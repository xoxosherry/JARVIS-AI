"""JARVIS 5 for Windows 11. Use --console for the old terminal view. Run with --choose --follow-up to use a headset
and take another question for up to 8 seconds after an answer. "Go to sleep"
returns to wake-word mode. Ctrl+C exits. Speech is processed locally. Confirmed web searches open Google in your browser.

Piper is optional: python -m pip install piper-tts==1.9.2
--voice-test plays a sample. --windows-voice uses Windows instead.
--text tests typed questions and preferences. --check tests Ollama.
--enable-startup and --disable-startup explicitly add/remove a visible
per-user sign-in shortcut. No shortcut is created during normal use.

Preferences and chat history are held only during this run. Say "clear memory"
to reset them. Voice files are cached separately. Piper voice and dataset info:
https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_GB/northern_english_male/medium/MODEL_CARD
Northern English male model, trained on OpenSLR 83, dataset CC BY-SA 4.0.
"""
import queue
import threading
from urllib.parse import urlencode
import io
import sys
import wave
import http.client
import re
from collections import deque
from datetime import datetime
import hashlib
import json
import tempfile
import urllib.request
import zipfile
import argparse
import math
import os
from pathlib import Path
import subprocess
import time


RATE = 16000
FRAME = 1280  # 80 milliseconds of 16 kHz mono audio


MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_URL = "https://alphacephei.com/vosk/models/" + MODEL_NAME + ".zip"
MODEL_SHA256 = "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498"
SYSTEM = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"

COMMANDS = {
    "open calculator": "Calculator",
    "open notepad": "Notepad",
    "open note pad": "Notepad",
    "open chrome": "Chrome",
    "open google chrome": "Chrome",
    "what time is it": "time",
    "volume up": "vol_up",
    "volume down": "vol_down",
    "toggle mute": "vol_toggle",
    "start work mode": "work_mode",
    "cancel": "cancel",
    "go to sleep": "sleep",
    "stop listening": "sleep",
    "clear memory": "forget",
}
GRAMMAR = json.dumps(["hey jarvis", "[unk]", *COMMANDS,
                      *("hey jarvis " + cmd for cmd in COMMANDS)])


def model_folder():
    """Check the official archive before unpacking into a new directory."""
    home = Path(__file__).resolve().parent
    path = home / MODEL_NAME
    if path.exists():
        if not (path / "am" / "final.mdl").is_file():
            raise RuntimeError(f"The model directory looks incomplete: {path}")
        return path
    print("First run: downloading the English command model (about 40 MB).")
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        archive = Path(tmp) / "model.zip"
        digest = hashlib.sha256()
        count = 0
        with urllib.request.urlopen(MODEL_URL, timeout=45) as src, archive.open("wb") as dst:
            while chunk := src.read(256 * 1024):
                count += len(chunk)
                if count > 45_000_000:
                    raise RuntimeError("Unexpected model size. Download stopped.")
                digest.update(chunk)
                dst.write(chunk)
                print(f"\rDownloaded {count / 1_000_000:.1f} MB", end="", flush=True)
        print()
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("Download incomplete or different from the expected model. "
                               "Check your connection and try again.")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        (Path(tmp) / MODEL_NAME).rename(path)
    return path


def open_mic(device):
    """Prefer 16 kHz. Some Windows drivers only accept the native rate."""
    info = sd.query_devices(device, kind="input")
    native = round(info["default_samplerate"])
    last_error = None
    for rate in dict.fromkeys([RATE, native, 48000, 44100]):
        for channels in (1, 2):
            if channels > info["max_input_channels"]:
                continue
            try:
                stream = sd.InputStream(device=device, channels=channels,
                                        dtype="int16", samplerate=rate)
                return stream, rate
            except sd.PortAudioError as exc:
                last_error = exc
    raise RuntimeError(f"Could not open this microphone. {last_error or ''}")


def audio_frame(block, rate):
    """Make one mono, signed 16-bit frame, with anti-aliasing if needed."""
    if rate == RATE and block.shape[1] == 1:
        return block[:, 0].copy()
    mono = block.mean(axis=1, dtype=np.float32)
    if rate != RATE:
        mono = resample_poly(mono, FRAME, len(mono))
    return np.rint(mono).clip(-32768, 32767).astype(np.int16)


def listen(stream, rate, detector, threshold):
    # Preserve the start of commands spoken immediately after the wake phrase.
    history = deque(maxlen=20)
    size = round(rate * FRAME / RATE)
    best = 0.0
    count = 0
    warned = False
    state("Warming up")
    print("Warming up...", flush=True)
    while True:
        check_input()
        block, overflow = stream.read(size)
        check_input()
        if overflow and not warned:
            print("\nSome audio was dropped. Close busy apps if this continues.")
            warned = True
        frame = audio_frame(block, rate)
        mic_level(frame)
        history.append(frame.tobytes())
        score = float(detector.predict(frame)["hey_jarvis"])
        count += 1
        if count <= 13:
            if count == 13:
                state("Ready")
                print('Ready. Say "Hey Jarvis".', flush=True)
            continue

        best = max(best, score)
        if score >= threshold:
            print(f"\rWake word detected!  Score {score:.3f}                         ")
            return b"".join(history)

        # A logarithmic scale keeps quiet speech visible on laptop microphones.
        peak = max(abs(int(frame.min())), abs(int(frame.max())))
        level = max(0, min(16, round(16 + 5 * math.log10(max(1, peak) / 32768))))
        bar = "#" * level + "-" * (16 - level)
        if PANEL:
            continue
        print(f"\rMic [{bar}]  Best score {best:.3f}  Target {threshold:.2f}",
              end="", flush=True)


VOICE_NAME = "en_GB-northern_english_male-medium.onnx"
VOICE_BASE = ("https://huggingface.co/rhasspy/piper-voices/resolve/main/"
              "en/en_GB/northern_english_male/medium/")
VOICE_HASHES = {
    VOICE_NAME: "41199d55776c142c151e018cf77bea80ca5f01b7b834f81cd781df5b751bf2fb",
    VOICE_NAME + ".json": "0159d481609238e47e31114496d004b86d7b49d1f95a81adfb6e5ff758d99013",
}
VOICE_DIR = Path(__file__).resolve().parent / "jarvis-voices"
VOICE = None
PREVIEW = "Good evening, Sherry. How can I help you today?"


def voice_asset(name):
    """Check the official model bytes before loading, including cached copies."""
    VOICE_DIR.mkdir(exist_ok=True)
    path = VOICE_DIR / name
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == VOICE_HASHES[name]:
                return path
        raise ValueError(f"Unexpected voice data. Move {path} aside and retry.")
    print("Downloading Piper voice file:", name, flush=True)
    with tempfile.TemporaryDirectory(dir=VOICE_DIR) as folder:
        partial = Path(folder) / "incoming"
        digest = hashlib.sha256()
        count = 0
        with urllib.request.urlopen(VOICE_BASE + name, timeout=90) as src, partial.open("wb") as dst:
            while chunk := src.read(512 * 1024):
                count += len(chunk)
                if count > 70000000:
                    raise ValueError("Voice file is larger than expected.")
                digest.update(chunk)
                dst.write(chunk)
                if count > 100000:
                    print(f"\rVoice model {count/1000000:4.1f} / 63.2 MB", end="", flush=True)
        if count > 100000:
            print()
        if digest.hexdigest() != VOICE_HASHES[name]:
            raise ValueError("Incomplete or changed voice download. Please retry later.")
        partial.rename(path)
    return path


def load_voice(windows_only=False):
    global VOICE
    VOICE = None
    if not windows_only:
        try:
            from piper_tts import PiperVoice
            path = voice_asset(VOICE_NAME)
            config = voice_asset(VOICE_NAME + ".json")
            VOICE = PiperVoice.load(str(path), config_path=str(config), use_cuda=False)
            print("Piper ready. British English voice.", flush=True)
            return
        except ImportError as exc:
            print("Piper unavailable:", exc)
            print(r"Install with .\.venv\Scripts\python.exe -m pip install piper-tts==1.9.2")
        except Exception as exc:
            print("Voice setup failed:", exc)
    print("Using Windows voice.")


def neural_audio(text):
    from piper_tts import SynthesisConfig
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        VOICE.synthesize_wav(text, out, syn_config=SynthesisConfig(
            length_scale=1.02, sentence_silence=0.18))
    if buffer.tell() <= 44:
        raise ValueError("Empty synthesized audio")
    return buffer.getvalue()


def say(text):
    """Speak only after closing the input stream. Never evaluate the reply."""
    global VOICE
    if PANEL and PANEL.stopped.is_set():
        return
    post("jarvis", text)
    state("Speaking")
    print("Jarvis >", text, flush=True)
    if VOICE is not None:
        try:
            import winsound
            wav = neural_audio(text)
            winsound.PlaySound(wav, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
            return
        except Exception as exc:
            print("Piper playback failed. Using Windows voice.", type(exc).__name__)
            VOICE = None
    powershell = (Path(os.environ.get("SystemRoot", r"C:\Windows"))
                  / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
    script = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice.SetOutputToDefaultAudioDevice()
    $voice.Speak($env:JARVIS_REPLY)
} finally {
    $voice.Dispose()
}
"""
    try:
        subprocess.run([str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive",
                        "-Command", script], check=True, timeout=55,
                       stdin=subprocess.DEVNULL, env={**os.environ, "JARVIS_REPLY": text})
    except (OSError, subprocess.SubprocessError):
        print("Windows could not play the spoken reply.")
        try:
            import winsound
            winsound.MessageBeep()
        except (ImportError, OSError, RuntimeError):
            pass


CHAT_MODEL = "qwen2.5:1.5b"
INSTRUCTIONS = (
    "You are Jarvis, Sherry's spoken question-answering assistant. Reply in plain English "
    "in one or two short sentences, at most 30 words. Answer the question directly. "
    "Use recent messages for follow-up questions. If the input sounds garbled, ask for "
    "clarification. Avoid markdown. You cannot run commands, browse the web, read local "
    "files or see a screen. Never claim you took an action. If unsure, say so."
)


class LocalAIError(Exception):
    pass


LOAD_SECONDS = 180
TEST_SECONDS = 60
ANSWER_SECONDS = 120
LIFETIME = "10m"
SMALL_MODEL = "qwen2.5:0.5b"


def local_api(path, payload=None, timeout=5):
    """Use the local Ollama server only. No proxy or HTTP redirects."""
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(payload).encode("utf-8"),
                               {"Content-Type": "application/json"})
        response = connection.getresponse()
        raw = response.read(1024 * 1024)
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError):
            data = None
        if response.status == 404 and path == "/api/chat":
            raise LocalAIError(f"Model missing. Run: ollama pull {CHAT_MODEL}")
        error = data.get("error") if isinstance(data, dict) else None
        if response.status != 200 or error:
            detail = str(error or response.reason)
            safe = "".join(c for c in detail if c.isprintable())[:280]
            raise LocalAIError(f"Ollama HTTP {response.status} - {safe}")
        if not isinstance(data, dict):
            raise LocalAIError("Unexpected data from the local Ollama service.")
        return data
    except TimeoutError as exc:
        raise LocalAIError(f"No response from Ollama within {timeout:g} seconds.") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise LocalAIError("Cannot reach Ollama on 127.0.0.1:11434. Open Ollama "
                           "from the Windows Start menu and retry.") from exc
    finally:
        connection.close()


def request_chat(messages, token_limit, timeout):
    payload = {"model": CHAT_MODEL, "messages": messages, "stream": False,
               "keep_alive": LIFETIME,
               "options": {"num_ctx": 2048, "num_predict": token_limit,
                           "temperature": 0.25}}
    return local_api("/api/chat", payload, timeout=timeout)


def reply_text(result):
    message = result.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise LocalAIError("Missing text in Ollama's reply.")
    return spoken_text(message["content"])


def check_ai():
    """Separate service availability, model loading and token generation."""
    stage = "server"
    try:
        print("[1/3] Checking local Ollama and model...", flush=True)
        models = local_api("/api/tags").get("models", [])
        if not any(m.get("name") == CHAT_MODEL or m.get("model") == CHAT_MODEL
                   for m in models if isinstance(m, dict)):
            raise LocalAIError(f"Model missing. Run: ollama pull {CHAT_MODEL}")
        print("      Found", CHAT_MODEL)
        stage = "model loading"
        print(f"[2/3] Loading model into memory (up to {LOAD_SECONDS:g} seconds)...", flush=True)
        start = time.monotonic()
        request_chat([], 72, LOAD_SECONDS)
        print(f"      Loaded in {time.monotonic()-start:.1f} s.", flush=True)
        stage = "test reply"
        print(f"[3/3] Testing a short reply (up to {TEST_SECONDS:g} seconds)...", flush=True)
        start = time.monotonic()
        test = request_chat([{"role": "user", "content": "Reply with just the word Ready."}],
                            10, TEST_SECONDS)
        reply_text(test)
        print(f"      Test reply received in {time.monotonic()-start:.1f} s.")
        print("Local AI ready.", flush=True)
        return True
    except LocalAIError as exc:
        print(f"AI check failed [{stage}]: {exc}", flush=True)
        if stage != "server" and "Model missing" not in str(exc):
            print("Quit Ollama from the system tray, reopen it and rerun this test.")
            if CHAT_MODEL != SMALL_MODEL:
                print(f"For a smaller model, run: ollama pull {SMALL_MODEL}")
                print("Then add --small to the Jarvis command.")
        return False


def spoken_text(raw):
    # Strip control characters, markup and very long completions before TTS.
    clean = "".join(c if c.isprintable() else " " for c in raw)
    clean = " ".join(re.sub(r"[*#\x60]+", "", clean).split())
    if len(clean) > 420:
        short = clean[:420]
        boundary = max(short.rfind(p) for p in (". ", "? ", "! "))
        clean = short[:boundary + 1] if boundary >= 80 else short.rsplit(" ", 1)[0] + "..."
    if not clean:
        raise LocalAIError("No spoken answer received. Please ask again.")
    return clean


def ask(question, history):
    turn = {"role": "user", "content": question[:900]}
    messages = [{"role": "system", "content": INSTRUCTIONS}, *history, turn]
    start = time.monotonic()
    result = request_chat(messages, 72, ANSWER_SECONDS)
    answer = reply_text(result)
    print(f"Reply received in {time.monotonic()-start:.1f} s.")
    history.extend((turn, {"role": "assistant", "content": answer}))
    return answer


# These values do not go into prompt history or a file.
FAVOURITES = {}
CATEGORIES = {
    "cricketer": "cricketer", "cricket player": "cricketer", "cricket": "cricketer",
    "batsman": "batsman", "batter": "batter", "bowler": "bowler",
    "color": "colour", "colour": "colour", "food": "food", "sport": "sport",
    "song": "song", "movie": "film", "film": "film", "actor": "actor",
    "team": "team", "cricket team": "cricket team", "singer": "singer",
}
FAV = r"(?:favou?rite|fav|fave)"
CATEGORY = r"(?P<category>" + "|".join(sorted(CATEGORIES, key=len, reverse=True)) + r")"
PREF = r"my " + FAV + " " + CATEGORY
SUBJECT = re.compile(PREF, re.I)
FIRST_PERSON = r"(?:please )?(?:remember (?:that )?)?"
VALUE = r"(?P<value>[^?!.;\n]{1,76})"
SET = re.compile(FIRST_PERSON + PREF + r"(?: is|'s| was changed to) " + VALUE, re.I)
REVERSE = re.compile(FIRST_PERSON + VALUE + r" is " + PREF, re.I)
CRICKET_HINTS = ("Cricket players: Virat Kohli, Sachin Tendulkar, Rohit Sharma, MS Dhoni, "
                 "Jasprit Bumrah, Yuvraj Singh, Rahul Dravid, Shubman Gill, AB de Villiers.")


def normal_words(text):
    return " ".join(text.replace("’", "'").replace(",", " ").split()).strip(" .?!")


def preference(text):
    """Handle explicit favourite statements, changes and direct recall without the LLM."""
    words = normal_words(text)
    subject = SUBJECT.search(words)
    if not subject:
        return None
    topic = CATEGORIES[subject["category"].lower()]
    if re.fullmatch(r"(?:please )?(?:forget|clear|remove) " + PREF, words, re.I):
        FAVOURITES.pop(topic, None)
        return f"I've cleared your favourite {topic}."
    match = SET.fullmatch(words) or REVERSE.fullmatch(words)
    if (match and not text.rstrip().endswith("?") and
            not re.match(r"^(?:who|what|which|tell|do you|can you|guess|name|remind)\b", words, re.I)):
        value = match["value"].strip()
        if (not value or len(value.split()) > 7 or
                value.casefold() in {"who", "what", "which", "unknown", "someone"} or
                re.search(r"\b(?:not|isn't|actually not|what|who|guess|don't)\b", value, re.I)):
            return f"Please say, my favourite {topic} is, followed by the name."
        FAVOURITES[topic] = value
        return f"I'll remember {value} as your favourite {topic} for this session."
    if (re.search(r"\b(?:who|what|which|tell|recall|remember|know|name|remind|guess)\b", words, re.I)
            or SUBJECT.fullmatch(words) or text.rstrip().endswith("?")):
        if topic in FAVOURITES:
            return f"Your favourite {topic} is {FAVOURITES[topic]}."
        return f"You haven't told me your favourite {topic} in this session yet."
    return None


def answer_question(question, history, voice=True):
    emit = say if voice else lambda text: print("Jarvis >", text)
    if normal_words(question).lower() in ("clear memory", "forget our conversation"):
        history.clear()
        FAVOURITES.clear()
        emit("Conversation and favourites cleared.")
        return False
    direct = preference(question)
    if direct:
        emit(direct)
        return True
    state("Thinking")
    print("Thinking locally...", flush=True)
    try:
        answer = ask(question, history)
        post("ai", True)
    except LocalAIError as exc:
        print("AI setup:", exc)
        post("ai", False)
        emit("I couldn't get an answer from the local model. Check PowerShell.")
        return False
    emit(answer)
    return True


def read_turn(stream, rate, speech, previous=b"", follow=False):
    """Retain a bounded clip in memory for a second, open-vocabulary pass."""
    import vosk
    recog = vosk.KaldiRecognizer(speech, RATE, GRAMMAR)
    recog.SetWords(True)
    state("Follow-up" if follow else "Listening")
    frames = [previous]
    if previous:
        recog.AcceptWaveform(previous)
    elif follow:
        print("Follow-up: up to 8 seconds. Say Go to sleep to end.", flush=True)
    else:
        print("Listening for a question or command...", flush=True)
    size = round(rate * FRAME / RATE)
    for i in range(100 if follow else 155):  # 80 ms per frame.
        check_input()
        block, overflow = stream.read(size)
        check_input()
        if overflow:
            print("Some audio was lost. Please repeat the question.")
            return "retry", b"", 0
        frame = audio_frame(block, rate)
        mic_level(frame)
        data = frame.tobytes()
        frames.append(data)
        if recog.AcceptWaveform(data):
            result = json.loads(recog.Result())
            if result.get("text"):
                break
            if i >= 60 and not follow:
                return None, b"", 0
    else:
        result = json.loads(recog.FinalResult())
    match = parse_command(result.get("text", ""))
    if match not in ("unknown", "time"):
        return match, b"", 0
    # Remove the wake phrase using Vosk word timestamps. This prevents words like
    # "jar of" at the start of an otherwise correctly transcribed question.
    skip = 0
    if previous:
        for word in result.get("result", [])[:2]:
            if word.get("word") == "jarvis":
                skip = round(word["end"] * RATE) * 2
                break
        if not skip:
            skip = max(0, len(previous) - 2 * FRAME * 2)
    return ("time_check" if match == "time" else "question"), b"".join(frames), skip


def speech_engine():
    """Prefer the English Whisper model. Keep the installed Vosk as a fallback."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    try:
        from faster_whisper import WhisperModel
        settings = dict(device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
        try:
            model = WhisperModel("base.en", local_files_only=True, **settings)
        except Exception:
            print("Getting the English speech model (about 148 MB on first run)...", flush=True)
            model = WhisperModel("base.en", **settings)
        print("Whisper ready.")
        return model
    except Exception as error:
        print(f"Using Vosk for questions because Whisper is unavailable ({type(error).__name__}).")
        print(r"To enable Whisper: .\.venv\Scripts\python.exe -m pip install faster-whisper==1.2.1")
        return None


def transcribe(speech, audio, skip, engine=None):
    if engine is not None:
        samples = np.frombuffer(audio[skip:], dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) < RATE // 5 or np.max(np.abs(samples)) < 0.001:
            return ""
        try:
            segments, _ = engine.transcribe(
                samples, language="en", beam_size=3, temperature=0.0,
                condition_on_previous_text=False, without_timestamps=True,
            )
            words = " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.75)
            # Re-decode only cricket preference statements with a neutral list
            # of spellings. Never use the hint itself as a stored answer.
            if re.search(r"\bmy (?:favou?rite|fav|fave) cricket(?:er| player)? (?:is|was)\b",
                         words, re.I) and not words.strip().endswith("?"):
                better, _ = engine.transcribe(
                    samples, language="en", beam_size=3, temperature=0.0,
                    condition_on_previous_text=False, without_timestamps=True,
                    hotwords=CRICKET_HINTS)
                fresh = " ".join(s.text.strip() for s in better if s.no_speech_prob < 0.75)
                improved = SET.fullmatch(normal_words(fresh))
                if improved and CATEGORIES[improved["category"].lower()] == "cricketer":
                    words = fresh
            return re.sub(r"^(?:hey[,\s]+)?jarvis\b[\s,.!]*", "", words, flags=re.I).strip()
        except (RuntimeError, ValueError) as error:
            print("Whisper could not decode audio. Using Vosk.", type(error).__name__)
    import vosk
    free = vosk.KaldiRecognizer(speech, RATE)
    # Short silence on either side helps the recognizer delimit the utterance.
    pad = bytes(6400)
    free.AcceptWaveform(pad + audio[skip:] + pad)
    text = json.loads(free.FinalResult()).get("text", "").strip()
    return re.sub(r"^(?:hey )?jarvis\b\s*", "", text, flags=re.I).strip()


def parse_command(text):
    """Accept an exact known phrase. Never send transcripts to a shell."""
    phrase = " ".join(text.lower().split())
    if phrase in ("", "hey", "jarvis", "hey jarvis"):
        return None
    for prefix in ("hey jarvis ", "jarvis "):
        if phrase.startswith(prefix):
            phrase = phrase[len(prefix):]
            break
    return COMMANDS.get(phrase, "unknown")


def executable(app):
    if app == "Calculator":
        return SYSTEM / "calc.exe"
    if app == "Notepad":
        return SYSTEM / "notepad.exe"
    if app == "Chrome":
        for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            root = os.environ.get(key)
            if root and Path(root).is_absolute():
                candidate = Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe"
                if candidate.is_file():
                    return candidate
    return None


def respond(action):
    if action == "cancel":
        say("Cancelled.")
    elif action == "time":
        say("It is " + datetime.now().strftime("%I:%M %p").lstrip("0"))
    elif action in ("Calculator", "Notepad", "Chrome"):
        path = executable(action)
        if path is None or not path.is_file():
            say(f"I couldn't find {action} on this computer.")
            return
        try:
            subprocess.Popen([str(path)], shell=False)
        except OSError as exc:
            print("Could not start the app:", exc)
            say(f"I couldn't open {action}.")
        else:
            say(f"Opening {action}.")
    elif action:
        say("I didn't recognize that command.")
    else:
        print("No command heard. Returning to the wake word.")


def choose_device(args):
    if not args.choose and not args.list:
        return args.device
    inputs = {}
    for i, info in enumerate(sd.query_devices()):
        if info["max_input_channels"]:
            host = sd.query_hostapis(info["hostapi"])["name"]
            inputs[i] = info["name"]
            print(f"{i:3}  {inputs[i]} ({host})")
    if not inputs:
        raise RuntimeError("No microphones available. Check Windows microphone permissions.")
    if args.list:
        return None
    while True:
        answer = input("Headset microphone number (Enter for Windows default): ").strip()
        if not answer:
            return None
        if answer.isdecimal() and int(answer) in inputs:
            return int(answer)
        print("Choose an input number from the list above.")



# The audio worker owns the microphone. The Tk thread only exchanges plain data.
class Controls:
    def __init__(self):
        self.events = queue.SimpleQueue()
        self.requests = queue.Queue(maxsize=1)
        self.paused = threading.Event()
        self.stopped = threading.Event()
        self.level = 0
        self.enabled = False

    def send(self, command):
        if self.enabled and not self.stopped.is_set():
            try:
                self.requests.put_nowait(command)
                return True
            except queue.Full:
                pass
        return False


class Recheck(Exception):
    pass


PANEL = None


def post(kind, text):
    if PANEL:
        PANEL.events.put((kind, text))


def state(label):
    post("state", label)


def check_input():
    if PANEL and (PANEL.stopped.is_set() or PANEL.paused.is_set()
                  or not PANEL.requests.empty()):
        raise Recheck


def mic_level(frame):
    if PANEL:
        peak = max(abs(int(frame.min())), abs(int(frame.max())))
        PANEL.level = min(1.0, math.sqrt(peak / 13500))


def heard(text):
    print("I heard >", text, flush=True)
    post("you", text)


# No assistant-generated text is passed to these commands. Desktop actions
# require a direct voice phrase or a local dashboard request.
APPS = None
ALIASES = {
    "outlook": ("outlook", "outlook new", "outlook classic", "microsoft outlook", "outlook for windows"),
    "teams": ("microsoft teams", "teams", "microsoft teams work or school", "microsoft teams classic"),
    "word": ("word", "microsoft word"),
    "excel": ("excel", "microsoft excel"),
    "edge": ("microsoft edge", "edge"),
    "powerpoint": ("powerpoint", "microsoft powerpoint"),
    "code": ("visual studio code",), "vs code": ("visual studio code",),
    "file explorer": ("file explorer", "windows explorer"),
}
PENDING = None


def key_name(value):
    return " ".join(re.findall(r"\w+", value.casefold().replace("_", " ")))


def app_index():
    global APPS
    if APPS is not None:
        return APPS
    ps = SYSTEM / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    # Fixed, read-only Start menu query. No speech enters PowerShell.
    listing = """
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
@(Get-StartApps | Select-Object Name,AppID) | ConvertTo-Json -Compress
"""
    result = subprocess.run([str(ps), "-NoProfile", "-NonInteractive", "-Command", listing],
                            check=True, capture_output=True, timeout=16,
                            encoding="utf-8-sig", errors="replace")
    entries = json.loads(result.stdout or "[]")
    found = {}
    for item in entries if isinstance(entries, list) else [entries]:
        name, target = item.get("Name"), item.get("AppID")
        if not isinstance(name, str) or not isinstance(target, str):
            continue
        label = key_name(name)
        if (not label or not target or re.search(r'[\x00-\x1f",/]', target)
                or re.search(r"\b(uninstall|uninstaller|remove|reset|shutdown|restart|"
                             r"powershell|terminal|command prompt|run as|recovery)\b", label)):
            continue
        found.setdefault(label, []).append((name, target))
    if found:
        APPS = found
    return found


def start_installed(label):
    # Only one exact Start menu label may match. Never execute a raw transcription.
    key = key_name(label)
    for name in ("teams", "outlook", "edge", "word", "excel", "powerpoint"):
        if key == "microsoft " + name:
            key = name
    entries = app_index()
    for choice in ALIASES.get(key, (key,)):
        matched = entries.get(choice, [])
        if len(matched) == 1:
            title, target = matched[0]
            subprocess.Popen([str(SYSTEM.parent / "explorer.exe"), "shell:AppsFolder\\" + target],
                             shell=False)
            return title
        if len(matched) > 1:
            return None
    return None


def change_volume(mode):
    """Send only the dedicated Windows audio keys, in press/release pairs."""
    import ctypes as ct
    from ctypes import wintypes as wt

    class Key(ct.Structure):
        _fields_ = [("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
                    ("time", wt.DWORD), ("extra", ct.c_size_t)]

    class Mouse(ct.Structure):
        _fields_ = [("x", wt.LONG), ("y", wt.LONG), ("data", wt.DWORD),
                    ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ct.c_size_t)]

    class EventData(ct.Union):
        _fields_ = [("key", Key), ("mouse", Mouse)]

    class Event(ct.Structure):
        _fields_ = [("type", wt.DWORD), ("value", EventData)]

    vk = {"toggle": 0xAD, "down": 0xAE, "up": 0xAF}[mode]
    send = ct.WinDLL("user32", use_last_error=True).SendInput
    send.argtypes = [wt.UINT, ct.POINTER(Event), ct.c_int]
    send.restype = wt.UINT
    count = 2 if mode == "toggle" else 6
    events = (Event * count)()
    for i, event in enumerate(events):
        event.type = 1
        event.value.key.vk = vk
        event.value.key.flags = 1 | (2 if i % 2 else 0)
    if send(count, events, ct.sizeof(Event)) != count:
        raise OSError("Windows did not accept the audio key.")


VOLUME_WORDS = {
    "volume up": "up", "turn up the volume": "up", "increase volume": "up",
    "turn the volume up": "up", "increase the volume": "up", "louder": "up",
    "volume down": "down", "turn down the volume": "down", "lower the volume": "down",
    "turn the volume down": "down", "decrease volume": "down", "quieter": "down",
    "toggle mute": "toggle", "toggle sound": "toggle", "toggle speaker mute": "toggle",
}
WEB_PHRASE = re.compile(r"^(?:please )?(?:search (?:the )?(?:web|internet|google) for|"
                        r"google search for|search for|google)\s+(.+)$", re.I)


def desktop_request(text, history):
    """Handle one human request. Returns whether a follow-up makes sense."""
    global PENDING
    phrase = " ".join(text.split()).strip(" .!?")
    low = phrase.lower().replace("’", "'")
    if low in ("clear memory", "forget our conversation", "pause microphone", "pause the microphone", "pause mic"):
        PENDING = None
    if PENDING is not None:
        query, deadline = PENDING
        PENDING = None
        if low in ("confirm search", "confirm the search", "confirmed search") and time.monotonic() <= deadline:
            url = "https://www.google.com/search?" + urlencode({"q": query})
            os.startfile(url)
            say("Opening the search results.")
            return False
        say("Search cancelled.")
        return False
    if low in ("cancel", "stop listening", "go to sleep", "never mind", "nevermind",
               "goodbye", "that's all", "that is all"):
        say("Back to wake word mode.")
        return False
    if low in ("confirm search", "confirm the search", "confirmed search"):
        say("There's no active search to confirm.")
        return False
    if low in ("pause microphone", "pause the microphone", "pause mic") and PANEL:
        PANEL.paused.set()
        post("jarvis", "Microphone paused. Click Resume mic when you're ready.")
        return False
    if low in ("clear memory", "forget our conversation"):
        post("clear", "")
        return answer_question("clear memory", history)
    if low in VOLUME_WORDS:
        mode = VOLUME_WORDS[low]
        change_volume(mode)
        status = {"up": "Volume up", "down": "Volume down", "toggle": "Speaker mute toggled"}[mode]
        print(status)
        post("jarvis", status)
        return False
    if low in ("start work mode", "work mode", "start my work day", "start my workday"):
        state("Opening apps")
        results = [start_installed(app) for app in ("teams", "outlook")]
        if all(results):
            say("Opening Teams and Outlook.")
        elif any(results):
            missing = "Outlook" if results[0] else "Teams"
            say("Opening " + next(r for r in results if r) + ". I couldn't find " + missing + ".")
        else:
            say("I couldn't find Teams or Outlook in your Start menu.")
        return False
    search = WEB_PHRASE.fullmatch(phrase)
    if search:
        query = search[1].strip()
        if not 1 <= len(query) <= 250:
            say("Try a shorter search.")
            return False
        say(f"Search Google for {query}? Say confirm search, or cancel.")
        PENDING = (query, time.monotonic() + 25)
        return True
    if low in ("time", "tell me the time", "what's the time", "what time is it", "what is the time"):
        respond("time")
        return False
    match = re.fullmatch(r"(?:please )?(?:open|launch|start) (.+)", low)
    if match:
        label = match[1].removesuffix(" please")
        fixed = COMMANDS.get("open " + label)
        if fixed in ("Calculator", "Notepad", "Chrome"):
            respond(fixed)
            return False
        state("Finding app")
        title = start_installed(label)
        say(f"Opening {title}." if title else "I couldn't find a unique match in the Start menu.")
        return False
    if low.startswith(("close ", "shut down ", "delete ", "send an email", "run a command")):
        say("That action isn't enabled.")
        return False
    return answer_question(text, history)


def handle_request(text, history):
    heard(text)
    try:
        return desktop_request(text, history)
    except (OSError, ValueError, subprocess.SubprocessError, AttributeError) as error:
        print("Desktop error:", error)
        say("Windows couldn't complete that action.")
        return False


def process(turn, speech, history, engine):
    action, audio, skip = turn
    if action in ("question", "time_check"):
        state("Recognizing")
        question = transcribe(speech, audio, skip, engine)
        if PANEL and (PANEL.paused.is_set() or PANEL.stopped.is_set()):
            return False
        if not question:
            post("jarvis", "I didn't catch that. Please try again.")
            return False
        return handle_request(question, history)
    if action == "retry":
        say("Please try again.")
        return False
    original = next((key for key, value in COMMANDS.items() if value == action), None)
    return handle_request(original, history) if original else False



def orb_image(tk, size):
    """Render a static depth-shaded surface once. Only the audio bars animate."""
    xx = np.linspace(-1.6, 1.6, size, dtype=np.float32)
    x, y = np.meshgrid(xx, xx)
    r = np.sqrt(x*x + y*y)
    phi = np.arctan2(y, x)
    z = np.sqrt(np.maximum(1 - r*r, 0))
    hue = np.clip((x - y + 1.1)/2.25, 0, 1)
    base = np.array([14., 24., 39.])
    light = np.dstack([40+28*hue, 110+139*hue, 252-23*hue])
    glow = .29*np.exp(-((r-.95)/.24)**2) + .06*np.exp(-((r-1.2)/.26)**2)
    intensity = np.zeros_like(r)
    for k in range(3):
        wave = (.10*np.sin(3*phi + 1.5*k + 4*r) + .075*np.cos(2*phi-2*r+k))
        surface = .89 + wave
        distance = r - surface
        intensity += .52*np.exp(-(distance/.014)**2)+.13*np.exp(-(distance/.075)**2)
    stripes = (.5+.5*np.cos(82*r + 5*np.cos(4*phi+8*r)+6*np.sin(phi*2-5*r)))**6
    lightness = glow + intensity + (r < 1)*(.08+.24*(1-z)+stripes*.48*r)
    lightness *= np.clip(.46 + r, .4, 1)
    rgb = base + lightness[...,None]*light
    rgb += (np.exp(-((r-.85)/.25)**2)*(.55+.45*np.sin(3*phi+2))*40)[...,None]
    pixels = np.clip(rgb, 0, 255).astype('uint8')
    return tk.PhotoImage(data=f'P6\n{size} {size}\n255\n'.encode()+pixels.tobytes(), format='PPM')


class Dashboard:
    def __init__(self, root, tk, controls, device_name, follow):
        self.root, self.tk, self.ctrl = root, tk, controls
        self.level, self.phase = 0, 0
        self.current = "Starting"
        self.follow = follow
        self.bg, self.panel, self.line = "#090f1b", "#0e1827", "#203147"
        self.ink, self.muted, self.cyan = "#eff6ff", "#9aafc6", "#64e5e4"
        self.s = min(1.18, (root.winfo_screenwidth()-35)/1000, (root.winfo_screenheight()-100)/656)
        self.s = max(.54, self.s)
        self.p = lambda x: round(x*self.s)
        p = self.p
        root.title("Jarvis  •  Voice assistant")
        root.geometry(f"{p(1000)}x{p(656)}")
        root.resizable(False,False)
        root.configure(bg=self.bg)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.font = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
        c = self.c = tk.Canvas(root,width=p(1000),height=p(656),bg=self.bg,highlightthickness=0)
        c.pack()
        self.pill(27,21,65,59,11,"#1a394e")
        for i,h in enumerate([6,16,24,14,8]):
            self.line_at([36+i*5,40-h/2,36+i*5,40+h/2],self.cyan,2.5)
        self.txt(78,39,"JARVIS",23,self.ink,True)
        self.pill(180,27,218,51,10,"#172538")
        self.txt(199,39,"V5",12,self.muted,True,"center")
        self.indicator=c.create_oval(p(252),p(36),p(260),p(44),outline="",fill="#fcb963")
        self.ai_label=self.txt(270,39,"Connecting",13,self.muted)
        self.button("work",793,19,179,42,"Start work mode",lambda:self.send("start work mode"),"briefcase")
        self.pill(26,80,443,589,24,self.panel,self.line)
        self.pill(462,80,974,589,24,self.panel,self.line)
        self.voice_label=self.txt(49,108,"Preparing voice",12,self.muted)
        self.follow_label=self.txt(419,108,"8s follow-up" if follow else "Wake word",12,self.muted,False,"e")
        self.orb=orb_image(tk,p(292))
        c.create_image(p(234),p(265),image=self.orb)
        for i in range(96):
            a=math.tau*i/96
            rr=128 if i%8==0 else 124
            self.line_at([234+120*math.cos(a),265+120*math.sin(a),
                          234+rr*math.cos(a),265+rr*math.sin(a)],
                         "#578caa" if i%8==0 else "#26516f",1.2)
        self.bars=[]
        for i in range(-12,13):
            self.bars.append(self.line_at([234+4*i,263,234+4*i,267],"#ebffff",2.2))
        self.status=self.txt(234,429,"Starting",27,self.ink,True,"center")
        self.sub=self.txt(234,465,"Loading local speech models",14,self.muted,False,"center")
        self.button("pause",49,514,173,50,"Pause mic",self.toggle,"pause")
        self.button("talk",233,514,186,50,"Talk now",lambda:self.send("@talk"),"mic",True)
        self.txt(489,115,"Conversation",19,self.ink,True)
        self.button("clear",805,98,144,34,"Clear memory",lambda:self.send("clear memory"),None,False,12)
        self.line_at([488,149,948,149],self.line)
        self.log=tk.Text(c,wrap="word",bg=self.panel,fg=self.ink,relief="flat",borderwidth=0,
                         highlightthickness=0,font=self.f(15),state="disabled",
                         padx=p(2),pady=p(4),cursor="arrow",spacing2=p(3),takefocus=False)
        self.log.tag_configure("you",foreground="#a7b9ff",font=self.f(12,True),spacing1=p(10),spacing3=p(4))
        self.log.tag_configure("jarvis",foreground=self.cyan,font=self.f(12,True),spacing1=p(10),spacing3=p(4))
        self.log.tag_configure("body",spacing3=p(10),foreground=self.ink)
        self.log_window=c.create_window(p(487),p(158),window=self.log,width=p(463),height=p(342),anchor="nw",state="hidden")
        self.txt(490,197,"What would you like to do?",19,self.ink,True,tag="examples")
        self.txt(490,228,"Choose a suggestion to try it.",14,self.muted,tag="examples")
        for i, (title,cmd,icon) in enumerate([
                ("Open Calculator","open calculator","calc"),
                ("Explain why the sky is blue","Why is the sky blue?","spark"),
                ("Search the web for…","@search","search")]):
            self.button("sample"+str(i),489,263+70*i,459,56,title,lambda s=cmd:self.send(s),icon,False,14,"examples",True)
        self.pill(486,509,950,566,15,"#131f32","#334761")
        self.entry=tk.Entry(c,font=self.f(15),relief="flat",borderwidth=0,bg="#131f32",
                            fg=self.ink,insertbackground=self.cyan,highlightthickness=0)
        c.create_window(p(503),p(538),window=self.entry,width=p(379),height=p(34),anchor="w")
        self.placeholder="Type a question or command"
        self.hint=True
        self.entry.insert(0,self.placeholder)
        self.entry.configure(fg=self.muted)
        self.entry.bind("<FocusIn>",self.focus_entry)
        self.entry.bind("<FocusOut>",self.restore_hint)
        self.entry.bind("<Return>",self.submit)
        self.button("send",897,517,43,41,"",self.submit,"send",True)
        self.icon("mic",44,622,self.muted,None)
        name=device_name if len(device_name)<=48 else device_name[:46]+"…"
        self.txt(64,622,name,13,self.muted)
        self.txt(631,622,"Speaker volume",13,self.muted,False,"e")
        self.button("minus",649,603,46,38,"",lambda:self.send("volume down"),"minus")
        self.button("mute",704,603,127,38,"Toggle mute",lambda:self.send("toggle mute"),None,False,13)
        self.button("plus",840,603,46,38,"",lambda:self.send("volume up"),"plus")
        self.button("exit",902,603,71,38,"Exit",self.close,None,False,13)
        root.bind("<Escape>",lambda e:self.close())
        self.root.after(45,self.tick)

    def f(self,size,bold=False):
        return (self.font,-max(9,self.p(size)),"bold" if bold else "normal")

    def pill(self,x,y,x2,y2,r,fill,stroke="",tags=()):
        v=[x+r,y,x+r,y,x2-r,y,x2-r,y,x2,y,x2,y+r,x2,y+r,x2,y2-r,x2,y2-r,
           x2,y2,x2-r,y2,x2-r,y2,x+r,y2,x+r,y2,x,y2,x,y2-r,x,y2-r,x,y+r,x,y+r,x,y]
        return self.c.create_polygon([self.p(k) for k in v],smooth=True,splinesteps=18,
                                    fill=fill,outline=stroke,width=1,tags=tags)

    def txt(self,x,y,text,size,color,bold=False,anchor="w",tag=()):
        return self.c.create_text(self.p(x),self.p(y),text=text,fill=color,anchor=anchor,
                                  font=self.f(size,bold),tags=tag)

    def line_at(self,coords,fill,width=1,tags=()):
        return self.c.create_line([self.p(v) for v in coords],capstyle="round",joinstyle="round",
                                  fill=fill,width=max(1,self.p(width)),tags=tags)

    def icon(self,kind,x,y,color,tags):
        def path(*points):
            self.line_at([n+(x if i%2==0 else y) for i,n in enumerate(points)],color,1.7,tags or ())
        def circle(cx,cy,r):
            self.c.create_oval(self.p(x+cx-r),self.p(y+cy-r),self.p(x+cx+r),self.p(y+cy+r),
                               outline=color,width=self.p(1.6),tags=tags or ())
        if kind=="mic":
            path(-3,-5,-3,1,-2,3,0,4,2,3,3,1,3,-5,2,-7,0,-8,-2,-7,-3,-5)
            path(-7,0,-6,4,-3,6,0,7,3,6,6,4,7,0)
            path(0,7,0,10)
        elif kind=="pause":
            path(-3,-6,-3,6)
            path(3,-6,3,6)
        elif kind=="briefcase":
            path(-9,-4,9,-4,9,7,-9,7,-9,-4)
            path(-3,-5,-3,-8,3,-8,3,-5)
            path(-9,0,0,2,9,0)
        elif kind=="calc":
            path(-7,-9,7,-9,7,9,-7,9,-7,-9)
            path(-3,-5,3,-5)
            for i in [-3,0,3]:
                path(i,0,i,.5)
                path(i,4,i,4.5)
        elif kind=="spark":
            path(-2,-8,0,-2,6,0,0,2,-2,8,-4,2,-10,0,-4,-2,-2,-8)
            path(6,-9,6,-5)
            path(4,-7,8,-7)
        elif kind=="search":
            circle(-2,-2,6)
            path(3,3,8,8)
        elif kind=="send":
            path(0,8,0,-8)
            path(-7,-1,0,-8,7,-1)
        elif kind in ("plus","minus"):
            path(-6,0,6,0)
            if kind=="plus":
                path(0,-6,0,6)

    def button(self,key,x,y,w,h,title,action,icon=None,primary=False,size=14,group="",align=False):
        tags=(key,group) if group else (key,)
        bg,hover,fg=("#63e2df","#98f4eb","#062533") if primary else ("#18273b","#233950",self.ink)
        box=self.pill(x,y,x+w,y+h,min(13,h/3),bg,"" if primary else "#273b52",tags)
        if title:
            pos=x+51 if align else x+w/2+(12 if icon else 0)
            self.txt(pos,y+h/2,title,size,fg,primary,"w" if align else "center",tags+(key+"_name",))
        if icon:
            off=24 if align else ((w-len(title)*size*.5)/2-11 if title else w/2)
            self.icon(icon,x+off,y+h/2,self.cyan if align else fg,tags+(key+"_icon",))
        if align:
            self.line_at([x+w-28,y+h/2-4,x+w-24,y+h/2,x+w-28,y+h/2+4],self.muted,1.6,tags)
        def paint(on):
            self.c.itemconfigure(box,fill=hover if on else bg)
            self.c.configure(cursor="hand2" if on else "")
        self.c.tag_bind(key,"<Enter>",lambda e:paint(True))
        self.c.tag_bind(key,"<Leave>",lambda e:paint(False))
        self.c.tag_bind(key,"<Button-1>",lambda e:action())

    def focus_entry(self,event=None):
        if self.hint:
            self.entry.delete(0,"end")
            self.hint=False
            self.entry.configure(fg=self.ink)

    def restore_hint(self,event=None):
        if not self.entry.get():
            self.entry.insert(0,self.placeholder)
            self.entry.configure(fg=self.muted)
            self.hint=True

    def submit(self,event=None):
        text=self.entry.get().strip()
        if text and not self.hint and self.send(text):
            self.entry.delete(0,"end")
            self.c.focus_set()
            self.restore_hint()

    def send(self,text):
        if text=="@search":
            self.focus_entry()
            self.entry.focus_set()
            self.entry.delete(0,"end")
            self.entry.insert(0,"Search the web for ")
            self.entry.icursor("end")
            return True
        if text=="@talk" and self.ctrl.paused.is_set():
            self.c.itemconfigure(self.sub,text="Resume the mic to talk")
            return False
        if not self.ctrl.send(text):
            self.c.itemconfigure(self.sub,text="Please wait a moment")
            return False
        return True

    def toggle(self):
        suspended=self.ctrl.paused.is_set()
        if suspended:
            self.ctrl.paused.clear()
        else:
            self.ctrl.paused.set()
        self.c.itemconfigure("pause_name",text="Pause mic" if suspended else "Resume mic")
        self.c.itemconfigure("pause_icon",state="normal" if suspended else "hidden")
        self.c.itemconfigure(self.status,text="Resuming" if suspended else "Pausing")

    def append(self,kind,value):
        self.c.itemconfigure("examples",state="hidden")
        self.c.itemconfigure(self.log_window,state="normal")
        self.log.configure(state="normal")
        stamp=datetime.now().strftime("%H:%M")
        self.log.insert("end",("YOU" if kind=="you" else "JARVIS")+"    "+stamp+"\n",kind)
        self.log.insert("end",value+"\n","body")
        if int(self.log.index('end-1c').split(".")[0])>200:
            self.log.delete("1.0","41.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def event(self,key,value):
        if key=="state":
            self.current=value
            tip={"Ready":"Say “Hey Jarvis” or click Talk now",
                 "Listening":"Speak your question or command",
                 "Follow-up":"Speak again or say “Go to sleep”",
                 "Paused":"Microphone off  ·  You can still type",
                 "Thinking":"Generating a local reply",
                 "Speaking":"Microphone off during playback",
                 "Recognizing":"Transcribing on this device",
                 "Microphone error":"Check the headset, then resume",
                 "Setup error":"See PowerShell for details",
                 "Warming up":"Checking your microphone"}.get(value,"Please wait a moment")
            self.c.itemconfigure(self.status,text=value)
            self.c.itemconfigure(self.sub,text=tip)
        elif key in ("you","jarvis"):
            self.append(key,value)
        elif key=="clear":
            self.log.configure(state="normal")
            self.log.delete("1.0","end")
            self.log.configure(state="disabled")
        elif key=="voice":
            self.c.itemconfigure(self.voice_label,text=value)
        elif key=="ai":
            self.c.itemconfigure(self.ai_label,text="Local AI connected" if value else "Local AI unavailable")
            self.c.itemconfigure(self.indicator,fill="#5ee2b1" if value else "#f6b86a")
        elif key=="paused":
            self.c.itemconfigure("pause_name",text="Resume mic")
            self.c.itemconfigure("pause_icon",state="hidden")

    def tick(self):
        while not self.ctrl.events.empty():
            self.event(*self.ctrl.events.get_nowait())
        if self.ctrl.stopped.is_set():
            self.root.destroy()
            return
        listen=self.current in ("Ready","Listening","Follow-up")
        self.level=.62*self.level+.38*(self.ctrl.level if listen else 0)
        self.phase+=.22
        if self.root.state()!="iconic":
            for i,bar in enumerate(self.bars):
                j=i-12
                amp=8+29*self.level if listen else (19 if self.current=="Speaking" else 5)
                a=2+amp*math.exp(-j*j/90)*(.63+.36*math.sin(.98*j+self.phase)+.23*math.cos(.66*j-1.4*self.phase))
                if self.current=="Paused":
                    a=1
                x=self.p(234+4*j)
                self.c.coords(bar,x,self.p(265-a),x,self.p(265+a))
        self.root.after(65 if self.root.state()!="iconic" else 320,self.tick)

    def close(self):
        self.ctrl.stopped.set()
        self.ctrl.paused.set()
        self.root.destroy()


# Windows startup is opt-in. Create a normal, visible user shortcut. Do not
# modify the registry or schedule a task. Remove only the shortcut we created.
SHORTCUT_SCRIPT = """
$ErrorActionPreference = 'Stop'
$folder = [Environment]::GetFolderPath([Environment+SpecialFolder]::Startup)
$file = Join-Path $folder 'Jarvis Voice V5.lnk'
$owner = 'Jarvis Voice V5 - user sign-in'
$ws = New-Object -ComObject WScript.Shell
$link = $ws.CreateShortcut($file)
if ((Test-Path -LiteralPath $file) -and ($link.Description -ne $owner)) {
    throw 'An unrelated shortcut already uses this name. No changes were made.'
}
if ($env:JV5_ACTION -eq 'remove') {
    if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
    Write-Output 'Automatic startup disabled.'
} else {
    $link.Description = $owner
    $link.TargetPath = $env:JV5_PYTHON
    $link.Arguments = $env:JV5_ARGS
    $link.WorkingDirectory = $env:JV5_DIR
    $link.WindowStyle = 1
    $link.Save()
    if (!(Test-Path -LiteralPath $file)) { throw 'Shortcut was not saved.' }
    Write-Output 'Jarvis will open in a visible window at your next Windows sign-in.'
}
"""


def startup(args, device=None):
    if sys.platform != "win32":
        raise SystemExit("Startup shortcuts are available on Windows only.")
    script = Path(__file__).resolve()
    params = [str(script), "--at-sign-in", "--threshold", str(args.threshold)]
    if not args.disable_startup and device is not None:
        mic = sd.query_devices(device, kind="input")
        params += ["--input-name", mic["name"], "--input-host", sd.query_hostapis(mic["hostapi"])["name"]]
    for option in ("small", "follow_up", "windows_voice"):
        if getattr(args, option):
            params.append("--" + option.replace("_", "-"))
    env = dict(os.environ, JV5_ACTION="remove" if args.disable_startup else "create",
               JV5_PYTHON=sys.executable, JV5_DIR=str(script.parent),
               JV5_ARGS=subprocess.list2cmdline(params))
    powershell = SYSTEM / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-Command",
                    SHORTCUT_SCRIPT], env=env, check=True, timeout=25)


def select_input(args):
    if args.input_name:
        matches = [i for i, d in enumerate(sd.query_devices())
                   if d["max_input_channels"] and d["name"] == args.input_name and
                   sd.query_hostapis(d["hostapi"])["name"] == args.input_host]
        if len(matches) == 1:
            return matches[0]
        print("Saved headset not identified. Please select a microphone.")
        args.choose = True
    return choose_device(args)


def main():
    global CHAT_MODEL
    parser = argparse.ArgumentParser(description="Jarvis voice commands and local Q&A")
    mic = parser.add_mutually_exclusive_group()
    mic.add_argument("--list", action="store_true", help="show input devices")
    mic.add_argument("--choose", action="store_true", help="pick the headset at startup")
    mic.add_argument("--device", type=int, help="microphone number")
    mic.add_argument("--text", action="store_true", help="type questions, without the microphone")
    mic.add_argument("--check", action="store_true", help="only test Ollama, without starting the mic")
    mic.add_argument("--voice-test", action="store_true", help="try the new voice without the microphone")
    mic.add_argument("--enable-startup", action="store_true", help="choose a mic and add a Windows sign-in shortcut")
    mic.add_argument("--disable-startup", action="store_true", help="remove only this app's shortcut")
    parser.add_argument("--at-sign-in", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--input-name", help=argparse.SUPPRESS)
    parser.add_argument("--input-host", help=argparse.SUPPRESS)
    parser.add_argument("--follow-up", action="store_true", help="allow 8 seconds for a follow-up after Q&A")
    parser.add_argument("--windows-voice", action="store_true", help="use Windows speech instead of Piper")
    parser.add_argument("--console", action="store_true", help="use the terminal without the desktop panel")
    parser.add_argument("--small", action="store_true", help="use qwen2.5:0.5b if installed")
    parser.add_argument("--threshold", type=float, default=0.50, help="wake-word sensitivity threshold")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Choose a threshold above 0 and up to 1.")
    if args.small:
        CHAT_MODEL = SMALL_MODEL
    if args.check:
        raise SystemExit(0 if check_ai() else 1)
    if args.disable_startup:
        startup(args)
        return
    if args.voice_test:
        load_voice(args.windows_voice)
        say(PREVIEW)
        return
    if args.at_sign_in:
        print("Jarvis sign-in startup. Press Ctrl+C to stop.", flush=True)
        time.sleep(7)
    print("JARVIS V5 | Local commands and Q&A | Ctrl+C to stop")
    history = deque(maxlen=6)
    if args.text:
        if not check_ai():
            print("Local favourites are still available.")
        print("Type a question or /exit to finish.")
        while True:
            q = input("You > ").strip()
            if q.lower() == "/exit":
                return
            if q:
                answer_question(q, history, voice=False)
    # Diagnostics and text mode work even if an audio dependency is broken.
    global np, sd, Model, resample_poly
    try:
        import numpy as np
        import sounddevice as sd
        from openwakeword.model import Model
        from scipy.signal import resample_poly
    except ImportError as error:
        raise SystemExit(f"Voice dependency missing: {error}. Use the Jarvis virtual environment.")
    try:
        voice_loop(args, history)
    except sd.PortAudioError as error:
        print("\nMicrophone error:", error)
        raise SystemExit("Check the Windows input device and try --choose.")


def voice_loop(args, history):
    if args.enable_startup:
        args.choose = True
    device = select_input(args)
    if args.enable_startup:
        startup(args, device)
        return
    if args.list:
        return
    try:
        import vosk
    except ImportError:
        raise SystemExit(r"Run .\.venv\Scripts\python.exe -m pip install vosk==0.3.45")
    global PANEL
    name = sd.query_devices(device, kind="input")["name"]
    print("Microphone:", name)
    if args.console:
        run_audio(args, history, device)
        return
    try:
        import tkinter as tk
        root = tk.Tk()
    except (ImportError, RuntimeError) as error:
        print("Dashboard unavailable. Using terminal:", error)
        run_audio(args, history, device)
        return
    except Exception as error:
        if type(error).__name__ != "TclError":
            raise
        print("Display unavailable. Using terminal:", error)
        run_audio(args, history, device)
        return
    PANEL = Controls()
    panel = Dashboard(root, tk, PANEL, name, args.follow_up)
    worker = threading.Thread(target=audio_worker, args=(args, history, device), daemon=True)
    worker.start()
    try:
        root.mainloop()
    finally:
        PANEL.stopped.set()
        PANEL.paused.set()
        worker.join(timeout=1)


def audio_worker(args, history, device):
    try:
        run_audio(args, history, device)
    except (Exception, SystemExit) as exc:
        print("Audio setup error:", exc)
        state("Setup error")
        post("jarvis", str(exc)[:250])
        PANEL.enabled = False


def run_audio(args, history, device):
    global PENDING
    import vosk
    vosk.SetLogLevel(-1)
    state("Loading speech")
    speech = vosk.Model(str(model_folder()))
    engine = speech_engine()
    state("Loading voice")
    load_voice(args.windows_voice)
    post("voice", "Piper  /  English UK" if VOICE else "Windows voice")
    detector = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    state("Checking AI")
    connected = check_ai()
    post("ai", connected)
    if not connected:
        print("Voice commands still work. Ollama will retry on the next question.")
    print('Say "Hey Jarvis", then wait for "Yes, Sherry?".')
    if PANEL:
        PANEL.enabled = True
    while not PANEL or not PANEL.stopped.is_set():
        try:
            requested = None
            if PANEL:
                if PANEL.paused.is_set():
                    state("Paused")
                    post("paused", True)
                    while PANEL.paused.is_set() and not PANEL.stopped.is_set():
                        try:
                            requested = PANEL.requests.get(timeout=.15)
                            break
                        except queue.Empty:
                            pass
                    if PANEL.stopped.is_set():
                        return
                elif not PANEL.requests.empty():
                    requested = PANEL.requests.get_nowait()
            if requested and requested != "@talk":
                another = handle_request(requested, history)
            else:
                if PANEL and PANEL.paused.is_set():
                    continue
                if requested == "@talk":
                    post("you", "Talk now")
                    stream, rate = open_mic(device)
                    with stream:
                        turn = read_turn(stream, rate, speech)
                else:
                    stream, rate = open_mic(device)
                    with stream:
                        recent = listen(stream, rate, detector, args.threshold)
                        turn = read_turn(stream, rate, speech, recent)
                    del recent
                    if turn[0] is None:
                        say("Yes, Sherry?")
                        time.sleep(.15)
                        check_input()
                        stream, rate = open_mic(device)
                        with stream:
                            turn = read_turn(stream, rate, speech)
                check_input()
                another = process(turn, speech, history, engine)
                del turn
            while another and (args.follow_up or PENDING):
                if PANEL and PANEL.paused.is_set():
                    break
                time.sleep(.18)
                check_input()
                stream, rate = open_mic(device)
                with stream:
                    turn = read_turn(stream, rate, speech, follow=True)
                if turn[0] is None:
                    if PENDING:
                        PENDING = None
                        post("jarvis", "Search cancelled.")
                    break
                check_input()
                another = process(turn, speech, history, engine)
                del turn
        except Recheck:
            if PANEL and PANEL.paused.is_set():
                PENDING = None
        except (sd.PortAudioError, RuntimeError, ValueError) as error:
            if not PANEL:
                raise
            print("Input error:", error)
            post("jarvis", "Check your headset and click Resume mic. " + str(error)[:120])
            PANEL.paused.set()
        finally:
            detector.reset()
        time.sleep(.1)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Microphone released.")
    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        raise SystemExit(f"\nCould not continue: {error}")

