"""JARVIS 4 for Windows 11. Run with --choose --follow-up to use a headset
and take another question for up to 8 seconds after an answer. "Go to sleep"
returns to wake-word mode. Ctrl+C exits. Speech and questions stay local.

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
    print("Warming up...", flush=True)
    while True:
        block, overflow = stream.read(size)
        if overflow and not warned:
            print("\nSome audio was dropped. Close busy apps if this continues.")
            warned = True
        frame = audio_frame(block, rate)
        history.append(frame.tobytes())
        score = float(detector.predict(frame)["hey_jarvis"])
        count += 1
        if count <= 13:
            if count == 13:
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
    print("Thinking locally...", flush=True)
    try:
        answer = ask(question, history)
    except LocalAIError as exc:
        print("AI setup:", exc)
        emit("I couldn't get an answer from the local model. Check PowerShell.")
        return False
    emit(answer)
    return True


def read_turn(stream, rate, speech, previous=b"", follow=False):
    """Retain a bounded clip in memory for a second, open-vocabulary pass."""
    import vosk
    recog = vosk.KaldiRecognizer(speech, RATE, GRAMMAR)
    recog.SetWords(True)
    frames = [previous]
    if previous:
        recog.AcceptWaveform(previous)
    elif follow:
        print("Follow-up: up to 8 seconds. Say Go to sleep to end.", flush=True)
    else:
        print("Listening for a question or command...", flush=True)
    size = round(rate * FRAME / RATE)
    for i in range(100 if follow else 155):  # 80 ms per frame.
        block, overflow = stream.read(size)
        if overflow:
            print("Some audio was lost. Please repeat the question.")
            return "retry", b"", 0
        data = audio_frame(block, rate).tobytes()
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


def process(turn, speech, history, engine):
    """True enables the optional short follow-up window for a new question."""
    action, audio, skip = turn
    if action in ("sleep", "cancel"):
        say("Back to wake word mode.")
        return False
    if action in ("question", "time_check"):
        print("Recognizing speech...", flush=True)
        question = transcribe(speech, audio, skip, engine)
        if not question:
            print("No clear speech. Returning to wake word mode.")
            return False
        print("I heard >", question, flush=True)
        cleaned = normal_words(question).lower()
        if cleaned in ("go to sleep", "stop listening", "cancel", "that's all",
                       "that is all", "goodbye", "never mind", "nevermind"):
            say("Back to wake word mode.")
        elif action == "time_check" and "time" in cleaned.split():
            respond("time")
        elif cleaned.startswith(("open ", "launch ", "close ", "shut down ", "delete ")):
            say("I can open Chrome, Calculator or Notepad. Please repeat the exact command.")
        else:
            return answer_question(question, history)
    elif action == "forget":
        answer_question("clear memory", history)
    elif action == "retry":
        say("Please try again.")
    else:
        respond(action)
    return False


# Windows startup is opt-in. Create a normal, visible user shortcut. Do not
# modify the registry or schedule a task. Remove only the shortcut we created.
SHORTCUT_SCRIPT = """
$ErrorActionPreference = 'Stop'
$folder = [Environment]::GetFolderPath([Environment+SpecialFolder]::Startup)
$file = Join-Path $folder 'Jarvis Voice V4.lnk'
$owner = 'Jarvis Voice V4 - user sign-in'
$ws = New-Object -ComObject WScript.Shell
$link = $ws.CreateShortcut($file)
if ((Test-Path -LiteralPath $file) -and ($link.Description -ne $owner)) {
    throw 'An unrelated shortcut already uses this name. No changes were made.'
}
if ($env:JV4_ACTION -eq 'remove') {
    if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
    Write-Output 'Automatic startup disabled.'
} else {
    $link.Description = $owner
    $link.TargetPath = $env:JV4_PYTHON
    $link.Arguments = $env:JV4_ARGS
    $link.WorkingDirectory = $env:JV4_DIR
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
    env = dict(os.environ, JV4_ACTION="remove" if args.disable_startup else "create",
               JV4_PYTHON=sys.executable, JV4_DIR=str(script.parent),
               JV4_ARGS=subprocess.list2cmdline(params))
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
    print("JARVIS V4 | Local commands and Q&A | Ctrl+C to stop")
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
    print("Microphone:", sd.query_devices(device, kind="input")["name"])
    vosk.SetLogLevel(-1)
    speech = vosk.Model(str(model_folder()))
    engine = speech_engine()
    load_voice(args.windows_voice)
    detector = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    if not check_ai():
        print("Voice commands still work. I will retry Ollama on your next question.")
    print('Say "Hey Jarvis", wait for "Yes, Sherry?", then ask a question.')
    print("Favourites last until you exit or say Clear memory.")
    if args.follow_up:
        print("Follow-ups enabled. Say Go to sleep or wait eight seconds to end the exchange.")
    else:
        print("Use Hey Jarvis for every question.")
    while True:
        stream, rate = open_mic(device)
        with stream:
            recent = listen(stream, rate, detector, args.threshold)
            turn = read_turn(stream, rate, speech, recent)
        if turn[0] is None:
            say("Yes, Sherry?")
            stream, rate = open_mic(device)
            with stream:
                turn = read_turn(stream, rate, speech)
        # Release input during decoding and playback to avoid feedback.
        another = process(turn, speech, history, engine)
        del turn, recent
        while args.follow_up and another:
            time.sleep(0.18)
            stream, rate = open_mic(device)
            with stream:
                turn = read_turn(stream, rate, speech, follow=True)
            if turn[0] is None:
                print("Returning to wake word mode.")
                break
            another = process(turn, speech, history, engine)
            del turn
        detector.reset()
        time.sleep(0.25)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Microphone released.")
    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        raise SystemExit(f"\nCould not continue: {error}")

