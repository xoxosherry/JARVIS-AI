"""JARVIS V3.1 for Windows. Use --check to test Ollama without using the mic.
Use --small for qwen2.5:0.5b if you have installed it separately.
The model is preloaded and requested to stay in memory for ten minutes. Run with --choose to select your headset.
The V2 app commands stay local. Ollama answers questions on 127.0.0.1.
After installing Ollama, run: ollama pull qwen2.5:1.5b
For improved speech recognition install faster-whisper. The first voice run
loads its English base.en model (about 148 MB). The last three Q&A pairs stay in RAM.
Use 'clear memory' to forget them or Ctrl+C to exit. --text tests Q&A only.
"""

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


def say(text):
    """Pass speech as data. The PowerShell program is a fixed string."""
    print("Jarvis >", text, flush=True)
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


def answer_question(question, history, voice=True):
    emit = say if voice else lambda text: print("Jarvis >", text)
    if question.lower().strip(" .!?") in ("clear memory", "forget our conversation"):
        history.clear()
        emit("Conversation cleared.")
        return
    print("Thinking locally...", flush=True)
    try:
        answer = ask(question, history)
    except LocalAIError as exc:
        print("AI setup:", exc)
        emit("I couldn't get an answer from the local model. Check PowerShell.")
        return
    # AI text only reaches speech or the terminal. It is never parsed as an action.
    emit(answer)


def read_turn(stream, rate, speech, previous=b""):
    """Retain a bounded clip in memory for a second, open-vocabulary pass."""
    import vosk
    recog = vosk.KaldiRecognizer(speech, RATE, GRAMMAR)
    recog.SetWords(True)
    frames = [previous]
    if previous:
        recog.AcceptWaveform(previous)
    else:
        print("Listening for a question or command...", flush=True)
    size = round(rate * FRAME / RATE)
    for i in range(155):  # At most 12.4 seconds after activation.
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
            if i >= 60:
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
    action, audio, skip = turn
    if action in ("question", "time_check"):
        print("Recognizing speech...", flush=True)
        question = transcribe(speech, audio, skip, engine)
        if not question:
            say("I didn't catch that. Try again after the prompt.")
            return
        print("I heard >", question, flush=True)
        cleaned = question.lower().strip(" .!?")
        if action == "time_check" and "time" in cleaned.split():
            respond("time")
        elif cleaned == "cancel":
            say("Cancelled.")
        elif cleaned.startswith(("open ", "launch ", "close ", "shut down ", "delete ")):
            say("I can open Chrome, Calculator or Notepad. Please repeat the exact command.")
        else:
            answer_question(question, history)
    elif action == "forget":
        answer_question("clear memory", history)
    elif action == "retry":
        say("Please try again.")
    else:
        respond(action)


def main():
    global CHAT_MODEL
    parser = argparse.ArgumentParser(description="Jarvis voice commands and local Q&A")
    mic = parser.add_mutually_exclusive_group()
    mic.add_argument("--list", action="store_true", help="show input devices")
    mic.add_argument("--choose", action="store_true", help="pick the headset at startup")
    mic.add_argument("--device", type=int, help="microphone number")
    mic.add_argument("--text", action="store_true", help="type questions, without the microphone")
    mic.add_argument("--check", action="store_true", help="only test Ollama, without starting the mic")
    parser.add_argument("--small", action="store_true", help="use qwen2.5:0.5b if installed")
    parser.add_argument("--threshold", type=float, default=0.50, help="wake-word sensitivity threshold")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Choose a threshold above 0 and up to 1.")
    if args.small:
        CHAT_MODEL = SMALL_MODEL
    if args.check:
        raise SystemExit(0 if check_ai() else 1)
    print("JARVIS V3.1 | Local commands and Q&A | Ctrl+C to stop")
    history = deque(maxlen=6)
    if args.text:
        if not check_ai():
            return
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
    device = choose_device(args)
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
    detector = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    if not check_ai():
        print("Voice commands still work. I will retry Ollama on your next question.")
    print('Say "Hey Jarvis", wait for "Yes, Sherry?", then ask a question.')
    print('Use "Hey Jarvis" for each follow-up. Say "clear memory" to start fresh.')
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
        process(turn, speech, history, engine)
        del turn, recent
        detector.reset()
        time.sleep(0.25)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Microphone released.")
    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"\nCould not continue: {error}")

