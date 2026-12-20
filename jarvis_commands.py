"""JARVIS for Windows 11. Local wake word and a small set of spoken commands.

Run with --choose to select a microphone, --list to show inputs, or --device N
to reuse a device number. Ctrl+C exits. This script never sets itself to run
at login. The first launch downloads a verified Vosk model next to this file.
No microphone audio is saved or sent to a service.
"""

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

import numpy as np
import sounddevice as sd
from openwakeword.model import Model
from scipy.signal import resample_poly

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
    """Only call this function with the fixed replies or the local time."""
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
                        "-Command", script], check=True, timeout=12,
                       stdin=subprocess.DEVNULL, env={**os.environ, "JARVIS_REPLY": text})
    except (OSError, subprocess.SubprocessError):
        print("Windows could not play the spoken reply.")
        try:
            import winsound
            winsound.MessageBeep()
        except (ImportError, OSError, RuntimeError):
            pass


def listen_command(stream, rate, recognizer, previous=b""):
    """Read a single, time-limited utterance. The detector has already fired."""
    size = round(rate * FRAME / RATE)
    if previous:
        recognizer.AcceptWaveform(previous)
    else:
        print("Listening for a command...", flush=True)
    # Allow over five seconds for a command. Vosk normally ends it on a pause.
    for _ in range(70):
        block, lost = stream.read(size)
        if lost:
            print("Skipped audio. Please try again.")
            return None
        data = audio_frame(block, rate).tobytes()
        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            if result.get("text"):
                return parse_command(result["text"])
    return parse_command(json.loads(recognizer.FinalResult()).get("text", ""))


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


def main():
    parser = argparse.ArgumentParser(description="Local Jarvis app launcher")
    mic = parser.add_mutually_exclusive_group()
    mic.add_argument("--list", action="store_true", help="show available inputs and exit")
    mic.add_argument("--choose", action="store_true", help="pick your input at startup")
    mic.add_argument("--device", type=int, help="use this microphone number")
    parser.add_argument("--threshold", type=float, default=0.50, help="wake-word score")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Choose a threshold above 0 and up to 1.")
    device = choose_device(args)
    if args.list:
        return
    try:
        import vosk
    except ImportError:
        raise SystemExit(r"Install the command recognizer first: "
                         r".\.venv\Scripts\python.exe -m pip install vosk==0.3.45")
    print("JARVIS | Local voice commands | Ctrl+C to stop")
    print("Microphone:", sd.query_devices(device, kind="input")["name"])
    vosk.SetLogLevel(-1)
    speech = vosk.Model(str(model_folder()))
    detector = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    print('Try "Hey Jarvis, open Calculator" or "Hey Jarvis, what time is it?"')
    while True:
        stream, rate = open_mic(device)
        with stream:
            recent = listen(stream, rate, detector, args.threshold)
            recognizer = vosk.KaldiRecognizer(speech, RATE, GRAMMAR)
            action = listen_command(stream, rate, recognizer, recent)
        # Each spoken reply is played with the microphone closed.
        if action is None:
            say("Yes, Sherry?")
            recognizer = vosk.KaldiRecognizer(speech, RATE, GRAMMAR)
            stream, rate = open_mic(device)
            with stream:
                action = listen_command(stream, rate, recognizer)
        respond(action)
        detector.reset()
        time.sleep(0.25)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Microphone released.")
    except sd.PortAudioError as error:
        print("\nMicrophone error:", error)
        raise SystemExit("Check the Windows input device and try --choose.")
    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"\nCould not continue: {error}")

