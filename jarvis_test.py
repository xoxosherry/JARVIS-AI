"""Local Windows 11 wake-word test. Run in the Jarvis virtual environment.
Use --list to show input devices or --device 3 to select input number 3.
Press Ctrl+C to stop. No audio files, online services or startup tasks.
"""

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
        score = float(detector.predict(frame)["hey_jarvis"])
        count += 1
        if count <= 13:
            if count == 13:
                print('Ready. Say "Hey Jarvis".', flush=True)
            continue

        best = max(best, score)
        if score >= threshold:
            print(f"\rWake word detected!  Score {score:.3f}                         ")
            return

        # A logarithmic scale keeps quiet speech visible on laptop microphones.
        peak = max(abs(int(frame.min())), abs(int(frame.max())))
        level = max(0, min(16, round(16 + 5 * math.log10(max(1, peak) / 32768))))
        bar = "#" * level + "-" * (16 - level)
        print(f"\rMic [{bar}]  Best score {best:.3f}  Target {threshold:.2f}",
              end="", flush=True)


def reply():
    """Play one fixed phrase through Windows. No microphone data goes to PowerShell."""
    print("Jarvis > Yes, Sherry?", flush=True)
    powershell = (Path(os.environ.get("SystemRoot", r"C:\Windows"))
                  / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
    script = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice.SetOutputToDefaultAudioDevice()
    $voice.Speak('Yes, Sherry?')
} finally {
    $voice.Dispose()
}
"""
    try:
        subprocess.run([str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive",
                        "-Command", script], check=True, timeout=12,
                       stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        print("Detection worked. Windows could not play the spoken reply.")
        try:
            import winsound
            winsound.MessageBeep()
        except (ImportError, OSError, RuntimeError):
            pass


def main():
    parser = argparse.ArgumentParser(description="Local Hey Jarvis microphone test")
    parser.add_argument("--list", action="store_true", help="list input devices and exit")
    parser.add_argument("--device", type=int, help="microphone number from --list")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="detection score from 0 to 1, default 0.5")
    args = parser.parse_args()
    if args.list:
        for number, info in enumerate(sd.query_devices()):
            if info["max_input_channels"]:
                host = sd.query_hostapis(info["hostapi"])["name"]
                print(f'{number:3}  {info["name"]} ({host})')
        return
    if not 0 < args.threshold <= 1:
        parser.error("Choose a threshold above 0 and up to 1.")

    print("JARVIS | Local wake-word test | Ctrl+C to stop")
    print("Loading the Hey Jarvis model...", flush=True)
    detector = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    print("Microphone:", sd.query_devices(args.device, kind="input")["name"])
    while True:
        stream, rate = open_mic(args.device)
        with stream:
            listen(stream, rate, detector, args.threshold)
        # Close the input while speaking so the answer cannot retrigger detection.
        reply()
        detector.reset()
        time.sleep(0.3)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Microphone released.")
    except (sd.PortAudioError, RuntimeError, ValueError) as exc:
        print(f"\n{exc}")
        print("For input problems, check Windows Settings > System > Sound > Input")
        print("and Privacy & security > Microphone > Let desktop apps access your microphone.")
        print("Use --list to see microphones, then --device followed by the number.")
        raise SystemExit(1)
