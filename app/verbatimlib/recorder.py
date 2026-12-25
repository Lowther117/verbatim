"""Record from the microphone straight into a WAV file.

Used by the Record button, so a meeting or a note can be transcribed without
making a file somewhere else first. The sound goes from the default input
device to a 16-bit mono WAV on disk, a block at a time, so a long recording
never sits in memory and a crash loses nothing already written. Nothing is
sent anywhere.

miniaudio does the capture (the same optional library that plays the
read-along audio). Without it `available()` says so and the button explains.
"""
from __future__ import annotations

import array
import os
import sys
import threading
import time
import wave
from typing import Callable, Optional, Tuple

RATE = 16000            # what the speech models take; about 115 MB an hour
QUIET = 0.004           # peak below this (of full scale) counts as silence


def available() -> Tuple[bool, str]:
    """(True, "") when recording can work here, else (False, why)."""
    try:
        import miniaudio  # noqa: F401
    except Exception as e:      # noqa: BLE001
        return False, ("Recording needs the miniaudio library, which is not in this copy of the app "
                       f"({e.__class__.__name__}). Rebuild the app, or record with another program and add the file.")
    return True, ""


def default_name(now: Optional[float] = None) -> str:
    return time.strftime("Recording %Y-%m-%d %H-%M-%S.wav", time.localtime(now))


def unused_path(folder: str, name: str) -> str:
    """folder/name, with " (2)", " (3)"… added if that file is already there."""
    stem, ext = os.path.splitext(name)
    path, n = os.path.join(folder, name), 1
    while os.path.exists(path):
        n += 1
        path = os.path.join(folder, f"{stem} ({n}){ext}")
    return path


def mic_help() -> str:
    """Where to allow the microphone on this system, for when only silence arrives."""
    if sys.platform == "darwin":
        return ("Nothing heard yet. If this carries on, allow the microphone in System Settings > "
                "Privacy & Security > Microphone (Verbatim, or Terminal when run from source), then record again.")
    if sys.platform == "win32":
        return ("Nothing heard yet. If this carries on, check Settings > Privacy & security > Microphone "
                "(\"Let desktop apps access your microphone\") and that the right input is the default.")
    return "Nothing heard yet. If this carries on, check that the right input device is the default."


def _open_device(rate: int):
    import miniaudio
    return miniaudio.CaptureDevice(input_format=miniaudio.SampleFormat.SIGNED16, nchannels=1,
                                   sample_rate=rate, buffersize_msec=100)


class Recorder:
    """One recording. start() -> (read .seconds / .level / .heard) -> stop() or discard()."""

    def __init__(self, path: str, rate: int = RATE, open_device: Optional[Callable] = None):
        self.path = path
        self.rate = rate
        self.seconds = 0.0          # sound written so far
        self.level = 0.0            # peak of the latest block, 0..1
        self.heard = False          # anything above silence since the start
        self.error = ""
        self._open = open_device or _open_device
        self._dev = None
        self._wav = None
        self._lock = threading.Lock()

    # the capture thread feeds blocks of 16-bit samples in here
    def _sink(self):
        while True:
            data = yield
            if not data:
                continue
            self.feed(bytes(data))

    def feed(self, data: bytes):
        samples = array.array("h")
        samples.frombytes(data[:len(data) - (len(data) % 2)])
        if sys.byteorder == "big":
            samples.byteswap()
        if not samples:
            return
        peak = max(max(samples), -min(samples)) / 32768.0
        with self._lock:
            if self._wav is None:
                return
            try:
                self._wav.writeframesraw(data[:len(samples) * 2])
            except OSError as e:
                self.error = f"The recording could not be written ({e}). Is the disk full?"
                return
            self.seconds += len(samples) / float(self.rate)
            self.level = peak
            if peak > QUIET:
                self.heard = True

    def start(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        w = wave.open(self.path, "wb")
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(self.rate)
        self._wav = w
        try:
            self._dev = self._open(self.rate)
            sink = self._sink()
            next(sink)
            self._dev.start(sink)
        except Exception as e:      # noqa: BLE001 - no input device, or the system refused
            self._close_file()
            self._remove()
            self._dev = None
            raise RuntimeError(f"The microphone could not be opened ({e.__class__.__name__}: {e}).") from e

    def _close_device(self):
        dev, self._dev = self._dev, None
        if dev is not None:
            for fn in ("stop", "close"):
                try:
                    getattr(dev, fn)()
                except Exception:   # noqa: BLE001
                    pass

    def _close_file(self):
        with self._lock:
            w, self._wav = self._wav, None
        if w is not None:
            try:
                w.close()           # patches the length into the header
            except OSError as e:
                self.error = self.error or f"The recording could not be finished ({e})."

    def _remove(self):
        try:
            os.remove(self.path)
        except OSError:
            pass

    def stop(self) -> str:
        """Finish the file and return its path ("" if nothing was recorded)."""
        self._close_device()
        self._close_file()
        if self.seconds <= 0.0:
            self._remove()
            return ""
        return self.path

    def discard(self):
        self._close_device()
        self._close_file()
        self._remove()


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"
