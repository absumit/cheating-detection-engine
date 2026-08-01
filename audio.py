import threading
import time
from collections import deque
from typing import Deque

import numpy as np
import sounddevice as sd

from constants import DEFAULT_SAMPLE_RATE


class AudioMonitor:
    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self.audio_lock = threading.Lock()
        self.speech_active = False
        self.speech_level = 0.0
        self.voice_threshold = 0.0
        self.audio_history: Deque[float] = deque(maxlen=120)
        self.running = True
        self._calibrate_voice_threshold()
        self.audio_thread = threading.Thread(target=self._audio_loop, daemon=True)
        self.audio_thread.start()

    def _calibrate_voice_threshold(self) -> None:
        try:
            samples = sd.rec(int(2 * self.sample_rate), samplerate=self.sample_rate, channels=1, dtype="float32")
            sd.wait()
            rms = float(np.sqrt(np.mean(np.square(samples))))
            self.voice_threshold = max(0.015, rms * 3.0)
        except Exception:
            self.voice_threshold = 0.02

    def _audio_loop(self) -> None:
        def callback(indata, frames, time_info, status):
            if status:
                return
            level = float(np.sqrt(np.mean(np.square(indata))))
            with self.audio_lock:
                self.audio_history.append(level)
                self.speech_level = level
                self.speech_active = level > self.voice_threshold

        try:
            with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", callback=callback):
                while self.running:
                    time.sleep(0.1)
        except Exception:
            with self.audio_lock:
                self.speech_active = False
                self.speech_level = 0.0

    def get_state(self) -> tuple[bool, float]:
        with self.audio_lock:
            return self.speech_active, self.speech_level

    def close(self) -> None:
        self.running = False
        if self.audio_thread.is_alive():
            self.audio_thread.join(timeout=1.0)