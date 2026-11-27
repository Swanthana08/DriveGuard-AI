"""Audio alerts with per-category cooldown (never plays every frame)."""
import os
import time
import wave

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from config import settings

SAMPLE_RATE = 22050
CATEGORY_SOUNDS = {
    "eye": settings.ALARM_PATH,
    "yawn": settings.YAWN_ALARM_PATH,
    "distraction": settings.DISTRACTION_ALARM_PATH,
}


def _tone(freq: float, seconds: float, volume: float = 0.6) -> np.ndarray:
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)
    wave_ = np.sin(2 * np.pi * freq * t) * volume
    fade = int(SAMPLE_RATE * 0.01)
    wave_[:fade] *= np.linspace(0, 1, fade)
    wave_[-fade:] *= np.linspace(1, 0, fade)
    return wave_


def _write_wav(path, samples: np.ndarray) -> None:
    data = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(data.tobytes())


def ensure_alarm_files() -> None:
    """Create the three alert sounds if they are missing (so no download is needed)."""
    settings.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    gap = np.zeros(int(SAMPLE_RATE * 0.08))
    if not settings.ALARM_PATH.exists():          # urgent two-tone alarm
        parts = []
        for _ in range(3):
            parts += [_tone(880, 0.2), _tone(660, 0.2)]
        _write_wav(settings.ALARM_PATH, np.concatenate(parts))
    if not settings.YAWN_ALARM_PATH.exists():     # two soft beeps
        _write_wav(settings.YAWN_ALARM_PATH,
                   np.concatenate([_tone(523, 0.25, 0.4), gap, _tone(523, 0.25, 0.4)]))
    if not settings.DISTRACTION_ALARM_PATH.exists():   # three short high beeps
        _write_wav(settings.DISTRACTION_ALARM_PATH,
                   np.concatenate([_tone(1100, 0.12), gap, _tone(1100, 0.12), gap, _tone(1100, 0.12)]))


class AlertManager:
    """trigger() returns True when an alert is raised, False when still in cooldown."""

    def __init__(self, sound_enabled: bool = True):
        self.sound_enabled = sound_enabled
        self.audio_ok = False
        self.audio_error = ""
        self._last = {}
        self._sounds = {}
        if sound_enabled:
            self._init_audio()

    def _init_audio(self) -> None:
        try:
            import pygame
            ensure_alarm_files()
            pygame.mixer.init()
            self._sounds = {cat: pygame.mixer.Sound(str(path)) for cat, path in CATEGORY_SOUNDS.items()}
            self.audio_ok = True
        except Exception as exc:          # no sound card, missing driver, ...
            self.audio_error = str(exc)

    def trigger(self, category: str, cooldown: float, now: float = None) -> bool:
        now = time.monotonic() if now is None else now
        last = self._last.get(category)
        if last is not None and now - last < cooldown:
            return False
        self._last[category] = now
        if self.sound_enabled and self.audio_ok:
            try:
                self._sounds[category].play()
            except Exception as exc:
                self.audio_error = str(exc)
        return True

    def close(self) -> None:
        if self.audio_ok:
            try:
                import pygame
                pygame.mixer.quit()
            except Exception:
                pass
