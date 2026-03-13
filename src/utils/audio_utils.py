# src/utils/audio_utils.py

import numpy as np
import time


def calculate_audio_levels(audio_data):
    """Calculate audio metrics for debugging"""
    if len(audio_data) == 0:
        return {}

    audio_float = audio_data.astype(np.float32)

    return {
        'peak': np.max(np.abs(audio_data)),
        'rms': np.sqrt(np.mean(audio_float ** 2)),
        'mean': np.mean(audio_float),
        'std': np.std(audio_float),
        'min': np.min(audio_data),
        'max': np.max(audio_data)
    }


def save_audio_to_file(audio_data, sample_rate, filename):
    """Save audio to WAV file for debugging"""
    import wave
    import struct

    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data.tobytes())

    print(f"💾 Saved audio to {filename}")


def create_silence_threshold(audio_data, window_ms=100):
    """Calculate adaptive silence threshold"""
    window_size = int(len(audio_data) * window_ms / 1000)

    if window_size < 1:
        return np.mean(np.abs(audio_data)) * 0.1

    # Calculate RMS in windows
    windows = []
    for i in range(0, len(audio_data), window_size):
        window = audio_data[i:i + window_size]
        if len(window) > 0:
            rms = np.sqrt(np.mean(window.astype(np.float32) ** 2))
            windows.append(rms)

    # Threshold at 10% of mean RMS
    return np.mean(windows) * 0.1


class AudioTimer:
    """Simple timer for audio duration tracking"""

    def __init__(self):
        self.start_time = None
        self.total_seconds = 0

    def start(self):
        self.start_time = time.time()

    def stop(self):
        if self.start_time:
            self.total_seconds += time.time() - self.start_time
            self.start_time = None
        return self.total_seconds

    def reset(self):
        self.total_seconds = 0
        self.start_time = None