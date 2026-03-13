# src/acoustic/energy_extractor.py

import numpy as np
import librosa
from typing import List, Dict, Optional, Tuple


class EnergyExtractor:
    """
    Extract RMS energy from audio signal following PDF specifications

    PDF Section 1.1:
    - RMS_i = sqrt((1/N) Σ x_j^2)
    - Energy Variation = σ(E) / μ(E)
    """

    def __init__(self, sample_rate=16000, frame_length=2048, hop_length=512,
                 db_range=(-100, 0)):
        """
        Initialize energy extractor

        Args:
            sample_rate: Audio sample rate (Hz)
            frame_length: Frame size for RMS calculation
            hop_length: Hop size between frames
            db_range: Range for dB conversion (min, max)
        """
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.db_min, self.db_max = db_range

        # Time resolution
        self.hop_duration = hop_length / sample_rate

    def extract_rms(self, audio: np.ndarray, return_db: bool = True) -> Dict:
        """
        Extract RMS energy from audio signal

        PDF Section 1.1: RMS_i = sqrt((1/N) Σ x_j^2)

        Args:
            audio: Audio signal (int16 or float32)
            return_db: Return values in decibels

        Returns:
            Dictionary with RMS values, timestamps, and metrics
        """
        # Convert to float if needed
        if audio.dtype == np.int16:
            audio_float = audio.astype(np.float32) / 32768.0
        else:
            audio_float = audio.astype(np.float32)

        # Calculate RMS
        try:
            # Method 1: Using librosa
            rms = librosa.feature.rms(
                y=audio_float,
                frame_length=self.frame_length,
                hop_length=self.hop_length
            )[0]
        except:
            # Method 2: Manual calculation
            rms = self._calculate_rms_manual(audio_float)

        # Generate timestamps
        n_frames = len(rms)
        timestamps = np.arange(n_frames) * self.hop_duration

        # Convert to dB if requested
        if return_db:
            rms_db = self._linear_to_db(rms)
            current_values = rms_db
        else:
            rms_db = None
            current_values = rms

        # Calculate metrics (PDF Section 1.1)
        energy_metrics = self.calculate_energy_metrics(rms)

        # Detect silent frames (for pause detection)
        silence_mask = self.detect_silence(rms)

        result = {
            'rms_linear': rms.tolist(),
            'timestamps': timestamps.tolist(),
            'metrics': energy_metrics,
            'silence_mask': silence_mask.tolist(),
            'metadata': {
                'sample_rate': self.sample_rate,
                'hop_length': self.hop_length,
                'frame_length': self.frame_length,
                'n_frames': n_frames,
                'duration': n_frames * self.hop_duration
            }
        }

        if return_db:
            result['rms_db'] = rms_db.tolist()
            result['rms_current'] = current_values.tolist()

        return result

    def _calculate_rms_manual(self, audio: np.ndarray) -> np.ndarray:
        """Manual RMS calculation"""
        n_frames = 1 + (len(audio) - self.frame_length) // self.hop_length
        rms = np.zeros(n_frames)

        for i in range(n_frames):
            start = i * self.hop_length
            end = start + self.frame_length
            frame = audio[start:end]

            # RMS = sqrt(mean(x^2))
            rms[i] = np.sqrt(np.mean(frame ** 2))

        return rms

    def _linear_to_db(self, rms: np.ndarray, eps=1e-10) -> np.ndarray:
        """Convert linear RMS to decibels"""
        # Avoid log(0)
        rms_safe = np.maximum(rms, eps)

        # Convert to dB: 20 * log10(rms)
        rms_db = 20 * np.log10(rms_safe)

        # Clip to range
        rms_db = np.clip(rms_db, self.db_min, self.db_max)

        return rms_db

    def calculate_energy_metrics(self, rms: np.ndarray) -> Dict:
        """
        Calculate energy metrics following PDF Section 1.1

        Formula: Energy Variation = σ(E) / μ(E)
        """
        if len(rms) == 0:
            return {
                'energy_variation': 0,
                'mean_energy': 0,
                'std_energy': 0,
                'min_energy': 0,
                'max_energy': 0,
                'dynamic_range': 0
            }

        # Basic statistics
        mean_energy = np.mean(rms)
        std_energy = np.std(rms)
        min_energy = np.min(rms)
        max_energy = np.max(rms)

        # PDF Section 1.1: Energy Variation = σ(E) / μ(E)
        energy_variation = std_energy / mean_energy if mean_energy > 0 else 0

        # Dynamic range in dB
        if min_energy > 0:
            dynamic_range = 20 * np.log10(max_energy / min_energy)
        else:
            dynamic_range = 0

        return {
            'energy_variation': energy_variation,
            'mean_energy': mean_energy,
            'std_energy': std_energy,
            'min_energy': min_energy,
            'max_energy': max_energy,
            'dynamic_range_db': dynamic_range
        }

    def detect_silence(self, rms: np.ndarray, threshold_db: float = -40) -> np.ndarray:
        """
        Detect silent frames based on energy threshold

        Args:
            rms: RMS energy values
            threshold_db: Silence threshold in dB

        Returns:
            Boolean mask where True = silence
        """
        # Convert threshold to linear
        threshold_linear = 10 ** (threshold_db / 20)

        return rms < threshold_linear

    def extract_energy_envelope(self, audio: np.ndarray, smooth: bool = True) -> Dict:
        """
        Extract energy envelope with smoothing for visualization
        """
        result = self.extract_rms(audio)

        if smooth and len(result['rms_linear']) > 10:
            from scipy import signal
            rms = np.array(result['rms_linear'])
            rms_smooth = signal.savgol_filter(rms, window_length=11, polyorder=3)
            result['rms_smooth'] = rms_smooth.tolist()

        return result

    def get_energy_profile(self, audio: np.ndarray, window_duration: float = 1.0) -> Dict:
        """
        Get energy profile over larger windows

        Args:
            audio: Audio signal
            window_duration: Window duration in seconds

        Returns:
            Energy profile per window
        """
        result = self.extract_rms(audio)
        rms = np.array(result['rms_linear'])
        timestamps = np.array(result['timestamps'])

        # Calculate window size in frames
        window_frames = int(window_duration / self.hop_duration)

        profiles = []
        for i in range(0, len(rms), window_frames):
            window_rms = rms[i:i + window_frames]
            if len(window_rms) > 0:
                profiles.append({
                    'start': timestamps[i] if i < len(timestamps) else 0,
                    'end': timestamps[min(i + window_frames, len(timestamps) - 1)] if i < len(timestamps) else 0,
                    'mean_energy': np.mean(window_rms),
                    'max_energy': np.max(window_rms),
                    'min_energy': np.min(window_rms),
                    'std_energy': np.std(window_rms)
                })

        return {
            'window_duration': window_duration,
            'profiles': profiles
        }