# src/utils/signal_utils.py

import numpy as np
from scipy import signal
from typing import Tuple, Optional, List


class SignalUtils:
    """Utility functions for signal processing"""

    @staticmethod
    def prepare_audio(audio: np.ndarray, target_sr: int = 16000) -> np.ndarray:
        """
        Prepare audio for feature extraction

        Args:
            audio: Audio signal (int16 or float32)
            target_sr: Target sample rate

        Returns:
            Float32 audio normalized to [-1, 1]
        """
        # Convert to float if needed
        if audio.dtype == np.int16:
            audio_float = audio.astype(np.float32) / 32768.0
        else:
            audio_float = audio.astype(np.float32)

        # Ensure mono
        if len(audio_float.shape) > 1:
            audio_float = np.mean(audio_float, axis=1)

        return audio_float

    @staticmethod
    def apply_preemphasis(audio: np.ndarray, alpha: float = 0.97) -> np.ndarray:
        """Apply pre-emphasis filter"""
        return np.append(audio[0], audio[1:] - alpha * audio[:-1])

    @staticmethod
    def compute_spectrogram(audio: np.ndarray, sr: int,
                            n_fft: int = 2048, hop_length: int = 512) -> Tuple:
        """Compute spectrogram"""
        frequencies, times, spectrogram = signal.spectrogram(
            audio,
            fs=sr,
            nperseg=n_fft,
            noverlap=n_fft - hop_length
        )
        return frequencies, times, spectrogram

    @staticmethod
    def find_voiced_regions(f0: np.ndarray, min_duration: float = 0.1,
                            sr: int = 16000, hop_length: int = 512) -> List[Tuple]:
        """
        Find contiguous voiced regions

        Returns:
            List of (start_frame, end_frame) tuples
        """
        voiced = f0 > 0

        regions = []
        in_region = False
        start = 0

        for i, v in enumerate(voiced):
            if v and not in_region:
                in_region = True
                start = i
            elif not v and in_region:
                in_region = False
                duration = (i - start) * hop_length / sr
                if duration >= min_duration:
                    regions.append((start, i))

        # Handle last region
        if in_region:
            duration = (len(voiced) - start) * hop_length / sr
            if duration >= min_duration:
                regions.append((start, len(voiced)))

        return regions

    @staticmethod
    def smooth_signal(x: np.ndarray, window_length: int = 11,
                      polyorder: int = 3) -> np.ndarray:
        """Apply Savitzky-Golay smoothing"""
        if len(x) < window_length:
            return x

        try:
            return signal.savgol_filter(x, window_length, polyorder)
        except:
            # Fallback to moving average
            window = np.ones(window_length) / window_length
            return np.convolve(x, window, mode='same')

    @staticmethod
    def normalize_signal(x: np.ndarray) -> np.ndarray:
        """Normalize signal to [-1, 1]"""
        max_val = np.max(np.abs(x))
        if max_val > 0:
            return x / max_val
        return x

    @staticmethod
    def compute_autocorrelation(x: np.ndarray, max_lag: Optional[int] = None) -> np.ndarray:
        """Compute autocorrelation"""
        if max_lag is None:
            max_lag = len(x) // 2

        result = np.correlate(x, x, mode='full')
        result = result[len(result) // 2:]
        result = result[:max_lag]

        return result / result[0] if result[0] != 0 else result

    @staticmethod
    def extract_formants(audio: np.ndarray, sr: int,
                         n_formants: int = 4) -> List[float]:
        """
        Extract formant frequencies (LPC-based)
        """
        # Pre-emphasis
        audio = SignalUtils.apply_preemphasis(audio)

        # LPC analysis
        order = 2 * n_formants + 2
        try:
            from scipy.signal import lfilter
            # Autocorrelation LPC
            n = len(audio)
            r = np.correlate(audio, audio, mode='full')
            r = r[n - 1:]

            # Levinson-Durbin recursion
            a = np.zeros(order + 1)
            a[0] = 1.0
            e = r[0]

            for i in range(1, order + 1):
                # Calculate reflection coefficient
                sum_k = 0
                for j in range(1, i):
                    sum_k += a[j] * r[i - j]
                k = (r[i] - sum_k) / e

                # Update polynomial
                new_a = a.copy()
                for j in range(1, i):
                    new_a[j] = a[j] - k * a[i - j]
                new_a[i] = -k
                a = new_a

                # Update error
                e = (1 - k * k) * e

            # Find roots of LPC polynomial
            roots = np.roots(a)
            roots = [r for r in roots if np.imag(r) > 0]  # Keep only complex with positive imag

            # Convert to frequencies
            angles = np.arctan2(np.imag(roots), np.real(roots))
            formants = sorted(angles * (sr / (2 * np.pi)))

            return formants[:n_formants]

        except Exception as e:
            print(f"⚠️ Formant extraction failed: {e}")
            return [0] * n_formants