# src/acoustic/pitch_extractor.py

import numpy as np
import librosa
from scipy import signal
from typing import List, Dict, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')


class PitchExtractor:
    """
    Extract pitch (F0) from audio signal following PDF specifications

    PDF Section 1.1:
    - F0 = [f1, f2, ..., fn] in Hz
    - Pitch Variance = σ(F0) / μ(F0)
    - Pitch Jitter = (1/(n-1)) Σ |fᵢ₊₁ - fᵢ|
    """

    def __init__(self, sample_rate=16000, frame_length=2048, hop_length=512,
                 fmin=75, fmax=600, method='librosa'):
        """
        Initialize pitch extractor

        Args:
            sample_rate: Audio sample rate (Hz)
            frame_length: Frame size for FFT
            hop_length: Hop size between frames
            fmin: Minimum frequency to detect (Hz)
            fmax: Maximum frequency to detect (Hz)
            method: 'librosa', 'pyin', or 'crepe'
        """
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.fmin = fmin
        self.fmax = fmax
        self.method = method

        # Time resolution
        self.frame_duration = frame_length / sample_rate
        self.hop_duration = hop_length / sample_rate

    def extract_pitch(self, audio: np.ndarray, return_confidence: bool = True) -> Dict:
        """
        Extract pitch (F0) from audio signal

        Args:
            audio: Audio signal (int16 or float32)
            return_confidence: Return confidence scores for each frame

        Returns:
            Dictionary with pitch values, timestamps, and metadata
        """
        # Convert to float if needed
        if audio.dtype == np.int16:
            audio_float = audio.astype(np.float32) / 32768.0
        else:
            audio_float = audio.astype(np.float32)

        # Extract pitch based on method
        if self.method == 'librosa':
            f0, voiced_flag, voiced_probs = self._extract_librosa_pyin(audio_float)
        elif self.method == 'pyin':
            f0, voiced_flag, voiced_probs = self._extract_pyin(audio_float)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # Generate timestamps
        n_frames = len(f0)
        timestamps = np.arange(n_frames) * self.hop_duration

        # Calculate metrics (PDF Section 1.1)
        pitch_metrics = self.calculate_pitch_metrics(f0)

        result = {
            'f0': f0.tolist() if isinstance(f0, np.ndarray) else f0,
            'timestamps': timestamps.tolist(),
            'voiced_flag': voiced_flag.tolist() if isinstance(voiced_flag, np.ndarray) else voiced_flag,
            'voiced_ratio': np.sum(voiced_flag) / n_frames if n_frames > 0 else 0,
            'metrics': pitch_metrics,
            'metadata': {
                'sample_rate': self.sample_rate,
                'hop_length': self.hop_length,
                'frame_length': self.frame_length,
                'fmin': self.fmin,
                'fmax': self.fmax,
                'method': self.method,
                'n_frames': n_frames
            }
        }

        if return_confidence:
            result['confidence'] = voiced_probs.tolist() if isinstance(voiced_probs, np.ndarray) else voiced_probs

        return result

    def _extract_librosa_pyin(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract pitch using librosa's pYIN algorithm
        """
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio,
                fmin=self.fmin,
                fmax=self.fmax,
                sr=self.sample_rate,
                frame_length=self.frame_length,
                hop_length=self.hop_length,
                fill_na=0.0
            )

            # Convert NaN to 0 for unvoiced
            f0 = np.nan_to_num(f0, nan=0.0)

            return f0, voiced_flag, voiced_probs

        except Exception as e:
            print(f"⚠️ Pitch extraction failed: {e}")
            # Return zeros as fallback
            n_frames = len(audio) // self.hop_length
            return np.zeros(n_frames), np.zeros(n_frames, dtype=bool), np.zeros(n_frames)

    def _extract_pyin(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fallback: Use librosa's piptrack for pitch
        """
        try:
            # Use piptrack as fallback
            pitches, magnitudes = librosa.piptrack(
                y=audio,
                sr=self.sample_rate,
                fmin=self.fmin,
                fmax=self.fmax,
                hop_length=self.hop_length
            )

            # Get the best pitch per frame
            f0 = np.zeros(pitches.shape[1])
            voiced_flag = np.zeros(pitches.shape[1], dtype=bool)
            confidence = np.zeros(pitches.shape[1])

            for i in range(pitches.shape[1]):
                index = magnitudes[:, i].argmax()
                if magnitudes[index, i] > 0.1:  # Confidence threshold
                    f0[i] = pitches[index, i]
                    voiced_flag[i] = True
                    confidence[i] = magnitudes[index, i]

            return f0, voiced_flag, confidence

        except Exception as e:
            print(f"⚠️ Fallback pitch extraction failed: {e}")
            n_frames = len(audio) // self.hop_length
            return np.zeros(n_frames), np.zeros(n_frames, dtype=bool), np.zeros(n_frames)

    def calculate_pitch_metrics(self, f0: np.ndarray) -> Dict:
        """
        Calculate pitch metrics following PDF Section 1.1

        Formulas:
        - Pitch Variance = σ(F0) / μ(F0)
        - Pitch Jitter = (1/(n-1)) Σ |fᵢ₊₁ - fᵢ|
        """
        # Remove unvoiced frames (0 values)
        f0_voiced = f0[f0 > 0]

        if len(f0_voiced) < 2:
            return {
                'pitch_variance_raw': 0,
                'pitch_variance_normalized': 0,
                'pitch_jitter': 0,
                'mean_pitch': 0,
                'std_pitch': 0,
                'min_pitch': 0,
                'max_pitch': 0
            }

        # Basic statistics
        mean_pitch = np.mean(f0_voiced)
        std_pitch = np.std(f0_voiced)
        min_pitch = np.min(f0_voiced)
        max_pitch = np.max(f0_voiced)

        # PDF Section 1.1: Pitch Variance = σ(F0) / μ(F0)
        pitch_variance = std_pitch / mean_pitch if mean_pitch > 0 else 0

        # PDF Section 1.1: Normalization: (PV - 0.05) / (0.50 - 0.05)
        pitch_variance_norm = (pitch_variance - 0.05) / (0.50 - 0.05)
        pitch_variance_norm = max(0, min(1, pitch_variance_norm))

        # PDF Section 1.1: Pitch Jitter = (1/(n-1)) Σ |fᵢ₊₁ - fᵢ|
        if len(f0_voiced) > 1:
            differences = np.abs(np.diff(f0_voiced))
            pitch_jitter = np.mean(differences) / mean_pitch
        else:
            pitch_jitter = 0

        return {
            'pitch_variance_raw': pitch_variance,
            'pitch_variance_normalized': pitch_variance_norm,
            'pitch_jitter': pitch_jitter,
            'mean_pitch': mean_pitch,
            'std_pitch': std_pitch,
            'min_pitch': min_pitch,
            'max_pitch': max_pitch,
            'voiced_frames': len(f0_voiced),
            'total_frames': len(f0)
        }

    def get_pitch_contour(self, audio: np.ndarray) -> Dict:
        """
        Get pitch contour with smoothing for visualization
        """
        result = self.extract_pitch(audio)

        # Smooth the contour for visualization
        f0 = np.array(result['f0'])
        f0_smooth = signal.savgol_filter(f0, window_length=11, polyorder=3)

        result['f0_smooth'] = f0_smooth.tolist()

        return result

    def extract_pitch_segments(self, audio: np.ndarray, min_duration: float = 0.1) -> List[Dict]:
        """
        Extract continuous pitch segments (voiced regions)

        Args:
            audio: Audio signal
            min_duration: Minimum segment duration in seconds

        Returns:
            List of pitch segments with start/end times
        """
        result = self.extract_pitch(audio)
        f0 = np.array(result['f0'])
        timestamps = np.array(result['timestamps'])
        voiced = np.array(result['voiced_flag'])

        # Find contiguous voiced regions
        segments = []
        in_segment = False
        start_idx = 0

        for i, is_voiced in enumerate(voiced):
            if is_voiced and not in_segment:
                in_segment = True
                start_idx = i
            elif not is_voiced and in_segment:
                in_segment = False
                duration = timestamps[i] - timestamps[start_idx]
                if duration >= min_duration:
                    segments.append({
                        'start': timestamps[start_idx],
                        'end': timestamps[i],
                        'duration': duration,
                        'mean_pitch': np.mean(f0[start_idx:i]),
                        'std_pitch': np.std(f0[start_idx:i])
                    })

        # Handle last segment
        if in_segment:
            duration = timestamps[-1] - timestamps[start_idx]
            if duration >= min_duration:
                segments.append({
                    'start': timestamps[start_idx],
                    'end': timestamps[-1],
                    'duration': duration,
                    'mean_pitch': np.mean(f0[start_idx:]),
                    'std_pitch': np.std(f0[start_idx:])
                })

        return segments