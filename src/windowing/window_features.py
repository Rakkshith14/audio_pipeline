# src/windowing/window_features.py

from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
import numpy as np
from enum import Enum


class AggregationMethod(Enum):
    """Aggregation methods for window features"""
    MEAN = "mean"
    MEDIAN = "median"
    STD = "std"
    MIN = "min"
    MAX = "max"
    DENSITY = "density"
    RATIO = "ratio"
    RATE = "rate"


@dataclass
class WindowFeatures:
    """All features extracted for a single window"""

    # Window identification
    window_id: int
    start_time: float
    end_time: float
    duration: float

    # Acoustic features (PDF 1.1)
    pitch_values: List[float]
    mean_pitch: float
    std_pitch: float
    pitch_variance_raw: float
    pitch_variance_norm: float
    pitch_jitter: float
    voiced_ratio: float

    # Energy features (PDF 1.1)
    energy_values: List[float]
    mean_energy: float
    std_energy: float
    energy_variation: float
    silence_ratio: float

    # Timing features (PDF 1.2)
    words: List[Dict]
    word_count: int
    filler_words: List[Dict]
    filler_count: int
    filler_density: float
    filler_density_norm: float

    # Pause features (PDF 1.2)
    pauses: List[Dict]
    pause_count: int
    total_pause_duration: float
    pause_ratio: float
    mean_pause_duration: float

    # Speech rate features (PDF 1.2)
    speaking_duration: float
    speech_rate_wpm: float
    speech_rate_score: float

    # Derived metrics (PDF 4)
    fumble_score: float = 0.0
    is_valid: bool = True
    quality_score: float = 1.0

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        data = asdict(self)
        # Convert numpy types
        for key, value in data.items():
            if isinstance(value, np.floating):
                data[key] = float(value)
            elif isinstance(value, np.integer):
                data[key] = int(value)
        return data

    @property
    def has_speech(self) -> bool:
        """Check if window contains speech"""
        return self.word_count > 0 and self.voiced_ratio > 0.1

    @property
    def is_problematic(self) -> bool:
        """Check if window has problematic patterns"""
        return (self.fumble_score > 0.6 or
                self.pause_ratio > 0.4 or
                self.pitch_variance_norm < 0.1)


class WindowFeatureExtractor:
    """Extract all features for a single window"""

    def __init__(self, config: Dict):
        """
        Initialize window feature extractor

        Args:
            config: Window configuration dictionary
        """
        self.config = config

    def extract_features(self,
                         window_id: int,
                         start: float,
                         end: float,
                         audio_segment: Optional[np.ndarray],
                         pitch_data: Dict,
                         energy_data: Dict,
                         words_in_window: List[Dict],
                         fillers_in_window: List[Dict],
                         pauses_in_window: List[Dict]) -> WindowFeatures:
        """
        Extract all features for a window

        Args:
            window_id: Window identifier
            start: Window start time
            end: Window end time
            audio_segment: Audio data for this window
            pitch_data: Pitch data for this window
            energy_data: Energy data for this window
            words_in_window: Words in this window
            fillers_in_window: Filler words in this window
            pauses_in_window: Pauses in this window

        Returns:
            WindowFeatures object
        """
        duration = end - start

        # Extract acoustic features
        pitch_features = self._extract_pitch_features(pitch_data)
        energy_features = self._extract_energy_features(energy_data)

        # Extract timing features
        timing_features = self._extract_timing_features(
            words_in_window, fillers_in_window, duration
        )

        # Extract pause features
        pause_features = self._extract_pause_features(
            pauses_in_window, duration
        )

        # Extract speech rate features
        rate_features = self._extract_speech_rate_features(
            words_in_window, pauses_in_window, duration
        )

        # Create window features
        features = WindowFeatures(
            window_id=window_id,
            start_time=start,
            end_time=end,
            duration=duration,

            # Pitch features
            pitch_values=pitch_features['values'],
            mean_pitch=pitch_features['mean'],
            std_pitch=pitch_features['std'],
            pitch_variance_raw=pitch_features['variance_raw'],
            pitch_variance_norm=pitch_features['variance_norm'],
            pitch_jitter=pitch_features['jitter'],
            voiced_ratio=pitch_features['voiced_ratio'],

            # Energy features
            energy_values=energy_features['values'],
            mean_energy=energy_features['mean'],
            std_energy=energy_features['std'],
            energy_variation=energy_features['variation'],
            silence_ratio=energy_features['silence_ratio'],

            # Word features
            words=words_in_window,
            word_count=timing_features['word_count'],
            filler_words=fillers_in_window,
            filler_count=timing_features['filler_count'],
            filler_density=timing_features['filler_density'],
            filler_density_norm=timing_features['filler_density_norm'],

            # Pause features
            pauses=pauses_in_window,
            pause_count=pause_features['count'],
            total_pause_duration=pause_features['total_duration'],
            pause_ratio=pause_features['ratio'],
            mean_pause_duration=pause_features['mean_duration'],

            # Speech rate features
            speaking_duration=rate_features['speaking_duration'],
            speech_rate_wpm=rate_features['wpm'],
            speech_rate_score=rate_features['score']
        )

        # Calculate fumble score
        features.fumble_score = self._calculate_fumble_score(features)

        # Validate window
        features.is_valid = self._validate_window(features)

        return features

    def _extract_pitch_features(self, pitch_data: Dict) -> Dict:
        """Extract pitch features for window"""
        f0 = np.array(pitch_data.get('f0', []))

        if len(f0) == 0:
            return {
                'values': [],
                'mean': 0,
                'std': 0,
                'variance_raw': 0,
                'variance_norm': 0,
                'jitter': 0,
                'voiced_ratio': 0
            }

        # Voiced frames
        voiced = f0[f0 > 0]
        voiced_ratio = len(voiced) / len(f0) if len(f0) > 0 else 0

        if len(voiced) < 2:
            return {
                'values': f0.tolist(),
                'mean': np.mean(voiced) if len(voiced) > 0 else 0,
                'std': 0,
                'variance_raw': 0,
                'variance_norm': 0,
                'jitter': 0,
                'voiced_ratio': voiced_ratio
            }

        # Pitch variance (PDF 1.1)
        mean_pitch = np.mean(voiced)
        std_pitch = np.std(voiced)
        variance_raw = std_pitch / mean_pitch if mean_pitch > 0 else 0

        # Normalized variance
        variance_norm = (variance_raw - 0.05) / (0.50 - 0.05)
        variance_norm = max(0, min(1, variance_norm))

        # Pitch jitter
        if len(voiced) > 1:
            differences = np.abs(np.diff(voiced))
            jitter = np.mean(differences) / mean_pitch if mean_pitch > 0 else 0
        else:
            jitter = 0

        return {
            'values': f0.tolist(),
            'mean': float(mean_pitch),
            'std': float(std_pitch),
            'variance_raw': float(variance_raw),
            'variance_norm': float(variance_norm),
            'jitter': float(jitter),
            'voiced_ratio': float(voiced_ratio)
        }

    def _extract_energy_features(self, energy_data: Dict) -> Dict:
        """Extract energy features for window"""
        rms = np.array(energy_data.get('rms_linear', []))

        if len(rms) == 0:
            return {
                'values': [],
                'mean': 0,
                'std': 0,
                'variation': 0,
                'silence_ratio': 1.0
            }

        mean_energy = np.mean(rms)
        std_energy = np.std(rms)

        # Energy variation (PDF 1.1)
        energy_variation = std_energy / mean_energy if mean_energy > 0 else 0

        # Silence ratio
        silence_threshold = 10 ** (-40 / 20)  # -40 dB
        silence_ratio = np.sum(rms < silence_threshold) / len(rms)

        return {
            'values': rms.tolist(),
            'mean': float(mean_energy),
            'std': float(std_energy),
            'variation': float(energy_variation),
            'silence_ratio': float(silence_ratio)
        }

    def _extract_timing_features(self,
                                 words: List[Dict],
                                 fillers: List[Dict],
                                 duration: float) -> Dict:
        """Extract timing features for window"""
        word_count = len(words)
        filler_count = len(fillers)

        # Filler density
        filler_density = filler_count / word_count if word_count > 0 else 0
        filler_density_norm = min(filler_density / 0.20, 1.0)  # PDF normalization

        return {
            'word_count': word_count,
            'filler_count': filler_count,
            'filler_density': filler_density,
            'filler_density_norm': filler_density_norm
        }

    def _extract_pause_features(self,
                                pauses: List[Dict],
                                duration: float) -> Dict:
        """Extract pause features for window"""
        pause_count = len(pauses)

        if pause_count == 0:
            return {
                'count': 0,
                'total_duration': 0,
                'ratio': 0,
                'mean_duration': 0
            }

        total_duration = sum(p['duration'] for p in pauses)
        mean_duration = total_duration / pause_count
        pause_ratio = total_duration / duration if duration > 0 else 0

        return {
            'count': pause_count,
            'total_duration': total_duration,
            'ratio': pause_ratio,
            'mean_duration': mean_duration
        }

    def _extract_speech_rate_features(self,
                                      words: List[Dict],
                                      pauses: List[Dict],
                                      duration: float) -> Dict:
        """Extract speech rate features for window"""
        word_count = len(words)

        # Calculate speaking duration
        if pauses:
            pause_duration = sum(p['duration'] for p in pauses)
        else:
            pause_duration = 0
            if len(words) > 1:
                for i in range(len(words) - 1):
                    gap = words[i + 1]['start'] - words[i]['end']
                    if gap > 0.3:  # Pause threshold
                        pause_duration += gap

        speaking_duration = max(0, duration - pause_duration)

        # WPM calculation
        if speaking_duration > 0:
            wpm = (word_count / speaking_duration) * 60
        else:
            wpm = 0

        # Speech rate score (PDF 1.2)
        optimal_wpm = 145
        score = 1 - abs(wpm - optimal_wpm) / optimal_wpm
        score = max(0, min(1, score))

        return {
            'speaking_duration': speaking_duration,
            'wpm': wpm,
            'score': score
        }

    def _calculate_fumble_score(self, features: WindowFeatures) -> float:
        """Calculate fumble score for window (PDF Section 4)"""
        weights = self.config['fumble_weights']

        score = (
                weights['filler_ratio'] * features.filler_density_norm +
                weights['pause_ratio'] * features.pause_ratio +
                weights['pitch_variance'] * features.pitch_variance_norm +
                weights['rate_instability'] * 0.1  # Placeholder, actual from neighboring windows
        )

        return float(score)

    def _validate_window(self, features: WindowFeatures) -> bool:
        """Validate window has sufficient data"""
        min_words = self.config.get('min_words_per_window', 3)
        min_voiced = self.config.get('min_voiced_frames', 5)

        if features.word_count < min_words:
            return False

        if len([v for v in features.pitch_values if v > 0]) < min_voiced:
            return False

        return True