# src/metrics/window_aggregator.py

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict


@dataclass
class WindowData:
    """Data for a single analysis window"""
    start_time: float
    end_time: float
    duration: float

    # Acoustic features
    pitch_values: List[float]
    pitch_variance: float
    pitch_variance_norm: float
    pitch_jitter: float

    # Energy features
    energy_values: List[float]
    mean_energy: float
    energy_variation: float

    # Timing features
    words: List[Dict]
    filler_words: List[Dict]
    filler_ratio: float
    pause_ratio: float
    speech_rate_wpm: float

    # Derived metrics
    fumble_score: float = 0.0
    is_voiced: bool = False


class WindowAggregator:
    """
    Aggregate metrics into windows for event detection

    PDF Section 4: Window-level event triggers
    Windows are typically 5 seconds with 50% overlap
    """

    def __init__(self, config: Dict):
        """
        Initialize window aggregator

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config
        self.window_size = config['audio']['window_size_seconds']
        self.overlap = config['audio']['window_overlap']
        self.hop_size = self.window_size * (1 - self.overlap)

        # Thresholds
        self.pause_threshold = config['timing']['pause_threshold']
        self.silence_threshold = 10 ** (config['acoustic']['energy']['silence_threshold_db'] / 20)

    def create_windows(self, total_duration: float) -> List[Dict]:
        """
        Create time windows for analysis

        Args:
            total_duration: Total audio duration in seconds

        Returns:
            List of window dictionaries with start/end times
        """
        windows = []
        start = 0

        while start < total_duration:
            end = min(start + self.window_size, total_duration)
            windows.append({
                'start': start,
                'end': end,
                'duration': end - start
            })
            start += self.hop_size

        return windows

    def aggregate_features(self,
                           windows: List[Dict],
                           pitch_result: Dict,
                           energy_result: Dict,
                           words: List[Dict],
                           filler_words: List[Dict]) -> List[WindowData]:
        """
        Aggregate features for each window

        Args:
            windows: List of window definitions
            pitch_result: Output from pitch extractor
            energy_result: Output from energy extractor
            words: List of all words with timestamps
            filler_words: List of filler words with timestamps

        Returns:
            List of WindowData objects
        """
        window_data = []

        # Convert to numpy arrays for faster processing.
        # Support both raw pitch extractor output (with 'f0') and
        # the wrapped structure from AcousticFeatureExtractor (with 'values').
        pitch_values = np.array(
            pitch_result.get('f0', pitch_result.get('values', []))
        )
        pitch_times = np.array(pitch_result.get('timestamps', []))
        energy_values = np.array(energy_result.get('rms_linear', []))
        energy_times = np.array(energy_result.get('timestamps', []))

        for window in windows:
            # Find indices for this window
            pitch_mask = (pitch_times >= window['start']) & (pitch_times <= window['end'])
            energy_mask = (energy_times >= window['start']) & (energy_times <= window['end'])

            # Get window data
            window_pitch = pitch_values[pitch_mask]
            window_energy = energy_values[energy_mask]

            # Find words in this window
            window_words = [
                w for w in words
                if w['start'] >= window['start'] and w['end'] <= window['end']
            ]

            window_fillers = [
                f for f in filler_words
                if f['start_time'] >= window['start'] and f['end_time'] <= window['end']
            ]

            # Skip if no data
            if len(window_pitch) == 0 or len(window_energy) == 0:
                continue

            # Calculate pitch metrics
            pitch_metrics = self._calculate_window_pitch_metrics(window_pitch)

            # Calculate energy metrics
            energy_metrics = self._calculate_window_energy_metrics(window_energy)

            # Calculate timing metrics
            timing_metrics = self._calculate_window_timing_metrics(
                window_words, window_fillers, window['duration']
            )

            # Calculate fumble score (PDF Section 4)
            fumble_score = self._calculate_fumble_score(
                filler_ratio=timing_metrics['filler_ratio'],
                pause_ratio=timing_metrics['pause_ratio'],
                pitch_variance_norm=pitch_metrics['variance_norm'],
                rate_instability=timing_metrics.get('rate_instability', 0.1)
            )

            # Create window data object
            window_data.append(WindowData(
                start_time=window['start'],
                end_time=window['end'],
                duration=window['duration'],

                pitch_values=window_pitch.tolist(),
                pitch_variance=pitch_metrics['variance_raw'],
                pitch_variance_norm=pitch_metrics['variance_norm'],
                pitch_jitter=pitch_metrics['jitter'],

                energy_values=window_energy.tolist(),
                mean_energy=energy_metrics['mean'],
                energy_variation=energy_metrics['variation'],

                words=window_words,
                filler_words=window_fillers,
                filler_ratio=timing_metrics['filler_ratio'],
                pause_ratio=timing_metrics['pause_ratio'],
                speech_rate_wpm=timing_metrics['speech_rate_wpm'],

                fumble_score=fumble_score,
                is_voiced=len(window_pitch[window_pitch > 0]) > 0
            ))

        return window_data

    def _calculate_window_pitch_metrics(self, pitch_values: np.ndarray) -> Dict:
        """Calculate pitch metrics for a window"""
        # Remove unvoiced
        voiced = pitch_values[pitch_values > 0]

        if len(voiced) < 2:
            return {
                'variance_raw': 0,
                'variance_norm': 0,
                'jitter': 0,
                'mean': 0
            }

        # Pitch variance (PDF Section 1.1)
        mean_pitch = np.mean(voiced)
        std_pitch = np.std(voiced)
        variance_raw = std_pitch / mean_pitch if mean_pitch > 0 else 0

        # Normalized variance
        variance_min = self.config['acoustic']['pitch']['variance_min']
        variance_max = self.config['acoustic']['pitch']['variance_max']
        variance_norm = (variance_raw - variance_min) / (variance_max - variance_min)
        variance_norm = max(0, min(1, variance_norm))

        # Pitch jitter
        if len(voiced) > 1:
            differences = np.abs(np.diff(voiced))
            jitter = np.mean(differences) / mean_pitch
        else:
            jitter = 0

        return {
            'variance_raw': variance_raw,
            'variance_norm': variance_norm,
            'jitter': jitter,
            'mean': mean_pitch
        }

    def _calculate_window_energy_metrics(self, energy_values: np.ndarray) -> Dict:
        """Calculate energy metrics for a window"""
        if len(energy_values) == 0:
            return {'mean': 0, 'variation': 0}

        mean_energy = np.mean(energy_values)

        if mean_energy > 0:
            variation = np.std(energy_values) / mean_energy
        else:
            variation = 0

        return {
            'mean': mean_energy,
            'variation': variation
        }

    def _calculate_window_timing_metrics(self, words: List[Dict],
                                         filler_words: List[Dict],
                                         duration: float) -> Dict:
        """Calculate timing metrics for a window"""
        total_words = len(words)
        filler_count = len(filler_words)

        # Filler ratio
        filler_ratio = filler_count / total_words if total_words > 0 else 0

        # Speech rate (WPM)
        speech_rate_wpm = (total_words / duration) * 60 if duration > 0 else 0

        # Pause ratio (estimated from word gaps)
        if len(words) > 1:
            total_pause = 0
            for i in range(len(words) - 1):
                gap = words[i + 1]['start'] - words[i]['end']
                if gap > self.pause_threshold:
                    total_pause += gap
            pause_ratio = total_pause / duration
        else:
            pause_ratio = 0

        return {
            'filler_ratio': filler_ratio,
            'speech_rate_wpm': speech_rate_wpm,
            'pause_ratio': pause_ratio,
            'total_words': total_words,
            'filler_count': filler_count
        }

    def _calculate_fumble_score(self, filler_ratio: float, pause_ratio: float,
                                pitch_variance_norm: float, rate_instability: float) -> float:
        """
        Calculate fumble score for a window (PDF Section 4)

        Formula: 0.35(Filler) + 0.25(Pause) + 0.20(PitchVar) + 0.20(RateInstability)
        """
        weights = self.config['event_detection']['fumble_spike']

        score = (
                weights['weight_filler'] * filler_ratio +
                weights['weight_pause'] * pause_ratio +
                weights['weight_pitch_var'] * pitch_variance_norm +
                weights['weight_rate_instability'] * min(rate_instability, 1.0)
        )

        return score

    def get_window_summary(self, window_data: List[WindowData]) -> Dict:
        """Get summary statistics across all windows"""
        if not window_data:
            return {}

        fumble_scores = [w.fumble_score for w in window_data]
        pitch_vars = [w.pitch_variance_norm for w in window_data]
        filler_ratios = [w.filler_ratio for w in window_data]
        pause_ratios = [w.pause_ratio for w in window_data]

        return {
            'num_windows': len(window_data),
            'fumble_score': {
                'mean': np.mean(fumble_scores),
                'std': np.std(fumble_scores),
                'max': np.max(fumble_scores),
                'min': np.min(fumble_scores)
            },
            'pitch_variance': {
                'mean': np.mean(pitch_vars),
                'std': np.std(pitch_vars)
            },
            'filler_ratio': {
                'mean': np.mean(filler_ratios),
                'max': np.max(filler_ratios)
            },
            'pause_ratio': {
                'mean': np.mean(pause_ratios),
                'max': np.max(pause_ratios)
            }
        }