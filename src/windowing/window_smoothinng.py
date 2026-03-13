# src/windowing/window_smoothing.py

import numpy as np
from typing import List, Dict
from scipy import signal
from .window_features import WindowFeatures


class WindowSmoother:
    """Smooth window features to reduce noise"""

    def __init__(self, config: Dict):
        """
        Initialize window smoother

        Args:
            config: Window configuration
        """
        self.smoothing_window = config.get('smoothing_window', 3)
        self.outlier_threshold = config.get('outlier_threshold', 2.5)

    def smooth_windows(self, windows: List[WindowFeatures]) -> List[WindowFeatures]:
        """Apply smoothing to window features"""
        if len(windows) < self.smoothing_window:
            return windows

        # Extract time series
        fumble_scores = [w.fumble_score for w in windows]
        pitch_vars = [w.pitch_variance_norm for w in windows]
        filler_densities = [w.filler_density_norm for w in windows]
        pause_ratios = [w.pause_ratio for w in windows]

        # Apply moving average
        fumble_smooth = self._moving_average(fumble_scores)
        pitch_smooth = self._moving_average(pitch_vars)
        filler_smooth = self._moving_average(filler_densities)
        pause_smooth = self._moving_average(pause_ratios)

        # Detect and handle outliers
        for i, window in enumerate(windows):
            # Check for outliers
            if i < len(fumble_smooth):
                if abs(fumble_scores[i] - fumble_smooth[i]) > self.outlier_threshold * np.std(fumble_scores):
                    window.fumble_score = fumble_smooth[i]
                    window.quality_score *= 0.8  # Reduce quality score for smoothed values

            # Apply smoothed values
            if i < len(pitch_smooth):
                window.pitch_variance_norm = pitch_smooth[i]
            if i < len(filler_smooth):
                window.filler_density_norm = filler_smooth[i]
            if i < len(pause_smooth):
                window.pause_ratio = pause_smooth[i]

        return windows

    def _moving_average(self, data: List[float]) -> List[float]:
        """Apply moving average smoothing"""
        if len(data) < self.smoothing_window:
            return data

        window = np.ones(self.smoothing_window) / self.smoothing_window
        smoothed = np.convolve(data, window, mode='same')

        # Handle edges
        half_window = self.smoothing_window // 2
        smoothed[:half_window] = data[:half_window]
        smoothed[-half_window:] = data[-half_window:]

        return smoothed.tolist()

    def detect_outliers(self, windows: List[WindowFeatures]) -> List[int]:
        """Detect outlier windows"""
        if len(windows) < 3:
            return []

        fumble_scores = [w.fumble_score for w in windows]
        mean = np.mean(fumble_scores)
        std = np.std(fumble_scores)

        outliers = []
        for i, score in enumerate(fumble_scores):
            if abs(score - mean) > self.outlier_threshold * std:
                outliers.append(i)

        return outliers

    def interpolate_missing(self, windows: List[WindowFeatures]) -> List[WindowFeatures]:
        """Interpolate missing windows"""
        # Find missing indices
        valid_indices = [i for i, w in enumerate(windows) if w.is_valid]

        if len(valid_indices) == len(windows):
            return windows

        # Linear interpolation for missing windows
        for i in range(len(windows)):
            if not windows[i].is_valid:
                # Find nearest valid windows
                prev_idx = max([idx for idx in valid_indices if idx < i] or [None])
                next_idx = min([idx for idx in valid_indices if idx > i] or [None])

                if prev_idx is not None and next_idx is not None:
                    # Linear interpolation
                    alpha = (i - prev_idx) / (next_idx - prev_idx)
                    windows[i] = self._interpolate_window(
                        windows[prev_idx], windows[next_idx], alpha
                    )

        return windows

    def _interpolate_window(self,
                            w1: WindowFeatures,
                            w2: WindowFeatures,
                            alpha: float) -> WindowFeatures:
        """Interpolate between two windows"""
        # Create new window with interpolated values
        interpolated = WindowFeatures(
            window_id=-1,
            start_time=w1.start_time + alpha * (w2.start_time - w1.start_time),
            end_time=w1.end_time + alpha * (w2.end_time - w1.end_time),
            duration=w1.duration,

            pitch_values=[],
            mean_pitch=(1 - alpha) * w1.mean_pitch + alpha * w2.mean_pitch,
            std_pitch=(1 - alpha) * w1.std_pitch + alpha * w2.std_pitch,
            pitch_variance_raw=(1 - alpha) * w1.pitch_variance_raw + alpha * w2.pitch_variance_raw,
            pitch_variance_norm=(1 - alpha) * w1.pitch_variance_norm + alpha * w2.pitch_variance_norm,
            pitch_jitter=(1 - alpha) * w1.pitch_jitter + alpha * w2.pitch_jitter,
            voiced_ratio=(1 - alpha) * w1.voiced_ratio + alpha * w2.voiced_ratio,

            energy_values=[],
            mean_energy=(1 - alpha) * w1.mean_energy + alpha * w2.mean_energy,
            std_energy=(1 - alpha) * w1.std_energy + alpha * w2.std_energy,
            energy_variation=(1 - alpha) * w1.energy_variation + alpha * w2.energy_variation,
            silence_ratio=(1 - alpha) * w1.silence_ratio + alpha * w2.silence_ratio,

            words=[],
            word_count=int((1 - alpha) * w1.word_count + alpha * w2.word_count),
            filler_words=[],
            filler_count=int((1 - alpha) * w1.filler_count + alpha * w2.filler_count),
            filler_density=(1 - alpha) * w1.filler_density + alpha * w2.filler_density,
            filler_density_norm=(1 - alpha) * w1.filler_density_norm + alpha * w2.filler_density_norm,

            pauses=[],
            pause_count=int((1 - alpha) * w1.pause_count + alpha * w2.pause_count),
            total_pause_duration=(1 - alpha) * w1.total_pause_duration + alpha * w2.total_pause_duration,
            pause_ratio=(1 - alpha) * w1.pause_ratio + alpha * w2.pause_ratio,
            mean_pause_duration=(1 - alpha) * w1.mean_pause_duration + alpha * w2.mean_pause_duration,

            speaking_duration=(1 - alpha) * w1.speaking_duration + alpha * w2.speaking_duration,
            speech_rate_wpm=(1 - alpha) * w1.speech_rate_wpm + alpha * w2.speech_rate_wpm,
            speech_rate_score=(1 - alpha) * w1.speech_rate_score + alpha * w2.speech_rate_score,

            fumble_score=(1 - alpha) * w1.fumble_score + alpha * w2.fumble_score,
            is_valid=True,
            quality_score=min(w1.quality_score, w2.quality_score)
        )

        return interpolated