# src/acoustic/jitter_calculator.py

import numpy as np
from typing import List, Dict, Optional, Tuple


class JitterCalculator:
    """
    Specialized jitter calculation following PDF specifications

    PDF Section 1.1:
    - Pitch Jitter = (1/(n-1)) Σ |fᵢ₊₁ - fᵢ|
    - Also supports relative jitter, absolute jitter, and RAP
    """

    def __init__(self):
        """Initialize jitter calculator"""
        pass

    def calculate_jitter(self, f0: np.ndarray, method: str = 'relative') -> Dict:
        """
        Calculate pitch jitter using various methods

        Args:
            f0: Pitch values array (Hz)
            method: 'relative' (PDF default), 'absolute', 'rap', 'ppq5'

        Returns:
            Dictionary with jitter metrics
        """
        # Remove unvoiced frames
        f0_voiced = f0[f0 > 0]

        if len(f0_voiced) < 3:
            return {
                'jitter_relative': 0,
                'jitter_absolute': 0,
                'jitter_rap': 0,
                'jitter_ppq5': 0,
                'mean_period': 0
            }

        # Convert to period (ms) for some calculations
        periods = 1000.0 / f0_voiced  # Period in milliseconds

        # Calculate differences
        diffs_abs = np.abs(np.diff(periods))

        # PDF Section 1.1: Relative jitter
        # Jitter = (1/(n-1)) Σ |fᵢ₊₁ - fᵢ| / mean(F0)
        jitter_relative = np.mean(diffs_abs) / np.mean(periods)

        # Absolute jitter (in ms)
        jitter_absolute = np.mean(diffs_abs)

        # RAP (Relative Average Perturbation) - 3-point average
        if len(periods) >= 3:
            rap_diffs = []
            for i in range(1, len(periods) - 1):
                local_mean = np.mean(periods[i - 1:i + 2])
                rap_diffs.append(abs(periods[i] - local_mean))
            jitter_rap = np.mean(rap_diffs) / np.mean(periods) if rap_diffs else 0
        else:
            jitter_rap = 0

        # PPQ5 (5-point Period Perturbation Quotient)
        if len(periods) >= 5:
            ppq5_diffs = []
            for i in range(2, len(periods) - 2):
                local_mean = np.mean(periods[i - 2:i + 3])
                ppq5_diffs.append(abs(periods[i] - local_mean))
            jitter_ppq5 = np.mean(ppq5_diffs) / np.mean(periods) if ppq5_diffs else 0
        else:
            jitter_ppq5 = 0

        return {
            'jitter_relative': jitter_relative,  # PDF standard
            'jitter_absolute_ms': jitter_absolute,
            'jitter_rap': jitter_rap,
            'jitter_ppq5': jitter_ppq5,
            'mean_period_ms': np.mean(periods),
            'std_period_ms': np.std(periods)
        }

    def calculate_jitter_per_window(self, f0: np.ndarray, timestamps: np.ndarray,
                                    window_duration: float = 1.0) -> List[Dict]:
        """
        Calculate jitter in sliding windows

        Args:
            f0: Pitch values
            timestamps: Time stamps for each frame
            window_duration: Window duration in seconds

        Returns:
            List of jitter values per window
        """
        if len(f0) == 0:
            return []

        # Calculate samples per window
        dt = timestamps[1] - timestamps[0] if len(timestamps) > 1 else 0.01
        window_samples = int(window_duration / dt)

        windows = []
        for i in range(0, len(f0) - window_samples, window_samples // 2):
            window_f0 = f0[i:i + window_samples]
            window_time = timestamps[i]

            jitter = self.calculate_jitter(window_f0)

            windows.append({
                'start_time': window_time,
                'end_time': window_time + window_duration,
                **jitter
            })

        return windows

    def detect_jitter_spikes(self, f0: np.ndarray, timestamps: np.ndarray,
                             threshold: float = 0.1) -> List[Dict]:
        """
        Detect spikes in jitter (high instability)

        Args:
            f0: Pitch values
            timestamps: Time stamps
            threshold: Jitter threshold for spike detection

        Returns:
            List of spike events
        """
        if len(f0) < 10:
            return []

        # Calculate jitter in small windows
        window_duration = 0.5  # 500ms windows
        dt = timestamps[1] - timestamps[0] if len(timestamps) > 1 else 0.01
        window_samples = int(window_duration / dt)

        spikes = []
        for i in range(0, len(f0) - window_samples, window_samples // 4):
            window_f0 = f0[i:i + window_samples]

            # Skip if too few voiced frames
            if np.sum(window_f0 > 0) < 3:
                continue

            jitter = self.calculate_jitter(window_f0)

            if jitter['jitter_relative'] > threshold:
                spikes.append({
                    'start_time': timestamps[i],
                    'end_time': timestamps[i + window_samples - 1],
                    'jitter_value': jitter['jitter_relative'],
                    'threshold': threshold
                })

        return spikes

    def get_jitter_profile(self, f0: np.ndarray) -> Dict:
        """
        Get comprehensive jitter profile
        """
        # Overall jitter
        overall = self.calculate_jitter(f0)

        # Voiced/unvoiced analysis
        voiced_frames = f0 > 0
        n_voiced = np.sum(voiced_frames)
        n_total = len(f0)

        return {
            'overall': overall,
            'voiced_ratio': n_voiced / n_total if n_total > 0 else 0,
            'n_voiced_frames': n_voiced,
            'n_total_frames': n_total
        }