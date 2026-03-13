# src/timing/instability_analyzer.py

import numpy as np
from typing import List, Dict, Optional, Tuple
from scipy import stats


class InstabilityAnalyzer:
    """
    Analyze speech rate instability

    PDF Section 1.2 & 4:
    - Speech Rate Instability = σ(WPM_window)
    - Window-to-window variation
    - Trend analysis
    """

    def __init__(self, config: Dict):
        """
        Initialize instability analyzer

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config
        self.optimal_wpm = config['timing']['optimal_wpm']

    def analyze_instability(self, wpm_values: List[float],
                            timestamps: List[float]) -> Dict:
        """
        Analyze speech rate instability

        Args:
            wpm_values: List of WPM values per window
            timestamps: List of window timestamps

        Returns:
            Dictionary with instability metrics
        """
        if len(wpm_values) < 2:
            return {
                'instability': 0,
                'normalized_instability': 0,
                'coefficient_of_variation': 0,
                'trend': 'stable',
                'outliers': []
            }

        # Basic instability metrics
        mean_wpm = np.mean(wpm_values)
        std_wpm = np.std(wpm_values)

        # PDF Section 1.2: Speech Rate Instability = σ(WPM_window)
        instability = std_wpm

        # Normalized instability (relative to mean)
        if mean_wpm > 0:
            coefficient_of_variation = std_wpm / mean_wpm
            normalized_instability = min(instability / 20, 1.0)  # Assume max instability ~20
        else:
            coefficient_of_variation = 0
            normalized_instability = 0

        # Detect outliers (windows with extreme WPM)
        z_scores = np.abs(stats.zscore(wpm_values))
        outliers = []
        for i, (wpm, z) in enumerate(zip(wpm_values, z_scores)):
            if z > 2.0:  # More than 2 standard deviations
                outliers.append({
                    'window_index': i,
                    'timestamp': timestamps[i] if i < len(timestamps) else 0,
                    'wpm': wpm,
                    'z_score': z,
                    'deviation': wpm - mean_wpm
                })

        # Trend analysis
        trend = self._analyze_trend(wpm_values)

        # Calculate running instability (rolling window)
        running_instability = self._calculate_running_instability(wpm_values)

        return {
            'instability': instability,
            'normalized_instability': normalized_instability,
            'coefficient_of_variation': coefficient_of_variation,
            'mean_wpm': mean_wpm,
            'std_wpm': std_wpm,
            'trend': trend,
            'outliers': outliers,
            'running_instability': running_instability,
            'num_windows': len(wpm_values)
        }

    def _analyze_trend(self, values: List[float]) -> str:
        """Analyze trend in time series"""
        if len(values) < 3:
            return 'stable'

        # Simple linear regression
        x = np.arange(len(values))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)

        # Determine trend based on slope
        if abs(slope) < 0.5:
            return 'stable'
        elif slope > 0:
            return 'increasing'
        else:
            return 'decreasing'

    def _calculate_running_instability(self, values: List[float],
                                       window_size: int = 3) -> List[float]:
        """Calculate running instability (rolling standard deviation)"""
        if len(values) < window_size:
            return []

        running_std = []
        for i in range(len(values) - window_size + 1):
            window = values[i:i + window_size]
            running_std.append(np.std(window))

        return running_std

    def detect_instability_spikes(self, wpm_values: List[float],
                                  timestamps: List[float],
                                  threshold: float = 2.0) -> List[Dict]:
        """
        Detect spikes in instability

        Args:
            wpm_values: List of WPM values
            timestamps: List of window timestamps
            threshold: Z-score threshold for spike detection

        Returns:
            List of instability spike events
        """
        if len(wpm_values) < 3:
            return []

        # Calculate local instability
        local_instability = []
        for i in range(1, len(wpm_values) - 1):
            local_std = np.std([wpm_values[i - 1], wpm_values[i], wpm_values[i + 1]])
            local_instability.append(local_std)

        if not local_instability:
            return []

        # Detect spikes
        mean_instability = np.mean(local_instability)
        std_instability = np.std(local_instability)

        spikes = []
        for i, inst in enumerate(local_instability):
            if inst > mean_instability + threshold * std_instability:
                spikes.append({
                    'window_index': i + 1,  # Center window
                    'timestamp': timestamps[i + 1] if i + 1 < len(timestamps) else 0,
                    'instability': inst,
                    'z_score': (inst - mean_instability) / std_instability if std_instability > 0 else 0,
                    'local_wpm': [
                        wpm_values[i],
                        wpm_values[i + 1],
                        wpm_values[i + 2]
                    ] if i + 2 < len(wpm_values) else []
                })

        return spikes

    def get_stability_profile(self, wpm_values: List[float]) -> Dict:
        """Get comprehensive stability profile"""
        if not wpm_values:
            return {}

        # Calculate various stability metrics
        differences = np.abs(np.diff(wpm_values))

        return {
            'mean_absolute_change': np.mean(differences),
            'max_absolute_change': np.max(differences) if len(differences) > 0 else 0,
            'percentiles': {
                '25th': np.percentile(wpm_values, 25),
                '50th': np.percentile(wpm_values, 50),
                '75th': np.percentile(wpm_values, 75),
                '90th': np.percentile(wpm_values, 90)
            },
            'range': max(wpm_values) - min(wpm_values) if wpm_values else 0,
            'normalized_range': (max(wpm_values) - min(wpm_values)) / np.mean(wpm_values) if np.mean(
                wpm_values) > 0 else 0
        }