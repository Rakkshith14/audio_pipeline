# src/windowing/window_statistics.py

import numpy as np
from typing import List, Dict, Optional
from .window_features import WindowFeatures


class WindowStatistics:
    """Calculate statistics across windows"""

    def __init__(self):
        self.statistics = {}

    def calculate_statistics(self, windows: List[WindowFeatures]) -> Dict:
        """Calculate statistics for all windows"""
        if not windows:
            return {}

        # Extract metrics
        fumble_scores = [w.fumble_score for w in windows if w.is_valid]
        pitch_vars = [w.pitch_variance_norm for w in windows if w.is_valid]
        filler_densities = [w.filler_density for w in windows if w.is_valid]
        pause_ratios = [w.pause_ratio for w in windows if w.is_valid]
        speech_rates = [w.speech_rate_wpm for w in windows if w.is_valid]

        # Calculate statistics
        self.statistics = {
            'window_count': len(windows),
            'valid_windows': sum(1 for w in windows if w.is_valid),

            'fumble_scores': {
                'mean': float(np.mean(fumble_scores)) if fumble_scores else 0,
                'std': float(np.std(fumble_scores)) if fumble_scores else 0,
                'min': float(np.min(fumble_scores)) if fumble_scores else 0,
                'max': float(np.max(fumble_scores)) if fumble_scores else 0,
                'median': float(np.median(fumble_scores)) if fumble_scores else 0,
                'percentiles': {
                    '25': float(np.percentile(fumble_scores, 25)) if fumble_scores else 0,
                    '50': float(np.percentile(fumble_scores, 50)) if fumble_scores else 0,
                    '75': float(np.percentile(fumble_scores, 75)) if fumble_scores else 0,
                    '90': float(np.percentile(fumble_scores, 90)) if fumble_scores else 0,
                    '95': float(np.percentile(fumble_scores, 95)) if fumble_scores else 0
                }
            },

            'pitch_variance': {
                'mean': float(np.mean(pitch_vars)) if pitch_vars else 0,
                'std': float(np.std(pitch_vars)) if pitch_vars else 0
            },

            'filler_density': {
                'mean': float(np.mean(filler_densities)) if filler_densities else 0,
                'max': float(np.max(filler_densities)) if filler_densities else 0
            },

            'pause_ratio': {
                'mean': float(np.mean(pause_ratios)) if pause_ratios else 0,
                'max': float(np.max(pause_ratios)) if pause_ratios else 0
            },

            'speech_rate': {
                'mean': float(np.mean(speech_rates)) if speech_rates else 0,
                'std': float(np.std(speech_rates)) if speech_rates else 0
            }
        }

        # Calculate distribution
        self.statistics['distributions'] = self._calculate_distributions(windows)

        return self.statistics

    def _calculate_distributions(self, windows: List[WindowFeatures]) -> Dict:
        """Calculate distributions of window types"""
        distributions = {
            'by_fumble_score': {
                'low': 0,  # < 0.3
                'medium': 0,  # 0.3-0.6
                'high': 0  # > 0.6
            },
            'by_pitch_variance': {
                'monotone': 0,  # < 0.1
                'normal': 0,  # 0.1-0.7
                'expressive': 0,  # 0.7-1.0
                'unstable': 0  # > 1.0 (should not happen)
            },
            'by_filler_density': {
                'low': 0,  # < 0.1
                'medium': 0,  # 0.1-0.2
                'high': 0  # > 0.2
            },
            'by_pause_ratio': {
                'low': 0,  # < 0.2
                'medium': 0,  # 0.2-0.4
                'high': 0  # > 0.4
            }
        }

        for window in windows:
            if not window.is_valid:
                continue

            # Fumble score distribution
            if window.fumble_score < 0.3:
                distributions['by_fumble_score']['low'] += 1
            elif window.fumble_score < 0.6:
                distributions['by_fumble_score']['medium'] += 1
            else:
                distributions['by_fumble_score']['high'] += 1

            # Pitch variance distribution
            if window.pitch_variance_norm < 0.1:
                distributions['by_pitch_variance']['monotone'] += 1
            elif window.pitch_variance_norm < 0.7:
                distributions['by_pitch_variance']['normal'] += 1
            else:
                distributions['by_pitch_variance']['expressive'] += 1

            # Filler density distribution
            if window.filler_density < 0.1:
                distributions['by_filler_density']['low'] += 1
            elif window.filler_density < 0.2:
                distributions['by_filler_density']['medium'] += 1
            else:
                distributions['by_filler_density']['high'] += 1

            # Pause ratio distribution
            if window.pause_ratio < 0.2:
                distributions['by_pause_ratio']['low'] += 1
            elif window.pause_ratio < 0.4:
                distributions['by_pause_ratio']['medium'] += 1
            else:
                distributions['by_pause_ratio']['high'] += 1

        # Convert to percentages
        total_valid = sum(1 for w in windows if w.is_valid)
        if total_valid > 0:
            for category in distributions:
                for key in distributions[category]:
                    distributions[category][key] = (
                            distributions[category][key] / total_valid
                    )

        return distributions

    def get_summary(self, windows: List[WindowFeatures]) -> Dict:
        """Get human-readable summary"""
        stats = self.calculate_statistics(windows)

        return {
            'total_windows': stats['window_count'],
            'valid_windows': stats['valid_windows'],
            'average_fumble': stats['fumble_scores']['mean'],
            'peak_fumble': stats['fumble_scores']['max'],
            'windows_with_high_fumble': stats['distributions']['by_fumble_score']['high'] * stats['valid_windows'],
            'monotone_windows': stats['distributions']['by_pitch_variance']['monotone'] * stats['valid_windows'],
            'high_filler_windows': stats['distributions']['by_filler_density']['high'] * stats['valid_windows'],
            'high_pause_windows': stats['distributions']['by_pause_ratio']['high'] * stats['valid_windows']
        }

    def compare_windows(self, windows1: List[WindowFeatures],
                        windows2: List[WindowFeatures]) -> Dict:
        """Compare two sets of windows"""
        stats1 = self.calculate_statistics(windows1)
        stats2 = self.calculate_statistics(windows2)

        return {
            'fumble_score_delta': stats2['fumble_scores']['mean'] - stats1['fumble_scores']['mean'],
            'pitch_variance_delta': stats2['pitch_variance']['mean'] - stats1['pitch_variance']['mean'],
            'filler_density_delta': stats2['filler_density']['mean'] - stats1['filler_density']['mean'],
            'pause_ratio_delta': stats2['pause_ratio']['mean'] - stats1['pause_ratio']['mean'],
            'speech_rate_delta': stats2['speech_rate']['mean'] - stats1['speech_rate']['mean']
        }