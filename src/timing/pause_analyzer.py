# src/timing/pause_analyzer.py

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict


@dataclass
class WindowPauseMetrics:
    """Pause metrics for a single window"""
    window_start: float
    window_end: float
    pauses: List[Dict]
    pause_count: int
    total_pause_duration: float
    pause_ratio: float  # total_pause_duration / window_duration
    mean_pause_duration: float
    max_pause_duration: float
    pause_density: float  # pauses per minute


class PauseAnalyzer:
    """
    Analyze pause patterns in sliding windows

    PDF Section 1.2 & 4:
    - Pause Ratio per window
    - Excessive pause detection
    - Pause pattern analysis
    """

    def __init__(self, config: Dict):
        """
        Initialize pause analyzer

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config
        self.window_size = config['audio']['window_size_seconds']
        self.overlap = config['audio']['window_overlap']
        self.hop_size = self.window_size * (1 - self.overlap)
        self.pause_threshold = config['timing']['pause_threshold']

    def analyze_file(self,
                     pauses: List[Dict],
                     total_duration: float) -> Dict:
        """
        Analyze pause patterns for entire file with windows

        Args:
            pauses: List of pause events
            total_duration: Total audio duration

        Returns:
            Dictionary with pause analysis
        """
        # Create windows
        windows = self._create_windows(total_duration)

        # Analyze each window
        window_pauses = []
        for window in windows:
            window_metrics = self.analyze_window(pauses, window)
            window_pauses.append(window_metrics)

        # Calculate overall statistics
        if window_pauses:
            pause_ratios = [w.pause_ratio for w in window_pauses]
            pause_counts = [w.pause_count for w in window_pauses]
            pause_durations = [w.total_pause_duration for w in window_pauses]

            overall_stats = {
                'mean_pause_ratio': np.mean(pause_ratios),
                'std_pause_ratio': np.std(pause_ratios),
                'max_pause_ratio': np.max(pause_ratios),
                'total_pauses': sum(pause_counts),
                'total_pause_duration': sum(pause_durations),
                'windows_with_pauses': sum(1 for w in window_pauses if w.pause_count > 0),
                'mean_pause_density': np.mean([w.pause_density for w in window_pauses])
            }

            # Find windows with excessive pauses
            excessive_threshold = self.config['event_detection']['excessive_pause']['pause_ratio_threshold']
            excessive_windows = [
                w for w in window_pauses
                if w.pause_ratio > excessive_threshold
            ]

            overall_stats['excessive_pause_windows'] = [
                {
                    'start': w.window_start,
                    'end': w.window_end,
                    'pause_ratio': w.pause_ratio,
                    'pause_count': w.pause_count
                }
                for w in excessive_windows
            ]

        else:
            overall_stats = {
                'mean_pause_ratio': 0,
                'std_pause_ratio': 0,
                'max_pause_ratio': 0,
                'total_pauses': 0,
                'total_pause_duration': 0,
                'windows_with_pauses': 0,
                'mean_pause_density': 0,
                'excessive_pause_windows': []
            }

        return {
            'overall': {
                'pause_ratio': overall_stats['mean_pause_ratio'],
                'total_pause_duration': overall_stats['total_pause_duration'],
                'total_pauses': overall_stats['total_pauses']
            },
            'windows': [asdict(w) for w in window_pauses],
            'statistics': overall_stats
        }

    def analyze_window(self,
                       pauses: List[Dict],
                       window: Dict) -> WindowPauseMetrics:
        """
        Analyze pause metrics for a single window

        Args:
            pauses: List of all pauses
            window: Window definition with start/end

        Returns:
            WindowPauseMetrics object
        """
        # Find pauses in this window
        window_pauses = [
            p for p in pauses
            if p['start'] >= window['start'] and p['end'] <= window['end']
        ]

        pause_count = len(window_pauses)

        if pause_count == 0:
            return WindowPauseMetrics(
                window_start=window['start'],
                window_end=window['end'],
                pauses=[],
                pause_count=0,
                total_pause_duration=0,
                pause_ratio=0,
                mean_pause_duration=0,
                max_pause_duration=0,
                pause_density=0
            )

        # Calculate pause metrics
        total_duration = sum(p['duration'] for p in window_pauses)
        mean_duration = total_duration / pause_count
        max_duration = max(p['duration'] for p in window_pauses)

        # Pause ratio
        pause_ratio = total_duration / window['duration']

        # Pause density (pauses per minute)
        pause_density = (pause_count / window['duration']) * 60

        return WindowPauseMetrics(
            window_start=window['start'],
            window_end=window['end'],
            pauses=window_pauses,
            pause_count=pause_count,
            total_pause_duration=total_duration,
            pause_ratio=pause_ratio,
            mean_pause_duration=mean_duration,
            max_pause_duration=max_duration,
            pause_density=pause_density
        )

    def _create_windows(self, total_duration: float) -> List[Dict]:
        """Create sliding windows for analysis"""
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

    def classify_pause_types(self, window_pauses: List[Dict]) -> Dict:
        """Classify pauses by type (short, medium, long)"""
        short_pauses = []
        medium_pauses = []
        long_pauses = []

        for pause in window_pauses:
            duration = pause['duration']

            if duration < 0.5:
                short_pauses.append(pause)
            elif duration < 1.5:
                medium_pauses.append(pause)
            else:
                long_pauses.append(pause)

        return {
            'short': {
                'count': len(short_pauses),
                'total_duration': sum(p['duration'] for p in short_pauses)
            },
            'medium': {
                'count': len(medium_pauses),
                'total_duration': sum(p['duration'] for p in medium_pauses)
            },
            'long': {
                'count': len(long_pauses),
                'total_duration': sum(p['duration'] for p in long_pauses)
            }
        }

    def get_pause_timeline(self, window_pauses: List[WindowPauseMetrics]) -> Dict:
        """Get pause timeline for visualization"""
        return {
            'timestamps': [(w.window_start + w.window_end) / 2 for w in window_pauses],
            'pause_ratios': [w.pause_ratio for w in window_pauses],
            'pause_counts': [w.pause_count for w in window_pauses],
            'total_durations': [w.total_pause_duration for w in window_pauses]
        }