# src/timing/timing_window_aggregator.py

from typing import List, Dict, Optional, Tuple
import numpy as np
from dataclasses import dataclass, asdict

from .speech_rate_analyzer import SpeechRateAnalyzer, WindowSpeechRate
from .filler_density_analyzer import FillerDensityAnalyzer, WindowFillerDensity
from .pause_analyzer import PauseAnalyzer, WindowPauseMetrics
from .instability_analyzer import InstabilityAnalyzer


@dataclass
class CompleteWindowTiming:
    """Complete timing metrics for a single window"""
    window_start: float
    window_end: float

    # Speech rate
    speech_rate: WindowSpeechRate

    # Filler density
    filler_density: WindowFillerDensity

    # Pause metrics
    pause_metrics: WindowPauseMetrics

    # Combined metrics
    fumble_contribution: float  # For fumble score calculation

    @property
    def is_valid(self) -> bool:
        """Check if window has valid data"""
        return (self.speech_rate.is_valid and
                self.filler_density.is_valid and
                self.pause_metrics.pause_count >= 0)


class TimingWindowAggregator:
    """
    Aggregate all timing metrics into windows

    Combines:
    - Speech rate per window
    - Filler density per window
    - Pause metrics per window
    - Instability analysis
    """

    def __init__(self, config: Dict):
        """
        Initialize timing window aggregator

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config

        # Initialize analyzers
        self.speech_rate_analyzer = SpeechRateAnalyzer(config)
        self.filler_analyzer = FillerDensityAnalyzer(config)
        self.pause_analyzer = PauseAnalyzer(config)
        self.instability_analyzer = InstabilityAnalyzer(config)

    def aggregate(self,
                  words: List[Dict],
                  filler_details: List[Dict],
                  pauses: List[Dict],
                  total_duration: float) -> Dict:
        """
        Aggregate all timing metrics into windows

        Args:
            words: List of all words
            filler_details: List of filler word details
            pauses: List of pause events
            total_duration: Total audio duration

        Returns:
            Dictionary with complete timing analysis
        """
        # Get individual analyses
        speech_rate_analysis = self.speech_rate_analyzer.analyze_file(words, total_duration, pauses)
        filler_analysis = self.filler_analyzer.analyze_file(words, filler_details, total_duration)
        pause_analysis = self.pause_analyzer.analyze_file(pauses, total_duration)

        # Combine windows
        complete_windows = self._combine_windows(
            speech_rate_analysis['windows'],
            filler_analysis['windows'],
            pause_analysis['windows']
        )

        # Calculate instability
        wpm_values = [w.speech_rate.wpm for w in complete_windows]
        timestamps = [(w.window_start + w.window_end) / 2 for w in complete_windows]

        instability_analysis = self.instability_analyzer.analyze_instability(wpm_values, timestamps)

        # Calculate fumble contributions
        for window in complete_windows:
            window.fumble_contribution = self._calculate_fumble_contribution(window)

        return {
            'overall': {
                'speech_rate': speech_rate_analysis['overall'],
                'filler_metrics': filler_analysis['overall'],
                'pause_metrics': pause_analysis['overall'],
                'instability': instability_analysis
            },
            'windows': [asdict(w) for w in complete_windows],
            'statistics': {
                'speech_rate_stats': speech_rate_analysis['statistics'],
                'filler_stats': filler_analysis['statistics'],
                'pause_stats': pause_analysis['statistics']
            }
        }

    def _combine_windows(self,
                         speech_windows: List[Dict],
                         filler_windows: List[Dict],
                         pause_windows: List[Dict]) -> List[CompleteWindowTiming]:
        """Combine different window analyses"""
        # Convert dicts back to objects
        speech_objs = [WindowSpeechRate(**w) for w in speech_windows]
        filler_objs = [WindowFillerDensity(**w) for w in filler_windows]
        pause_objs = [WindowPauseMetrics(**w) for w in pause_windows]

        # Ensure same number of windows
        n_windows = min(len(speech_objs), len(filler_objs), len(pause_objs))

        complete = []
        for i in range(n_windows):
            complete.append(CompleteWindowTiming(
                window_start=speech_objs[i].window_start,
                window_end=speech_objs[i].window_end,
                speech_rate=speech_objs[i],
                filler_density=filler_objs[i],
                pause_metrics=pause_objs[i],
                fumble_contribution=0.0
            ))

        return complete

    def _calculate_fumble_contribution(self, window: CompleteWindowTiming) -> float:
        """
        Calculate contribution to fumble score for this window

        Used in PDF Section 4 fumble spike detection
        """
        weights = self.config['event_detection']['fumble_spike']

        # Get normalized filler ratio
        filler_norm = min(window.filler_density.filler_density /
                          self.config['timing']['max_filler_ratio'], 1.0)

        contribution = (
                weights['weight_filler'] * filler_norm +
                weights['weight_pause'] * window.pause_metrics.pause_ratio
            # Pitch and rate instability added later from acoustic data
        )

        return contribution

    def get_peak_timing_windows(self, complete_windows: List[CompleteWindowTiming]) -> Dict:
        """Get windows with peak timing metrics"""
        if not complete_windows:
            return {}

        # Sort by different metrics
        by_speech_rate = sorted(complete_windows,
                                key=lambda x: x.speech_rate.wpm,
                                reverse=True)

        by_filler = sorted(complete_windows,
                           key=lambda x: x.filler_density.filler_density,
                           reverse=True)

        by_pause = sorted(complete_windows,
                          key=lambda x: x.pause_metrics.pause_ratio,
                          reverse=True)

        return {
            'fastest_speech': [{
                'start': w.window_start,
                'end': w.window_end,
                'wpm': w.speech_rate.wpm
            } for w in by_speech_rate[:3]],

            'highest_filler': [{
                'start': w.window_start,
                'end': w.window_end,
                'filler_density': w.filler_density.filler_density,
                'filler_count': w.filler_density.filler_count
            } for w in by_filler[:3]],

            'most_pauses': [{
                'start': w.window_start,
                'end': w.window_end,
                'pause_ratio': w.pause_metrics.pause_ratio,
                'pause_count': w.pause_metrics.pause_count
            } for w in by_pause[:3]]
        }