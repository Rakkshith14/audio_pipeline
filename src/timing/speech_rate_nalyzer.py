# src/timing/speech_rate_analyzer.py

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict


@dataclass
class WindowSpeechRate:
    """Speech rate metrics for a single window"""
    window_start: float
    window_end: float
    word_count: int
    duration: float
    wpm: float
    speaking_duration: float
    pause_duration: float
    words_per_second: float
    is_valid: bool = True


class SpeechRateAnalyzer:
    """
    Analyze speech rate in sliding windows

    PDF Section 1.2 & 4:
    - Speech Rate (WPM) = TotalWords / SpeakingDuration
    - Speech Rate Instability = σ(WPM_window)
    - Window-level WPM for event detection
    """

    def __init__(self, config: Dict):
        """
        Initialize speech rate analyzer

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config
        self.window_size = config['audio']['window_size_seconds']
        self.overlap = config['audio']['window_overlap']
        self.hop_size = self.window_size * (1 - self.overlap)
        self.optimal_wpm = config['timing']['optimal_wpm']
        self.pause_threshold = config['timing']['pause_threshold']

    def analyze_file(self,
                     words: List[Dict],
                     total_duration: float,
                     pauses: Optional[List[Dict]] = None) -> Dict:
        """
        Analyze speech rate for entire file with windows

        Args:
            words: List of word objects with timestamps
            total_duration: Total audio duration
            pauses: Optional list of pause events

        Returns:
            Dictionary with speech rate analysis
        """
        # Create windows
        windows = self._create_windows(total_duration)

        # Analyze each window
        window_rates = []
        for window in windows:
            window_rate = self.analyze_window(words, window, pauses)
            if window_rate.is_valid:
                window_rates.append(window_rate)

        # Calculate overall statistics
        if window_rates:
            wpm_values = [w.wpm for w in window_rates]
            speaking_durations = [w.speaking_duration for w in window_rates]

            overall_stats = {
                'mean_wpm': np.mean(wpm_values),
                'std_wpm': np.std(wpm_values),
                'min_wpm': np.min(wpm_values),
                'max_wpm': np.max(wpm_values),
                'median_wpm': np.median(wpm_values),
                'instability': np.std(wpm_values),  # PDF Section 1.2
                'num_windows': len(window_rates)
            }
        else:
            overall_stats = {
                'mean_wpm': 0,
                'std_wpm': 0,
                'min_wpm': 0,
                'max_wpm': 0,
                'median_wpm': 0,
                'instability': 0,
                'num_windows': 0
            }

        # Calculate speech rate score for overall
        if overall_stats['mean_wpm'] > 0:
            rate_score = 1 - abs(overall_stats['mean_wpm'] - self.optimal_wpm) / self.optimal_wpm
            rate_score = max(0, min(1, rate_score))
        else:
            rate_score = 0

        return {
            'overall': {
                'wpm': overall_stats['mean_wpm'],
                'speech_rate_score': rate_score,
                'instability': overall_stats['instability'],
                'total_words': len(words)
            },
            'windows': [asdict(w) for w in window_rates],
            'statistics': overall_stats
        }

    def analyze_window(self,
                       words: List[Dict],
                       window: Dict,
                       pauses: Optional[List[Dict]] = None) -> WindowSpeechRate:
        """
        Analyze speech rate for a single window

        Args:
            words: List of all words
            window: Window definition with start/end
            pauses: Optional list of pauses

        Returns:
            WindowSpeechRate object
        """
        # Find words in this window
        window_words = [
            w for w in words
            if w['start'] >= window['start'] and w['end'] <= window['end']
        ]

        word_count = len(window_words)

        if word_count == 0:
            return WindowSpeechRate(
                window_start=window['start'],
                window_end=window['end'],
                word_count=0,
                duration=window['duration'],
                wpm=0,
                speaking_duration=0,
                pause_duration=window['duration'],
                words_per_second=0,
                is_valid=False
            )

        # Calculate speaking duration (excluding pauses)
        if pauses:
            # Use provided pauses
            window_pauses = [
                p for p in pauses
                if p['start'] >= window['start'] and p['end'] <= window['end']
            ]
            pause_duration = sum(p['duration'] for p in window_pauses)
        else:
            # Estimate from word gaps
            pause_duration = self._estimate_pause_duration(window_words)

        speaking_duration = window['duration'] - pause_duration

        # Calculate WPM
        if speaking_duration > 0:
            wpm = (word_count / speaking_duration) * 60
            words_per_second = word_count / speaking_duration
        else:
            wpm = 0
            words_per_second = 0

        return WindowSpeechRate(
            window_start=window['start'],
            window_end=window['end'],
            word_count=word_count,
            duration=window['duration'],
            wpm=wpm,
            speaking_duration=speaking_duration,
            pause_duration=pause_duration,
            words_per_second=words_per_second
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

    def _estimate_pause_duration(self, words: List[Dict]) -> float:
        """Estimate pause duration from word gaps"""
        if len(words) < 2:
            return 0

        total_pause = 0
        for i in range(len(words) - 1):
            gap = words[i + 1]['start'] - words[i]['end']
            if gap > self.pause_threshold:
                total_pause += gap

        return total_pause

    def detect_rapid_speech_windows(self, window_rates: List[WindowSpeechRate],
                                    threshold: Optional[float] = None) -> List[Dict]:
        """
        Detect windows with rapid speech

        Args:
            window_rates: List of window speech rates
            threshold: WPM threshold (default from config)

        Returns:
            List of windows with rapid speech
        """
        if threshold is None:
            threshold = self.config['event_detection']['rapid_speech']['wpm_threshold']

        rapid_windows = []
        for window in window_rates:
            if window.wpm > threshold:
                rapid_windows.append({
                    'start': window.window_start,
                    'end': window.window_end,
                    'wpm': window.wpm,
                    'word_count': window.word_count,
                    'threshold': threshold
                })

        return rapid_windows

    def detect_slow_speech_windows(self, window_rates: List[WindowSpeechRate],
                                   threshold: Optional[float] = None) -> List[Dict]:
        """
        Detect windows with slow speech
        """
        if threshold is None:
            threshold = 100  # Below 100 WPM is slow

        slow_windows = []
        for window in window_rates:
            if 0 < window.wpm < threshold:
                slow_windows.append({
                    'start': window.window_start,
                    'end': window.window_end,
                    'wpm': window.wpm,
                    'word_count': window.word_count
                })

        return slow_windows

    def get_wpm_timeline(self, window_rates: List[WindowSpeechRate]) -> Dict:
        """Get WPM timeline for visualization"""
        return {
            'timestamps': [(w.window_start + w.window_end) / 2 for w in window_rates],
            'wpm_values': [w.wpm for w in window_rates],
            'word_counts': [w.word_count for w in window_rates],
            'windows': [(w.window_start, w.window_end) for w in window_rates]
        }