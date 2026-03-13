# src/events/adaptive_detector.py

from typing import List, Dict, Optional
import numpy as np
from collections import deque
from .event_detector import BaseEventDetector, EventType, EventSeverity, DetectedEvent
from ..windowing.window_features import WindowFeatures


class AdaptiveSpikeDetector(BaseEventDetector):
    """
    Adaptive spike detection based on speaker baseline

    PDF Section 4:
    Delta_k = FumbleScore_k - mean(FumbleScore_session)
    Event if Delta_k > 2σ
    """

    def __init__(self, config: Dict, adaptation_window: int = 10):
        """
        Initialize adaptive detector

        Args:
            config: Event detection configuration
            adaptation_window: Number of windows for baseline
        """
        super().__init__(config)
        self.adaptation_window = adaptation_window
        self.baseline = deque(maxlen=adaptation_window)

    def detect(self, windows: List[WindowFeatures]) -> List[DetectedEvent]:
        """Detect adaptive spikes in windows"""
        self.reset()

        if len(windows) < self.adaptation_window:
            return []

        # Calculate baseline from first N windows
        baseline_scores = [w.fumble_score for w in windows[:self.adaptation_window] if w.has_speech]
        if len(baseline_scores) < 3:
            return []

        mean_baseline = np.mean(baseline_scores)
        std_baseline = np.std(baseline_scores)

        # Detect spikes in remaining windows
        for window in windows[self.adaptation_window:]:
            if not window.has_speech:
                continue

            delta = window.fumble_score - mean_baseline

            if delta > 2 * std_baseline:
                severity = self._determine_severity(delta / std_baseline, 2.0)

                details = {
                    'fumble_score': window.fumble_score,
                    'baseline_mean': mean_baseline,
                    'baseline_std': std_baseline,
                    'delta': delta,
                    'z_score': delta / std_baseline if std_baseline > 0 else 0,
                    'percent_increase': (delta / mean_baseline * 100) if mean_baseline > 0 else 0
                }

                self._create_event(
                    event_type=EventType.ADAPTIVE_SPIKE,
                    window=window,
                    score=window.fumble_score,
                    threshold=mean_baseline + 2 * std_baseline,
                    severity=severity,
                    details=details
                )

        return self.events

    def update_baseline(self, window: WindowFeatures):
        """Update baseline with new window"""
        if window.has_speech:
            self.baseline.append(window.fumble_score)

    def get_current_baseline(self) -> Dict:
        """Get current baseline statistics"""
        if len(self.baseline) < 2:
            return {'mean': 0, 'std': 0, 'n': len(self.baseline)}

        return {
            'mean': float(np.mean(self.baseline)),
            'std': float(np.std(self.baseline)),
            'min': float(np.min(self.baseline)),
            'max': float(np.max(self.baseline)),
            'n': len(self.baseline)
        }

    def detect_relative_spike(self,
                              windows: List[WindowFeatures],
                              multiplier: float = 1.5) -> List[DetectedEvent]:
        """Detect spikes relative to recent history"""
        events = []

        for i in range(1, len(windows)):
            if not windows[i].has_speech:
                continue

            # Look at previous windows
            start = max(0, i - 5)
            recent_scores = [w.fumble_score for w in windows[start:i] if w.has_speech]

            if len(recent_scores) < 2:
                continue

            recent_mean = np.mean(recent_scores)

            if windows[i].fumble_score > recent_mean * multiplier:
                events.append(DetectedEvent(
                    event_type=EventType.ADAPTIVE_SPIKE,
                    time_start=windows[i].start_time,
                    time_end=windows[i].end_time,
                    severity=EventSeverity.MEDIUM,
                    score=windows[i].fumble_score,
                    threshold=recent_mean * multiplier,
                    window_id=windows[i].window_id,
                    details={
                        'current_score': windows[i].fumble_score,
                        'recent_mean': recent_mean,
                        'multiplier': multiplier,
                        'increase_percent': (windows[i].fumble_score / recent_mean - 1) * 100
                    }
                ))

        return events