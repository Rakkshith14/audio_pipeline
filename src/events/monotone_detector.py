# src/events/monotone_detector.py

from typing import List, Dict
from .event_detector import BaseEventDetector, EventType, EventSeverity, DetectedEvent
from ..windowing.window_features import WindowFeatures
import numpy as np   # added


class MonotoneDetector(BaseEventDetector):
    """
    Detect monotone delivery segments

    PDF Section 4:
    Event if PitchVarianceNormalized_k < 0.10
    """

    def __init__(self, config: Dict):
        """
        Initialize monotone detector

        Args:
            config: Event detection configuration
        """
        super().__init__(config)
        self.threshold = config['event_detection']['monotone_spike']['threshold']

    def detect(self, windows: List[WindowFeatures]) -> List[DetectedEvent]:
        """Detect monotone segments in windows"""
        self.reset()

        for window in windows:
            if not window.has_speech:
                continue

            # Check if monotone (PDF formula)
            if window.pitch_variance_norm < self.threshold:
                severity = self._determine_severity(
                    self.threshold - window.pitch_variance_norm,
                    self.threshold
                )

                details = {
                    'pitch_variance': window.pitch_variance_norm,
                    'mean_pitch': window.mean_pitch,
                    'std_pitch': window.std_pitch,
                    'voiced_ratio': window.voiced_ratio
                }

                self._create_event(
                    event_type=EventType.MONOTONE_SEGMENT,
                    window=window,
                    score=window.pitch_variance_norm,
                    threshold=self.threshold,
                    severity=severity,
                    details=details
                )

        return self.events

    def detect_sustained_monotone(self,
                                  windows: List[WindowFeatures],
                                  min_consecutive: int = 3) -> List[DetectedEvent]:
        """Detect sustained monotone segments across multiple windows"""
        events = []
        consecutive = 0
        start_window = None

        for window in windows:
            if window.pitch_variance_norm < self.threshold:
                consecutive += 1
                if consecutive == 1:
                    start_window = window
            else:
                if consecutive >= min_consecutive:
                    # Create merged event
                    end_window = windows[windows.index(window) - 1]
                    events.append(self._create_merged_event(
                        start_window, end_window, consecutive
                    ))
                consecutive = 0

        # Check at the end
        if consecutive >= min_consecutive:
            end_window = windows[-1]
            events.append(self._create_merged_event(
                start_window, end_window, consecutive
            ))

        return events

    def _create_merged_event(self,
                             start: WindowFeatures,
                             end: WindowFeatures,
                             count: int) -> DetectedEvent:
        """Create event for sustained monotone segment"""
        return DetectedEvent(
            event_type=EventType.MONOTONE_SEGMENT,
            time_start=start.start_time,
            time_end=end.end_time,
            severity=EventSeverity.MEDIUM,
            score=np.mean([start.pitch_variance_norm, end.pitch_variance_norm]),
            threshold=self.threshold,
            window_id=start.window_id,
            details={
                'duration': end.end_time - start.start_time,
                'consecutive_windows': count,
                'avg_pitch_variance': np.mean([start.pitch_variance_norm, end.pitch_variance_norm])
            }
        )