# src/events/pause_detector.py

from typing import List, Dict
from .event_detector import BaseEventDetector, EventType, EventSeverity, DetectedEvent
from ..windowing.window_features import WindowFeatures


class ExcessivePauseDetector(BaseEventDetector):
    """
    Detect excessive pause events

    PDF Section 4:
    Event if PauseRatio_k > 0.40
    """

    def __init__(self, config: Dict):
        """
        Initialize pause detector

        Args:
            config: Event detection configuration
        """
        super().__init__(config)
        self.threshold = config['event_detection']['excessive_pause']['pause_ratio_threshold']

    def detect(self, windows: List[WindowFeatures]) -> List[DetectedEvent]:
        """Detect excessive pauses in windows"""
        self.reset()

        for window in windows:
            if not window.has_speech:
                continue

            # Check for excessive pauses (PDF formula)
            if window.pause_ratio > self.threshold:
                severity = self._determine_severity(window.pause_ratio, self.threshold)

                details = {
                    'pause_ratio': window.pause_ratio,
                    'pause_count': window.pause_count,
                    'total_pause_duration': window.total_pause_duration,
                    'mean_pause_duration': window.mean_pause_duration,
                    'speaking_duration': window.speaking_duration
                }

                self._create_event(
                    event_type=EventType.EXCESSIVE_PAUSE,
                    window=window,
                    score=window.pause_ratio,
                    threshold=self.threshold,
                    severity=severity,
                    details=details
                )

        return self.events

    def detect_long_pauses(self,
                           windows: List[WindowFeatures],
                           min_pause_duration: float = 2.0) -> List[DetectedEvent]:
        """Detect individual long pauses"""
        events = []

        for window in windows:
            for pause in window.pauses:
                if pause['duration'] > min_pause_duration:
                    events.append(DetectedEvent(
                        event_type=EventType.EXCESSIVE_PAUSE,
                        time_start=pause['start'],
                        time_end=pause['end'],
                        severity=EventSeverity.MEDIUM,
                        score=pause['duration'],
                        threshold=min_pause_duration,
                        window_id=window.window_id,
                        details={
                            'pause_duration': pause['duration'],
                            'position': 'within_window',
                            'word_before': pause.get('word_before', ''),
                            'word_after': pause.get('word_after', '')
                        }
                    ))

        return events