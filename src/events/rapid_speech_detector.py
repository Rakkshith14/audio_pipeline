# src/events/rapid_speech_detector.py

from typing import List, Dict
from .event_detector import BaseEventDetector, EventType, EventSeverity, DetectedEvent
from ..windowing.window_features import WindowFeatures


class RapidSpeechDetector(BaseEventDetector):
    """
    Detect rapid speech segments

    PDF Section 4:
    Event if SpeechRate_k > 180 WPM
    """

    def __init__(self, config: Dict):
        """
        Initialize rapid speech detector

        Args:
            config: Event detection configuration
        """
        super().__init__(config)
        self.threshold = config['event_detection']['rapid_speech']['wpm_threshold']

    def detect(self, windows: List[WindowFeatures]) -> List[DetectedEvent]:
        """Detect rapid speech in windows"""
        self.reset()

        for window in windows:
            if not window.has_speech or window.word_count < 3:
                continue

            # Check for rapid speech (PDF formula)
            if window.speech_rate_wpm > self.threshold:
                severity = self._determine_severity(window.speech_rate_wpm, self.threshold)

                details = {
                    'wpm': window.speech_rate_wpm,
                    'word_count': window.word_count,
                    'duration': window.duration,
                    'speaking_duration': window.speaking_duration,
                    'words_per_second': window.word_count / window.speaking_duration if window.speaking_duration > 0 else 0
                }

                self._create_event(
                    event_type=EventType.RAPID_SPEECH,
                    window=window,
                    score=window.speech_rate_wpm,
                    threshold=self.threshold,
                    severity=severity,
                    details=details
                )

        return self.events

    def detect_acceleration(self,
                            windows: List[WindowFeatures],
                            acceleration_threshold: float = 20) -> List[DetectedEvent]:
        """Detect rapid acceleration in speech rate"""
        events = []

        for i in range(1, len(windows)):
            if not windows[i].has_speech or not windows[i - 1].has_speech:
                continue

            acceleration = windows[i].speech_rate_wpm - windows[i - 1].speech_rate_wpm

            if acceleration > acceleration_threshold:
                events.append(DetectedEvent(
                    event_type=EventType.RAPID_SPEECH,
                    time_start=windows[i - 1].start_time,
                    time_end=windows[i].end_time,
                    severity=EventSeverity.MEDIUM,
                    score=windows[i].speech_rate_wpm,
                    threshold=acceleration_threshold,
                    window_id=windows[i].window_id,
                    details={
                        'acceleration': acceleration,
                        'previous_wpm': windows[i - 1].speech_rate_wpm,
                        'current_wpm': windows[i].speech_rate_wpm
                    }
                ))

        return events