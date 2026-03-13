# src/events/instability_detector.py

from typing import List, Dict
from .event_detector import BaseEventDetector, EventType, EventSeverity, DetectedEvent
from ..windowing.window_features import WindowFeatures


class VocalInstabilityDetector(BaseEventDetector):
    """
    Detect vocal instability spikes

    PDF Section 4:
    Event if PitchVarianceNormalized_k > 0.70 OR JitterNormalized_k > 0.65
    """

    def __init__(self, config: Dict):
        """
        Initialize vocal instability detector

        Args:
            config: Event detection configuration
        """
        super().__init__(config)
        self.pitch_threshold = config['event_detection']['vocal_instability']['pitch_threshold']
        self.jitter_threshold = config['event_detection']['vocal_instability']['jitter_threshold']

    def detect(self, windows: List[WindowFeatures]) -> List[DetectedEvent]:
        """Detect vocal instability in windows"""
        self.reset()

        for window in windows:
            if not window.has_speech:
                continue

            reasons = []

            # Check pitch variance (PDF formula)
            if window.pitch_variance_norm > self.pitch_threshold:
                reasons.append('high_pitch_variance')

            # Check jitter (PDF formula)
            if window.pitch_jitter > self.jitter_threshold:
                reasons.append('high_jitter')

            if reasons:
                # Calculate combined score
                score = max(
                    window.pitch_variance_norm / self.pitch_threshold,
                    window.pitch_jitter / self.jitter_threshold
                )

                severity = self._determine_severity(score, 1.0)

                details = {
                    'pitch_variance': window.pitch_variance_norm,
                    'pitch_jitter': window.pitch_jitter,
                    'thresholds': {
                        'pitch': self.pitch_threshold,
                        'jitter': self.jitter_threshold
                    },
                    'reasons': reasons,
                    'voiced_ratio': window.voiced_ratio,
                    'mean_pitch': window.mean_pitch
                }

                self._create_event(
                    event_type=EventType.VOCAL_INSTABILITY,
                    window=window,
                    score=score,
                    threshold=1.0,
                    severity=severity,
                    details=details
                )

        return self.events

    def detect_tremor(self,
                      windows: List[WindowFeatures],
                      min_fluctuation: float = 0.3) -> List[DetectedEvent]:
        """Detect vocal tremor (rapid pitch fluctuations)"""
        events = []

        for window in windows:
            if not window.has_speech or len(window.pitch_values) < 10:
                continue

            # Calculate fluctuation rate
            pitch_array = np.array([p for p in window.pitch_values if p > 0])
            if len(pitch_array) < 5:
                continue

            # Detect rapid changes
            changes = np.abs(np.diff(pitch_array))
            fluctuation_rate = np.mean(changes) / np.mean(pitch_array) if np.mean(pitch_array) > 0 else 0

            if fluctuation_rate > min_fluctuation:
                events.append(DetectedEvent(
                    event_type=EventType.VOCAL_INSTABILITY,
                    time_start=window.start_time,
                    time_end=window.end_time,
                    severity=EventSeverity.MEDIUM,
                    score=fluctuation_rate,
                    threshold=min_fluctuation,
                    window_id=window.window_id,
                    details={
                        'fluctuation_rate': fluctuation_rate,
                        'mean_pitch': np.mean(pitch_array),
                        'pitch_std': np.std(pitch_array)
                    }
                ))

        return events