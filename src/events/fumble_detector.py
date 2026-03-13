# src/events/fumble_detector.py

from typing import List, Dict, Optional
import numpy as np
from .event_detector import BaseEventDetector, EventType, EventSeverity, DetectedEvent
from ..windowing.window_features import WindowFeatures


class FumbleSpikeDetector(BaseEventDetector):
    """
    Detect high fumble spikes

    PDF Section 4:
    FumbleScore_k = 0.35(FillerRatio_k) + 0.25(PauseRatio_k) +
                    0.20(PitchVarNorm_k) + 0.20(RateInstability_k)

    Event if FumbleScore_k > 0.60
    """

    def __init__(self, config: Dict):
        """
        Initialize fumble spike detector

        Args:
            config: Event detection configuration
        """
        super().__init__(config)
        self.threshold = config['event_detection']['fumble_spike']['threshold']
        self.weights = config['event_detection']['fumble_spike']

    def detect(self, windows: List[WindowFeatures]) -> List[DetectedEvent]:
        """Detect fumble spikes in windows"""
        self.reset()

        # Calculate rate instability for each window
        rate_instabilities = self._calculate_rate_instabilities(windows)

        for i, window in enumerate(windows):
            if not window.has_speech:
                continue

            # Get rate instability for this window
            rate_instability = rate_instabilities[i] if i < len(rate_instabilities) else 0

            # Calculate fumble score (PDF formula)
            fumble_score = (
                    self.weights['weight_filler'] * window.filler_density_norm +
                    self.weights['weight_pause'] * window.pause_ratio +
                    self.weights['weight_pitch_var'] * window.pitch_variance_norm +
                    self.weights['weight_rate_instability'] * min(rate_instability, 1.0)
            )

            # Check threshold
            if fumble_score > self.threshold:
                severity = self._determine_severity(fumble_score, self.threshold)

                details = {
                    'filler_contribution': self.weights['weight_filler'] * window.filler_density_norm,
                    'pause_contribution': self.weights['weight_pause'] * window.pause_ratio,
                    'pitch_contribution': self.weights['weight_pitch_var'] * window.pitch_variance_norm,
                    'rate_contribution': self.weights['weight_rate_instability'] * min(rate_instability, 1.0),
                    'filler_density': window.filler_density,
                    'pause_ratio': window.pause_ratio,
                    'pitch_variance': window.pitch_variance_norm
                }

                self._create_event(
                    event_type=EventType.HIGH_FUMBLE_SPIKE,
                    window=window,
                    score=fumble_score,
                    threshold=self.threshold,
                    severity=severity,
                    details=details
                )

        return self.events

    def _calculate_rate_instabilities(self, windows: List[WindowFeatures]) -> List[float]:
        """Calculate speech rate instability for each window"""
        if len(windows) < 3:
            return [0] * len(windows)

        instabilities = []
        window_size = 3  # Use 3-window sliding window

        for i in range(len(windows)):
            start = max(0, i - window_size // 2)
            end = min(len(windows), i + window_size // 2 + 1)

            rates = [w.speech_rate_wpm for w in windows[start:end] if w.speech_rate_wpm > 0]

            if len(rates) >= 2:
                instability = np.std(rates) / 20  # Normalize to [0,1] approx
                instabilities.append(min(instability, 1.0))
            else:
                instabilities.append(0)

        return instabilities

    def detect_adaptive(self,
                        windows: List[WindowFeatures],
                        baseline_mean: float,
                        baseline_std: float) -> List[DetectedEvent]:
        """Adaptive detection based on speaker baseline"""
        events = []

        for window in windows:
            if not window.has_speech:
                continue

            # Calculate deviation from baseline
            delta = window.fumble_score - baseline_mean

            if delta > 2 * baseline_std:
                events.append(self._create_event(
                    event_type=EventType.ADAPTIVE_SPIKE,
                    window=window,
                    score=window.fumble_score,
                    threshold=baseline_mean + 2 * baseline_std,
                    severity=EventSeverity.HIGH,
                    details={
                        'delta': delta,
                        'baseline_mean': baseline_mean,
                        'baseline_std': baseline_std,
                        'z_score': delta / baseline_std if baseline_std > 0 else 0
                    }
                ))

        return events