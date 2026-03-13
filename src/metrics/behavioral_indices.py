# src/metrics/behavioral_indices.py

from typing import Dict, Optional, List
import numpy as np


class BehavioralIndicesCalculator:
    """
    Calculate derived behavioral indices from audio metrics

    PDF Section 1.3:
    - Audio Confidence
    - Audio Engagement
    - Audio Nervousness (Instability)
    """

    def __init__(self, config: Dict):
        """
        Initialize behavioral indices calculator

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config
        self.weights = config['behavioral_weights']

        # Target values from PDF
        self.pitch_expressive_target = 0.35
        self.energy_expressive_target = 0.40

    def calculate_audio_confidence(self,
                                   filler_ratio_norm: float,
                                   pitch_variance_norm: float,
                                   speech_rate_score: float,
                                   pause_ratio: float) -> float:
        """
        Calculate Audio Confidence (PDF Section 1.3)

        Formula:
        AudioConfidence = 0.40(1 - FillerRatioNorm) +
                         0.30(1 - PitchVarianceNorm) +
                         0.20(RateScore) +
                         0.10(1 - PauseRatio)
        """
        w = self.weights['audio_confidence']

        confidence = (
                w['filler_ratio'] * (1 - filler_ratio_norm) +
                w['pitch_variance'] * (1 - pitch_variance_norm) +
                w['speech_rate'] * speech_rate_score +
                w['pause_ratio'] * (1 - pause_ratio)
        )

        return max(0, min(1, confidence))

    def calculate_audio_engagement(self,
                                   pitch_variance_norm: float,
                                   energy_variation: float,
                                   speech_rate_score: float) -> float:
        """
        Calculate Audio Engagement (PDF Section 1.3)

        Formula:
        PitchExp = 1 - |PitchVarianceNorm - 0.35|
        EnergyExp = 1 - |EnergyVar - 0.40|
        AudioEngagement = 0.35(PitchExp) + 0.35(EnergyExp) + 0.30(RateScore)
        """
        w = self.weights['audio_engagement']

        # Pitch expressiveness
        pitch_exp = 1 - abs(pitch_variance_norm - self.pitch_expressive_target)

        # Energy expressiveness
        energy_exp = 1 - abs(energy_variation - self.energy_expressive_target)

        engagement = (
                w['pitch_expressiveness'] * pitch_exp +
                w['energy_expressiveness'] * energy_exp +
                w['speech_rate'] * speech_rate_score
        )

        return max(0, min(1, engagement))

    def calculate_audio_nervousness(self, audio_instability: float) -> float:
        """
        Calculate Audio Nervousness (PDF Section 1.3)

        AudioNervousness = AudioInstability
        """
        return max(0, min(1, audio_instability))

    def calculate_audio_instability(self,
                                    pitch_variance_norm: float,
                                    pitch_jitter: float,
                                    filler_ratio_norm: float,
                                    pause_ratio: float,
                                    speech_rate_instability: float) -> float:
        """
        Calculate Audio Instability (used for nervousness)

        Combines multiple instability factors
        """
        # Normalize jitter to [0, 1] (assuming max jitter ~0.3)
        jitter_norm = min(pitch_jitter / 0.3, 1.0)

        # Rate instability (assuming max instability ~20)
        rate_instability_norm = min(speech_rate_instability / 20, 1.0)

        instability = (
                0.30 * pitch_variance_norm +
                0.20 * jitter_norm +
                0.20 * filler_ratio_norm +
                0.15 * pause_ratio +
                0.15 * rate_instability_norm
        )

        return instability

    def calculate_all_indices(self,
                              acoustic_metrics: Dict,
                              timing_metrics: Dict,
                              window_data: Optional[List] = None) -> Dict:
        """
        Calculate all behavioral indices

        Args:
            acoustic_metrics: Metrics from acoustic extraction
            timing_metrics: Metrics from transcription
            window_data: Optional window-level data for instability

        Returns:
            Dictionary with all behavioral indices
        """
        # Extract needed values
        pitch_variance_norm = acoustic_metrics.get('pitch_variance_normalized', 0)
        pitch_jitter = acoustic_metrics.get('pitch_jitter', 0)
        energy_variation = acoustic_metrics.get('energy_variation', 0)

        filler_ratio_norm = timing_metrics.get('filler_ratio_normalized', 0)
        pause_ratio = timing_metrics.get('pause_ratio', 0)
        speech_rate_score = timing_metrics.get('speech_rate_score', 0)

        # Calculate speech rate instability from windows if available
        if window_data and len(window_data) > 1:
            wpm_values = [w.speech_rate_wpm for w in window_data if w.speech_rate_wpm > 0]
            speech_rate_instability = np.std(wpm_values) if wpm_values else 0
        else:
            speech_rate_instability = timing_metrics.get('speech_rate_instability', 0)

        # Calculate indices
        audio_instability = self.calculate_audio_instability(
            pitch_variance_norm=pitch_variance_norm,
            pitch_jitter=pitch_jitter,
            filler_ratio_norm=filler_ratio_norm,
            pause_ratio=pause_ratio,
            speech_rate_instability=speech_rate_instability
        )

        audio_confidence = self.calculate_audio_confidence(
            filler_ratio_norm=filler_ratio_norm,
            pitch_variance_norm=pitch_variance_norm,
            speech_rate_score=speech_rate_score,
            pause_ratio=pause_ratio
        )

        audio_engagement = self.calculate_audio_engagement(
            pitch_variance_norm=pitch_variance_norm,
            energy_variation=energy_variation,
            speech_rate_score=speech_rate_score
        )

        audio_nervousness = self.calculate_audio_nervousness(audio_instability)

        return {
            'audio_confidence': audio_confidence,
            'audio_engagement': audio_engagement,
            'audio_nervousness': audio_nervousness,
            'audio_instability': audio_instability,
            'component_scores': {
                'pitch_contribution': pitch_variance_norm,
                'jitter_contribution': min(pitch_jitter / 0.3, 1.0),
                'filler_contribution': filler_ratio_norm,
                'pause_contribution': pause_ratio
            }
        }