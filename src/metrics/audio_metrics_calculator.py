# src/metrics/audio_metrics_calculator.py

from typing import List, Dict, Optional
import numpy as np


class AudioMetricsCalculator:
    """
    Calculate audio metrics following PDF specifications

    Implements all formulas from PDF Section 1:
    - Pitch Variance and Normalization
    - Pitch Jitter
    - Energy Variation
    - Speech Rate and Score
    - Filler Ratio
    - Pause Ratio
    - Derived Behavioral Indices
    """

    def __init__(self):
        # PDF-defined thresholds
        self.optimal_wpm = 145
        self.pitch_variance_min = 0.05
        self.pitch_variance_max = 0.50
        self.filler_threshold = 0.20
        self.pause_threshold = 0.3  # seconds

    def calculate_pitch_variance(self, f0_values: List[float]) -> Dict:
        """
        Calculate Pitch Variance = σ(F0) / μ(F0) (PDF Section 1.1)

        Args:
            f0_values: List of pitch values in Hz

        Returns:
            Dict with raw and normalized pitch variance
        """
        if not f0_values:
            return {'raw': 0, 'normalized': 0}

        # Remove zeros (unvoiced)
        f0_voiced = [f for f in f0_values if f > 0]

        if len(f0_voiced) < 2:
            return {'raw': 0, 'normalized': 0}

        # Pitch Variance = σ(F0) / μ(F0) (PDF formula)
        mean_f0 = np.mean(f0_voiced)
        std_f0 = np.std(f0_voiced)
        pitch_variance = std_f0 / mean_f0 if mean_f0 > 0 else 0

        # Normalization: (PV - 0.05) / (0.50 - 0.05) (PDF formula)
        # Clamped to [0, 1]
        normalized = (pitch_variance - self.pitch_variance_min) / (self.pitch_variance_max - self.pitch_variance_min)
        normalized = max(0, min(1, normalized))

        return {
            'raw': pitch_variance,
            'normalized': normalized,
            'mean_f0': mean_f0,
            'std_f0': std_f0
        }

    def calculate_pitch_jitter(self, f0_values: List[float]) -> float:
        """
        Calculate Pitch Jitter = (1/(n-1)) Σ |f_i+1 - f_i| (PDF Section 1.1)

        Args:
            f0_values: List of pitch values in Hz

        Returns:
            Jitter value
        """
        if len(f0_values) < 2:
            return 0

        # Remove zeros
        f0_voiced = [f for f in f0_values if f > 0]

        if len(f0_voiced) < 2:
            return 0

        # Calculate consecutive differences
        differences = [abs(f0_voiced[i + 1] - f0_voiced[i]) for i in range(len(f0_voiced) - 1)]

        # Jitter = (1/(n-1)) Σ |f_i+1 - f_i| (PDF formula)
        jitter = np.mean(differences) / np.mean(f0_voiced) if np.mean(f0_voiced) > 0 else 0

        return jitter

    def calculate_energy_variation(self, energy_values: List[float]) -> float:
        """
        Calculate Energy Variation = σ(E) / μ(E) (PDF Section 1.1)

        Args:
            energy_values: List of RMS energy values

        Returns:
            Energy variation
        """
        if len(energy_values) < 2:
            return 0

        mean_energy = np.mean(energy_values)
        if mean_energy == 0:
            return 0

        # Energy Variation = σ(E) / μ(E) (PDF formula)
        energy_variation = np.std(energy_values) / mean_energy

        return energy_variation

    def calculate_speech_rate_score(self, wpm: float) -> float:
        """
        Calculate Speech Rate Score = 1 - (|WPM - 145|) / 145 (PDF Section 1.2)

        Args:
            wpm: Words per minute

        Returns:
            Speech rate score [0, 1]
        """
        # RateScore = 1 - (|WPM - 145|) / 145 (PDF formula)
        score = 1 - abs(wpm - self.optimal_wpm) / self.optimal_wpm

        # Clamp to [0, 1]
        return max(0, min(1, score))

    def calculate_filler_ratio_normalized(self, filler_ratio: float) -> float:
        """
        Normalize filler ratio: min(FillerRatio / 0.20, 1) (PDF Section 1.2)

        Args:
            filler_ratio: Raw filler ratio

        Returns:
            Normalized filler ratio [0, 1]
        """
        # FillerRatioNormalized = min(FillerRatio / 0.20, 1) (PDF formula)
        return min(filler_ratio / self.filler_threshold, 1)

    def calculate_audio_confidence(self, filler_ratio_norm: float,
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
        confidence = (
                0.40 * (1 - filler_ratio_norm) +
                0.30 * (1 - pitch_variance_norm) +
                0.20 * speech_rate_score +
                0.10 * (1 - pause_ratio)
        )

        return max(0, min(1, confidence))

    def calculate_audio_engagement(self, pitch_variance_norm: float,
                                   energy_variation: float,
                                   speech_rate_score: float) -> float:
        """
        Calculate Audio Engagement (PDF Section 1.3)

        Formula:
        PitchExp = 1 - |PitchVarianceNorm - 0.35|
        EnergyExp = 1 - |EnergyVar - 0.40|
        AudioEngagement = 0.35(PitchExp) + 0.35(EnergyExp) + 0.30(RateScore)
        """
        # Pitch Expressiveness
        pitch_exp = 1 - abs(pitch_variance_norm - 0.35)

        # Energy Expressiveness
        energy_exp = 1 - abs(energy_variation - 0.40)

        # Audio Engagement
        engagement = (
                0.35 * pitch_exp +
                0.35 * energy_exp +
                0.30 * speech_rate_score
        )

        return max(0, min(1, engagement))

    def calculate_audio_nervousness(self, audio_instability: float) -> float:
        """
        Calculate Audio Nervousness (PDF Section 1.3)
        AudioNervousness = AudioInstability
        """
        return audio_instability

    def calculate_fumble_score(self, filler_ratio: float, pause_ratio: float,
                               pitch_variance_norm: float,
                               speech_rate_instability: float) -> float:
        """
        Calculate Fumble Score for event detection (PDF Section 4)

        Formula:
        FumbleScore = 0.35(FillerRatio) + 0.25(PauseRatio) +
                      0.20(PitchVarNorm) + 0.20(RateInstability)
        """
        fumble_score = (
                0.35 * filler_ratio +
                0.25 * pause_ratio +
                0.20 * pitch_variance_norm +
                0.20 * speech_rate_instability
        )

        return fumble_score