# src/preprocessing/normalizer.py

import numpy as np


class AmplitudeNormalizer:
    def __init__(self, target_level=-20.0):  # dBFS
        """
        Normalize audio amplitude

        Args:
            target_level: Target loudness level in dBFS (default -20dB)
        """
        self.target_level = target_level
        self.target_amplitude = 10 ** (target_level / 20) * 32768

    def normalize_peak(self, audio_data):
        """
        Normalize based on peak amplitude
        """
        peak = np.max(np.abs(audio_data))

        if peak == 0:
            print("⚠️ Audio is silent, skipping normalization")
            return audio_data

        # Calculate gain to reach target
        gain = self.target_amplitude / peak

        # Apply gain
        normalized = audio_data * gain

        # Clip to prevent overflow
        normalized = np.clip(normalized, -32768, 32767).astype(np.int16)

        print(f"✅ Amplitude normalized: peak from {peak:.0f} to {self.target_amplitude:.0f}")
        print(f"   Gain applied: {gain:.2f}")

        return normalized

    def normalize_rms(self, audio_data):
        """
        Normalize based on RMS (perceived loudness)
        """
        # Convert to float for RMS calculation
        audio_float = audio_data.astype(np.float32)

        # Calculate RMS
        rms = np.sqrt(np.mean(audio_float ** 2))

        if rms == 0:
            return audio_data

        # Target RMS value (approximately -20dBFS)
        target_rms = 0.1 * 32768  # -20dBFS ~= 0.1 * max

        # Calculate gain
        gain = target_rms / rms

        # Apply gain
        normalized = audio_float * gain

        # Clip and convert back
        normalized = np.clip(normalized, -32768, 32767).astype(np.int16)

        print(f"✅ RMS normalized: from {rms:.0f} to {target_rms:.0f}")

        return normalized

    def normalize_with_headroom(self, audio_data, headroom_db=1.0):
        """
        Normalize with headroom to avoid clipping
        """
        # Convert headroom dB to linear
        headroom_linear = 10 ** (headroom_db / 20)

        peak = np.max(np.abs(audio_data))
        if peak == 0:
            return audio_data

        # Leave headroom
        max_allowed = 32767 * (1 - 1 / headroom_linear)
        gain = max_allowed / peak

        normalized = audio_data * gain
        normalized = normalized.astype(np.int16)

        return normalized