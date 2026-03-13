# src/preprocessing/resampler.py

import numpy as np
from scipy import signal
import librosa


class AudioResampler:
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr

    def resample(self, audio_data, original_sr):
        """
        Resample audio to target sample rate

        Args:
            audio_data: numpy array of audio samples
            original_sr: original sample rate

        Returns:
            resampled_audio: numpy array at target_sr
        """
        if original_sr == self.target_sr:
            print(f"✅ Audio already at {self.target_sr}Hz")
            return audio_data

        # Method 1: Using librosa (good quality, handles int16)
        try:
            # Convert to float for librosa
            audio_float = audio_data.astype(np.float32) / 32768.0
            resampled = librosa.resample(
                audio_float,
                orig_sr=original_sr,
                target_sr=self.target_sr,
                res_type='kaiser_best'
            )
            # Convert back to int16
            resampled = (resampled * 32767).astype(np.int16)

        except Exception as e:
            print(f"Librosa resampling failed: {e}, using scipy")

            # Method 2: Using scipy.signal
            duration = len(audio_data) / original_sr
            num_samples = int(duration * self.target_sr)

            resampled = signal.resample(
                audio_data.astype(np.float32),
                num_samples
            ).astype(np.int16)

        print(f"✅ Resampled from {original_sr}Hz to {self.target_sr}Hz")
        print(f"   Original samples: {len(audio_data)} → {len(resampled)}")

        return resampled

    def resample_poly(self, audio_data, original_sr):
        """Polyphase resampling - faster but slightly lower quality"""
        if original_sr == self.target_sr:
            return audio_data

        # Calculate resampling ratio
        resample_ratio = self.target_sr / original_sr

        # Use scipy.signal.resample_poly
        resampled = signal.resample_poly(
            audio_data.astype(np.float32),
            up=int(resample_ratio * 1000),
            down=1000
        ).astype(np.int16)

        return resampled