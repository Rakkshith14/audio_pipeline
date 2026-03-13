# src/preprocessing/preprocess.py

import numpy as np
from .converter import convert_to_mono
from .resampler import AudioResampler
from .normalizer import AmplitudeNormalizer


class AudioPreprocessor:
    def __init__(self, target_sr=16000, normalize_method='peak'):
        """
        Main audio preprocessing pipeline

        Args:
            target_sr: Target sample rate (16kHz for Whisper)
            normalize_method: 'peak', 'rms', or 'headroom'
        """
        self.target_sr = target_sr
        self.normalize_method = normalize_method

        # Initialize components
        self.resampler = AudioResampler(target_sr)
        self.normalizer = AmplitudeNormalizer()

    def preprocess(self, audio_data, original_sr, original_channels=1):
        """
        Complete preprocessing pipeline:
        1. Convert to mono
        2. Resample to 16kHz
        3. Normalize amplitude

        Returns:
            clean_audio: Preprocessed audio signal x_t
            metadata: Processing metadata
        """
        metadata = {
            'original_sr': original_sr,
            'original_channels': original_channels,
            'original_length': len(audio_data) if audio_data is not None else 0,
            'original_duration': len(audio_data) / original_sr if audio_data is not None else 0
        }

        # Step 1: Convert to mono
        print("🎛️ Step 1: Converting to mono...")
        mono_audio = convert_to_mono(audio_data, original_channels)

        # Step 2: Resample to 16kHz
        print("🎛️ Step 2: Resampling...")
        resampled_audio = self.resampler.resample(mono_audio, original_sr)

        # Step 3: Normalize amplitude
        print("🎛️ Step 3: Normalizing amplitude...")
        if self.normalize_method == 'peak':
            clean_audio = self.normalizer.normalize_peak(resampled_audio)
        elif self.normalize_method == 'rms':
            clean_audio = self.normalizer.normalize_rms(resampled_audio)
        else:
            clean_audio = self.normalizer.normalize_with_headroom(resampled_audio)

        # Update metadata
        metadata.update({
            'processed_sr': self.target_sr,
            'processed_length': len(clean_audio),
            'processed_duration': len(clean_audio) / self.target_sr,
            'processing_method': self.normalize_method
        })

        print("✅ Preprocessing complete!")
        print(f"   Duration: {metadata['processed_duration']:.2f} seconds")
        print(f"   Samples: {metadata['processed_length']}")

        return clean_audio, metadata

    def preprocess_streaming(self, audio_chunk, original_sr, original_channels=1):
        """
        Preprocess a streaming chunk (for real-time use)
        """
        # Mono conversion
        mono_chunk = convert_to_mono(audio_chunk, original_channels)

        # Resample if needed
        if original_sr != self.target_sr:
            resampled_chunk = self.resampler.resample(mono_chunk, original_sr)
        else:
            resampled_chunk = mono_chunk

        # Normalize (use a simpler method for streaming)
        normalized_chunk = self.normalizer.normalize_peak(resampled_chunk)

        return normalized_chunk