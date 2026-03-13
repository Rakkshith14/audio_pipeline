# src/preprocessing/converter.py

import numpy as np


def convert_to_mono(audio_data, original_channels):
    """
    Convert stereo/multi-channel audio to mono

    Args:
        audio_data: numpy array of shape (samples,) or (channels, samples)
        original_channels: number of channels in original audio

    Returns:
        mono_audio: numpy array of shape (samples,)
    """
    if original_channels == 1:
        return audio_data

    # If audio is 2D (channels, samples), reshape
    if len(audio_data.shape) > 1:
        if audio_data.shape[0] == original_channels:
            # Average across channels
            mono_audio = np.mean(audio_data, axis=0)
        else:
            # Transpose if needed
            mono_audio = np.mean(audio_data.T, axis=1)
    else:
        # Already 1D, assume it's mono
        mono_audio = audio_data

    # Ensure int16 output
    if mono_audio.dtype != np.int16:
        # Scale if necessary
        if mono_audio.dtype == np.float32 or mono_audio.dtype == np.float64:
            # Assume float in [-1, 1]
            mono_audio = (mono_audio * 32767).astype(np.int16)

    print(f"✅ Converted {original_channels} channels to mono")
    return mono_audio.astype(np.int16)


def stereo_to_mono_fast(stereo_audio):
    """Fast stereo to mono conversion using numpy"""
    if len(stereo_audio.shape) == 2:
        return np.mean(stereo_audio, axis=1).astype(stereo_audio.dtype)
    return stereo_audio