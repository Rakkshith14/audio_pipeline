# src/acoustic/feature_extractor.py

import numpy as np
from typing import List, Dict, Optional, Tuple
import json
import time

from .pitch_extractor import PitchExtractor
from .energy_extractor import EnergyExtractor
from .jitter_calculator import JitterCalculator
from ..utils.signal_utils import SignalUtils


class AcousticFeatureExtractor:
    """
    Main acoustic feature extractor following PDF specifications

    Extracts all acoustic features required for PDF Section 1.1:
    - Pitch (F0) and pitch variance
    - Pitch jitter
    - RMS energy and energy variation
    - Pause detection
    """

    def __init__(self, sample_rate=16000, frame_length=2048, hop_length=512):
        """
        Initialize acoustic feature extractor

        Args:
            sample_rate: Audio sample rate (Hz)
            frame_length: Frame size for analysis
            hop_length: Hop size between frames
        """
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length

        # Initialize sub-components
        self.pitch_extractor = PitchExtractor(
            sample_rate=sample_rate,
            frame_length=frame_length,
            hop_length=hop_length
        )

        self.energy_extractor = EnergyExtractor(
            sample_rate=sample_rate,
            frame_length=frame_length,
            hop_length=hop_length
        )

        self.jitter_calculator = JitterCalculator()
        self.signal_utils = SignalUtils()

    def extract_all_features(self, audio: np.ndarray, audio_path: Optional[str] = None) -> Dict:
        """
        Extract all acoustic features from audio

        Args:
            audio: Audio signal (int16)
            audio_path: Optional path to audio file

        Returns:
            Dictionary with all acoustic features following PDF specs
        """
        start_time = time.time()

        print("🎵 Extracting acoustic features...")

        # Convert to float and ensure correct format
        audio_float = self.signal_utils.prepare_audio(audio, self.sample_rate)

        # Extract pitch features
        print("   - Extracting pitch (F0)...")
        pitch_result = self.pitch_extractor.extract_pitch(audio_float)

        # Extract energy features
        print("   - Extracting RMS energy...")
        energy_result = self.energy_extractor.extract_rms(audio_float)

        # Calculate jitter
        print("   - Calculating pitch jitter...")
        jitter_result = self.jitter_calculator.get_jitter_profile(
            np.array(pitch_result['f0'])
        )

        # Detect pauses from energy
        print("   - Detecting pauses...")
        pauses = self.detect_pauses(energy_result)

        # Calculate window-level features for event detection
        print("   - Calculating window features...")
        window_features = self.calculate_window_features(
            audio_float,
            pitch_result,
            energy_result
        )

        # Compile all features
        features = {
            'metadata': {
                'sample_rate': self.sample_rate,
                'frame_length': self.frame_length,
                'hop_length': self.hop_length,
                'audio_duration': len(audio) / self.sample_rate,
                'audio_path': audio_path,
                'extraction_time': time.time() - start_time
            },
            'pitch': {
                'values': pitch_result['f0'],
                'timestamps': pitch_result['timestamps'],
                'voiced_ratio': pitch_result['voiced_ratio'],
                'metrics': pitch_result['metrics']
            },
            'energy': {
                'rms_linear': energy_result['rms_linear'],
                'rms_db': energy_result.get('rms_db', []),
                'timestamps': energy_result['timestamps'],
                'metrics': energy_result['metrics']
            },
            'jitter': jitter_result,
            'pauses': pauses,
            'window_features': window_features,

            # PDF Section 1.1 formatted metrics
            'pdf_metrics': {
                'pitch_variance_raw': pitch_result['metrics']['pitch_variance_raw'],
                'pitch_variance_normalized': pitch_result['metrics']['pitch_variance_normalized'],
                'pitch_jitter': pitch_result['metrics']['pitch_jitter'],
                'energy_variation': energy_result['metrics']['energy_variation']
            }
        }

        print(f"✅ Feature extraction complete in {time.time() - start_time:.2f}s")

        return features

    def detect_pauses(self, energy_result: Dict,
                      min_pause_duration: float = 0.3,
                      energy_threshold_db: float = -40) -> List[Dict]:
        """
        Detect pauses from energy (PDF Section 1.2)

        Args:
            energy_result: Output from energy extractor
            min_pause_duration: Minimum pause duration in seconds
            energy_threshold_db: Energy threshold for silence

        Returns:
            List of pause events
        """
        rms = np.array(energy_result['rms_linear'])
        timestamps = np.array(energy_result['timestamps'])

        # Convert threshold to linear
        threshold_linear = 10 ** (energy_threshold_db / 20)

        # Find silent frames
        is_silent = rms < threshold_linear

        # Find contiguous silent regions
        pauses = []
        in_pause = False
        pause_start = 0

        for i, silent in enumerate(is_silent):
            if silent and not in_pause:
                in_pause = True
                pause_start = timestamps[i]
            elif not silent and in_pause:
                in_pause = False
                pause_end = timestamps[i - 1] if i > 0 else timestamps[i]
                pause_duration = pause_end - pause_start

                if pause_duration >= min_pause_duration:
                    pauses.append({
                        'start': pause_start,
                        'end': pause_end,
                        'duration': pause_duration,
                        'type': 'silence'
                    })

        # Handle pause at the end
        if in_pause:
            pause_end = timestamps[-1]
            pause_duration = pause_end - pause_start
            if pause_duration >= min_pause_duration:
                pauses.append({
                    'start': pause_start,
                    'end': pause_end,
                    'duration': pause_duration,
                    'type': 'silence'
                })

        return pauses

    def calculate_window_features(self, audio: np.ndarray,
                                  pitch_result: Dict,
                                  energy_result: Dict,
                                  window_duration: float = 5.0) -> List[Dict]:
        """
        Calculate features in sliding windows (for event detection)

        PDF Section 4: Window-level event triggers
        - Fumble Spike detection
        - Monotone Spike detection

        Args:
            audio: Audio signal
            pitch_result: Pitch extraction result
            energy_result: Energy extraction result
            window_duration: Window duration in seconds

        Returns:
            List of window features
        """
        pitch_values = np.array(pitch_result['f0'])
        pitch_times = np.array(pitch_result['timestamps'])
        energy_values = np.array(energy_result['rms_linear'])
        energy_times = np.array(energy_result['timestamps'])

        # Calculate window size in frames
        dt = pitch_times[1] - pitch_times[0] if len(pitch_times) > 1 else 0.01
        window_frames = int(window_duration / dt)

        windows = []
        for i in range(0, len(pitch_values) - window_frames, window_frames // 2):
            # Get window data
            window_pitch = pitch_values[i:i + window_frames]
            window_energy = energy_values[i:i + window_frames]
            window_start = pitch_times[i]
            window_end = pitch_times[i + window_frames - 1]

            # Skip if too few voiced frames
            if np.sum(window_pitch > 0) < 3:
                continue

            # Calculate pitch variance for this window
            f0_voiced = window_pitch[window_pitch > 0]
            if len(f0_voiced) > 1:
                pitch_var = np.std(f0_voiced) / np.mean(f0_voiced)
                pitch_var_norm = (pitch_var - 0.05) / (0.50 - 0.05)
                pitch_var_norm = max(0, min(1, pitch_var_norm))
            else:
                pitch_var_norm = 0

            # Calculate energy metrics for this window
            if len(window_energy) > 0:
                energy_var = np.std(window_energy) / np.mean(window_energy) if np.mean(window_energy) > 0 else 0
                mean_energy = np.mean(window_energy)
            else:
                energy_var = 0
                mean_energy = 0

            # Calculate pause ratio for this window
            threshold = 10 ** (-40 / 20)
            silent_frames = np.sum(window_energy < threshold)
            pause_ratio = silent_frames / len(window_energy) if len(window_energy) > 0 else 0

            windows.append({
                'start': window_start,
                'end': window_end,
                'duration': window_end - window_start,
                'pitch_variance': pitch_var_norm,
                'energy_variation': energy_var,
                'mean_energy': mean_energy,
                'pause_ratio': pause_ratio,
                'voiced_frames': len(f0_voiced) if 'f0_voiced' in locals() else 0
            })

        return windows

    def get_feature_summary(self, features: Dict) -> Dict:
        """
        Get summary of extracted features (for quick viewing)
        """
        return {
            'duration': features['metadata']['audio_duration'],
            'pitch': {
                'mean': features['pitch']['metrics']['mean_pitch'],
                'std': features['pitch']['metrics']['std_pitch'],
                'variance_raw': features['pdf_metrics']['pitch_variance_raw'],
                'variance_norm': features['pdf_metrics']['pitch_variance_normalized']
            },
            'energy': {
                'mean': features['energy']['metrics']['mean_energy'],
                'variation': features['pdf_metrics']['energy_variation']
            },
            'jitter': features['jitter']['overall']['jitter_relative'],
            'pauses': {
                'count': len(features['pauses']),
                'total_duration': sum(p['duration'] for p in features['pauses'])
            }
        }

    def save_features(self, features: Dict, output_path: str):
        """
        Save extracted features to JSON file
        """
        # Convert numpy arrays to lists for JSON serialization
        serializable = self._make_serializable(features)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, indent=2)

        print(f"💾 Features saved to: {output_path}")

    def _make_serializable(self, obj):
        """Convert numpy types to Python native types"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        else:
            return obj