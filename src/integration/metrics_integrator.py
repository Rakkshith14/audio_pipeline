# src/integration/metrics_integrator.py

from typing import Dict, List, Optional
import numpy as np
from ..transcription.word_counter import WordCounter
from ..acoustic_features.feature_extractor import AcousticFeatureExtractor
from ..metrics.window_aggregator import WindowAggregator
from ..metrics.behavioral_indices import BehavioralIndicesCalculator


class MetricsIntegrator:
    """
    Integrates all audio metrics from different sources

    Combines:
    - Acoustic features (Phase 3)
    - Transcription metrics (Phase 2)
    - Window-level features
    - Behavioral indices
    """

    def __init__(self, config: Dict):
        """
        Initialize metrics integrator

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config

        # Initialize components
        self.word_counter = WordCounter()
        self.window_aggregator = WindowAggregator(config)
        self.behavioral_calculator = BehavioralIndicesCalculator(config)

    def integrate(self,
                  acoustic_features: Dict,
                  transcription_result: Dict,
                  words: List[Dict],
                  filler_details: List[Dict]) -> Dict:
        """
        Integrate all metrics into unified structure

        Args:
            acoustic_features: Output from acoustic extractor
            transcription_result: Output from transcription
            words: List of word objects with timestamps
            filler_details: List of filler word details

        Returns:
            Integrated metrics dictionary
        """
        # Calculate timing metrics (PDF Section 1.2)
        timing_metrics = self._calculate_timing_metrics(
            words,
            acoustic_features.get('pauses', []),
            acoustic_features['metadata']['audio_duration']
        )

        # Create windows and aggregate
        windows = self.window_aggregator.create_windows(
            acoustic_features['metadata']['audio_duration']
        )

        window_data = self.window_aggregator.aggregate_features(
            windows=windows,
            pitch_result=acoustic_features['pitch'],
            energy_result=acoustic_features['energy'],
            words=words,
            filler_words=filler_details
        )

        # Calculate behavioral indices (PDF Section 1.3)
        behavioral_indices = self.behavioral_calculator.calculate_all_indices(
            acoustic_metrics=acoustic_features['pdf_metrics'],
            timing_metrics=timing_metrics,
            window_data=window_data
        )

        # Calculate filler ratio normalized
        filler_ratio = timing_metrics['filler_ratio']
        filler_ratio_norm = min(filler_ratio / self.config['timing']['max_filler_ratio'], 1.0)

        # Compile all metrics
        integrated = {
            'metadata': {
                'duration': acoustic_features['metadata']['audio_duration'],
                'sample_rate': acoustic_features['metadata']['sample_rate'],
                'num_windows': len(window_data)
            },

            # PDF Section 1.1 - Acoustic metrics
            'acoustic_metrics': {
                'pitch_variance_raw': acoustic_features['pdf_metrics']['pitch_variance_raw'],
                'pitch_variance_normalized': acoustic_features['pdf_metrics']['pitch_variance_normalized'],
                'pitch_jitter': acoustic_features['pdf_metrics']['pitch_jitter'],
                'energy_variation': acoustic_features['pdf_metrics']['energy_variation'],
                'voiced_ratio': acoustic_features['pitch']['voiced_ratio'],
                'mean_pitch': acoustic_features['pitch']['metrics']['mean_pitch']
            },

            # PDF Section 1.2 - Timing metrics
            'timing_metrics': {
                'total_words': timing_metrics['total_words'],
                'wpm': timing_metrics['wpm'],
                'speech_rate_score': timing_metrics['speech_rate_score'],
                'filler_ratio_raw': filler_ratio,
                'filler_ratio_normalized': filler_ratio_norm,
                'pause_ratio': timing_metrics['pause_ratio'],
                'speaking_duration': timing_metrics['speaking_duration'],
                'speech_rate_instability': timing_metrics.get('speech_rate_instability', 0)
            },

            # PDF Section 1.3 - Behavioral indices
            'behavioral_indices': behavioral_indices,

            # Window-level data (for JSON/reporting)
            'window_data': [self._window_to_dict(w) for w in window_data],

            # Keep original window objects for EventDetector and advanced analysis
            'window_objects': window_data,

            # Raw data
            'pauses': acoustic_features.get('pauses', []),
            'filler_details': filler_details,

            # Optional debug data for PDF validation / troubleshooting
            'debug': {
                'window_data': [self._window_to_dict(w) for w in window_data],
                'pitch_values': (acoustic_features.get('pitch', {}) or {}).get('values', []),
                'pitch_timestamps': (acoustic_features.get('pitch', {}) or {}).get('timestamps', []),
                'energy_values': (acoustic_features.get('energy', {}) or {}).get('rms_linear', []),
                'energy_timestamps': (acoustic_features.get('energy', {}) or {}).get('timestamps', []),
            }
        }

        return integrated

    def _calculate_timing_metrics(self, words: List[Dict],
                                  pauses: List[Dict],
                                  total_duration: float) -> Dict:
        """Calculate timing metrics following PDF Section 1.2"""
        total_words = len(words)

        # Calculate speaking duration
        if pauses:
            pause_duration = sum(p['duration'] for p in pauses)
        else:
            # Estimate from word gaps
            pause_duration = 0
            if len(words) > 1:
                for i in range(len(words) - 1):
                    gap = words[i + 1]['start'] - words[i]['end']
                    if gap > self.config['timing']['pause_threshold']:
                        pause_duration += gap

        speaking_duration = max(0, total_duration - pause_duration)

        # WPM calculation
        if speaking_duration > 0:
            wpm = (total_words / speaking_duration) * 60
        else:
            wpm = 0

        # Speech rate score
        optimal_wpm = self.config['timing']['optimal_wpm']
        speech_rate_score = 1 - abs(wpm - optimal_wpm) / optimal_wpm
        speech_rate_score = max(0, min(1, speech_rate_score))

        # Filler ratio
        filler_words = [w for w in words if w.get('is_filler', False)]
        filler_ratio = len(filler_words) / total_words if total_words > 0 else 0

        # Pause ratio
        pause_ratio = pause_duration / total_duration if total_duration > 0 else 0

        return {
            'total_words': total_words,
            'filler_words': len(filler_words),
            'filler_ratio': filler_ratio,
            'wpm': wpm,
            'speech_rate_score': speech_rate_score,
            'pause_duration': pause_duration,
            'speaking_duration': speaking_duration,
            'pause_ratio': pause_ratio
        }

    def _window_to_dict(self, window) -> Dict:
        """Convert WindowData to dictionary"""
        return {
            'start': window.start_time,
            'end': window.end_time,
            'duration': window.duration,
            'pitch_variance_norm': window.pitch_variance_norm,
            'pitch_jitter': window.pitch_jitter,
            'filler_ratio': window.filler_ratio,
            'pause_ratio': window.pause_ratio,
            'speech_rate_wpm': window.speech_rate_wpm,
            'fumble_score': window.fumble_score,
            'is_voiced': window.is_voiced,
            'words_in_window': len(window.words),
            'fillers_in_window': len(window.filler_words)
        }