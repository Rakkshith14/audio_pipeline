# src/windowing/window_aggregator.py

from typing import List, Dict, Optional, Tuple, Generator
import numpy as np
from collections import deque
from dataclasses import dataclass
import logging

from .window_features import WindowFeatureExtractor, WindowFeatures
from .window_smoothing import WindowSmoother
from .window_statistics import WindowStatistics


class WindowAggregator:
    """
    Main window aggregator for Phase 6

    Creates sliding windows and aggregates all features
    Follows PDF Section 4 specifications
    """

    def __init__(self, config: Dict):
        """
        Initialize window aggregator

        Args:
            config: Window configuration dictionary
        """
        self.config = config
        self.window_size = config['window']['size_seconds']
        self.overlap = config['window']['overlap']
        self.hop_size = self.window_size * (1 - self.overlap)

        # Initialize components
        self.feature_extractor = WindowFeatureExtractor(config['window'])
        self.smoother = WindowSmoother(config['window'])
        self.statistics = WindowStatistics()

        # Logger
        self.logger = logging.getLogger(__name__)

    def create_windows(self, total_duration: float) -> List[Dict]:
        """
        Create time windows for analysis

        Args:
            total_duration: Total audio duration in seconds

        Returns:
            List of window definitions
        """
        windows = []
        start = 0
        window_id = 0

        while start < total_duration:
            end = min(start + self.window_size, total_duration)
            windows.append({
                'id': window_id,
                'start': start,
                'end': end,
                'duration': end - start
            })
            start += self.hop_size
            window_id += 1

        self.logger.info(f"Created {len(windows)} windows")
        return windows

    def aggregate(self,
                  windows: List[Dict],
                  pitch_data: Dict,
                  energy_data: Dict,
                  words: List[Dict],
                  filler_details: List[Dict],
                  pauses: List[Dict]) -> List[WindowFeatures]:
        """
        Aggregate features for all windows

        Args:
            windows: List of window definitions
            pitch_data: Complete pitch data from Phase 3
            energy_data: Complete energy data from Phase 3
            words: All words with timestamps
            filler_details: All filler words with details
            pauses: All pause events

        Returns:
            List of WindowFeatures for each window
        """
        window_features = []

        # Pre-process data for faster lookup
        pitch_by_time = self._index_by_time(pitch_data)
        energy_by_time = self._index_by_time(energy_data)

        for window in windows:
            # Get data for this window
            window_pitch = self._get_window_data(pitch_by_time, window)
            window_energy = self._get_window_data(energy_by_time, window)

            window_words = self._get_items_in_window(words, window)
            window_fillers = self._get_items_in_window(filler_details, window)
            window_pauses = self._get_items_in_window(pauses, window)

            # Extract features
            features = self.feature_extractor.extract_features(
                window_id=window['id'],
                start=window['start'],
                end=window['end'],
                audio_segment=None,  # Not needed for now
                pitch_data=window_pitch,
                energy_data=window_energy,
                words_in_window=window_words,
                fillers_in_window=window_fillers,
                pauses_in_window=window_pauses
            )

            window_features.append(features)

        # Apply smoothing
        window_features = self.smoother.smooth_windows(window_features)

        # Calculate statistics
        self.statistics.calculate_statistics(window_features)

        self.logger.info(f"Aggregated {len(window_features)} windows")

        return window_features

    def aggregate_streaming(self,
                            pitch_stream: Generator,
                            energy_stream: Generator,
                            word_stream: Generator) -> Generator[WindowFeatures, None, None]:
        """
        Streaming window aggregation for real-time processing

        Args:
            pitch_stream: Streaming pitch data
            energy_stream: Streaming energy data
            word_stream: Streaming word data

        Yields:
            WindowFeatures as they complete
        """
        buffer = deque(maxlen=int(self.window_size / 0.01))  # 10ms frames
        current_window = []
        window_start = 0

        for frame in pitch_stream:
            buffer.append(frame)
            current_time = frame['time']

            # Check if window is complete
            if current_time >= window_start + self.window_size:
                # Process complete window
                window_data = self._process_stream_window(
                    window_start,
                    window_start + self.window_size,
                    buffer,
                    word_stream
                )

                yield window_data
                window_start += self.hop_size

    def _index_by_time(self, data: Dict) -> Dict:
        """Index data by time for faster lookup"""
        if 'timestamps' not in data:
            return data

        return {
            'values': data.get('f0', data.get('rms_linear', [])),
            'timestamps': data['timestamps']
        }

    def _get_window_data(self, data: Dict, window: Dict) -> Dict:
        """Get data for specific window"""
        if 'timestamps' not in data:
            return {'f0': [], 'rms_linear': []}

        timestamps = np.array(data['timestamps'])
        mask = (timestamps >= window['start']) & (timestamps <= window['end'])

        if 'f0' in data:
            return {
                'f0': np.array(data['f0'])[mask].tolist(),
                'timestamps': timestamps[mask].tolist()
            }
        else:
            return {
                'rms_linear': np.array(data['values'])[mask].tolist(),
                'timestamps': timestamps[mask].tolist()
            }

    def _get_items_in_window(self, items: List[Dict], window: Dict) -> List[Dict]:
        """Get items that fall within window"""
        return [
            item for item in items
            if item.get('start', item.get('start_time', 0)) >= window['start'] and
               item.get('end', item.get('end_time', 0)) <= window['end']
        ]

    def _process_stream_window(self,
                               start: float,
                               end: float,
                               buffer: deque,
                               word_stream: Generator) -> WindowFeatures:
        """Process a window in streaming mode"""
        # Implementation for streaming
        pass

    def get_window_summary(self, windows: List[WindowFeatures]) -> Dict:
        """Get summary of all windows"""
        return self.statistics.get_summary(windows)

    def get_problematic_windows(self,
                                windows: List[WindowFeatures],
                                threshold: float = 0.6) -> List[WindowFeatures]:
        """Get windows with high fumble scores"""
        return [w for w in windows if w.fumble_score > threshold]

    def get_windows_by_type(self, windows: List[WindowFeatures]) -> Dict:
        """Categorize windows by type"""
        categories = {
            'normal': [],
            'high_filler': [],
            'high_pause': [],
            'monotone': [],
            'unstable': []
        }

        for window in windows:
            if window.filler_density > 0.2:
                categories['high_filler'].append(window)
            elif window.pause_ratio > 0.4:
                categories['high_pause'].append(window)
            elif window.pitch_variance_norm < 0.1:
                categories['monotone'].append(window)
            elif window.pitch_variance_norm > 0.7:
                categories['unstable'].append(window)
            else:
                categories['normal'].append(window)

        return {k: len(v) for k, v in categories.items()}