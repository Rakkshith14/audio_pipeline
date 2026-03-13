# src/timing/filler_density_analyzer.py

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import Counter


@dataclass
class WindowFillerDensity:
    """Filler density metrics for a single window"""
    window_start: float
    window_end: float
    total_words: int
    filler_words: List[str]
    filler_count: int
    filler_density: float  # filler_count / total_words
    filler_types: Dict[str, int]  # Count by filler type
    is_valid: bool = True


class FillerDensityAnalyzer:
    """
    Analyze filler word density in sliding windows

    PDF Section 1.2 & 4:
    - Filler Ratio per window
    - Filler density patterns
    - Contextual filler analysis
    """

    def __init__(self, config: Dict):
        """
        Initialize filler density analyzer

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config
        self.window_size = config['audio']['window_size_seconds']
        self.overlap = config['audio']['window_overlap']
        self.hop_size = self.window_size * (1 - self.overlap)

        # Filler word categories
        self.filler_categories = {
            'hesitations': ['um', 'uh', 'er', 'erm', 'ah'],
            'discourse_markers': ['like', 'well', 'so', 'actually', 'basically'],
            'fillers': ['you know', 'i mean', 'sort of', 'kind of'],
            'thinking': ['hmm', 'mm', 'mhm']
        }

    def analyze_file(self,
                     words: List[Dict],
                     filler_details: List[Dict],
                     total_duration: float) -> Dict:
        """
        Analyze filler density for entire file with windows

        Args:
            words: List of all words
            filler_details: List of filler word details
            total_duration: Total audio duration

        Returns:
            Dictionary with filler density analysis
        """
        # Create windows
        windows = self._create_windows(total_duration)

        # Analyze each window
        window_densities = []
        for window in windows:
            density = self.analyze_window(words, filler_details, window)
            if density.is_valid:
                window_densities.append(density)

        # Calculate overall statistics
        if window_densities:
            densities = [d.filler_density for d in window_densities]
            filler_counts = [d.filler_count for d in window_densities]

            # Find windows with highest filler density
            sorted_windows = sorted(window_densities,
                                    key=lambda x: x.filler_density,
                                    reverse=True)

            overall_stats = {
                'mean_density': np.mean(densities),
                'std_density': np.std(densities),
                'max_density': np.max(densities),
                'min_density': np.min(densities),
                'total_fillers': sum(filler_counts),
                'windows_with_fillers': sum(1 for d in window_densities if d.filler_count > 0),
                'peak_filler_windows': [asdict(w) for w in sorted_windows[:3]]
            }

            # Aggregate filler types
            all_filler_types = Counter()
            for window in window_densities:
                for filler, count in window.filler_types.items():
                    all_filler_types[filler] += count

            overall_stats['filler_type_breakdown'] = dict(all_filler_types)

        else:
            overall_stats = {
                'mean_density': 0,
                'std_density': 0,
                'max_density': 0,
                'min_density': 0,
                'total_fillers': 0,
                'windows_with_fillers': 0,
                'peak_filler_windows': [],
                'filler_type_breakdown': {}
            }

        return {
            'overall': {
                'filler_ratio_raw': overall_stats['mean_density'],
                'filler_ratio_normalized': min(overall_stats['mean_density'] /
                                               self.config['timing']['max_filler_ratio'], 1.0),
                'total_fillers': overall_stats['total_fillers']
            },
            'windows': [asdict(w) for w in window_densities],
            'statistics': overall_stats
        }

    def analyze_window(self,
                       words: List[Dict],
                       filler_details: List[Dict],
                       window: Dict) -> WindowFillerDensity:
        """
        Analyze filler density for a single window

        Args:
            words: List of all words
            filler_details: List of filler word details
            window: Window definition with start/end

        Returns:
            WindowFillerDensity object
        """
        # Find words in this window
        window_words = [
            w for w in words
            if w['start'] >= window['start'] and w['end'] <= window['end']
        ]

        # Find fillers in this window
        window_fillers = [
            f for f in filler_details
            if f['start_time'] >= window['start'] and f['end_time'] <= window['end']
        ]

        total_words = len(window_words)
        filler_count = len(window_fillers)

        if total_words == 0:
            return WindowFillerDensity(
                window_start=window['start'],
                window_end=window['end'],
                total_words=0,
                filler_words=[],
                filler_count=0,
                filler_density=0,
                filler_types={},
                is_valid=False
            )

        # Calculate filler density
        filler_density = filler_count / total_words

        # Categorize filler types
        filler_types = self._categorize_fillers(window_fillers)

        # Extract filler words
        filler_words = [f['word'] for f in window_fillers]

        return WindowFillerDensity(
            window_start=window['start'],
            window_end=window['end'],
            total_words=total_words,
            filler_words=filler_words,
            filler_count=filler_count,
            filler_density=filler_density,
            filler_types=filler_types
        )

    def _create_windows(self, total_duration: float) -> List[Dict]:
        """Create sliding windows for analysis"""
        windows = []
        start = 0

        while start < total_duration:
            end = min(start + self.window_size, total_duration)
            windows.append({
                'start': start,
                'end': end,
                'duration': end - start
            })
            start += self.hop_size

        return windows

    def _categorize_fillers(self, filler_details: List[Dict]) -> Dict[str, int]:
        """Categorize filler words by type"""
        categories = {
            'hesitations': 0,
            'discourse_markers': 0,
            'fillers': 0,
            'thinking': 0,
            'other': 0
        }

        for filler in filler_details:
            word = filler['word'].lower()

            if word in self.filler_categories['hesitations']:
                categories['hesitations'] += 1
            elif word in self.filler_categories['discourse_markers']:
                categories['discourse_markers'] += 1
            elif word in self.filler_categories['fillers']:
                categories['fillers'] += 1
            elif word in self.filler_categories['thinking']:
                categories['thinking'] += 1
            else:
                categories['other'] += 1

        return categories

    def find_high_density_windows(self,
                                  window_densities: List[WindowFillerDensity],
                                  threshold: float = 0.20) -> List[Dict]:
        """
        Find windows with high filler density

        Args:
            window_densities: List of window filler densities
            threshold: Density threshold (default 20%)

        Returns:
            List of windows with high filler density
        """
        high_density = []

        for window in window_densities:
            if window.filler_density > threshold:
                high_density.append({
                    'start': window.window_start,
                    'end': window.window_end,
                    'density': window.filler_density,
                    'filler_count': window.filler_count,
                    'total_words': window.total_words,
                    'filler_types': window.filler_types
                })

        return high_density

    def get_filler_timeline(self, window_densities: List[WindowFillerDensity]) -> Dict:
        """Get filler density timeline for visualization"""
        return {
            'timestamps': [(w.window_start + w.window_end) / 2 for w in window_densities],
            'densities': [w.filler_density for w in window_densities],
            'filler_counts': [w.filler_count for w in window_densities],
            'total_words': [w.total_words for w in window_densities]
        }