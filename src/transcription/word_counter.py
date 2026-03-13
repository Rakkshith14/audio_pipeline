# src/transcription/word_counter.py

from typing import List, Dict, Optional
from collections import Counter
import re
import numpy as np


class WordCounter:
    """
    Count words and compute statistics using PDF formulas

    Formulas implemented:
    - Filler Ratio = FillerWords / TotalWords
    - Speech Rate (WPM) = TotalWords / SpeakingDuration
    - Speech Rate Score = 1 - (|WPM - 145|) / 145
    - Pause Ratio = PauseDuration / TotalDuration
    """

    def __init__(self):
        # Filler words dictionary from PDF
        self.filler_words = {
            'um', 'uh', 'er', 'erm', 'ah', 'hmm', 'mm', 'mhm',
            'like', 'basically', 'actually', 'literally',
            'you know', 'i mean', 'sort of', 'kind of',
            'well', 'so', 'you see'
        }

        # Optimal speech rate from PDF (145 WPM)
        self.optimal_wpm = 145

    def count_words(self, word_list: List[Dict]) -> Dict:
        """
        Count words and compute statistics using PDF formulas

        Args:
            word_list: List of word objects with timestamps

        Returns:
            Dictionary with word counts and statistics following PDF specs
        """
        words = [w['word'] for w in word_list]

        # Basic counts
        total_words = len(words)
        unique_words = len(set(words))

        # Filler words detection (PDF Section 1.2)
        filler_words, filler_indices, filler_details = self._find_filler_words(word_list)
        total_fillers = len(filler_words)

        # Filler Ratio = FillerWords / TotalWords (PDF formula)
        filler_ratio = total_fillers / total_words if total_words > 0 else 0

        # Word frequency
        word_freq = Counter(words)
        most_common = word_freq.most_common(10)

        # Calculate statistics following PDF format
        stats = {
            'total_words': total_words,
            'unique_words': unique_words,
            'vocabulary_richness': unique_words / total_words if total_words > 0 else 0,

            # Filler word metrics (PDF Section 1.2)
            'filler_words': {
                'count': total_fillers,
                'ratio': filler_ratio,  # FillerRatio = FillerWords/TotalWords
                'words': filler_words,
                'indices': filler_indices,
                'details': filler_details
            },

            'most_common_words': most_common,
            'average_word_length': sum(len(w) for w in words) / total_words if total_words > 0 else 0,
        }

        # Word length distribution
        word_lengths = [len(w) for w in words]
        stats['word_length_distribution'] = {
            '1-3': sum(1 for l in word_lengths if l <= 3),
            '4-6': sum(1 for l in word_lengths if 4 <= l <= 6),
            '7-9': sum(1 for l in word_lengths if 7 <= l <= 9),
            '10+': sum(1 for l in word_lengths if l >= 10)
        }

        return stats

    def _find_filler_words(self, word_list: List[Dict]) -> tuple:
        """
        Find filler words in the word list with context awareness

        Returns:
            Tuple of (list of filler words, list of indices, detailed info)
        """
        filler_words = []
        filler_indices = []
        filler_details = []

        # Handle multi-word fillers
        i = 0
        while i < len(word_list):
            word = word_list[i]['word'].lower()
            original_word = word_list[i]['word']

            # Check for multi-word fillers
            matched = False
            for filler in self.filler_words:
                if ' ' in filler:  # Multi-word filler
                    filler_parts = filler.split()
                    if i + len(filler_parts) <= len(word_list):
                        phrase = ' '.join([word_list[i + j]['word'].lower()
                                           for j in range(len(filler_parts))])
                        if phrase == filler:
                            # Calculate context for this filler
                            context = self._get_filler_context(word_list, i, len(filler_parts))

                            filler_words.append(phrase)
                            filler_indices.extend([i + j for j in range(len(filler_parts))])
                            filler_details.append({
                                'word': phrase,
                                'start_time': word_list[i]['start'],
                                'end_time': word_list[i + len(filler_parts) - 1]['end'],
                                'type': 'multi_word',
                                'context': context
                            })
                            i += len(filler_parts)
                            matched = True
                            break

            if not matched:
                # Check single-word filler
                if word in self.filler_words:
                    context = self._get_filler_context(word_list, i, 1)
                    filler_words.append(word)
                    filler_indices.append(i)
                    filler_details.append({
                        'word': original_word,
                        'start_time': word_list[i]['start'],
                        'end_time': word_list[i]['end'],
                        'type': 'single_word',
                        'context': context
                    })
                i += 1

        return filler_words, filler_indices, filler_details

    def _get_filler_context(self, word_list: List[Dict], index: int, length: int) -> Dict:
        """Get context around a filler word"""
        context = {
            'before': [],
            'after': []
        }

        # Words before (up to 3)
        start_idx = max(0, index - 3)
        for j in range(start_idx, index):
            context['before'].append({
                'word': word_list[j]['word'],
                'time': word_list[j]['start']
            })

        # Words after (up to 3)
        end_idx = min(len(word_list), index + length + 3)
        for j in range(index + length, end_idx):
            context['after'].append({
                'word': word_list[j]['word'],
                'time': word_list[j]['start']
            })

        return context

    def calculate_speech_rate(self, word_list: List[Dict], total_duration: float,
                              pauses: List[Dict] = None) -> Dict:
        """
        Calculate speech rate metrics using PDF formulas

        Formulas:
        - WPM = TotalWords / SpeakingDuration (PDF Section 1.2)
        - RateScore = 1 - (|WPM - 145|) / 145 (PDF Section 1.2)
        - PauseRatio = PauseDuration / TotalDuration (PDF Section 1.2)

        Args:
            word_list: List of word objects
            total_duration: Total duration in seconds
            pauses: List of pause events (from Phase 4)

        Returns:
            Speech rate statistics following PDF specs
        """
        if not word_list or total_duration == 0:
            return {
                'wpm': 0,
                'speech_rate_score': 0,
                'words_per_second': 0,
                'speaking_duration': 0,
                'pause_duration': 0,
                'pause_ratio': 0,
                'speech_ratio': 0
            }

        total_words = len(word_list)

        # Calculate speaking duration (excluding pauses)
        if pauses:
            # Use provided pause events
            pause_duration = sum(p['duration'] for p in pauses)
            speaking_duration = total_duration - pause_duration
        else:
            # Estimate pauses from word gaps
            speaking_duration = 0
            pause_duration = 0
            prev_end = word_list[0]['start']

            for word in word_list:
                # Gap before this word
                gap = word['start'] - prev_end
                if gap > 0.3:  # Consider gaps > 300ms as pauses
                    pause_duration += gap
                else:
                    speaking_duration += gap

                # Word duration
                word_duration = word['end'] - word['start']
                speaking_duration += word_duration

                prev_end = word['end']

        # Words per minute (PDF formula)
        if speaking_duration > 0:
            wpm = (total_words / speaking_duration) * 60
        else:
            wpm = 0

        # Speech Rate Score = 1 - (|WPM - 145|) / 145 (PDF formula)
        # Clamped between 0 and 1
        speech_rate_score = 1 - abs(wpm - self.optimal_wpm) / self.optimal_wpm
        speech_rate_score = max(0, min(1, speech_rate_score))

        # Pause Ratio = PauseDuration / TotalDuration (PDF formula)
        pause_ratio = pause_duration / total_duration if total_duration > 0 else 0

        return {
            'wpm': wpm,
            'speech_rate_score': speech_rate_score,  # PDF Section 1.2
            'words_per_second': total_words / speaking_duration if speaking_duration > 0 else 0,
            'total_words': total_words,
            'speaking_duration': speaking_duration,
            'total_duration': total_duration,
            'pause_duration': pause_duration,
            'pause_ratio': pause_ratio,  # PDF Section 1.2
            'speech_ratio': speaking_duration / total_duration if total_duration > 0 else 0
        }

    def calculate_word_durations(self, word_list: List[Dict]) -> Dict:
        """Calculate word duration statistics"""
        durations = [w['end'] - w['start'] for w in word_list]

        if not durations:
            return {}

        return {
            'mean_duration': np.mean(durations),
            'std_duration': np.std(durations),
            'min_duration': min(durations),
            'max_duration': max(durations),
            'median_duration': np.median(durations)
        }

    def get_word_timeline(self, word_list: List[Dict]) -> Dict:
        """Create a timeline of words"""
        return {
            'words': [w['word'] for w in word_list],
            'start_times': [w['start'] for w in word_list],
            'end_times': [w['end'] for w in word_list],
            'confidences': [w.get('probability', 1.0) for w in word_list]
        }

    def calculate_speech_rate_instability(self, word_list: List[Dict],
                                          window_size_seconds: float = 5.0) -> float:
        """
        Calculate speech rate instability (σ of WPM across windows)
        Used in fumble spike detection (PDF Section 4)

        Args:
            word_list: List of word objects
            window_size_seconds: Size of sliding window in seconds

        Returns:
            Standard deviation of WPM across windows
        """
        if len(word_list) < 2:
            return 0

        # Create sliding windows
        windows = []
        start_time = word_list[0]['start']
        end_time = word_list[-1]['end']

        current_start = start_time
        while current_start < end_time:
            current_end = current_start + window_size_seconds

            # Find words in this window
            window_words = [
                w for w in word_list
                if w['start'] >= current_start and w['end'] <= current_end
            ]

            if window_words:
                # Calculate WPM for this window
                window_duration = current_end - current_start
                wpm = (len(window_words) / window_duration) * 60
                windows.append(wpm)

            current_start += window_size_seconds / 2  # 50% overlap

        if len(windows) < 2:
            return 0

        # Speech Rate Instability = σ(WPM_window) (PDF Section 4)
        return np.std(windows)