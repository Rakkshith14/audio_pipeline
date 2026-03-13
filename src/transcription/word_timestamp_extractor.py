# src/transcription/word_timestamp_extractor.py

import numpy as np
from typing import List, Dict, Optional
import re


class WordTimestampExtractor:
    """
    Extract and process word-level timestamps from Whisper output
    Handles edge cases, merges words, and provides various formats
    """

    def __init__(self, include_punctuation=True, merge_hyphens=True,
                 pause_threshold=0.3):  # Pause threshold from PDF (300ms)
        """
        Initialize word timestamp extractor

        Args:
            include_punctuation: Whether to include punctuation as separate words
            merge_hyphens: Whether to merge hyphenated words
            pause_threshold: Minimum silence to consider as pause (PDF: 0.3s)
        """
        self.include_punctuation = include_punctuation
        self.merge_hyphens = merge_hyphens
        self.pause_threshold = pause_threshold

    def extract_from_result(self, whisper_result: Dict) -> List[Dict]:
        """
        Extract word timestamps from Whisper transcription result

        Args:
            whisper_result: Output from WhisperTranscriber.transcribe()

        Returns:
            List of word objects with timestamps
        """
        words = []

        for segment in whisper_result.get('segments', []):
            if 'words' in segment:
                # Whisper already provides word timestamps
                segment_words = self._process_word_list(segment['words'])
                words.extend(segment_words)
            else:
                # No word timestamps - estimate from segment
                words.extend(self._estimate_word_timestamps(segment))

        # Post-process words
        words = self._post_process_words(words)

        # Detect pauses between words (for filler detection)
        self._add_pause_info(words)

        return words

    def _add_pause_info(self, words: List[Dict]):
        """Add pause information between words (used for filler detection)"""
        if len(words) < 2:
            return

        for i in range(len(words) - 1):
            gap = words[i + 1]['start'] - words[i]['end']
            words[i]['pause_after'] = gap
            words[i + 1]['pause_before'] = gap

    def _process_word_list(self, words: List[Dict]) -> List[Dict]:
        """Process a list of words from Whisper"""
        processed = []

        for word_info in words:
            word = word_info['word'].strip()

            # Skip empty words
            if not word:
                continue

            # Handle punctuation
            if not self.include_punctuation and self._is_punctuation(word):
                continue

            # Clean word
            word = self._clean_word(word)

            processed.append({
                'word': word,
                'start': word_info['start'],
                'end': word_info['end'],
                'probability': word_info.get('probability', 1.0),
                'original': word_info['word']
            })

        return processed

    def _estimate_word_timestamps(self, segment: Dict) -> List[Dict]:
        """Estimate word timestamps when not provided by Whisper"""
        text = segment['text'].strip()
        words = text.split()

        if not words:
            return []

        # Estimate duration per word (equal distribution)
        seg_duration = segment['end'] - segment['start']
        words_per_sec = len(words) / seg_duration

        word_timestamps = []
        current_time = segment['start']

        for word in words:
            # Estimate word duration based on length
            word_duration = max(0.1, len(word) / 10)
            word_duration = min(word_duration, seg_duration / len(words) * 1.5)

            word_timestamps.append({
                'word': self._clean_word(word),
                'start': current_time,
                'end': current_time + word_duration,
                'probability': 0.8,
                'original': word,
                'estimated': True
            })

            current_time += word_duration

        return word_timestamps

    def _clean_word(self, word: str) -> str:
        """Clean word by removing extra spaces and normalizing"""
        # Remove leading/trailing punctuation
        word = word.strip('.,!?;:""''()[]{}')

        # Convert to lowercase
        word = word.lower()

        return word

    def _is_punctuation(self, word: str) -> bool:
        """Check if word is just punctuation"""
        return bool(re.match(r'^[.,!?;:""''()\[\]{}\s]+$', word))

    def _post_process_words(self, words: List[Dict]) -> List[Dict]:
        """Post-process word list"""
        if not words:
            return words

        # Merge hyphenated words if needed
        if self.merge_hyphens:
            words = self._merge_hyphenated_words(words)

        # Ensure no overlapping timestamps
        words = self._fix_overlapping_timestamps(words)

        return words

    def _merge_hyphenated_words(self, words: List[Dict]) -> List[Dict]:
        """Merge hyphenated words into single word"""
        merged = []
        i = 0

        while i < len(words):
            if i < len(words) - 1 and words[i]['word'].endswith('-'):
                # Merge with next word
                merged_word = words[i]['word'] + words[i + 1]['word']
                merged.append({
                    'word': merged_word,
                    'start': words[i]['start'],
                    'end': words[i + 1]['end'],
                    'probability': min(words[i]['probability'], words[i + 1]['probability']),
                    'original': words[i]['original'] + ' ' + words[i + 1]['original']
                })
                i += 2
            else:
                merged.append(words[i])
                i += 1

        return merged

    def _fix_overlapping_timestamps(self, words: List[Dict]) -> List[Dict]:
        """Fix overlapping timestamps"""
        for i in range(1, len(words)):
            if words[i]['start'] < words[i - 1]['end']:
                # Adjust start time
                words[i]['start'] = words[i - 1]['end']

                # Ensure minimum duration
                if words[i]['end'] <= words[i]['start']:
                    words[i]['end'] = words[i]['start'] + 0.1
        return words

    def detect_pauses(self, words: List[Dict]) -> List[Dict]:
        """
        Detect pause events between words (PDF Section 1.2)

        Returns:
            List of pause events with start, end, duration
        """
        pauses = []

        for i in range(len(words) - 1):
            gap = words[i + 1]['start'] - words[i]['end']

            if gap > self.pause_threshold:  # Pause threshold from PDF
                pauses.append({
                    'start': words[i]['end'],
                    'end': words[i + 1]['start'],
                    'duration': gap,
                    'position': 'between_words',
                    'word_before': words[i]['word'],
                    'word_after': words[i + 1]['word']
                })

        return pauses