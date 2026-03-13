# src/transcription/segment_processor.py

from typing import List, Dict, Optional
import re
import numpy as np


class SegmentProcessor:
    """
    Process and clean transcription segments
    Handles text cleaning, normalization, and segment merging
    """

    def __init__(self, merge_threshold=1.0, min_segment_duration=0.5,
                 pause_threshold=0.3):  # From PDF
        """
        Initialize segment processor

        Args:
            merge_threshold: Merge segments closer than this (seconds)
            min_segment_duration: Minimum segment duration in seconds
            pause_threshold: Minimum silence to consider as pause
        """
        self.merge_threshold = merge_threshold
        self.min_segment_duration = min_segment_duration
        self.pause_threshold = pause_threshold

    def process_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Process and clean segments

        Args:
            segments: List of segments from Whisper

        Returns:
            Processed segments
        """
        if not segments:
            return []

        # Clean text in each segment
        segments = [self._clean_segment_text(s) for s in segments]

        # Merge nearby segments
        segments = self._merge_segments(segments)

        # Remove very short segments
        segments = self._filter_short_segments(segments)

        # Calculate pause info for each segment
        segments = self._add_pause_info(segments)

        return segments

    def _clean_segment_text(self, segment: Dict) -> Dict:
        """Clean text in a segment"""
        text = segment['text']

        # Remove extra whitespace
        text = ' '.join(text.split())

        # Fix common issues
        text = self._fix_punctuation_spacing(text)

        # Capitalize first letter
        if text and not text[0].isupper():
            text = text[0].upper() + text[1:]

        # Ensure sentence ends with punctuation
        if text and text[-1] not in '.!?':
            text += '.'

        segment['text'] = text
        segment['cleaned'] = True

        return segment

    def _fix_punctuation_spacing(self, text: str) -> str:
        """Fix spacing around punctuation"""
        # Remove space before punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)

        # Add space after punctuation if missing
        text = re.sub(r'([.,!?;:])([^\s\d])', r'\1 \2', text)

        return text

    def _merge_segments(self, segments: List[Dict]) -> List[Dict]:
        """Merge segments that are close together"""
        if len(segments) <= 1:
            return segments

        merged = []
        current = segments[0].copy()

        for next_seg in segments[1:]:
            gap = next_seg['start'] - current['end']

            if gap < self.merge_threshold:
                # Merge segments
                current['end'] = next_seg['end']
                current['text'] += ' ' + next_seg['text']

                # Merge words if present
                if 'words' in current and 'words' in next_seg:
                    current['words'].extend(next_seg['words'])
            else:
                merged.append(current)
                current = next_seg.copy()

        merged.append(current)
        return merged

    def _filter_short_segments(self, segments: List[Dict]) -> List[Dict]:
        """Remove very short segments"""
        return [
            s for s in segments
            if (s['end'] - s['start']) >= self.min_segment_duration
        ]

    def _add_pause_info(self, segments: List[Dict]) -> List[Dict]:
        """Add pause information to segments"""
        for i, segment in enumerate(segments):
            # Pause before segment
            if i > 0:
                segment['pause_before'] = segment['start'] - segments[i - 1]['end']
            else:
                segment['pause_before'] = 0

            # Pause after segment
            if i < len(segments) - 1:
                segment['pause_after'] = segments[i + 1]['start'] - segment['end']
            else:
                segment['pause_after'] = 0

        return segments

    def calculate_pause_ratio(self, segments: List[Dict], total_duration: float) -> float:
        """
        Calculate Pause Ratio = PauseDuration / TotalDuration (PDF Section 1.2)

        Args:
            segments: List of segments
            total_duration: Total audio duration

        Returns:
            Pause ratio (0-1)
        """
        if not segments or total_duration == 0:
            return 0

        # Calculate total pause duration
        pause_duration = 0

        # Pauses between segments
        for i in range(len(segments) - 1):
            gap = segments[i + 1]['start'] - segments[i]['end']
            if gap > self.pause_threshold:
                pause_duration += gap

        # Pauses within segments (from word gaps)
        for segment in segments:
            if 'words' in segment and len(segment['words']) > 1:
                for i in range(len(segment['words']) - 1):
                    gap = segment['words'][i + 1]['start'] - segment['words'][i]['end']
                    if gap > self.pause_threshold:
                        pause_duration += gap

        # Pause Ratio = PauseDuration / TotalDuration (PDF formula)
        return pause_duration / total_duration