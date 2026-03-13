# src/utils/text_utils.py

import re
from typing import List, Optional
import unicodedata


class TextUtils:
    """Utility functions for text processing"""

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize text for comparison"""
        # Convert to lowercase
        text = text.lower()

        # Remove extra whitespace
        text = ' '.join(text.split())

        # Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)

        # Normalize unicode
        text = unicodedata.normalize('NFKD', text)

        return text.strip()

    @staticmethod
    def split_into_sentences(text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    @staticmethod
    def count_syllables(word: str) -> int:
        """Estimate syllable count in a word"""
        word = word.lower()

        # Count vowel groups
        vowels = 'aeiouy'
        count = 0
        prev_is_vowel = False

        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_is_vowel:
                count += 1
            prev_is_vowel = is_vowel

        # Adjust for silent e
        if word.endswith('e') and count > 1:
            count -= 1

        return max(1, count)

    @staticmethod
    def calculate_readability(text: str) -> Dict:
        """Calculate readability scores"""
        sentences = TextUtils.split_into_sentences(text)
        words = text.split()

        if not sentences or not words:
            return {}

        # Average words per sentence
        avg_words_per_sentence = len(words) / len(sentences)

        # Average syllables per word
        total_syllables = sum(TextUtils.count_syllables(w) for w in words)
        avg_syllables_per_word = total_syllables / len(words)

        # Flesch Reading Ease
        flesch = 206.835 - (1.015 * avg_words_per_sentence) - (84.6 * avg_syllables_per_word)

        # Flesch-Kincaid Grade Level
        fk_grade = (0.39 * avg_words_per_sentence) + (11.8 * avg_syllables_per_word) - 15.59

        return {
            'flesch_reading_ease': flesch,
            'flesch_kincaid_grade': fk_grade,
            'avg_words_per_sentence': avg_words_per_sentence,
            'avg_syllables_per_word': avg_syllables_per_word,
            'total_sentences': len(sentences),
            'total_words': len(words)
        }

    @staticmethod
    def find_duplicates(words: List[str], min_length=3) -> List[tuple]:
        """Find repeated words or phrases"""
        from collections import Counter

        # Find repeated words
        word_counts = Counter(words)
        duplicates = [(word, count) for word, count in word_counts.items()
                      if count > 1 and len(word) >= min_length]

        return sorted(duplicates, key=lambda x: x[1], reverse=True)

    @staticmethod
    def calculate_lexical_diversity(words: List[str]) -> float:
        """Calculate lexical diversity (unique words / total words)"""
        if not words:
            return 0
        return len(set(words)) / len(words)