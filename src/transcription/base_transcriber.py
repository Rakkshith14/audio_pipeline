from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional


class BaseTranscriber(ABC):
    """Abstract base class for transcription providers."""

    transcriber_type: str = "base"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or self._get_api_key_from_env()

    @abstractmethod
    def _get_api_key_from_env(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def transcribe_file(self, audio_path: str, **kwargs) -> Dict:
        """
        Return a Whisper-compatible dict:
        {
          "text": str,
          "segments": [{"id": int, "start": float, "end": float, "text": str, "words": [{"word": str, "start": float, "end": float, "probability": float}]}],
          "language": str
        }
        """
        raise NotImplementedError

