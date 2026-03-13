from __future__ import annotations

import os
from typing import Dict, Optional, Any, List

from dotenv import load_dotenv

from .base_transcriber import BaseTranscriber


class AssemblyAITranscriber(BaseTranscriber):
    transcriber_type = "assemblyai"

    def __init__(self, api_key: Optional[str] = None):
        load_dotenv()
        super().__init__(api_key=api_key)

        try:
            import assemblyai as aai
        except Exception as e:
            raise ImportError(
                "AssemblyAI dependency missing. Install with: pip install assemblyai"
            ) from e

        self._aai = aai
        self._aai.settings.api_key = self.api_key
        self._transcriber = aai.Transcriber()

    def _get_api_key_from_env(self) -> str:
        api_key = os.getenv("ASSEMBLYAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "ASSEMBLYAI_API_KEY is not set. Create a .env file (see .env.example) "
                "or set it in your environment."
            )
        return api_key

    def transcribe_file(self, audio_path: str, **kwargs) -> Dict:
        aai = self._aai

        config = aai.TranscriptionConfig(
            punctuate=True,
            format_text=True,
            speaker_labels=bool(kwargs.get("speaker_detection", False)),
            language_detection=bool(kwargs.get("language_detection", True)),
        )

        transcript = self._transcriber.transcribe(str(audio_path), config=config)
        if transcript.status == aai.TranscriptStatus.error:
            raise RuntimeError(f"AssemblyAI error: {transcript.error}")

        return self._standardize_output(transcript)

    def _standardize_output(self, transcript: Any) -> Dict:
        # AssemblyAI timestamps are in ms.
        words: List[Dict] = []

        # Prefer word-level list if available
        if getattr(transcript, "words", None):
            for w in transcript.words:
                words.append(
                    {
                        "word": (w.text or "").strip(),
                        "start": (w.start or 0) / 1000.0,
                        "end": (w.end or 0) / 1000.0,
                        "probability": float(getattr(w, "confidence", 1.0) or 1.0),
                    }
                )

        # Fallback: no words provided
        text = (getattr(transcript, "text", "") or "").strip()
        seg_start = words[0]["start"] if words else 0.0
        seg_end = words[-1]["end"] if words else 0.0

        return {
            "text": text,
            "segments": [
                {
                    "id": 0,
                    "start": float(seg_start),
                    "end": float(seg_end),
                    "text": text,
                    "words": words,
                }
            ],
            "language": getattr(transcript, "language_code", None) or "en",
        }

