from __future__ import annotations

import os
from typing import Dict, Optional, List

from dotenv import load_dotenv

from .base_transcriber import BaseTranscriber


class DeepgramTranscriber(BaseTranscriber):
    transcriber_type = "deepgram"

    def __init__(self, api_key: Optional[str] = None):
        load_dotenv()
        super().__init__(api_key=api_key)

    def _get_api_key_from_env(self) -> str:
        api_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "DEEPGRAM_API_KEY is not set. Create a .env file (see .env.example) "
                "or set it in your environment."
            )
        return api_key

    def transcribe_file(self, audio_path: str, **kwargs) -> Dict:
        # Use Deepgram REST API via aiohttp to avoid SDK version drift.
        try:
            import aiohttp
        except Exception as e:
            raise ImportError(
                "aiohttp dependency missing. Install with: pip install aiohttp"
            ) from e

        punctuate = bool(kwargs.get("punctuate", True))
        diarize = bool(kwargs.get("speaker_detection", False))
        model = kwargs.get("model", "nova-2")
        language = kwargs.get("language", "en")

        # Build request URL
        params = []
        if punctuate:
            params.append("punctuate=true")
        if diarize:
            params.append("diarize=true")
        if model:
            params.append(f"model={model}")
        if language:
            params.append(f"language={language}")
        params.append("utterances=true")
        params.append("words=true")
        url = "https://api.deepgram.com/v1/listen" + ("?" + "&".join(params) if params else "")

        async def _run() -> Dict:
            headers = {"Authorization": f"Token {self.api_key}"}
            async with aiohttp.ClientSession() as session:
                with open(audio_path, "rb") as f:
                    data = f.read()
                async with session.post(url, headers=headers, data=data) as resp:
                    if resp.status >= 400:
                        text = await resp.text()
                        raise RuntimeError(f"Deepgram error {resp.status}: {text}")
                    return await resp.json()

        # Execute async without requiring caller to manage event loop
        import asyncio

        try:
            response = asyncio.run(_run())
        except RuntimeError:
            # If already in an event loop (rare for CLI), create a new loop
            loop = asyncio.new_event_loop()
            try:
                response = loop.run_until_complete(_run())
            finally:
                loop.close()

        return self._standardize_output(response)

    def _standardize_output(self, response: Dict) -> Dict:
        # Deepgram: results.channels[0].alternatives[0].words
        alt = (
            response.get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])[0]
        )
        dg_words = alt.get("words", []) or []

        words: List[Dict] = [
            {
                "word": (w.get("word") or "").strip(),
                "start": float(w.get("start", 0.0)),
                "end": float(w.get("end", 0.0)),
                "probability": float(w.get("confidence", 1.0)),
            }
            for w in dg_words
            if (w.get("word") or "").strip()
        ]

        text = (alt.get("transcript") or "").strip()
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
            "language": (response.get("results", {}) or {}).get("language", "en") or "en",
        }

