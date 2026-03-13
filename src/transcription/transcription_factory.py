from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .assembly_transcriber import AssemblyAITranscriber
from .deepgram_transcriber import DeepgramTranscriber
from .whisper_transcriber import WhisperTranscriber


@dataclass(frozen=True)
class TranscriberConfig:
    provider: str = "whisper"  # whisper | assemblyai | deepgram
    whisper: Dict[str, Any] = None
    assemblyai: Dict[str, Any] = None
    deepgram: Dict[str, Any] = None


class TranscriberFactory:
    @staticmethod
    def create(provider: str, config: Optional[Dict[str, Any]] = None):
        provider = (provider or "whisper").strip().lower()
        config = config or {}

        if provider == "whisper":
            wcfg = config.get("whisper", {}) if isinstance(config, dict) else {}
            return WhisperTranscriber(
                model_size=wcfg.get("model_size", "base"),
                device=wcfg.get("device", None),
                language=wcfg.get("language", "en"),
                verbose=bool(wcfg.get("verbose", False)),
            )

        if provider == "assemblyai":
            return AssemblyAITranscriber(api_key=config.get("api_key"))

        if provider == "deepgram":
            return DeepgramTranscriber(api_key=config.get("api_key"))

        raise ValueError(f"Unknown transcription provider: {provider}")

