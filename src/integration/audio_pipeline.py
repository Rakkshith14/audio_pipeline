# src/integration/audio_pipeline.py

import time
import yaml
import os
from pathlib import Path
from typing import Optional, Dict, Union
import numpy as np

from ..capture.live_recorder import LiveAudioRecorder
from ..preprocessing.preprocess import AudioPreprocessor
from ..transcription.word_timestamp_extractor import WordTimestampExtractor
from ..transcription.segment_processor import SegmentProcessor
from ..transcription.word_counter import WordCounter
from ..acoustic_features.feature_extractor import AcousticFeatureExtractor
from .metrics_integrator import MetricsIntegrator
from .event_detector import EventDetector
from ..output.json_builder import AudioJSONBuilder
from ..transcription.transcription_factory import TranscriberFactory


class AudioPipeline:
    """
    Main audio pipeline orchestrator

    Integrates all phases:
    - Phase 1: Audio capture & preprocessing
    - Phase 2: Transcription
    - Phase 3: Acoustic feature extraction
    - Phase 4: Integration & event detection
    """

    def __init__(self, config_path: str = "config/pipeline_config.yaml"):
        """
        Initialize audio pipeline

        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        print("🚀 Initializing Audio Pipeline...")

        # Phase 1: Preprocessing
        self.preprocessor = AudioPreprocessor(
            target_sr=self.config['audio']['sample_rate']
        )

        # Phase 2: Transcription (configurable provider)
        self.transcriber = self._initialize_transcriber()
        self.word_extractor = WordTimestampExtractor(
            pause_threshold=self.config['timing']['pause_threshold']
        )
        self.segment_processor = SegmentProcessor(
            pause_threshold=self.config['timing']['pause_threshold']
        )
        self.word_counter = WordCounter()

        # Phase 3: Acoustic features
        self.feature_extractor = AcousticFeatureExtractor(
            sample_rate=self.config['audio']['sample_rate'],
            frame_length=self.config['audio']['frame_length'],
            hop_length=self.config['audio']['hop_length']
        )

        # Phase 4: Integration
        self.metrics_integrator = MetricsIntegrator(self.config)
        self.event_detector = EventDetector(self.config)
        self.json_builder = AudioJSONBuilder(self.config)

        print("✅ Pipeline initialized")

    def _initialize_transcriber(self):
        trans_cfg = self.config.get("transcription", {}) or {}
        provider = (os.getenv("TRANSCRIPTION_PROVIDER") or trans_cfg.get("provider") or "whisper").strip().lower()

        print(f"🎙️ Transcriber provider: {provider}")

        if provider == "whisper":
            return TranscriberFactory.create("whisper", trans_cfg)
        if provider == "assemblyai":
            return TranscriberFactory.create("assemblyai", trans_cfg.get("assemblyai", {}))
        if provider == "deepgram":
            return TranscriberFactory.create("deepgram", trans_cfg.get("deepgram", {}))

        print(f"⚠️ Unknown provider '{provider}', falling back to whisper")
        return TranscriberFactory.create("whisper", trans_cfg)

    def _transcribe_with_fallback(self, audio_path: str) -> Dict:
        fallback_cfg = self.config.get("fallback", {}) or {}
        enable_fallback = bool(fallback_cfg.get("enable_fallback", True))
        fallback_provider = (fallback_cfg.get("fallback_provider") or "whisper").strip().lower()
        max_retries = int(fallback_cfg.get("max_retries", 1))

        last_err = None
        for _ in range(max_retries):
            try:
                # Pass provider-specific options if available
                trans_cfg = self.config.get("transcription", {}) or {}
                provider = (os.getenv("TRANSCRIPTION_PROVIDER") or trans_cfg.get("provider") or "whisper").strip().lower()

                if provider == "assemblyai":
                    opts = trans_cfg.get("assemblyai", {}) or {}
                    return self.transcriber.transcribe_file(audio_path, **opts)
                if provider == "deepgram":
                    opts = trans_cfg.get("deepgram", {}) or {}
                    return self.transcriber.transcribe_file(audio_path, **opts)

                # WhisperTranscriber doesn't accept config keys like model_size here.
                return self.transcriber.transcribe_file(audio_path)
            except Exception as e:
                last_err = e

        if enable_fallback and fallback_provider != getattr(self.transcriber, "transcriber_type", ""):
            print(f"⚠️ Transcription failed; falling back to {fallback_provider}")
            fb = TranscriberFactory.create(fallback_provider, self.config.get("transcription", {}) or {})
            return fb.transcribe_file(audio_path)

        raise last_err

    def process_file(self, audio_path: str) -> Dict:
        """
        Process audio file through complete pipeline

        Args:
            audio_path: Path to audio file

        Returns:
            Complete analysis results
        """
        start_time = time.time()
        print(f"\n📁 Processing file: {audio_path}")

        # Load and preprocess audio
        print("\n🔄 Phase 1: Preprocessing...")
        import librosa
        audio, sr = librosa.load(audio_path, sr=self.config['audio']['sample_rate'], mono=True)
        audio_int16 = (audio * 32767).astype(np.int16)

        # Phase 2: Transcription
        print("\n📝 Phase 2: Transcription...")
        result = self._transcribe_with_fallback(audio_path)
        words = self.word_extractor.extract_from_result(result)

        # Detect filler words
        filler_words, filler_indices, filler_details = self.word_counter._find_filler_words(words)
        filler_index_set = set(filler_indices)
        for idx, w in enumerate(words):
            w["is_filler"] = idx in filler_index_set

        # Phase 3: Acoustic features
        print("\n🎵 Phase 3: Acoustic feature extraction...")
        acoustic_features = self.feature_extractor.extract_all_features(audio_int16, audio_path)

        # Phase 4: Integration
        print("\n🔄 Phase 4: Integration & event detection...")

        # Integrate metrics
        integrated = self.metrics_integrator.integrate(
            acoustic_features=acoustic_features,
            transcription_result=result,
            words=words,
            filler_details=filler_details
        )

        # Detect events using full window objects
        events = self.event_detector.detect_all_events(
            integrated.get('window_objects', [])
        )

        # Build JSON output
        output = self.json_builder.build_output(
            integrated_metrics=integrated,
            events=events,
            transcript=result,
            filler_details=filler_details
        )

        # Add pipeline metadata
        output['pipeline_metadata'] = {
            'processing_time': time.time() - start_time,
            'config_used': self.config['audio']['sample_rate'],
            'phases_completed': ['preprocessing', 'transcription', 'acoustic', 'integration']
        }

        print(f"\n✅ Pipeline complete in {time.time() - start_time:.2f}s")
        print(f"📊 Detected {len(events)} events")

        return output

    def process_live(self, duration_seconds: int = 30) -> Dict:
        """
        Process live audio recording

        Args:
            duration_seconds: Recording duration

        Returns:
            Complete analysis results
        """
        print(f"\n🎤 Recording for {duration_seconds} seconds...")

        # Record audio
        recorder = LiveAudioRecorder(sample_rate=self.config['audio']['sample_rate'])
        recorder.start_recording()

        import time
        time.sleep(duration_seconds)

        audio_int16 = recorder.stop_recording()

        if audio_int16 is None:
            raise ValueError("No audio captured")

        # Save temporary file
        temp_path = "temp_recording.wav"
        from ..utils.audio_utils import save_audio_to_file
        save_audio_to_file(audio_int16, self.config['audio']['sample_rate'], temp_path)

        # Process the file
        return self.process_file(temp_path)

    def get_summary(self, output: Dict) -> Dict:
        """Get quick summary of results"""
        return {
            'duration': output['metadata']['duration_seconds'],
            'confidence': output['behavioral_indices']['audio_confidence'],
            'engagement': output['behavioral_indices']['audio_engagement'],
            'nervousness': output['behavioral_indices']['audio_nervousness'],
            'wpm': output['timing_metrics']['wpm'],
            'filler_ratio': output['timing_metrics']['filler_ratio_raw'],
            'events_detected': len(output['timestamp_events']),
            'quality': output['metadata']['audio_quality']
        }