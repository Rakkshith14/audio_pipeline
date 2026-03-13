# src/transcription/whisper_transcriber.py

import whisper
import torch
import numpy as np
from pathlib import Path
import time
import json
from typing import Optional, Dict, List, Union
import warnings

warnings.filterwarnings("ignore", category=UserWarning)


class WhisperTranscriber:
    """
    Main Whisper transcription class with word-level timestamps
    Supports multiple model sizes and languages
    """

    # Available model sizes and their characteristics
    MODEL_SIZES = {
        'tiny': {'params': '39M', 'speed': 'fastest', 'recommended': 'quick tests'},
        'base': {'params': '74M', 'speed': 'very fast', 'recommended': 'default'},
        'small': {'params': '244M', 'speed': 'fast', 'recommended': 'better accuracy'},
        'medium': {'params': '769M', 'speed': 'medium', 'recommended': 'high accuracy'},
        'large': {'params': '1550M', 'speed': 'slow', 'recommended': 'maximum accuracy'},
        'large-v2': {'params': '1550M', 'speed': 'slow', 'recommended': 'best for English'},
        'large-v3': {'params': '1550M', 'speed': 'slow', 'recommended': 'latest model'}
    }

    def __init__(self, model_size='base', device=None, compute_dtype='float16',
                 download_root='models/whisper_cache', language='en',
                 task='transcribe', verbose=False):
        """
        Initialize Whisper transcriber

        Args:
            model_size: Whisper model size (tiny/base/small/medium/large)
            device: 'cuda' or 'cpu' (auto-detected if None)
            compute_dtype: 'float16' (faster) or 'float32' (more accurate)
            download_root: Path to cache models
            language: Source language code (e.g., 'en', 'es', 'fr')
            task: 'transcribe' or 'translate'
            verbose: Print detailed logs
        """
        self.model_size = model_size
        self.language = language
        self.task = task
        self.verbose = verbose
        self.download_root = Path(download_root)
        self.download_root.mkdir(parents=True, exist_ok=True)

        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        # Set compute type
        self.compute_dtype = compute_dtype
        if self.device == 'cpu':
            self.compute_dtype = 'float32'

        # Print model info
        if self.verbose:
            print(f"🎙️ Initializing Whisper {model_size} on {self.device}")
            print(f"   Model info: {self.MODEL_SIZES.get(model_size, {})}")
            print(f"   Language: {language}")
            print(f"   Compute dtype: {self.compute_dtype}")

        # Load model
        self._load_model()

    def _load_model(self):
        """Load Whisper model from cache or download"""
        try:
            start_time = time.time()

            self.model = whisper.load_model(
                self.model_size,
                device=self.device,
                download_root=str(self.download_root)
            )

            load_time = time.time() - start_time

            if self.verbose:
                print(f"✅ Model loaded in {load_time:.2f}s")

        except Exception as e:
            print(f"❌ Failed to load Whisper model: {e}")
            raise

    def transcribe(self, audio_input, word_timestamps=True, **kwargs):
        """
        Transcribe audio using Whisper

        Args:
            audio_input: Path to audio file OR numpy array of audio samples
            word_timestamps: Whether to include word-level timestamps
            **kwargs: Additional Whisper options (temperature, compression_ratio_threshold, etc.)

        Returns:
            dict: Transcription result with segments and word timestamps
        """
        if self.verbose:
            print(f"\n🎤 Transcribing audio...")
            start_time = time.time()

        # Prepare options
        transcribe_options = {
            'language': self.language,
            'task': self.task,
            'fp16': self.compute_dtype == 'float16',
            'word_timestamps': word_timestamps,
            **kwargs
        }

        try:
            # Run transcription
            result = self.model.transcribe(
                audio_input,
                **transcribe_options
            )

            # Add metadata
            result['metadata'] = {
                'model': self.model_size,
                'language': self.language,
                'device': self.device,
                'word_timestamps': word_timestamps
            }

            if self.verbose:
                elapsed = time.time() - start_time
                segments = result.get('segments') or []
                duration = segments[-1].get('end', 0) if segments else 0.0

                print(f"✅ Transcription complete in {elapsed:.2f}s")
                print(f"   Duration: {duration:.2f}s audio")

                if duration > 0:
                    print(f"   Real-time factor: {elapsed / duration:.2f}x")
                else:
                    print("   Real-time factor: N/A (no segments)")

                print(f"   Segments: {len(segments)}")
                print(f"   Detected language: {result.get('language', 'unknown')}")

            return result

        except Exception as e:
            print(f"❌ Transcription failed: {e}")
            raise

    def transcribe_file(self, audio_path: Union[str, Path], **kwargs):
        """
        Transcribe audio file

        Args:
            audio_path: Path to audio file
            **kwargs: Additional options

        Returns:
            dict: Transcription result
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if self.verbose:
            print(f"📁 Transcribing file: {audio_path.name}")

        return self.transcribe(str(audio_path), **kwargs)

    def transcribe_array(self, audio_array: np.ndarray, sample_rate: int, **kwargs):
        """
        Transcribe numpy audio array

        Args:
            audio_array: numpy array of audio samples (int16)
            sample_rate: Sample rate of audio
            **kwargs: Additional options

        Returns:
            dict: Transcription result
        """
        if self.verbose:
            print(f"📊 Transcribing audio array: {len(audio_array)} samples @ {sample_rate}Hz")

        # Convert to float32 and normalize to [-1, 1]
        if audio_array.dtype == np.int16:
            audio_float = audio_array.astype(np.float32) / 32768.0
        else:
            audio_float = audio_array.astype(np.float32)

        # Whisper expects 16kHz audio
        if sample_rate != 16000:
            import librosa
            audio_float = librosa.resample(
                audio_float,
                orig_sr=sample_rate,
                target_sr=16000
            )

        return self.transcribe(audio_float, **kwargs)

    def get_model_info(self):
        """Get information about loaded model"""
        return {
            'model_size': self.model_size,
            'device': self.device,
            'language': self.language,
            'task': self.task,
            'model_details': self.MODEL_SIZES.get(self.model_size, {}),
            'parameters': sum(p.numel() for p in self.model.parameters())
        }

    def save_transcript(self, result: Dict, output_path: Union[str, Path],
                        format='json', include_word_timestamps=True):
        """
        Save transcription result to file

        Args:
            result: Transcription result from transcribe()
            output_path: Path to save file
            format: 'json', 'txt', 'srt', or 'vtt'
            include_word_timestamps: Include word timestamps in JSON
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == 'json':
            # Save as JSON
            output = {
                'text': result['text'],
                'language': result.get('language'),
                'segments': []
            }

            for segment in result['segments']:
                seg_data = {
                    'id': segment['id'],
                    'start': segment['start'],
                    'end': segment['end'],
                    'text': segment['text']
                }

                if include_word_timestamps and 'words' in segment:
                    seg_data['words'] = [
                        {
                            'word': w['word'],
                            'start': w['start'],
                            'end': w['end'],
                            'probability': w.get('probability', 1.0)
                        }
                        for w in segment['words']
                    ]

                output['segments'].append(seg_data)

            with open(output_path.with_suffix('.json'), 'w', encoding='utf-8') as f:
                json.dump(output, f, indent=2, ensure_ascii=False)

        elif format == 'txt':
            # Save as plain text
            with open(output_path.with_suffix('.txt'), 'w', encoding='utf-8') as f:
                f.write(result['text'])

        elif format == 'srt':
            # Save as SRT subtitles
            with open(output_path.with_suffix('.srt'), 'w', encoding='utf-8') as f:
                for i, segment in enumerate(result['segments'], 1):
                    start = self._format_timestamp(segment['start'])
                    end = self._format_timestamp(segment['end'])
                    f.write(f"{i}\n{start} --> {end}\n{segment['text'].strip()}\n\n")

        elif format == 'vtt':
            # Save as VTT subtitles
            with open(output_path.with_suffix('.vtt'), 'w', encoding='utf-8') as f:
                f.write("WEBVTT\n\n")
                for segment in result['segments']:
                    start = self._format_timestamp(segment['start'])
                    end = self._format_timestamp(segment['end'])
                    f.write(f"{start} --> {end}\n{segment['text'].strip()}\n\n")

        if self.verbose:
            print(f"💾 Transcript saved to {output_path}.{format}")

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds as SRT/VTT timestamp"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        millis = int((secs - int(secs)) * 1000)

        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{int(secs):02d},{millis:03d}"
        else:
            return f"{minutes:02d}:{int(secs):02d},{millis:03d}"