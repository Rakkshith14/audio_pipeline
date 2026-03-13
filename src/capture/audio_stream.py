# src/capture/audio_stream.py

import numpy as np
import threading
import time
from collections import deque
from .live_recorder import LiveAudioRecorder


class AudioStreamBuffer:
    def __init__(self, max_buffer_seconds=30, sample_rate=16000):
        """
        Circular buffer for real-time audio streaming

        Args:
            max_buffer_seconds: Maximum seconds to keep in buffer
            sample_rate: Audio sample rate
        """
        self.sample_rate = sample_rate
        self.max_buffer_size = max_buffer_seconds * sample_rate
        self.buffer = deque(maxlen=self.max_buffer_size)
        self.speech_buffer = deque(maxlen=self.max_buffer_size)  # For VAD-tagged audio
        self.lock = threading.Lock()

    def add_audio(self, audio_chunk, is_speech=False):
        """Add audio chunk to buffer with optional speech flag"""
        with self.lock:
            self.buffer.extend(audio_chunk)
            if is_speech:
                self.speech_buffer.extend(audio_chunk)

    def get_audio(self, duration_seconds=None, speech_only=False):
        """Get audio from buffer"""
        with self.lock:
            source_buffer = self.speech_buffer if speech_only else self.buffer

            if duration_seconds:
                samples_needed = int(duration_seconds * self.sample_rate)
                if len(source_buffer) >= samples_needed:
                    return np.array(list(source_buffer)[-samples_needed:])
                else:
                    return np.array(list(source_buffer))
            else:
                return np.array(list(source_buffer))

    def clear(self):
        """Clear buffer"""
        with self.lock:
            self.buffer.clear()
            self.speech_buffer.clear()

    def get_duration(self, speech_only=False):
        """Get current buffer duration in seconds"""
        source_buffer = self.speech_buffer if speech_only else self.buffer
        return len(source_buffer) / self.sample_rate

    def get_speech_ratio(self):
        """Get ratio of speech in buffer"""
        with self.lock:
            if len(self.buffer) == 0:
                return 0
            return len(self.speech_buffer) / len(self.buffer)


class RealtimeAudioProcessor:
    def __init__(self, device_index=None, sample_rate=16000, chunk_size=1024,
                 use_vad=True):
        """
        Real-time audio processor with buffering

        Args:
            device_index: Microphone device index
            sample_rate: Target sample rate
            chunk_size: Frames per buffer
            use_vad: Enable voice activity detection
        """
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size

        self.recorder = LiveAudioRecorder(
            device_index=device_index,
            sample_rate=sample_rate,
            chunk_size=chunk_size,
            use_vad=use_vad
        )
        self.buffer = AudioStreamBuffer(sample_rate=sample_rate)
        self.processing_callbacks = []

        # For real-time metrics
        self.current_speech_state = False
        self.last_speech_time = 0

    def add_processing_callback(self, callback):
        """Add callback for real-time processing"""
        self.processing_callbacks.append(callback)

    def _audio_handler(self, audio_chunk, is_speech, confidence):
        """Handle incoming audio chunks"""
        # Update state
        self.current_speech_state = is_speech
        if is_speech:
            self.last_speech_time = time.time()

        # Add to buffer with speech flag
        self.buffer.add_audio(audio_chunk, is_speech)

        # Call all processing callbacks
        for callback in self.processing_callbacks:
            try:
                callback(audio_chunk, is_speech, confidence, self.buffer)
            except Exception as e:
                print(f"Callback error: {e}")

    def start_stream(self):
        """Start real-time audio stream"""
        self.recorder.start_recording(callback=self._audio_handler)
        print("🔴 Real-time audio stream started")

    def stop_stream(self):
        """Stop audio stream"""
        audio_data = self.recorder.stop_recording()
        print("⏹️ Audio stream stopped")
        return audio_data

    def get_current_buffer(self, seconds=None, speech_only=False):
        """Get current buffer content"""
        return self.buffer.get_audio(seconds, speech_only)

    def is_speaking(self):
        """Check if user is currently speaking"""
        return self.current_speech_state

    def get_audio_level(self):
        """Get current audio level for visualization"""
        return self.recorder.get_audio_level()

    def get_stats(self):
        """Get processing statistics"""
        return {
            "speaking": self.current_speech_state,
            "buffer_duration": self.buffer.get_duration(),
            "speech_ratio": self.buffer.get_speech_ratio(),
            "recorder_stats": self.recorder.get_speech_stats()
        }