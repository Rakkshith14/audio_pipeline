# src/capture/live_recorder.py

import pyaudio
import numpy as np
import threading
import time
from queue import Queue
from .simple_vad import SimpleVAD


class LiveAudioRecorder:
    def __init__(self, device_index=None, sample_rate=16000, chunk_size=1024,
                 channels=1, use_vad=True):
        """
        Initialize live audio recorder with simple energy-based VAD

        Args:
            device_index: Microphone device index (None for default)
            sample_rate: Target sample rate (16kHz recommended)
            chunk_size: Frames per buffer (must be power of 2)
            channels: Number of audio channels (1 for mono)
            use_vad: Whether to use voice activity detection
        """
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels
        self.device_index = device_index
        self.use_vad = use_vad

        self.format = pyaudio.paInt16
        self.p = pyaudio.PyAudio()

        # Initialize simple VAD (no dependencies!)
        self.vad = SimpleVAD(sample_rate=sample_rate, adaptive=True) if use_vad else None

        # Recording state
        self.is_recording = False
        self.is_paused = False
        self.frames = []
        self.audio_queue = Queue()

        # For real-time processing
        self.callback = None

        # Metrics
        self.total_speech_frames = 0
        self.total_silence_frames = 0
        self.current_audio_level = 0

    def start_recording(self, callback=None):
        """Start recording from microphone"""
        if self.is_recording:
            print("Already recording")
            return

        self.callback = callback
        self.is_recording = True
        self.frames = []
        self.total_speech_frames = 0
        self.total_silence_frames = 0

        # Open stream
        self.stream = self.p.open(
            format=self.format,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            input_device_index=self.device_index,
            frames_per_buffer=self.chunk_size,
            stream_callback=self._audio_callback if callback else None
        )

        print(f"🎤 Recording started at {self.sample_rate}Hz...")
        print(f"   VAD: {'Enabled' if self.use_vad else 'Disabled'}")

        if not callback:
            # Start recording thread
            self.record_thread = threading.Thread(target=self._record)
            self.record_thread.daemon = True
            self.record_thread.start()

        # Start level monitoring thread
        self.monitor_thread = threading.Thread(target=self._monitor_levels)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()

    def _record(self):
        """Background recording without callback"""
        while self.is_recording:
            if not self.is_paused:
                try:
                    data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                    self.frames.append(data)

                    # Update VAD if enabled
                    if self.use_vad and self.vad:
                        audio_array = np.frombuffer(data, dtype=np.int16)
                        is_speech = self.vad.is_speech(audio_array)

                        if is_speech:
                            self.total_speech_frames += 1
                        else:
                            self.total_silence_frames += 1

                except Exception as e:
                    print(f"Recording error: {e}")
                    break

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for real-time audio processing"""
        if status:
            print(f"Audio callback status: {status}")

        if self.is_recording and not self.is_paused:
            # Convert to numpy array for processing
            audio_array = np.frombuffer(in_data, dtype=np.int16)

            # Update current audio level
            self.current_audio_level = np.sqrt(np.mean(audio_array.astype(np.float32) ** 2))

            # Apply VAD if enabled
            is_speech = False
            if self.use_vad and self.vad:
                is_speech, confidence = self.vad.is_speech(audio_array, return_confidence=True)

                if is_speech:
                    self.total_speech_frames += 1
                else:
                    self.total_silence_frames += 1

            # Store frame
            self.frames.append(in_data)

            # Call user callback with audio data
            if self.callback:
                self.callback(audio_array, is_speech, confidence if is_speech else 0)

        return (None, pyaudio.paContinue)

    def _monitor_levels(self):
        """Monitor audio levels for visualization"""
        while self.is_recording:
            if self.frames and not self.is_paused:
                try:
                    latest = np.frombuffer(self.frames[-1], dtype=np.int16)
                    self.current_audio_level = np.sqrt(np.mean(latest.astype(np.float32) ** 2))
                except:
                    pass
            time.sleep(0.05)  # 20Hz update

    def stop_recording(self):
        """Stop recording and return audio data"""
        self.is_recording = False

        # Wait for threads to finish
        if hasattr(self, 'record_thread') and self.record_thread.is_alive():
            self.record_thread.join(timeout=2.0)

        if hasattr(self, 'monitor_thread') and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=1.0)

        # Close stream
        if hasattr(self, 'stream'):
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass

        # Combine all frames
        if self.frames:
            audio_data = b''.join(self.frames)
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            duration = len(audio_array) / self.sample_rate

            # Calculate speech ratio if VAD enabled
            speech_ratio = 0
            if self.use_vad and self.total_speech_frames + self.total_silence_frames > 0:
                speech_ratio = self.total_speech_frames / (self.total_speech_frames + self.total_silence_frames)

            print(f"✅ Recording stopped. Captured {duration:.2f} seconds")
            if self.use_vad:
                print(f"   Speech ratio: {speech_ratio:.1%}")

            return audio_array
        else:
            print("⚠️ No audio captured")
            return None

    def pause_recording(self):
        """Pause recording temporarily"""
        self.is_paused = True
        print("⏸️ Recording paused")

    def resume_recording(self):
        """Resume recording"""
        self.is_paused = False
        print("▶️ Recording resumed")

    def get_audio_level(self):
        """Get current audio level normalized 0-1 for visualization"""
        if self.current_audio_level > 0:
            # Normalize to 0-1 (assuming max level ~5000 for normal speech)
            return min(self.current_audio_level / 5000, 1.0)
        return 0

    def get_speech_stats(self):
        """Get speech detection statistics"""
        if not self.use_vad:
            return {"vad_enabled": False}

        total = self.total_speech_frames + self.total_silence_frames
        return {
            "vad_enabled": True,
            "speech_frames": self.total_speech_frames,
            "silence_frames": self.total_silence_frames,
            "speech_ratio": self.total_speech_frames / total if total > 0 else 0
        }

    def __del__(self):
        if hasattr(self, 'stream'):
            try:
                self.stream.close()
            except:
                pass
        self.p.terminate()