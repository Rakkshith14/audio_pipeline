# src/capture/simple_vad.py

import numpy as np
from collections import deque


class SimpleVAD:
    def __init__(self, sample_rate=16000, frame_ms=30, threshold_db=-30,
                 adaptive=True, history_seconds=2):
        """
        Simple energy-based Voice Activity Detection
        No external dependencies, pure numpy

        Args:
            sample_rate: Audio sample rate (Hz)
            frame_ms: Frame size in milliseconds for detection
            threshold_db: Energy threshold in dB (default -30dB)
            adaptive: Use adaptive threshold based on noise floor
            history_seconds: Seconds of history to keep for adaptive threshold
        """
        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * frame_ms / 1000)
        self.threshold_db = threshold_db
        self.adaptive = adaptive

        # Convert dB to amplitude threshold
        # 0 dB = 32768 (max int16), -30dB = 1032 amplitude
        self.base_threshold = 10 ** (threshold_db / 20) * 32768

        # For adaptive threshold
        self.energy_history = deque(maxlen=int(history_seconds * 1000 / frame_ms))
        self.noise_floor = self.base_threshold
        self.speech_history = deque(maxlen=10)  # Last 10 speech decisions

        # State tracking
        self.speech_detected = False
        self.speech_frames_count = 0
        self.silence_frames_count = 0

        # Hangover (prevent chopping)
        self.hangover_frames = 5  # Keep speech state for N frames after energy drops

    def calculate_energy(self, audio_chunk):
        """
        Calculate RMS energy of audio chunk

        Args:
            audio_chunk: numpy array of int16 samples
        Returns:
            float: RMS energy value
        """
        if len(audio_chunk) == 0:
            return 0

        # Convert to float for accurate calculation
        audio_float = audio_chunk.astype(np.float32)

        # Calculate RMS
        rms = np.sqrt(np.mean(audio_float ** 2))

        return rms

    def calculate_energy_db(self, audio_chunk):
        """
        Calculate energy in dB

        Args:
            audio_chunk: numpy array of int16 samples
        Returns:
            float: Energy in dBFS
        """
        rms = self.calculate_energy(audio_chunk)

        if rms <= 0:
            return -100  # Negative infinity dB

        # Convert to dB (relative to max int16)
        db = 20 * np.log10(rms / 32768)

        return db

    def update_noise_floor(self, current_energy):
        """
        Update adaptive noise floor estimation
        Assumes bottom 20% of recent energies is noise
        """
        if len(self.energy_history) > 20:
            # Use percentile for noise estimation
            self.noise_floor = np.percentile(list(self.energy_history), 20)
        else:
            # Exponential moving average during warmup
            alpha = 0.1
            self.noise_floor = (1 - alpha) * self.noise_floor + alpha * current_energy

    def is_speech(self, audio_chunk, return_confidence=False):
        """
        Detect if chunk contains speech based on energy

        Args:
            audio_chunk: numpy array of int16 samples
            return_confidence: If True, return (bool, float) confidence

        Returns:
            bool or (bool, float): Speech detection result
        """
        if len(audio_chunk) < self.frame_size:
            # Pad if chunk is too small
            audio_chunk = np.pad(audio_chunk, (0, self.frame_size - len(audio_chunk)))

        # Calculate energy
        energy = self.calculate_energy(audio_chunk)
        self.energy_history.append(energy)

        # Update adaptive threshold
        if self.adaptive:
            self.update_noise_floor(energy)
            # Speech threshold: noise floor + 10dB (3.16x in linear)
            threshold = max(self.base_threshold, self.noise_floor * 3.16)
        else:
            threshold = self.base_threshold

        # Calculate confidence (0-1)
        if energy > 0:
            # Sigmoid-like confidence based on energy ratio
            ratio = energy / threshold
            if ratio < 0.5:
                confidence = 0
            elif ratio > 2:
                confidence = 1
            else:
                confidence = (ratio - 0.5) / 1.5
        else:
            confidence = 0

        # Simple threshold detection
        speech_now = energy > threshold

        # Apply hangover to smooth detection
        if speech_now:
            self.speech_frames_count += 1
            self.silence_frames_count = 0
            self.speech_detected = True
        else:
            self.silence_frames_count += 1
            if self.silence_frames_count > self.hangover_frames:
                self.speech_detected = False
                self.speech_frames_count = 0

        # Store decision
        self.speech_history.append(self.speech_detected)

        if return_confidence:
            return self.speech_detected, min(confidence, 1.0)

        return self.speech_detected

    def get_speech_segments(self, audio, min_segment_duration=0.5, merge_gap=0.3):
        """
        Find speech segments in entire audio file

        Args:
            audio: numpy array of int16 samples
            min_segment_duration: Minimum speech segment duration in seconds
            merge_gap: Merge segments closer than this gap (seconds)

        Returns:
            list: List of (start_sec, end_sec) speech segments
        """
        if len(audio) == 0:
            return []

        # Process in frames
        frame_hop = self.frame_size // 2  # 50% overlap
        speech_frames = []

        for i in range(0, len(audio) - self.frame_size, frame_hop):
            frame = audio[i:i + self.frame_size]
            if self.is_speech(frame):
                start_time = i / self.sample_rate
                end_time = (i + self.frame_size) / self.sample_rate
                speech_frames.append((start_time, end_time))

        if not speech_frames:
            return []

        # Merge overlapping/nearby frames
        merged_segments = []
        current_start, current_end = speech_frames[0]

        for start, end in speech_frames[1:]:
            if start <= current_end + merge_gap:
                # Merge if gap is small
                current_end = max(current_end, end)
            else:
                # Check duration before adding
                if current_end - current_start >= min_segment_duration:
                    merged_segments.append((current_start, current_end))
                current_start, current_end = start, end

        # Add last segment
        if current_end - current_start >= min_segment_duration:
            merged_segments.append((current_start, current_end))

        return merged_segments

    def get_speech_ratio(self, audio):
        """
        Calculate ratio of speech to total duration

        Args:
            audio: numpy array of int16 samples
        Returns:
            float: Speech ratio (0-1)
        """
        segments = self.get_speech_segments(audio, min_segment_duration=0.1)

        if not segments:
            return 0

        total_duration = len(audio) / self.sample_rate
        speech_duration = sum(end - start for start, end in segments)

        return speech_duration / total_duration

    def get_energy_profile(self, audio):
        """
        Get energy profile for visualization

        Returns:
            tuple: (times, energies) arrays
        """
        times = []
        energies = []

        frame_hop = self.frame_size // 2
        for i in range(0, len(audio) - self.frame_size, frame_hop):
            frame = audio[i:i + self.frame_size]
            energy = self.calculate_energy(frame)
            times.append(i / self.sample_rate)
            energies.append(energy)

        return np.array(times), np.array(energies)