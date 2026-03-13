# src/integration/event_detector.py

from typing import List, Dict, Optional
import numpy as np
from ..metrics.window_aggregator import WindowData


class EventDetector:
    """
    Detect timestamp-level events from window data

    PDF Section 4: Window-Level Event Triggers
    - High Fumble Spike
    - Excessive Pause Event
    - Rapid Speech Event
    - Monotone Delivery Event
    - Vocal Instability Event
    - Adaptive Spike Detection (2σ from baseline)
    """

    def __init__(self, config: Dict):
        """
        Initialize event detector

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config
        self.event_config = config['event_detection']

    def detect_all_events(self, windows: List[WindowData]) -> List[Dict]:
        """
        Detect all events from window data

        Args:
            windows: List of WindowData objects

        Returns:
            List of detected events with timestamps
        """
        events = []

        # Detect each event type
        events.extend(self.detect_fumble_spikes(windows))
        events.extend(self.detect_excessive_pauses(windows))
        events.extend(self.detect_rapid_speech(windows))
        events.extend(self.detect_monotone_segments(windows))
        events.extend(self.detect_vocal_instability(windows))
        events.extend(self.detect_adaptive_spikes(windows))

        # Sort by time
        events.sort(key=lambda x: x['time_start'])

        return self._merge_adjacent_events(events)

    def _merge_adjacent_events(self, events: List[Dict], max_gap_seconds: float = 0.0) -> List[Dict]:
        """
        Merge overlapping/adjacent events of the same type to avoid
        back-to-back duplicates (common with sliding windows).
        """
        if not events:
            return []

        merged: List[Dict] = []
        for ev in sorted(events, key=lambda x: (x["event_type"], x["time_start"], x["time_end"])):
            if not merged:
                merged.append(ev)
                continue

            prev = merged[-1]
            same_type = prev.get("event_type") == ev.get("event_type")
            overlaps_or_touches = ev["time_start"] <= (prev["time_end"] + max_gap_seconds)

            if same_type and overlaps_or_touches:
                prev["time_end"] = max(prev["time_end"], ev["time_end"])

                # Keep the "most severe" label if they differ
                severity_rank = {"low": 0, "medium": 1, "high": 2}
                if severity_rank.get(ev.get("severity", "medium"), 1) > severity_rank.get(prev.get("severity", "medium"), 1):
                    prev["severity"] = ev.get("severity", prev.get("severity"))

                # Keep the max trigger/score if present
                for k in ("score", "pause_ratio", "pitch_variance", "wpm"):
                    if k in ev:
                        prev[k] = max(prev.get(k, ev[k]), ev[k])

                # Merge details shallowly (prefer prev, fill missing)
                prev_details = prev.get("details", {}) or {}
                ev_details = ev.get("details", {}) or {}
                for dk, dv in ev_details.items():
                    prev_details.setdefault(dk, dv)
                prev["details"] = prev_details
            else:
                merged.append(ev)

        # Restore sort purely by time for output
        merged.sort(key=lambda x: x["time_start"])
        return merged

    def detect_fumble_spikes(self, windows: List[WindowData]) -> List[Dict]:
        """
        Detect high fumble spikes

        PDF Section 4: If FumbleScore_k > 0.60
        """
        events = []
        threshold = self.event_config['fumble_spike']['threshold']

        for window in windows:
            if window.fumble_score > threshold:
                events.append({
                    'time_start': window.start_time,
                    'time_end': window.end_time,
                    'event_type': 'high_fumble_spike',
                    'severity': 'high',
                    'score': window.fumble_score,
                    'threshold': threshold,
                    'details': {
                        'filler_ratio': window.filler_ratio,
                        'pause_ratio': window.pause_ratio,
                        'pitch_variance': window.pitch_variance_norm
                    }
                })

        return events

    def detect_excessive_pauses(self, windows: List[WindowData]) -> List[Dict]:
        """
        Detect excessive pause events

        PDF Section 4: If PauseRatio_k > 0.40
        """
        events = []
        threshold = self.event_config['excessive_pause']['pause_ratio_threshold']

        for window in windows:
            if window.pause_ratio > threshold:
                events.append({
                    'time_start': window.start_time,
                    'time_end': window.end_time,
                    'event_type': 'excessive_pause',
                    'severity': 'medium',
                    'pause_ratio': window.pause_ratio,
                    'threshold': threshold,
                    'details': {
                        'duration': window.duration,
                        'speech_rate': window.speech_rate_wpm
                    }
                })

        return events

    def detect_rapid_speech(self, windows: List[WindowData]) -> List[Dict]:
        """
        Detect rapid speech events

        PDF Section 4: If SpeechRate_k > 180 WPM
        """
        events = []
        threshold = self.event_config['rapid_speech']['wpm_threshold']

        for window in windows:
            if window.speech_rate_wpm > threshold:
                events.append({
                    'time_start': window.start_time,
                    'time_end': window.end_time,
                    'event_type': 'rapid_speech',
                    'severity': 'medium',
                    'wpm': window.speech_rate_wpm,
                    'threshold': threshold,
                    'details': {
                        'words_in_window': len(window.words),
                        'duration': window.duration
                    }
                })

        return events

    def detect_monotone_segments(self, windows: List[WindowData]) -> List[Dict]:
        """
        Detect monotone delivery events

        PDF Section 4: If PitchVarianceNormalized_k < 0.10
        """
        events = []
        threshold = self.event_config['monotone_spike']['threshold']

        for window in windows:
            if window.pitch_variance_norm < threshold and window.is_voiced:
                events.append({
                    'time_start': window.start_time,
                    'time_end': window.end_time,
                    'event_type': 'monotone_segment',
                    'severity': 'medium',
                    'score': window.pitch_variance_norm,
                    'pitch_variance': window.pitch_variance_norm,
                    'threshold': threshold,
                    'details': {
                        'mean_pitch': np.mean(window.pitch_values) if window.pitch_values else 0,
                        'pitch_variance': window.pitch_variance_norm
                    }
                })

        return events

    def detect_vocal_instability(self, windows: List[WindowData]) -> List[Dict]:
        """
        Detect vocal instability spikes

        PDF Section 4: If PitchVarianceNormalized_k > 0.70 OR Jitter > 0.65
        """
        events = []
        pitch_threshold = self.event_config['vocal_instability']['pitch_threshold']
        jitter_threshold = self.event_config['vocal_instability']['jitter_threshold']

        for window in windows:
            reasons = []

            if window.pitch_variance_norm > pitch_threshold:
                reasons.append('high_pitch_variance')

            if window.pitch_jitter > jitter_threshold:
                reasons.append('high_jitter')

            if reasons:
                events.append({
                    'time_start': window.start_time,
                    'time_end': window.end_time,
                    'event_type': 'vocal_instability',
                    'severity': 'high' if len(reasons) > 1 else 'medium',
                    'pitch_variance': window.pitch_variance_norm,
                    'jitter': window.pitch_jitter,
                    'thresholds': {
                        'pitch': pitch_threshold,
                        'jitter': jitter_threshold
                    },
                    'reasons': reasons,
                    'details': {
                        'voiced_ratio': np.sum(np.array(window.pitch_values) > 0) / len(
                            window.pitch_values) if window.pitch_values else 0
                    }
                })

        return events

    def detect_adaptive_spikes(self, windows: List[WindowData]) -> List[Dict]:
        """
        Detect adaptive spikes based on speaker baseline

        PDF Section 4: Delta_k = FumbleScore_k - mean(FumbleScore)
                      If Delta_k > 2σ
        """
        if len(windows) < 3:
            return []

        # Calculate baseline statistics
        fumble_scores = [w.fumble_score for w in windows]
        mean_score = np.mean(fumble_scores)
        std_score = np.std(fumble_scores)

        events = []
        for window in windows:
            delta = window.fumble_score - mean_score

            if delta > 2 * std_score:
                events.append({
                    'time_start': window.start_time,
                    'time_end': window.end_time,
                    'event_type': 'adaptive_fumble_spike',
                    'severity': 'high',
                    'score': window.fumble_score,
                    'delta': delta,
                    'baseline': {
                        'mean': mean_score,
                        'std': std_score
                    },
                    'details': {
                        'z_score': delta / std_score if std_score > 0 else 0
                    }
                })

        return events

    def get_event_summary(self, events: List[Dict]) -> Dict:
        """Get summary of detected events"""
        if not events:
            return {'total_events': 0}

        # Count by type
        type_counts = {}
        severity_counts = {'high': 0, 'medium': 0, 'low': 0}

        for event in events:
            event_type = event['event_type']
            type_counts[event_type] = type_counts.get(event_type, 0) + 1

            severity = event.get('severity', 'medium')
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        return {
            'total_events': len(events),
            'by_type': type_counts,
            'by_severity': severity_counts,
            'first_event': events[0]['time_start'] if events else None,
            'last_event': events[-1]['time_end'] if events else None
        }