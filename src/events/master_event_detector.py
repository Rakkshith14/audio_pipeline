# src/events/master_event_detector.py

from typing import List, Dict, Optional
import numpy as np
from .event_detector import DetectedEvent, EventType
from .fumble_detector import FumbleSpikeDetector
from .monotone_detector import MonotoneDetector
from .pause_detector import ExcessivePauseDetector
from .rapid_speech_detector import RapidSpeechDetector
from .instability_detector import VocalInstabilityDetector
from .adaptive_detector import AdaptiveSpikeDetector
from ..windowing.window_features import WindowFeatures


class MasterEventDetector:
    """
    Master event detector combining all detectors

    Coordinates all event detection from PDF Section 4
    """

    def __init__(self, config: Dict):
        """
        Initialize master event detector

        Args:
            config: Complete pipeline configuration
        """
        self.config = config

        # Initialize all detectors
        self.detectors = {
            'fumble': FumbleSpikeDetector(config),
            'monotone': MonotoneDetector(config),
            'pause': ExcessivePauseDetector(config),
            'rapid': RapidSpeechDetector(config),
            'instability': VocalInstabilityDetector(config),
            'adaptive': AdaptiveSpikeDetector(config)
        }

        self.events: List[DetectedEvent] = []

    def detect_all_events(self, windows: List[WindowFeatures]) -> List[DetectedEvent]:
        """
        Detect all events from windows

        Args:
            windows: List of window features

        Returns:
            List of all detected events
        """
        all_events = []

        # Run each detector
        for name, detector in self.detectors.items():
            events = detector.detect(windows)
            all_events.extend(events)
            print(f"   {name}: {len(events)} events")

        # Sort by time
        all_events.sort(key=lambda x: x.time_start)

        # Merge overlapping events
        all_events = self._merge_overlapping_events(all_events)

        self.events = all_events
        return all_events

    def detect_events_with_context(self,
                                   windows: List[WindowFeatures],
                                   context_windows: int = 2) -> List[DetectedEvent]:
        """
        Detect events with context awareness

        Args:
            windows: List of window features
            context_windows: Number of windows before/after for context

        Returns:
            List of events with context
        """
        events = self.detect_all_events(windows)

        # Add context to each event
        for event in events:
            event.details['context'] = self._get_event_context(
                windows, event, context_windows
            )

        return events

    def get_event_timeline(self, events: Optional[List[DetectedEvent]] = None) -> Dict:
        """Get timeline of events for visualization"""
        if events is None:
            events = self.events

        timeline = {
            'timestamps': [],
            'events': [],
            'types': [],
            'severities': []
        }

        for event in events:
            timeline['timestamps'].append((event.time_start + event.time_end) / 2)
            timeline['events'].append(event.event_type.value)
            timeline['types'].append(event.event_type.value)
            timeline['severities'].append(event.severity.value)

        return timeline

    def get_event_summary(self, events: Optional[List[DetectedEvent]] = None) -> Dict:
        """Get summary of detected events"""
        if events is None:
            events = self.events

        if not events:
            return {'total_events': 0}

        # Count by type
        type_counts = {}
        severity_counts = {'low': 0, 'medium': 0, 'high': 0, 'critical': 0}

        for event in events:
            type_counts[event.event_type.value] = type_counts.get(event.event_type.value, 0) + 1
            severity_counts[event.severity.value] += 1

        # Find time ranges
        times = [(e.time_start, e.time_end) for e in events]
        start_times = [t[0] for t in times]
        end_times = [t[1] for t in times]

        return {
            'total_events': len(events),
            'by_type': type_counts,
            'by_severity': severity_counts,
            'time_range': {
                'first_event': min(start_times) if start_times else None,
                'last_event': max(end_times) if end_times else None,
                'total_duration': max(end_times) - min(start_times) if start_times else 0
            },
            'event_density': len(events) / (max(end_times) - min(start_times)) if start_times else 0
        }

    def _merge_overlapping_events(self, events: List[DetectedEvent]) -> List[DetectedEvent]:
        """Merge events that overlap in time"""
        if len(events) < 2:
            return events

        merged = []
        current = events[0]

        for event in events[1:]:
            if event.time_start <= current.time_end:
                # Overlapping - merge
                current.time_end = max(current.time_end, event.time_end)
                current.severity = max(current.severity.value, event.severity.value)
                current.details['merged_events'] = current.details.get('merged_events', [current.event_type.value]) + [
                    event.event_type.value]
            else:
                merged.append(current)
                current = event

        merged.append(current)
        return merged

    def _get_event_context(self,
                           windows: List[WindowFeatures],
                           event: DetectedEvent,
                           context_windows: int) -> Dict:
        """Get context around an event"""
        # Find window index
        window_indices = [i for i, w in enumerate(windows) if w.window_id == event.window_id]
        if not window_indices:
            return {}

        idx = window_indices[0]

        # Get surrounding windows
        start_idx = max(0, idx - context_windows)
        end_idx = min(len(windows), idx + context_windows + 1)

        context = []
        for i in range(start_idx, end_idx):
            w = windows[i]
            context.append({
                'time': f"{w.start_time:.1f}-{w.end_time:.1f}",
                'fumble_score': w.fumble_score,
                'pitch_var': w.pitch_variance_norm,
                'filler_density': w.filler_density,
                'pause_ratio': w.pause_ratio
            })

        return {
            'pre_event': context[:context_windows],
            'event_window': context[context_windows:context_windows + 1],
            'post_event': context[context_windows + 1:],
            'trend': self._calculate_trend(context)
        }

    def _calculate_trend(self, context: List[Dict]) -> str:
        """Calculate trend from context"""
        if len(context) < 3:
            return 'unknown'

        scores = [c['fumble_score'] for c in context]

        if scores[-1] > scores[0] * 1.2:
            return 'increasing'
        elif scores[-1] < scores[0] * 0.8:
            return 'decreasing'
        else:
            return 'stable'