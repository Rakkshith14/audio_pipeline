# src/events/event_detector.py

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np
from ..windowing.window_features import WindowFeatures


class EventSeverity(Enum):
    """Event severity levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EventType(Enum):
    """Types of events from PDF Section 4"""
    HIGH_FUMBLE_SPIKE = "high_fumble_spike"
    EXCESSIVE_PAUSE = "excessive_pause"
    RAPID_SPEECH = "rapid_speech"
    MONOTONE_SEGMENT = "monotone_segment"
    VOCAL_INSTABILITY = "vocal_instability"
    ADAPTIVE_SPIKE = "adaptive_fumble_spike"


@dataclass
class DetectedEvent:
    """Event detected in audio"""
    event_type: EventType
    time_start: float
    time_end: float
    severity: EventSeverity
    score: float
    threshold: float
    window_id: int
    details: Dict[str, Any]

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON output"""
        return {
            'event_type': self.event_type.value,
            'time_start': round(self.time_start, 2),
            'time_end': round(self.time_end, 2),
            'severity': self.severity.value,
            'score': round(self.score, 3),
            'threshold': self.threshold,
            'details': self.details
        }


class BaseEventDetector(ABC):
    """Base class for all event detectors"""

    def __init__(self, config: Dict):
        """
        Initialize event detector

        Args:
            config: Event detection configuration
        """
        self.config = config
        self.events: List[DetectedEvent] = []

    @abstractmethod
    def detect(self, windows: List[WindowFeatures]) -> List[DetectedEvent]:
        """Detect events in windows"""
        pass

    def reset(self):
        """Reset detected events"""
        self.events = []

    def get_events(self) -> List[DetectedEvent]:
        """Get detected events"""
        return self.events

    def _create_event(self,
                      event_type: EventType,
                      window: WindowFeatures,
                      score: float,
                      threshold: float,
                      severity: EventSeverity,
                      details: Dict) -> DetectedEvent:
        """Create a new event"""
        event = DetectedEvent(
            event_type=event_type,
            time_start=window.start_time,
            time_end=window.end_time,
            severity=severity,
            score=score,
            threshold=threshold,
            window_id=window.window_id,
            details=details
        )
        self.events.append(event)
        return event

    def _determine_severity(self, score: float, threshold: float) -> EventSeverity:
        """Determine event severity based on score"""
        ratio = score / threshold

        if ratio > 2.0:
            return EventSeverity.CRITICAL
        elif ratio > 1.5:
            return EventSeverity.HIGH
        elif ratio > 1.2:
            return EventSeverity.MEDIUM
        else:
            return EventSeverity.LOW