# src/output/json_builder.py

import json
from typing import Dict, List, Optional
from datetime import datetime
import numpy as np


class AudioJSONBuilder:
    """
    Build JSON output following PDF specification

    Output structure:
    {
        "metadata": {...},
        "acoustic_metrics": {...},      # PDF 1.1
        "timing_metrics": {...},        # PDF 1.2
        "behavioral_indices": {...},    # PDF 1.3
        "timestamp_events": [...],      # PDF 4
        "transcript": {...},
        "filler_words_used": [...],
        "recommendations": {...}
    }
    """

    def __init__(self, config: Dict):
        """
        Initialize JSON builder

        Args:
            config: Pipeline configuration dictionary
        """
        self.config = config

    def build_output(self,
                     integrated_metrics: Dict,
                     events: List[Dict],
                     transcript: Dict,
                     filler_details: List[Dict]) -> Dict:
        """
        Build complete JSON output

        Args:
            integrated_metrics: Output from MetricsIntegrator
            events: Detected events from EventDetector
            transcript: Raw transcription result
            filler_details: List of filler words with context

        Returns:
            Complete JSON output dictionary
        """
        output = {
            # Session metadata
            "metadata": {
                "session_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "timestamp": datetime.now().isoformat(),
                "duration_seconds": integrated_metrics['metadata']['duration'],
                "audio_quality": self._assess_audio_quality(integrated_metrics)
            },

            # PDF Section 1.1 - Acoustic Metrics
            "acoustic_metrics": integrated_metrics['acoustic_metrics'],

            # PDF Section 1.2 - Timing Metrics
            "timing_metrics": integrated_metrics['timing_metrics'],

            # PDF Section 1.3 - Behavioral Indices
            "behavioral_indices": integrated_metrics['behavioral_indices'],

            # PDF Section 4 - Timestamp Events
            "timestamp_events": self._format_events(events),

            # Transcript
            "transcript": {
                "full_text": transcript.get('text', ''),
                "segments": transcript.get('segments', [])
            },

            # Filler words with context
            "filler_words_used": self._format_filler_words(filler_details),

            # Window-level summary
            "window_summary": self._create_window_summary(integrated_metrics),

            # Version info
            "pipeline_version": "2.0",
            "pdf_compliant": True
        }

        # Optional debug payload (raw contours + window data)
        if (self.config.get("output", {}) or {}).get("include_debug", False):
            output["debug"] = integrated_metrics.get("debug", {})

        # Add recommendations
        output["recommendations"] = self._generate_recommendations(output)

        return output

    def _format_events(self, events: List[Dict]) -> List[Dict]:
        """Format events for JSON output"""
        formatted = []

        for event in events:
            formatted.append({
                "time_start": round(event['time_start'], 2),
                "time_end": round(event['time_end'], 2),
                "event_type": event['event_type'],
                "severity": event.get('severity', 'medium'),
                "details": event.get('details', {}),
                "trigger_value": event.get(
                    'score',
                    event.get(
                        'pause_ratio',
                        event.get('pitch_variance', event.get('wpm', 0))
                    )
                )
            })

        return formatted

    def _format_filler_words(self, filler_details: List[Dict]) -> List[Dict]:
        """Format filler words with context"""
        formatted = []

        for filler in filler_details[:20]:  # Limit to 20 for readability
            formatted.append({
                "word": filler['word'],
                "time": round(filler['start_time'], 2),
                "context": {
                    "before": [w['word'] for w in filler.get('context', {}).get('before', [])],
                    "after": [w['word'] for w in filler.get('context', {}).get('after', [])]
                }
            })

        return formatted

    def _create_window_summary(self, integrated_metrics: Dict) -> Dict:
        """Create summary of window-level metrics"""
        window_data = integrated_metrics.get('window_data', [])

        if not window_data:
            return {}

        # Calculate statistics across windows
        fumble_scores = [w['fumble_score'] for w in window_data]
        pitch_vars = [w['pitch_variance_norm'] for w in window_data]

        return {
            "num_windows": len(window_data),
            "average_fumble_score": round(np.mean(fumble_scores), 3),
            "max_fumble_score": round(np.max(fumble_scores), 3),
            "windows_with_high_fumble": sum(1 for w in window_data if w['fumble_score'] > 0.6),
            "average_pitch_variance": round(np.mean(pitch_vars), 3),
            "windows_with_speech": sum(1 for w in window_data if w['is_voiced'])
        }

    def _assess_audio_quality(self, metrics: Dict) -> str:
        """Assess overall audio quality"""
        voiced_ratio = metrics['acoustic_metrics'].get('voiced_ratio', 0)

        if voiced_ratio > 0.8:
            return "excellent"
        elif voiced_ratio > 0.6:
            return "good"
        elif voiced_ratio > 0.4:
            return "fair"
        else:
            return "poor"

    def _generate_recommendations(self, output: Dict) -> List[Dict]:
        """Generate recommendations based on metrics"""
        recommendations = []

        # Check confidence
        confidence = output['behavioral_indices']['audio_confidence']
        if confidence < 0.5:
            recommendations.append({
                "category": "confidence",
                "priority": "high",
                "message": "Your speech shows signs of low confidence. Practice reducing filler words and maintaining steady pitch.",
                "metrics": {"confidence_score": confidence}
            })

        # Check filler words
        filler_ratio = output['timing_metrics']['filler_ratio_raw']
        if filler_ratio > 0.15:
            recommendations.append({
                "category": "fillers",
                "priority": "high",
                "message": f"High filler word usage ({filler_ratio:.1%}). Try to reduce words like 'um', 'uh', 'like'.",
                "metrics": {"filler_ratio": filler_ratio}
            })

        # Check speech rate
        wpm = output['timing_metrics']['wpm']
        if wpm > 170:
            recommendations.append({
                "category": "pace",
                "priority": "medium",
                "message": f"Speaking fast ({wpm:.0f} WPM). Try to slow down for better clarity.",
                "metrics": {"wpm": wpm}
            })
        elif wpm < 110:
            recommendations.append({
                "category": "pace",
                "priority": "medium",
                "message": f"Speaking slow ({wpm:.0f} WPM). Try to increase pace slightly.",
                "metrics": {"wpm": wpm}
            })

        # Check pitch variance
        pitch_var = output['acoustic_metrics']['pitch_variance_normalized']
        if pitch_var < 0.15:
            recommendations.append({
                "category": "expressiveness",
                "priority": "medium",
                "message": "Your speech sounds monotone. Add more pitch variation to sound engaging.",
                "metrics": {"pitch_variance": pitch_var}
            })

        return recommendations

    def save_json(self, output: Dict, filepath: str):
        """Save output to JSON file"""
        # Convert numpy types to Python native
        output = self._convert_numpy(output)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=self.config['output']['json_indent'], ensure_ascii=False)

        print(f"💾 Output saved to: {filepath}")

    def _convert_numpy(self, obj):
        """Convert numpy types to Python native types"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_numpy(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy(item) for item in obj]
        else:
            return obj