import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np

# Primary: run as package module (python -m src.run_pipeline)
try:
    from .integration.audio_pipeline import AudioPipeline
    from .utils.audio_utils import save_audio_to_file
except ImportError:
    # Fallback: running as plain script (python src/run_pipeline.py)
    # Add project root (parent of src) to sys.path and import via src.*
    _SRC_DIR = Path(__file__).resolve().parent
    _PROJECT_ROOT = _SRC_DIR.parent
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

    from src.integration.audio_pipeline import AudioPipeline
    from src.utils.audio_utils import save_audio_to_file


def _force_utf8_stdout() -> None:
    """Avoid Windows cp1252 UnicodeEncodeError when printing emojis."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _json_default(o):
    """Make numpy types JSON serializable."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def create_sample_audio(path: Path, sample_rate: int = 16000, duration: int = 10) -> None:
    """Create a simple sine-wave demo file if no real audio is provided."""
    print(f"Creating demo audio file at {path}...")
    t = np.linspace(0, duration, sample_rate * duration)
    audio = (np.sin(2 * np.pi * 440 * t) * 5000).astype(np.int16)
    save_audio_to_file(audio, sample_rate, str(path))


def run_file_mode(audio_path: Path) -> None:
    pipeline = AudioPipeline()

    if not audio_path.exists():
        # Fall back to a demo tone so the pipeline can still run
        create_sample_audio(audio_path)

    result = pipeline.process_file(str(audio_path))
    summary = pipeline.get_summary(result)

    # Save full JSON output
    output_path = Path("pipeline_output.json")
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=_json_default)

    print("\n=== Pipeline Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nFull output saved to {output_path.resolve()}")


def run_live_mode(duration: int) -> None:
    pipeline = AudioPipeline()
    result = pipeline.process_live(duration_seconds=duration)
    summary = pipeline.get_summary(result)

    output_path = Path("pipeline_live_output.json")
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=_json_default)

    print("\n=== Live Pipeline Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nFull live output saved to {output_path.resolve()}")


def main(argv=None) -> None:
    _force_utf8_stdout()
    parser = argparse.ArgumentParser(description="Speech evaluator audio pipeline runner")
    parser.add_argument(
        "--mode",
        choices=["file", "live"],
        default="live",
        help="Run on an audio file ('file') or capture live audio from microphone ('live').",
    )
    parser.add_argument(
        "--audio-path",
        type=str,
        default="sample_speech.wav",
        help="Path to input audio file (file mode).",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        help="Recording duration in seconds (live mode).",
    )

    args = parser.parse_args(argv)

    if args.mode == "file":
        run_file_mode(Path(args.audio_path))
    else:
        run_live_mode(args.duration)


if __name__ == "__main__":
    main()

