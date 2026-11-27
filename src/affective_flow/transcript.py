import json
from dataclasses import asdict
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from faster_whisper import WhisperModel

from affective_flow.config import (
    TRANSCRIPT_LANGUAGE,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_MODEL,
)


@cache
def _model() -> WhisperModel:
    return WhisperModel(
        WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE
    )


def transcribe_video(
    *,
    video_path: Path,
    output_dir: str | Path,
) -> None:
    """Transcribe one video to segment-level JSON."""

    output_dir = Path(output_dir)
    output_path = output_dir / "transcript.json"
    if output_path.is_file():
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    segments, info = _model().transcribe(
        str(video_path),
        language=TRANSCRIPT_LANGUAGE,
        word_timestamps=False,
    )
    records = [asdict(segment) for segment in segments]
    payload = {
        "text": "".join(segment["text"] for segment in records),
        "segments": records,
        "language": info.language,
        "video_stem": video_path.stem,
        "video_path": str(video_path),
        "backend": "faster-whisper",
    }
    with TemporaryDirectory(dir=output_dir) as directory:
        pending = Path(directory) / output_path.name
        pending.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pending.replace(output_path)
