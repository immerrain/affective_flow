import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict


KEYFRAME_INDEX_NAME = "keyframes.json"


class KeyframeRecord(TypedDict):
    frame_file: str
    timestamp_seconds: float
    candidate_index: int
    cluster: int


def read_keyframe_index(path: Path) -> list[KeyframeRecord]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_keyframe_index(path: Path, frames: list[KeyframeRecord]) -> None:
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        with pending.open("w", encoding="utf-8") as file:
            json.dump(frames, file, indent=2)
            file.write("\n")
        pending.replace(path)
