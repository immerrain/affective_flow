import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, TypedDict

import av
import numpy as np
import open_clip
import torch
from PIL import Image
from sklearn.cluster import KMeans
from tqdm.auto import tqdm

from affective_flow.config import (
    CANDIDATE_FRAME_INTERVAL_SECONDS,
    CLIP_BATCH_SIZE,
    CLIP_DEVICE,
    CLIP_KEYFRAME_COUNT,
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    RANDOM_SEED,
)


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


@dataclass(frozen=True)
class CandidateFrame:
    """A sampled frame before CLIP-based representative selection."""

    candidate_index: int
    timestamp_seconds: float
    image: Image.Image


@cache
def _load_clip_model() -> tuple[torch.nn.Module, Callable[[Image.Image], torch.Tensor]]:
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME,
        pretrained=CLIP_PRETRAINED,
    )
    model = model.to(torch.device(CLIP_DEVICE))
    model.eval()
    return model, preprocess


def extract_keyframes(
    *,
    video_path: str | Path,
    output_dir: str | Path,
) -> list[KeyframeRecord]:
    """Extract representative keyframes for a single video."""
    model, preprocess = _load_clip_model()
    return _extract_video_keyframes(
        video_path=video_path,
        output_dir=Path(output_dir),
        model=model,
        preprocess=preprocess,
    )


def extract(
    *,
    video_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, list[KeyframeRecord]]:
    """Extract representative keyframes for all matching videos in a directory."""

    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    video_paths = sorted(video_dir.glob("*.mp4"))

    model, preprocess = _load_clip_model()
    results: dict[str, list[KeyframeRecord]] = {}

    for video_path in tqdm(video_paths, desc="Extracting keyframes", unit="video"):
        results[video_path.stem] = _extract_video_keyframes(
            video_path=video_path,
            output_dir=output_dir / video_path.stem / "keyframes",
            model=model,
            preprocess=preprocess,
        )

    return results


def _extract_video_keyframes(
    video_path: str | Path,
    output_dir: Path,
    model: torch.nn.Module,
    preprocess: Callable[[Image.Image], torch.Tensor],
) -> list[KeyframeRecord]:
    video_path = Path(video_path)

    index_path = output_dir / KEYFRAME_INDEX_NAME
    if index_path.is_file():
        saved = read_keyframe_index(index_path)
        if len(saved) == CLIP_KEYFRAME_COUNT and all(
            frame["frame_file"].endswith(".png")
            and (output_dir / frame["frame_file"]).is_file()
            for frame in saved
        ):
            return saved
        index_path.unlink()

    candidates = _sample_candidate_frames(video_path)
    if len(candidates) < CLIP_KEYFRAME_COUNT:
        raise ValueError(
            f"{video_path} produced {len(candidates)} candidate frames, "
            f"but {CLIP_KEYFRAME_COUNT} are required."
        )

    embeddings = _embed_frames(candidates, model, preprocess)
    selected_indices = sorted(
        _select_keyframes(embeddings),
        key=lambda item: candidates[item[1]].timestamp_seconds,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_keyframes: list[KeyframeRecord] = []

    for output_index, (cluster, candidate_index) in enumerate(
        selected_indices, start=1
    ):
        candidate = candidates[candidate_index]
        frame_file = f"frame_{output_index:03d}.png"
        candidate.image.save(output_dir / frame_file)
        selected_keyframes.append(
            {
                "frame_file": frame_file,
                "timestamp_seconds": round(candidate.timestamp_seconds, 3),
                "candidate_index": candidate.candidate_index,
                "cluster": cluster,
            }
        )

    write_keyframe_index(index_path, selected_keyframes)
    return selected_keyframes


def _sample_candidate_frames(video_path: Path) -> list[CandidateFrame]:
    candidates: list[CandidateFrame] = []
    first_timestamp = None
    last_bucket = -1

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video_path}")
        for frame in container.decode(video=0):
            if frame.time is None:
                raise ValueError(f"Missing frame timestamp in {video_path}")
            if first_timestamp is None:
                first_timestamp = frame.time
            timestamp_seconds = frame.time - first_timestamp
            bucket = int(timestamp_seconds // CANDIDATE_FRAME_INTERVAL_SECONDS)
            if bucket <= last_bucket:
                continue
            candidates.append(
                CandidateFrame(len(candidates), timestamp_seconds, frame.to_image())
            )
            last_bucket = bucket
    return candidates


def _embed_frames(
    candidates: list[CandidateFrame],
    model: torch.nn.Module,
    preprocess: Callable[[Image.Image], torch.Tensor],
) -> np.ndarray:
    device_obj = torch.device(CLIP_DEVICE)
    batches: list[torch.Tensor] = []

    with torch.inference_mode():
        batch_starts = range(0, len(candidates), CLIP_BATCH_SIZE)
        for start in tqdm(
            batch_starts, desc="Embedding candidate frames", unit="batch", leave=False
        ):
            batch_candidates = candidates[start : start + CLIP_BATCH_SIZE]
            batch = torch.stack(
                [preprocess(candidate.image) for candidate in batch_candidates]
            )
            batch = batch.to(device_obj)
            image_features = model.encode_image(batch)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            batches.append(image_features.cpu())

    return torch.cat(batches).numpy()


def _select_keyframes(
    embeddings: np.ndarray,
) -> list[tuple[int, int]]:
    kmeans = KMeans(
        n_clusters=CLIP_KEYFRAME_COUNT,
        random_state=RANDOM_SEED,
        n_init=10,
    )
    labels = kmeans.fit_predict(embeddings)

    selected: list[tuple[int, int]] = []
    for cluster in range(CLIP_KEYFRAME_COUNT):
        member_indices = np.flatnonzero(labels == cluster)
        if len(member_indices) == 0:
            raise ValueError(f"K-Means produced an empty cluster: {cluster}")

        center = kmeans.cluster_centers_[cluster]
        member_embeddings = embeddings[member_indices]
        distances = np.linalg.norm(member_embeddings - center, axis=1)
        selected_member_index = int(member_indices[int(np.argmin(distances))])
        selected.append((cluster, selected_member_index))

    return selected
