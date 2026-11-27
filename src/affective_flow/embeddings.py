import json
from functools import cache
from pathlib import Path
from typing import Callable

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm.auto import tqdm

from affective_flow.config import (
    CLIP_BATCH_SIZE,
    CLIP_DEVICE,
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
)
from affective_flow.keyframe_index import KEYFRAME_INDEX_NAME, read_keyframe_index


def embed_video(*, video_dir: Path) -> None:
    """Build one video's multimodal embedding file."""

    model, preprocess, tokenizer = _load_clip_model()
    output_path = video_dir / "embeddings.npz"

    keyframes_dir = video_dir / "keyframes"
    frame_paths = [
        keyframes_dir / frame["frame_file"]
        for frame in read_keyframe_index(keyframes_dir / KEYFRAME_INDEX_NAME)
    ]

    transcript_path = video_dir / "transcript.json"
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    segments = transcript["segments"]
    segment_texts = [segment["text"].strip() for segment in segments]

    image_embeddings = _embed_images(frame_paths, model, preprocess)
    text_embeddings = _embed_texts(segment_texts, model, tokenizer)

    image_embedding = _normalize(image_embeddings.mean(axis=0))
    text_embedding = _normalize(text_embeddings.mean(axis=0))
    fused_embedding = np.concatenate([image_embedding, text_embedding])

    np.savez_compressed(
        output_path,
        image_embeddings=image_embeddings,
        text_embeddings=text_embeddings,
        image_embedding=image_embedding,
        text_embedding=text_embedding,
        fused_embedding=fused_embedding,
        frame_files=np.array([path.name for path in frame_paths]),
        segment_texts=np.array(segment_texts),
        segment_starts=np.array(
            [segment["start"] for segment in segments],
            dtype=np.float32,
        ),
        segment_ends=np.array(
            [segment["end"] for segment in segments],
            dtype=np.float32,
        ),
    )


@cache
def _load_clip_model() -> tuple[
    torch.nn.Module,
    Callable[[Image.Image], torch.Tensor],
    Callable[[list[str]], torch.Tensor],
]:
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME,
        pretrained=CLIP_PRETRAINED,
    )
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    model = model.to(torch.device(CLIP_DEVICE))
    model.eval()
    return model, preprocess, tokenizer


def _embed_images(
    frame_paths: list[Path],
    model: torch.nn.Module,
    preprocess: Callable[[Image.Image], torch.Tensor],
) -> np.ndarray:
    device_obj = torch.device(CLIP_DEVICE)
    batches: list[torch.Tensor] = []

    with torch.inference_mode():
        batch_starts = range(0, len(frame_paths), CLIP_BATCH_SIZE)
        for start in tqdm(
            batch_starts, desc="Embedding keyframes", unit="batch", leave=False
        ):
            batch_paths = frame_paths[start : start + CLIP_BATCH_SIZE]
            images = [Image.open(path).convert("RGB") for path in batch_paths]
            batch = torch.stack([preprocess(image) for image in images]).to(device_obj)
            features = model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True)
            batches.append(features.cpu())

    return torch.cat(batches).numpy()


def _embed_texts(
    texts: list[str],
    model: torch.nn.Module,
    tokenizer: Callable[[list[str]], torch.Tensor],
) -> np.ndarray:
    device_obj = torch.device(CLIP_DEVICE)
    batches: list[torch.Tensor] = []

    with torch.inference_mode():
        batch_starts = range(0, len(texts), CLIP_BATCH_SIZE)
        for start in tqdm(
            batch_starts,
            desc="Embedding transcript segments",
            unit="batch",
            leave=False,
        ):
            batch_texts = texts[start : start + CLIP_BATCH_SIZE]
            tokens = tokenizer(batch_texts).to(device_obj)
            features = model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
            batches.append(features.cpu())

    return torch.cat(batches).numpy()


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")
    return vector / norm
