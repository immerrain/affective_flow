# Affective Flow in Videos: Multimodal Narrative Rhythms of User-Generated Olympic News

Source code for「Affective Flow in Videos: Multimodal Narrative Rhythms of User-Generated Olympic News, submission for NCA XIAMEN 2026 (Extended Abstract).

For each MP4 video it extracts representative keyframes, transcribes the audio, generates a visual caption per frame, scores sentiment, and builds fused CLIP image–text embeddings.

## Introduction

Existing research has examined the motivations, participatory practices, and textual narratives of user-generated news, but has paid less attention to how multimodal affect shapes news value in platformized contexts. Focusing on sports event news, this study extends affective flows theory to multimodal video environments and uses multimodal media computation to identify narrative types and affective arc structures. It shows how news value is affectively organized, circulated, and stabilized through multimodal narrative, offering a framework for rethinking journalistic professionalism in platformized media environments.

## Pipeline

| Cell | Stage | What it does | Output per video |
|------|-------|--------------|-----------------|
| 2 | Keyframe extraction | Samples frames every 0.5 s, embeds them with CLIP, picks 16 representative frames via K-Means | `keyframes/frame_*.png`, `keyframes/keyframes.json` |
| 3 | Transcription | Runs faster-whisper to produce segment-level transcript | `transcript.json` |
| 4 | Frame captioning | Calls OpenAI Responses API to caption each keyframe | `captions.csv` |
| 5 | Sentiment scoring | Scores each caption with VADER compound sentiment | `sentiment.csv` |
| 6 | Embeddings | Builds per-frame image embeddings and per-segment text embeddings with CLIP, averages and concatenates them into a fused vector | `embeddings.npz` |
| 7 | Export | Collects fused vectors from all videos into one table | `output/<run_id>/video_embeddings.csv` |

## Requirements

**Python ≥ 3.11**

Install dependencies with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

Or with pip:

```bash
pip install -e .
```

**OpenAI API key** — required for frame captioning (cell 4):

```bash
export OPENAI_API_KEY=sk-...
```

## Directory structure

```
data/
  videos/            # ← place your MP4 files here
output/
  <run_id>/          # created automatically; set ARTIFACT_RUN_ID in cell 1 to reuse
    <video_stem>/
      keyframes/
        keyframes.json
        frame_001.png  ...
      transcript.json
      captions.csv
      sentiment.csv
      embeddings.npz
    video_embeddings.csv   # final fused embedding table
```

## Running

Open `example.ipynb` and run cells top to bottom:

1. **Cell 1 — setup**: scans `data/videos/` and sets `run_id`. Set `ARTIFACT_RUN_ID` to an existing directory ID to resume a previous run.
2. **Cell 2 — keyframe extraction**: skips a video automatically if its `keyframes.json` and all PNG files are already present.
3. **Cell 3 — transcription**: runs Whisper on each video.
4. **Cell 4 — captioning**: calls the OpenAI API for each keyframe. `captions.csv` is written atomically, so a partial run can be resumed by re-running this cell.
5. **Cell 5 — sentiment scoring**: runs VADER on each `captions.csv`.
6. **Cell 6 — embeddings**: computes CLIP embeddings per video.
7. **Cell 7 — export**: assembles `video_embeddings.csv` from all `embeddings.npz` files.

## Configuration

Edit `src/affective_flow/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CLIP_MODEL_NAME` | `ViT-B-32` | OpenCLIP model for keyframe selection and embeddings |
| `CLIP_PRETRAINED` | `laion2b_s34b_b79k` | Pretrained weights |
| `CLIP_DEVICE` | `mps` | Torch device |
| `CLIP_KEYFRAME_COUNT` | `16` | Keyframes selected per video via K-Means |
| `CANDIDATE_FRAME_INTERVAL_SECONDS` | `0.5` | Sampling interval for candidate frames |
| `WHISPER_MODEL` | `large-v3` | faster-whisper model size |
| `WHISPER_DEVICE` | `mps` | Device for Whisper inference |
| `WHISPER_COMPUTE_TYPE` | `float16` | Compute type for Whisper|
| `TRANSCRIPT_LANGUAGE` | `en` | Audio language passed to Whisper |
| `FRAME_CAPTION_MODEL` | `gpt-5.4-mini` | OpenAI model used to caption each keyframe |
| `RANDOM_SEED` | `42` | Seed for K-Means reproducibility |

