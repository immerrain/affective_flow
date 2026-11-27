# Affective Flow in Videos: Multimodal Narrative Rhythms of User-Generated Olympic News

## Introduction

Existing research has examined the motivations, participatory practices, and textual narratives of user-generated news, but has paid less attention to how multimodal affect shapes news value in platformized contexts. Focusing on sports event news, this study extends affective flows theory to multimodal video environments and uses multimodal media computation to identify narrative types and affective arc structures. It shows how news value is affectively organized, circulated, and stabilized through multimodal narrative, offering a framework for rethinking journalistic professionalism in platformized media environments.

## Quickstart

Requires **Python ≥ 3.11**.

1. Install dependencies with [uv](https://github.com/astral-sh/uv) (or `pip install -e .`):

   ```bash
   uv sync
   ```

2. Create `.env` from `.env.example` and set `OPENAI_API_KEY`.
3. Put `.mp4` files in `data/videos/` and run `example.ipynb` top to bottom.

> Frame captioning uses the OpenAI Chat Completions API by default. To use another OpenAI-compatible provider, set `OPENAI_BASE_URL` in `.env` and update `FRAME_CAPTION_MODEL` in `src/affective_flow/config.py`. Other model, language, and device settings are also in `src/affective_flow/config.py`.

## Pipeline

<img width="1532" height="672" alt="Multimodal Pipeline Diagram" src="https://github.com/user-attachments/assets/6d869b2f-f5ff-4ddc-a6e1-48e4d2233830" />

> To resume an existing run, set `ARTIFACT_RUN_ID` in cell 1. Leave it as `None` to start a new run. On resume, the pipeline skips completed keyframes, transcripts, and captions.

| Stage | What it does | Output |
|---|---|---|
| Keyframe extraction | Samples frames every 0.5 s, embeds them with OpenCLIP, and selects 16 keyframes with K-Means | `output/<run_id>/<video_stem>/keyframes/frame_*.png`, `output/<run_id>/<video_stem>/keyframes/keyframes.json` |
| Transcription | Transcribes audio into segments with `faster-whisper`. Review `transcript.json` before continuing. | `output/<run_id>/<video_stem>/transcript.json` |
| Frame captioning | Captions each keyframe with the OpenAI Chat Completions API | `output/<run_id>/<video_stem>/captions.csv` |
| Sentiment scoring | Scores captions in chronological order with VADER compound sentiment | `output/<run_id>/<video_stem>/sentiment.csv` |
| Embeddings | Averages and concatenates OpenCLIP image and transcript embeddings | `output/<run_id>/<video_stem>/embeddings.npz` |
| Export | Combines fused embeddings for all active videos into one table | `output/<run_id>/video_embeddings.csv` |
