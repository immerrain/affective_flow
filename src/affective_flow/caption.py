import base64
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv
from openai import OpenAI

from affective_flow.config import FRAME_CAPTION_MODEL, PROJECT_ROOT
from affective_flow.keyframes import KEYFRAME_INDEX_NAME, read_keyframe_index


def describe_frame(frame_path: Path) -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    encoded_image = base64.b64encode(frame_path.read_bytes()).decode("utf-8")
    with OpenAI() as client:
        response = client.chat.completions.create(
            model=FRAME_CAPTION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Describe this Olympic-related video frame in one short, literal English sentence. "
                                "Focus on visible people, actions, setting, and emotional tone. "
                                "Do not infer names, nationality, or unseen context."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{encoded_image}",
                            },
                        },
                    ],
                }
            ],
        )
    caption = (response.choices[0].message.content or "").strip()
    if not caption:
        raise ValueError(f"Empty caption returned for {frame_path}")
    return caption


def caption_video(*, video_dir: Path) -> None:
    output_path = video_dir / "captions.csv"
    if output_path.is_file():
        return

    keyframes_dir = video_dir / "keyframes"
    frames = [
        {
            **frame,
            "caption": describe_frame(keyframes_dir / frame["frame_file"]),
            "model": FRAME_CAPTION_MODEL,
        }
        for frame in read_keyframe_index(keyframes_dir / KEYFRAME_INDEX_NAME)
    ]
    with TemporaryDirectory(dir=video_dir) as directory:
        pending = Path(directory) / output_path.name
        with pending.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "frame_file",
                    "timestamp_seconds",
                    "candidate_index",
                    "cluster",
                    "caption",
                    "model",
                ],
            )
            writer.writeheader()
            writer.writerows(frames)
        pending.replace(output_path)
