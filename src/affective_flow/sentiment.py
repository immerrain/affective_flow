import csv
from pathlib import Path

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def score_sentiment(*, video_dir: Path) -> None:
    analyzer = SentimentIntensityAnalyzer()
    caption_path = video_dir / "captions.csv"
    output_path = caption_path.with_name("sentiment.csv")

    with caption_path.open(encoding="utf-8", newline="") as file:
        frames = sorted(
            csv.DictReader(file), key=lambda frame: float(frame["timestamp_seconds"])
        )
    rows = [
        {
            "frame_index": index,
            "frame_file": frame["frame_file"],
            "timestamp_seconds": frame["timestamp_seconds"],
            "caption": frame["caption"],
            "sentiment": analyzer.polarity_scores(frame["caption"])["compound"],
        }
        for index, frame in enumerate(frames, start=1)
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
