from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from app.config import get_settings

ALLOW_PATTERNS = [
    "*.json",
    "*.jinja",
    "*.txt",
    "*.md",
    "*.model",
    "*.py",
    "*.safetensors",
    "*.safetensors.index.json",
    "tokenizer.*",
    "merges.txt",
    "vocab.json",
]
IGNORE_PATTERNS = ["*.bin", "*.h5", "*.msgpack", "*.ot"]


def default_destination_for(model_name: str) -> Path:
    return Path("models") / model_name.replace("/", "__")


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Download a Hugging Face model snapshot for local CPU inference.")
    parser.add_argument("--model-name", default=settings.model_name, help="Hugging Face model id.")
    parser.add_argument(
        "--dest",
        default=None,
        help="Local directory used for the downloaded model snapshot.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    destination = Path(args.dest).expanduser().resolve() if args.dest else default_destination_for(args.model_name).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    snapshot_path = snapshot_download(
        repo_id=args.model_name,
        local_dir=str(destination),
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
    )

    print(
        json.dumps(
            {
                "model_name": args.model_name,
                "destination": str(destination),
                "snapshot_path": str(Path(snapshot_path).resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
