from __future__ import annotations

import argparse
import json

from .config import get_settings
from .logging_config import configure_logging
from .runner import run_prompt


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run local BitNet inference through a LangGraph pipeline.")
    parser.add_argument("--prompt", required=True, help="Prompt text sent to the local model.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=settings.max_new_tokens,
        help=f"Maximum number of tokens to generate. Default: {settings.max_new_tokens}.",
    )
    return parser


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    args = build_parser().parse_args()

    result = run_prompt(prompt=args.prompt, max_new_tokens=args.max_new_tokens)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
