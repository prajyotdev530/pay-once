"""What ``measure`` and ``train`` share: the flags for where things run."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from looper_cookbook.sandboxes.docker import DockerSandbox
from looper_cookbook.sandboxes.local import LocalSandbox
from looper_sdk import DEFAULT_BASE_URL


def add_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="Looper API URL")
    parser.add_argument("--project", default=os.environ.get("LOOPER_PROJECT", "my-first-project"))
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B", help="base model")
    parser.add_argument(
        "--sandbox",
        choices=("docker", "local"),
        default="docker",
        help="where the model's code runs. local has no isolation: only use it on a machine you "
        "can throw away, such as Colab",
    )
    parser.add_argument("--max-turn-tokens", type=int, default=4096, help="longest answer")
    parser.add_argument("--max-episode-tokens", type=int, default=6144, help="question and answer")


def where(args: argparse.Namespace) -> dict[str, Any]:
    """The sandbox the flags ask for, and the Python inside it."""
    if args.sandbox == "local":
        return {"sandbox": LocalSandbox.Config(), "python": sys.executable}
    return {
        "sandbox": DockerSandbox.Config(image="python:3.12-slim", memory_mb=512, cpus=1.0),
        "python": "python3",
    }
