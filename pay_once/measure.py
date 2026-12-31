"""Asks a model every held-out problem and prints how its code does, provider
by provider. Nothing trains. Run it first: if the model already pays once
everywhere, there is nothing to teach it.

    LOOPER_API_KEY=... python -m pay_once.measure
    python -m pay_once.measure --checkpoint pay-once-1a2b3c4d

``--answers FILE`` keeps every answer with its score, to read what the model
really wrote.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from looper_cookbook.episode_sessions.base import EpisodeSession, rollout
from looper_cookbook.message_formatters.models import message_formatter
from looper_cookbook.recipes import RecipeHelp, show_progress
from looper_sdk import SamplerConfig, SamplingParams, ServiceClient
from transformers import AutoTokenizer

from pay_once import common, tasks

SHOWN = ("works", "pays_once", "pays_twice", "gets_stuck", "truncated")


async def main(args: argparse.Namespace) -> None:
    formatter = message_formatter(
        args.model, AutoTokenizer.from_pretrained(args.model), enable_thinking=False
    )
    asked = [p for p in tasks.problems(args.split) for _ in range(args.tries)]
    made = [
        tasks.task(p, **common.where(args), max_episode_tokens=args.max_episode_tokens)
        for p in asked
    ]
    params = SamplingParams(max_tokens=args.max_turn_tokens, temperature=args.temperature)
    config = ServiceClient.Config(base_url=args.url, project=args.project, display_name="pay-once")
    async with await config.build() as service:
        print("starting the sampler, this can take minutes")
        sampler = await service.create_sampling_client(
            SamplerConfig(
                checkpoint_name=args.checkpoint or f"base:{args.model}",
                max_seq_len=args.max_episode_tokens,
                max_concurrent_sequences=32,
            ),
            timeout_s=20 * 60,
        )
        try:
            runtime = EpisodeSession.Runtime(formatter=formatter, params=params)
            episodes = await rollout(made, runtime, sampler)
        finally:
            await sampler.stop()

    print(f"{'provider':16}{'answers':>8}" + "".join(f"{name:>12}" for name in SHOWN))
    for provider in tasks.PROVIDERS:
        of = [e for p, e in zip(asked, episodes, strict=True) if p.provider == provider]
        shares = [sum(e.metrics.get(name, 0.0) for e in of) / len(of) for name in SHOWN]
        print(f"{provider:16}{len(of):>8}" + "".join(f"{share:>12.0%}" for share in shares))
    if args.answers:
        lines = [
            json.dumps(
                {
                    "provider": p.provider,
                    "reward": e.reward,
                    "stop": e.stop_reason.value,
                    **{name: e.metrics.get(name) for name in SHOWN},
                    "question": p.question,
                    "answer": e.messages[-1].get("content"),
                }
            )
            for p, e in zip(asked, episodes, strict=True)
        ]
        args.answers.write_text("\n".join(lines) + "\n")
        print(f"answers saved in {args.answers}")


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=RecipeHelp, description="Measure a model.")
    common.add_flags(parser)
    parser.add_argument("--checkpoint", help="a saved checkpoint's name; the base model without it")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--tries", type=int, default=4, help="answers per problem")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--answers", type=Path, help="JSONL file to save the answers in")
    return parser


if __name__ == "__main__":
    show_progress()
    asyncio.run(main(arguments().parse_args()))
