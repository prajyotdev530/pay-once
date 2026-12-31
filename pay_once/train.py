"""Trains a LoRA with RL to write payment code that pays exactly once.

    LOOPER_API_KEY=... python -m pay_once.train --steps 4
    python -m pay_once.train --steps 100 --resume-from NAME

A longer run saves its state every ``--save-every`` steps and prints the name,
so a run that stops can go on from there.

The steps are the cookbook's own: its RL loop, GRPO loss and LoRA settings.
Only the problems (``tasks.py``) and the score (``verifier.py``) are new.
"""

from __future__ import annotations

import argparse
import asyncio
from uuid import uuid4

from looper_cookbook import train_rl
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.message_formatters.models import message_formatter
from looper_cookbook.recipes import RecipeHelp, show_progress, tied_groups
from looper_cookbook.recipes.code_rl.train import resumed
from looper_sdk import AdamW, Lora, SamplingParams, ServiceClient, TrainingConfig
from transformers import AutoTokenizer

from pay_once import common, tasks

SHOWN = (
    "reward", "works", "pays_once", "pays_twice", "gets_stuck", "truncated",
    "eval/reward", "eval/pays_once", "eval/pays_once_stderr", "eval/pays_twice",
)  # fmt: skip


def show(report: train_rl.StepReport) -> None:
    shown = [f"{name} {report.metrics[name]:.3f}" for name in SHOWN if name in report.metrics]
    print(f"step {report.step}: {', '.join(shown)}{tied_groups(report.metrics)}", flush=True)
    if report.checkpoint is not None:
        print(f"saved as {report.checkpoint.name}", flush=True)


async def main(args: argparse.Namespace) -> list[train_rl.StepReport]:
    formatter = message_formatter(
        args.model, AutoTokenizer.from_pretrained(args.model), enable_thinking=False
    )

    def made(split: str) -> list:
        return [
            tasks.task(p, **common.where(args), max_episode_tokens=args.max_episode_tokens)
            for p in tasks.problems(split)
        ]

    training = TrainingConfig(
        model=args.model,
        kind=Lora(rank=32),
        tokens_per_step=args.batch_size * args.group_size * args.max_episode_tokens,
        max_seq_len=args.max_episode_tokens,
        optimizer=AdamW(learning_rate=args.learning_rate, betas=(0.9, 0.95), max_grad_norm=1.0),
    )
    config = ServiceClient.Config(base_url=args.url, project=args.project, display_name="pay-once")
    async with await config.build() as service:
        training = await resumed(service, training, args.resume_from, steps=args.steps)
        print("starting the run and its sampler, each can take minutes", flush=True)
        training_client = await service.create_training_client(
            training, expected_steps=args.steps, timeout_s=20 * 60
        )
        sampling_client = await training_client.create_sampling_client(
            max_seq_len=args.max_episode_tokens,
            max_concurrent_sequences=min(args.concurrency, args.batch_size * args.group_size),
            timeout_s=20 * 60,
        )
        reports = await train_rl.train(
            training_client,
            sampling_client,
            TaskDataset(made("train"), batch_size=args.batch_size, seed=args.seed),
            train_rl.Config(
                params=SamplingParams(max_tokens=args.max_turn_tokens, temperature=1.0),
                group_size=args.group_size,
                eval_every=args.eval_every,
                save_every=args.save_every,
            ),
            formatter=formatter,
            steps=args.steps,
            eval_tasks=made("test"),
            on_step=show,
        )
        name = args.checkpoint or f"pay-once-{uuid4().hex[:8]}"
        saved = await (await training_client.save_state(name)).result(timeout_s=300)
        ready = await service.wait_checkpoint(saved.id, timeout_s=15 * 60)
        print(f"checkpoint {name}: {ready.state.value}")
    return reports


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=RecipeHelp, description="Train a LoRA.")
    common.add_flags(parser)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8, help="problems per step")
    parser.add_argument("--group-size", type=int, default=8, help="answers per problem")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, help="steps between held-out checks")
    parser.add_argument("--save-every", type=int, default=20, help="steps between saves")
    parser.add_argument("--resume-from", help="a saved state's name")
    parser.add_argument("--checkpoint", help="the checkpoint's name; pay-once-... by default")
    return parser


if __name__ == "__main__":
    show_progress()
    asyncio.run(main(arguments().parse_args()))
