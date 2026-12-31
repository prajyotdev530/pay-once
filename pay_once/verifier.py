"""The reward: the share of crash stories the model's code survives.

``PayOnceVerifier`` takes the last code block of the reply and runs it under
``world.py`` in a sandbox of its own. The reward is:

- 1 when the money moved exactly once in every story;
- half the share of stories that went right, when some went wrong;
- 0 when the code fails with nothing going wrong at all, or there is no code.

The half keeps a clear step between code that is almost right and code that is
right. An almost right payment is still a wrong payment.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import os
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from looper_cookbook.environments.base import Environment
from looper_cookbook.message_formatters.base import Message
from looper_cookbook.sandboxes.base import Sandbox
from looper_cookbook.verifiers.base import Score, Verifier, last_reply
from looper_cookbook.verifiers.code_tests import last_code_block

__all__ = ["PayOnceVerifier"]

_WORLD = Path(__file__).with_name("world.py").read_text()
_TIMEOUT_S = 40.0  # world.py stops by itself before this


@functools.lru_cache(maxsize=1)
def _slots(loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
    """As many checks at once as this machine has cores. A step's answers all
    arrive together, and code that shares a core with thirty others looks slow."""
    return asyncio.Semaphore(max(2, os.cpu_count() or 2))


class PayOnceVerifier(Verifier):
    """Scores one reply. ``metrics`` say what went wrong, for the run's log."""

    @dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
    class Config:
        """A problem's hidden job and rules, and where the code runs."""

        sandbox: Sandbox.Config
        problem: Mapping[str, Any]
        python: str = "python3"

        async def build(self) -> PayOnceVerifier:
            return PayOnceVerifier(self)

    def __init__(self, config: Config) -> None:
        self._config = config
        self.results: list[list[str]] = []

    async def verify(self, messages: Sequence[Message], environment: Environment | None) -> Score:
        code = last_code_block(last_reply(messages))
        if code is None:
            return _score([])
        # The code never sees the token, so it can't print a verdict of its own.
        token = secrets.token_hex(16)
        asked = json.dumps({"config": self._config.problem, "code": code, "token": token})
        async with _slots(asyncio.get_running_loop()), await self._config.sandbox.build() as box:
            await box.write_file("world.py", _WORLD)
            done = await box.run(
                f"{self._config.python} -I world.py", timeout_s=_TIMEOUT_S, stdin=asked
            )
        self.results = _results(done.stdout, token)
        return _score(self.results)


def _results(output: str, token: str) -> list[list[str]]:
    """The checker's verdicts: none when the code stopped the checker."""
    for line in output.splitlines():
        try:
            said = json.loads(line)
        except ValueError:
            continue
        if isinstance(said, dict) and said.get("token") == token:
            return said["results"]
    return []


def _score(results: Sequence[Sequence[str]]) -> Score:
    verdicts = [verdict for _, verdict in results]
    works = bool(verdicts) and verdicts[0] == "ok"
    right = works and all(verdict == "ok" for verdict in verdicts)
    share = verdicts.count("ok") / len(verdicts) if works else 0.0
    return Score(
        reward=1.0 if right else share / 2,
        metrics={
            "works": float(works),
            "pays_once": float(right),
            "pays_twice": float("paid twice" in verdicts),
            "gets_stuck": float(works and bool({"never paid", "never finished"} & {*verdicts})),
        },
    )
