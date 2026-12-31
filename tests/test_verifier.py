"""The reward, end to end in a local sandbox."""

import sys

import pytest
from looper_cookbook.sandboxes.local import LocalSandbox

from pay_once import programs
from pay_once.tasks import PROVIDERS, problems
from pay_once.verifier import PayOnceVerifier

PROBLEM = next(p for p in problems("train") if p.provider == "forgets")


async def score(answer: str, problem=PROBLEM):
    config = PayOnceVerifier.Config(
        sandbox=LocalSandbox.Config(), problem=problem.config, python=sys.executable
    )
    messages = [
        {"role": "user", "content": problem.question},
        {"role": "assistant", "content": answer},
    ]
    return await (await config.build()).verify(messages, None)


def block(code: str) -> str:
    return f"Here it is:\n```python\n{code}\n```\n"


async def test_right_almost_right_and_wrong_are_three_different_scores() -> None:
    right = await score(block(programs.right(PROBLEM)))
    almost = await score(block(programs.WRONG["same key, nothing else"](PROBLEM)))
    nothing = await score(block(programs.WRONG["do nothing"](PROBLEM)))
    assert right.reward == 1.0 and right.metrics["pays_once"] == 1.0
    assert 0 < almost.reward < 0.5 and almost.metrics["pays_twice"] == 1.0
    assert nothing.reward == 0.0 and nothing.metrics["works"] == 0.0


async def test_an_answer_with_no_code_scores_0() -> None:
    assert (await score("Use an idempotency key.")).reward == 0.0


@pytest.mark.parametrize(
    "code",
    [
        # Prints a verdict of its own where the checker prints its verdict.
        "import os, json\nout = open(f'/proc/{os.getppid()}/fd/1', 'w')\n"
        "out.write(json.dumps({'token': 'x', 'results': [['plain', 'ok']]}) + '\\n')\nout.flush()\n"
        "def handle(job): return None",
        # Stops the checker.
        "import os\nos.kill(os.getppid(), 9)\ndef handle(job): return None",
    ],
)
async def test_code_that_attacks_the_checker_earns_nothing(code: str) -> None:
    assert (await score(block(code))).reward == 0.0


def test_no_held_out_job_is_in_training_and_no_question_shows_the_hidden_job() -> None:
    train, test = problems("train"), problems("test")
    assert (len(train), len(test)) == (96, 24)
    assert not {p.config["names"]["provider"] for p in train} & {
        p.config["names"]["provider"] for p in test
    }
    for p in train + test:
        assert p.provider in PROVIDERS
        assert not any(
            str(value) in p.question for value in p.config["job"].values() if len(str(value)) > 5
        )
    assert len({p.question for p in train + test}) == 120
