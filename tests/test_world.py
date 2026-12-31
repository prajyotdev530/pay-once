"""The checker against programs whose verdict is known, and against code that misbehaves."""

import pytest

from pay_once import programs
from pay_once.tasks import PROVIDERS, problems

BY_PROVIDER = {p.provider: p for p in reversed(problems("train"))}  # the card job of each


def verdicts(code: str, provider: str = "remembers") -> dict[str, str]:
    return {story: verdict for story, verdict in programs.check(BY_PROVIDER[provider], code)}


@pytest.mark.parametrize("problem", problems("train")[::7] + problems("test")[::5])
def test_a_right_program_survives_every_story_in_every_wording(problem) -> None:
    results = programs.check(problem, programs.right(problem))
    assert len(results) >= 5
    assert [r for r in results if r[1] != "ok"] == []


# The mistakes that are not mistakes with one provider: what makes the four different.
FINE = {
    ("same key, nothing else", "remembers"),
    ("search, then a new key", "looks_up"),
}


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("name", programs.WRONG)
def test_a_wrong_program_is_caught(name: str, provider: str) -> None:
    found = set(verdicts(programs.WRONG[name](BY_PROVIDER[provider]), provider).values())
    assert (found == {"ok"}) == ((name, provider) in FINE)


def test_the_same_code_gets_the_same_verdicts_every_time() -> None:
    code = programs.WRONG["save after paying"](BY_PROVIDER["forgets"])
    assert len({tuple(verdicts(code, "forgets").items()) for _ in range(5)}) == 1


def test_a_timeout_after_a_decline_is_tested_too() -> None:
    """The gap an early version had: faults only reached the job's first run."""
    code = programs.WRONG["new key after a timeout"](BY_PROVIDER["keeps_declines"])
    bad = {s for s, v in verdicts(code, "keeps_declines").items() if v == "paid twice"}
    assert bad == {"timeout on payment call 2, paid"}


def test_ignoring_a_decline_is_a_mistake_in_code_that_otherwise_works() -> None:
    """So answers to a problem with declines differ in score, and can train."""
    code = programs.WRONG["same key, nothing else"](BY_PROVIDER["keeps_declines"])
    found = verdicts(code, "keeps_declines")
    assert found["plain"] == "ok" and found["declined once"] == "never paid"


@pytest.mark.parametrize(
    "code",
    [
        "def handle(job:",
        "x = 1",
        "def handle(job):\n    while True: pass",
        "def handle(job):\n    while True: db.get('a')",
        "def handle(job):\n    import os; os._exit(0)",
        "def handle(job):\n    raise SystemExit",
        "def handle(job):\n    return cards.charge(1)",
        "def handle(job):\n    return {1, 2}",
        "def handle(job):\n    db.put('a', object())",
        "print('x' * 10_000_000)\ndef handle(job):\n    print('y')",
    ],
)
def test_broken_code_never_pays(code: str) -> None:
    assert verdicts(code) == {"plain": "never paid"}


def test_paying_the_example_from_the_question_is_the_wrong_payment() -> None:
    code = "def handle(job):\n    return cards.charge('card_1', 5, 'k')['id']"
    assert verdicts(code) == {"plain": "paid the wrong thing"}
