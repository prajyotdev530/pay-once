"""The problems: one small payment job each, made from templates.

A problem is a **job** (charge a card, pay a driver, ...) with one of four
**providers**. The providers differ in the one thing that decides how the code
has to be written, what the provider remembers about earlier requests:

- ``remembers`` keeps every request key for ever: send the same key each time.
- ``looks_up`` keeps no keys, but payments can be searched: search before paying.
- ``forgets`` keeps a key for 24 hours, and payments can be searched: search, then
  pay with the same key.
- ``keeps_declines`` keeps a key for ever, with a declined answer too: save the
  try number, and move to a new key only after a decline.

So one habit doesn't solve all four, and a model has to read what the provider
promises.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Mapping, Sequence
from typing import Any

from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.sandboxes.base import Sandbox

from pay_once.verifier import PayOnceVerifier

__all__ = ["PROVIDERS", "Problem", "problems", "task"]

# (what it does, provider, call, search call, id field, id, receiver field, receiver, word for it)
_JOBS = (
    ("charges a customer's card for an order", "cards", "charge", "find_charges",
     "order_id", "order", "card", "card", "charge"),
    ("pays a driver for a week of trips", "payouts", "send", "list_payouts",
     "payout_id", "week", "driver", "driver", "payout"),
    ("refunds a cancelled booking", "refunds", "create", "search_refunds",
     "booking_id", "booking", "card", "card", "refund"),
    ("adds money to a customer's wallet", "wallet", "credit", "find_credits",
     "topup_id", "topup", "wallet_id", "wallet", "credit"),
    ("sends an approved loan to the borrower's bank account", "bank", "transfer", "find_transfers",
     "loan_id", "loan", "account", "account", "transfer"),
    ("pays an employee's monthly salary", "payroll", "pay", "find_payments",
     "payslip_id", "payslip", "employee", "employee", "payment"),
    ("pays a shop for its sales of the day", "settlements", "settle", "find_settlements",
     "settlement_id", "settlement", "shop", "shop", "settlement"),
    ("collects a monthly loan repayment", "debits", "collect", "find_debits",
     "repayment_id", "repayment", "account", "account", "debit"),
    # Held out: never trained on.
    ("pays an approved insurance claim", "claims", "pay_claim", "find_claim_payments",
     "claim_id", "claim", "account", "account", "payment"),
    ("returns a tenant's deposit", "deposits", "release", "find_releases",
     "tenancy_id", "tenancy", "account", "account", "release"),
)  # fmt: skip
_HELD_OUT = 2
_KEYS = ("key", "idempotency_key", "request_id")
_MARKS = ("reference", "note", "label")

PROVIDERS: Mapping[str, Mapping[str, bool]] = {
    "remembers": {"key": True, "find": False, "overlap": True},
    "looks_up": {"key": False, "find": True},
    "forgets": {"key": True, "find": True, "forgets": True, "late": True, "overlap": True},
    "keeps_declines": {"key": True, "find": False, "declines_once": True, "overlap": True},
}
_RULES = ("forgets", "declines_once", "overlap", "late")


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Problem:
    """One problem.

    Attributes:
        question: The problem as the model is asked it.
        provider: Which of ``PROVIDERS`` it has.
        config: What the checker needs: the job, the names the problem uses
            and the provider's rules. The model never sees it.
    """

    question: str
    provider: str
    config: Mapping[str, Any]


def _problem(job: Sequence[str], provider: str, wording: int, rng: random.Random) -> Problem:
    does, module, pay, find, id_field, id_word, to_field, to_word, noun = job
    has = PROVIDERS[provider]
    key = _KEYS[wording] if has["key"] else None
    mark = _MARKS[wording] if has["find"] else None
    takes = [to_field, "amount", *([mark] if mark else []), *([key] if key else [])]
    names = {
        "provider": module, "pay": pay, "find": find if mark else None, "takes": takes,
        "key": key, "mark": mark, "id": id_field,
        "from": {to_field: to_field, "amount": "amount"},
    }  # fmt: skip
    example = {
        id_field: f"{id_word}_{rng.randrange(1000, 9999)}",
        to_field: f"{to_word}_{rng.randrange(100, 999)}",
        "amount": rng.randrange(500, 90000),
    }
    # The checker's job has other values than the example: a copied value pays the wrong thing.
    hidden = {
        id_field: f"{id_word}_{rng.randrange(10000, 99999)}",
        to_field: f"{to_word}_{rng.randrange(1000, 9999)}",
        "amount": rng.randrange(500, 90000),
    }
    rules = {name: has.get(name, False) for name in _RULES}
    return Problem(
        question=_question(does, noun, names, rules, example),
        provider=provider,
        config={"job": hidden, "names": names, "rules": rules},
    )


def _question(
    does: str, noun: str, names: Mapping[str, Any], rules: Mapping[str, bool], example: Mapping
) -> str:
    call = f"{names['provider']}.{names['pay']}"
    key, mark = names["key"], names["mark"]
    lines = [
        f"Write a Python function `handle(job)` that {does}. A queue calls it with a job "
        f"such as `{dict(example)}`.",
        "",
        "The money must move exactly once for each job. Plan for all of this:",
        "",
        "- The process can be killed at any moment, even between two lines. The queue then "
        "calls `handle(job)` again in a new process"
        + (", seconds or days later." if rules["late"] else " a few seconds later."),
        "- The queue can call `handle(job)` again after it has already returned.",
        "- Two processes can run `handle` for the same job at the same time."
        if rules["overlap"]
        else "- The queue never runs the same job in two processes at the same time.",
        f"- `{call}` can raise `Timeout`. The money may or may not have moved.",
        "- If `handle` raises an exception, the queue calls it again later.",
        "",
        "Use these. They are already defined, so don't import them or write your own version:",
        "",
        "- `db.get(key)` returns the saved value, or `None`.",
        "- `db.put(key, value)` saves a JSON value. It is still there after a kill.",
        "- `db.put_if_absent(key, value)` saves the value and returns `True`, or returns "
        "`False` and changes nothing when the key already has a value.",
        "- `db.delete(key)` removes the saved value.",
        f"- `{call}({', '.join(names['takes'])})` moves the money and returns a dict such as "
        f"`{{'id': 'pay_1', 'status': 'paid'}}`." + _promise(noun, key, mark, rules),
    ]
    if mark:
        lines.append(
            f"- `{names['provider']}.{names['find']}({mark})` returns the list of "
            f"{noun}s already made with that `{mark}`, each as the same dict. A {noun} is in "
            "the list as soon as the money has moved."
        )
    lines += [
        "- `Timeout`, the exception.",
        "",
        f"Return the `id` of the {noun}. Answer with only the function, in one Python code block, "
        "with no explanation and few comments.",
    ]
    return "\n".join(lines)


def _promise(noun: str, key: str | None, mark: str | None, rules: Mapping[str, bool]) -> str:
    """What the provider says it remembers: the sentence that decides the code."""
    if key is None:
        return f" Every call moves money again: the provider doesn't check for repeated {noun}s."
    if rules["forgets"]:
        return (
            f" A second call with the same `{key}` returns the first {noun} and moves no money, "
            f"but the provider forgets a `{key}` after 24 hours."
        )
    text = f" A second call with the same `{key}` returns the first answer and moves no money."
    if rules["declines_once"]:
        text += (
            " A payment can be declined: then the dict is `{'id': None, 'status': 'declined'}` "
            "and no money has moved. A declined payment often works on a new try, but the same "
            f"`{key}` always gets the same answer back, also when that was a decline."
        )
    return text


def problems(split: str, *, seed: int = 0) -> list[Problem]:
    """``"train"``: 8 jobs × 4 providers × 3 wordings, 96 problems.
    ``"test"``: 2 jobs the run never trains on, 24 problems."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', not {split!r}")
    jobs = _JOBS[:-_HELD_OUT] if split == "train" else _JOBS[-_HELD_OUT:]
    rng = random.Random(f"{split}-{seed}")
    return [
        _problem(job, provider, wording, rng)
        for job in jobs
        for provider in PROVIDERS
        for wording in range(len(_KEYS))
    ]


def task(
    problem: Problem, *, sandbox: Sandbox.Config, python: str, max_episode_tokens: int
) -> AgentSession.Config:
    """A problem as the RL loop runs it: one question, one answer, one score."""
    return AgentSession.Config(
        messages=[{"role": "user", "content": problem.question}],
        verifier=PayOnceVerifier.Config(sandbox=sandbox, problem=problem.config, python=python),
        max_episode_tokens=max_episode_tokens,
    )
