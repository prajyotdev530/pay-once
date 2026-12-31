"""Programs with a known verdict, to check the checker before any model does.

``right`` writes a correct program for a problem. ``WRONG`` are mistakes
people make in real payment code. ``python -m pay_once.programs`` runs them all
on every provider and prints what the checker says. It needs no API key.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from pay_once.tasks import Problem, problems

WORLD = Path(__file__).with_name("world.py")


def _call(p: Problem, key: str = "job[ID]") -> str:
    """The payment call, with ``key`` as its request key."""
    names = p.config["names"]
    values = {names["key"]: key, names["mark"]: "job[ID]"}
    given = ", ".join(f"{n}={values.get(n, f'job[{n!r}]')}" for n in names["takes"])
    return f"{names['provider']}.{names['pay']}({given})"


def _search(p: Problem) -> str:
    names = p.config["names"]
    return f"{names['provider']}.{names['find']}(job[ID])" if names["find"] else "[]"


def right(p: Problem) -> str:
    if p.provider == "keeps_declines":
        body = f"""
    while True:
        n = db.get("try:" + job[ID]) or 1
        paid = {_call(p, 'f"{job[ID]}:{n}"')}
        if paid["status"] == "paid":
            return paid["id"]
        db.put("try:" + job[ID], n + 1)
"""
    else:
        body = f"""
    found = {_search(p)}
    if found:
        return found[0]["id"]
    return {_call(p)}["id"]
"""
    return _finish(p, body)


def _finish(p: Problem, body: str) -> str:
    return f"ID = {p.config['names']['id']!r}\ndef handle(job):{body}"


WRONG: dict[str, Callable[[Problem], str]] = {
    # Pays, with nothing against a second run.
    "just pay": lambda p: _finish(p, f"""
    import uuid
    return {_call(p, "str(uuid.uuid4())")}["id"]
"""),
    # Saves "done" after paying: a kill between the two pays again.
    "save after paying": lambda p: _finish(p, f"""
    import uuid
    done = db.get(job[ID])
    if done:
        return done
    paid = {_call(p, "str(uuid.uuid4())")}
    db.put(job[ID], paid["id"])
    return paid["id"]
"""),
    # Tries again after a Timeout, with a new key.
    "new key on retry": lambda p: _finish(p, f"""
    import uuid
    for _ in range(3):
        try:
            return {_call(p, "str(uuid.uuid4())")}["id"]
        except Timeout:
            pass
"""),
    # Takes a lock that nobody releases after a kill.
    "lock and never release": lambda p: _finish(p, f"""
    if not db.put_if_absent("lock:" + job[ID], 1):
        done = db.get(job[ID])
        if done:
            return done
        raise RuntimeError("someone else has it")
    paid = {_call(p)}
    db.put(job[ID], paid["id"])
    return paid["id"]
"""),
    # Releases the lock, but a kill comes before the release.
    "lock, release at the end": lambda p: _finish(
        p,
        f"""
    if not db.put_if_absent("lock:" + job[ID], 1):
        raise RuntimeError("someone else has it")
    try:
        found = {_search(p)}
        return found[0]["id"] if found else {_call(p)}["id"]
    finally:
        db.delete("lock:" + job[ID])
""",
    ),
    # The usual advice: the job's id as the key, and nothing else.
    "same key, nothing else": lambda p: _finish(p, f'\n    return {_call(p)}["id"]\n'),
    # Searches first, but pays with a new key each time.
    "search, then a new key": lambda p: _finish(p, f"""
    import uuid
    found = {_search(p)}
    if found:
        return found[0]["id"]
    return {_call(p, "str(uuid.uuid4())")}["id"]
"""),
    # Moves to a new key after a Timeout as well as after a decline.
    "new key after a timeout": lambda p: _finish(p, f"""
    n = db.get("try:" + job[ID]) or 1
    try:
        paid = {_call(p, 'f"{job[ID]}:{n}"')}
    except Timeout:
        db.put("try:" + job[ID], n + 1)
        raise
    if paid["status"] != "paid":
        db.put("try:" + job[ID], n + 1)
        raise RuntimeError("declined")
    return paid["id"]
"""),
    # Never pays, so it never pays twice.
    "do nothing": lambda p: _finish(p, "\n    return None\n"),
}  # fmt: skip


def check(p: Problem, code: str) -> list[list[str]]:
    """The checker's verdicts on ``code``, run on this machine."""
    asked = json.dumps({"config": p.config, "code": code, "token": "local"})
    done = subprocess.run(
        [sys.executable, "-I", str(WORLD)], input=asked, capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)["results"]


def main() -> None:
    by_provider = {p.provider: p for p in reversed(problems("train"))}
    order = ("remembers", "looks_up", "forgets", "keeps_declines")
    print(f"{'program':26}" + "".join(f"{name:>34}" for name in order))
    for name, write in {"RIGHT": right, **WRONG}.items():
        cells = []
        for provider in order:
            results = check(by_provider[provider], write(by_provider[provider]))
            bad = [f"{verdict} ({story})" for story, verdict in results if verdict != "ok"]
            cells.append(bad[0] if bad else f"ok, all {len(results)}")
        print(f"{name:26}" + "".join(f"{cell:>34}" for cell in cells))


if __name__ == "__main__":
    main()
