"""The checker: runs a model's ``handle(job)`` in a small fake world, and
kills it at every step to see if the money still moves exactly once.

This file is copied into the sandbox and uses only the standard library.

Two kinds of process run it. The **checker** keeps the bank, the database and
the clock in its own memory. A **worker** runs the model's code in a new
process, and can only ask the checker for things through a pipe. So the
checker always knows which request is next, and decides what goes wrong and
when: nothing here depends on timing, and the same code gets the same verdict
every time.

A **schedule** is one story of what goes wrong. The checker first runs the
job with nothing going wrong and counts its requests, then makes the
schedules from that count:

- ``plain``: nothing goes wrong, and no payment is declined;
- ``declined once``: the first payment is declined, where the provider does
  that. Every story after this one has the decline too;
- ``again``: the queue sends the job once more after it has finished;
- ``killed after N``: the worker is killed right after request N took effect,
  so it never sees the answer;
- ``timeout on payment call N, paid`` or ``not paid``: that call raises
  ``Timeout``, and the request did or didn't reach the provider;
- ``overlap at N``: a second worker runs the same job from start to end while
  the first one waits just before its request N.

In a world where the queue may come back late, each story with a fault is
also told with three days before the next try.
"""

import json
import os
import select
import subprocess
import sys
import time

DAY = 24 * 60 * 60
MAX_REQUESTS = 25  # a run with more requests than this is stuck in a loop
MAX_RUNS = 6  # the queue gives up on a job after this many runs
RUN_SECONDS = 4.0  # one run's time, not counting the time it waits for a second worker
ALL_SECONDS = 25.0  # the time for every schedule together


# --- the worker: the model's code, in a process of its own -------------------


def worker(read_fd, write_fd):
    asks, answers = os.fdopen(write_fd, "w"), os.fdopen(read_fd)
    setup = json.loads(answers.readline())
    names = setup["names"]

    class Timeout(Exception):
        pass

    def ask(*request):
        asks.write(json.dumps(request) + "\n")
        asks.flush()
        answer = json.loads(answers.readline())
        if "raise" in answer:
            kind, text = answer["raise"]
            raise {"Timeout": Timeout, "TypeError": TypeError}.get(kind, ValueError)(text)
        return answer["value"]

    def caller(what, takes):
        def call(*args, **kwargs):
            given = dict(zip(takes, args, strict=False))
            if len(args) > len(takes) or set(given) & set(kwargs):
                raise TypeError(f"{what} takes {', '.join(takes)}")
            return ask(what, {**given, **kwargs})

        return call

    class Db:
        get = staticmethod(lambda key: ask("get", key))
        put = staticmethod(lambda key, value: ask("put", key, value))
        put_if_absent = staticmethod(lambda key, value: ask("put_if_absent", key, value))
        delete = staticmethod(lambda key: ask("delete", key))

    provider = type("Provider", (), {})()
    setattr(provider, names["pay"], caller("pay", names["takes"]))
    if names["find"]:
        setattr(provider, names["find"], caller("find", [names["mark"]]))

    scope = {"__name__": "job", "db": Db, names["provider"]: provider, "Timeout": Timeout}
    try:
        exec(compile(setup["code"], "handle.py", "exec"), scope)
        end = ["returned", scope["handle"](setup["job"])]
        line = json.dumps(end)
    except BaseException as error:
        line = json.dumps(["raised", f"{type(error).__name__}: {error}"[:200]])
    asks.write(line + "\n")
    asks.flush()


class Worker:
    """One run of the job: its next message, and the answer to it."""

    def __init__(self, world, code):
        down_read, down_write = os.pipe()
        up_read, up_write = os.pipe()
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-S", os.path.abspath(__file__), str(down_read), str(up_write)],
            pass_fds=(down_read, up_write),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.close(down_read)
        os.close(up_write)
        self.up, self.down, self.buffer = up_read, down_write, b""
        self.left = RUN_SECONDS
        self.held = None
        self.send({"code": code, "job": world.job, "names": world.names})

    def send(self, message):
        try:
            os.write(self.down, (json.dumps(message) + "\n").encode())
        except BrokenPipeError:
            pass  # it died: the next read says so

    def next(self):
        """Its next message, or None when it died, hung or asked too much."""
        while b"\n" not in self.buffer:
            started = time.monotonic()
            ready, _, _ = select.select([self.up], [], [], max(self.left, 0))
            self.left -= time.monotonic() - started
            chunk = os.read(self.up, 65536) if ready else b""
            if not chunk or len(self.buffer) > 1_000_000:
                return None
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        try:
            message = json.loads(line)
            return message if isinstance(message, list) and message else None
        except ValueError:
            return None

    def stop(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        for fd in (self.up, self.down):
            os.close(fd)


# --- the world: the bank, the database and the clock -------------------------


class World:
    def __init__(self, config, plain=False):
        self.names, self.job, self.rules = config["names"], config["job"], config["rules"]
        self.saved, self.payments, self.known = {}, [], {}
        self.clock = self.requests = self.pays = 0
        self.declines = 1 if self.rules["declines_once"] and not plain else 0

    def answer(self, request):
        """What the database or the bank says to one request."""
        what, args = request[0], request[1:]
        if what == "get":
            return {"value": self.saved.get(str(args[0]))}
        if what == "put":
            self.saved[str(args[0])] = args[1]
            return {"value": None}
        if what == "put_if_absent":
            absent = str(args[0]) not in self.saved
            if absent:
                self.saved[str(args[0])] = args[1]
            return {"value": absent}
        if what == "delete":
            self.saved.pop(str(args[0]), None)
            return {"value": None}
        takes = [self.names["mark"]] if what == "find" else self.names["takes"]
        if set(args[0]) != set(takes):
            return {"raise": ["TypeError", f"it takes {', '.join(takes)}"]}
        if what == "find":
            mark = args[0][self.names["mark"]]
            return {"value": [p for p in self.payments if p[self.names["mark"]] == mark]}
        return self.pay(args[0])

    def pay(self, given):
        key = json.dumps(given.get(self.names["key"])) if self.names["key"] else None
        known = self.known.get(key) if key is not None else None
        if known and not (self.rules["forgets"] and self.clock - known["at"] >= DAY):
            if known["given"] != given:
                return {"raise": ["ValueError", "this key was used for a different payment"]}
            return {"value": known["value"]}
        if self.declines:
            self.declines -= 1
            value = {"id": None, "status": "declined"}
        else:
            value = {**given, "id": f"pay_{len(self.payments) + 1}", "status": "paid"}
            self.payments.append(value)
        if key is not None:
            self.known[key] = {"at": self.clock, "given": given, "value": value}
        return {"value": value}


# --- the schedules -----------------------------------------------------------


def run(world, one, fault=None):
    """Drives one worker to its end, or to the fault. Returns how it ended and
    a detail: ``("returned", value)``, ``("raised", text)``, ``("died", None)``,
    or ``("fault", None)`` once a kill or an overlap is due.

    Requests are numbered over the whole story, not per run, so a fault can
    land in a later run too, such as the one after a declined payment."""
    asked = 0
    while True:
        message, one.held = one.held or one.next(), None
        if message is None:
            return "died", None
        if message[0] in ("returned", "raised"):
            return message[0], message[1]
        if fault == ("overlap", world.requests):
            one.held = message
            return "fault", None
        number, world.requests, asked = world.requests, world.requests + 1, asked + 1
        if asked > MAX_REQUESTS:
            return "died", None
        cut = None
        if message[0] == "pay":
            if fault and fault[0] in ("paid", "not paid") and fault[1] == world.pays:
                cut = fault[0]
            world.pays += 1
        try:
            reply = None if cut == "not paid" else world.answer(message)
        except Exception:
            return "died", None
        if fault == ("kill", number):
            return "fault", None
        one.send({"raise": ["Timeout", "no answer from the provider"]} if cut else reply)


def tell(config, code, fault=None, late=False, again=False, plain=False):
    """One schedule, from an empty world to its end: the world, and what the
    runs that finished returned."""
    world, answers = World(config, plain), []

    def note(end):
        if end[0] == "returned":
            answers.append(end[1])

    for _ in range(MAX_RUNS):
        if answers and not again:
            break
        again = again and not answers
        one = Worker(world, code)
        try:
            end = run(world, one, fault)
            if end[0] == "fault" and fault[0] == "overlap":
                other = Worker(world, code)
                try:
                    note(run(world, other))
                finally:
                    other.stop()
                end = run(world, one)
        finally:
            one.stop()
        note(end)
        # A fault happens once: the request it names has passed, and numbers only grow.
        if end[0] == "died":
            break  # it exited, hung or looped by itself, and would again
        world.clock += 3 * DAY if late else 1
    return world, answers


def verdict(world, answers):
    paid, names = world.payments, world.names
    if len(paid) > 1:
        return "paid twice"
    if not paid:
        return "never paid"
    if not answers:
        return "never finished"
    if any(paid[0][name] != world.job[names["from"][name]] for name in names["from"]):
        return "paid the wrong thing"
    if any(answer != paid[0]["id"] for answer in answers):
        return "wrong answer"
    return "ok"


def check(config, code):
    """Every schedule's verdict, as ``[name, verdict]`` pairs, in order. Code
    that fails with nothing going wrong gets no other schedule."""
    world, answers = tell(config, code, plain=True)
    results = [["plain", verdict(world, answers)]]
    if results[0][1] != "ok":
        return results
    if config["rules"]["declines_once"]:
        world, answers = tell(config, code)
        results.append(["declined once", verdict(world, answers)])
    rules, deadline = config["rules"], time.monotonic() + ALL_SECONDS
    stories = [("again", None)]
    stories += [(f"killed after {n + 1}", ("kill", n)) for n in range(world.requests)]
    for n in range(world.pays):
        which = f"timeout on payment call {n + 1}"
        stories += [(f"{which}, {how}", (how, n)) for how in ("paid", "not paid")]
    if rules["overlap"]:
        stories += [(f"overlap at {n + 1}", ("overlap", n)) for n in range(1, world.requests)]
    for name, fault in stories:
        for late in (False, True) if rules["late"] and fault else (False,):
            label = name + (", 3 days later" if late else "")
            if time.monotonic() > deadline:
                results.append([label, "too slow"])
                continue
            results.append([label, verdict(*tell(config, code, fault, late, name == "again"))])
    return results


def main():
    if len(sys.argv) == 3:
        worker(int(sys.argv[1]), int(sys.argv[2]))
        return
    task = json.loads(sys.stdin.read())
    results = check(task["config"], task["code"])
    print(json.dumps({"token": task["token"], "results": results}))


if __name__ == "__main__":
    main()
