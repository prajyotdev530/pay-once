# pay-once

An RL recipe for [Goaly's Looper](https://looper.goaly.ai/wiki/introduction.html) that teaches a small open model to write payment code that pays **exactly once**, even when the process is killed halfway.

**Status: a 4-step trial has run from start to end. A longer run is next.**

## Why this problem

Code that moves money looks right long before it is right. It works in a demo, then a process is killed between "pay" and "save that we paid", the queue runs the job again, and someone is charged twice. Reading the code rarely shows it. Running it and killing it at every step does.

That makes it a good fit for RL: the score needs no judge model and no opinion. The money moved once, or it didn't.

## How an answer is scored

The model writes one function, `handle(job)`. The checker (`pay_once/world.py`) runs it in a new process, with a small fake bank and database that live outside that process. It counts the function's requests, then runs the job again once per story:

- the first payment is declined, where the provider does that;
- the queue sends the job a second time;
- the process is killed right after request 1, 2, 3, ...;
- the payment call times out, and the money did or didn't move;
- a second process runs the same job while the first one is paused, where the problem says that can happen;
- the next try comes three days later, where the problem says that can happen.

The checker decides the order of every step, so the same code gets the same verdict each time. The one exception is code that thinks for more than 4 seconds, which is stopped. The reward is 1 when every story ends with one payment of the right amount to the right place, half the share of stories that went right otherwise, and 0 when the code doesn't even work with nothing going wrong.

## Why one habit is not enough

There are four kinds of provider, and each needs different code:

| Provider | What it remembers | What the code has to do |
|---|---|---|
| `remembers` | every request key, for ever | send the same key each time |
| `looks_up` | no keys, but payments can be searched | search before paying |
| `forgets` | a key for 24 hours; payments can be searched | search, then pay with the same key |
| `keeps_declines` | a key for ever, with a declined answer too | save the try number, use a new key only after a decline |

`python -m pay_once.programs` runs one correct program and nine common mistakes against all four. The usual advice, "use the order id as the idempotency key", is only enough for the first one:

| Program | `remembers` | `looks_up` | `forgets` | `keeps_declines` |
|---|---|---|---|---|
| correct | ok | ok | ok | ok |
| pays with no check | pays twice | pays twice | pays twice | never pays |
| saves "done" after paying | pays twice | pays twice | pays twice | never pays |
| tries again with a new key | pays twice | pays twice | pays twice | never pays |
| takes a lock, never releases it | never pays | never pays | never pays | never pays |
| releases its lock at the end | never pays | never pays | never pays | never pays |
| **order id as the key, nothing else** | **ok** | pays twice | pays twice | never pays |
| searches, then a new key | pays twice | ok | pays twice | never pays |
| new key after a timeout | pays twice | pays twice | pays twice | pays twice |
| does nothing | never pays | never pays | never pays | never pays |

There are 96 training problems (8 kinds of payment × 4 providers × 3 wordings) and 24 held-out ones, about two kinds of payment the model never trains on.

## Run it

You need Python 3.12 and a Looper API key in `LOOPER_API_KEY`.

```bash
pip install -e .
python -m pay_once.programs                       # the table above, no key needed
python -m pay_once.measure --answers before.jsonl # how the untrained model does
python -m pay_once.train --steps 4                # a short trial
```

The model's code runs in Docker by default. `--sandbox local` runs it with no isolation, so only use that on a machine you can throw away, such as a Colab one. `pay_once.ipynb` is the same run for Colab.

Measure first. If the untrained model already pays once everywhere, the problems are too easy and training on them shows nothing.

## Known limits

- The problems come from templates, so a model may learn the templates. The held-out set has new kinds of payment, but the same four providers.
- One fault per story. Two faults in one job, such as a kill and then a timeout, are not tried.
- The fake provider shows a payment in its search at once. Some real ones take a while.
- Code that attacks the checker itself is only partly covered: printing a fake verdict or stopping the checker earns 0.

## Credits

Built on the RL loop, episode session, sandboxes and verifier interface of [goaly-looper-cookbook](https://github.com/goalyinc/looper-cookbook) (Apache-2.0). I used Claude to help write and test this code.
