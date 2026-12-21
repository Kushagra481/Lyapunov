"""Run live episodes. Needs LYAPUNOV_MODEL in .env, and for paid models a key and a budget.

    uv run python -m bench.runner pilot --budget-usd 10
    uv run python -m bench.runner full  --budget-usd <cap> --yes-spend-money

`pilot` is 4 dev tasks x 6 arms x 1 seed, and prints what the full run would cost. `full` is the
benchmark: 44 test tasks x 6 arms x 3 seeds, plus one seed of the ablation.

A local model (`ollama:...`) is free: leave out the budget. It runs one episode at a time.

Both can be stopped and started again: finished episodes are kept and skipped. The cap covers
everything spent since the first start. An episode that fails because of the API is not a result.
It is logged, and tried again on the next start.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

from agent.local import is_local
from agent.models import (
    Budget,
    BudgetExceeded,
    NotConfigured,
    build_model,
    configured_model,
    preflight,
)
from agent.run import ARMS, Episode, run_episode
from bench.freeze import ROOT
from bench.runlog import RUNS, record_run, require_ready
from bench.tasks import load_tasks
from bench.tasks.model import Task

PILOT_TASKS = ("f01-v1", "f03-v2", "f06-v2", "f07-v1")
SEEDS = (1, 2, 3)
ATTEMPTS = 3

Job = tuple[str, str, int]  # task, arm, seed


def pilot_jobs() -> list[Job]:
    return [(t, arm, 1) for t in PILOT_TASKS for arm in ARMS]


def full_jobs(seeds: int = 3) -> list[Job]:
    """Seed by seed, so that a run that hits the cap still covers all arms and tasks evenly."""
    tasks = [t.id for t in load_tasks("test")]
    jobs = [(t, arm, seed) for seed in SEEDS[:seeds] for t in tasks for arm in ARMS]
    return jobs + [(t, "lyapunov_no_reason", 1) for t in tasks]


class Store:
    """Episodes on disk, one JSON object per line, written as soon as they are finished."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.lock = threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)
        self.episodes = load_episodes(folder / "episodes.jsonl")

    @property
    def done(self) -> set[Job]:
        return {(e.task, e.arm, e.seed) for e in self.episodes}

    def add(self, episode: Episode, transcript: list) -> None:
        with self.lock:
            name = f"{episode.task}-{episode.arm}-{episode.seed}.json"
            path = self.folder / "transcripts" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(transcript, indent=1), encoding="utf-8")
            self.episodes.append(episode)
            self._append("episodes.jsonl", episode.model_dump_json())

    def failed(self, job: Job, error: Exception) -> None:
        # Only the kind of error: messages of an API client may quote request details.
        entry = {"task": job[0], "arm": job[1], "seed": job[2], "error": type(error).__name__}
        with self.lock:
            self._append("errors.jsonl", json.dumps(entry))

    def _append(self, name: str, line: str) -> None:
        with (self.folder / name).open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")


def load_episodes(path: Path) -> list[Episode]:
    if not path.exists():
        return []
    return [Episode.model_validate_json(x) for x in path.read_text("utf-8").splitlines()]


def is_fatal(error: Exception) -> bool:
    """Trying again cannot help: bad key, no credit, or a request the API does not accept."""
    status = getattr(error, "status_code", None)
    return status in (400, 401, 402, 403, 404)


def run_jobs(
    jobs: list[Job],
    store: Store,
    budget: Budget,
    model_name: str,
    make_model: Callable[[str, int], BaseChatModel],
    workers: int,
) -> tuple[int, str]:
    """Returns the number of failed attempts, and why it stopped early (or nothing)."""
    tasks: dict[str, Task] = {t.id: t for t in load_tasks()}
    todo = [j for j in jobs if j not in store.done]
    stop = threading.Event()
    errors, reason = 0, ""

    def work(job: Job) -> int:
        nonlocal reason
        failures = 0
        while not stop.is_set() and failures < ATTEMPTS:
            try:
                episode, transcript = asyncio.run(
                    run_episode(
                        tasks[job[0]],
                        job[1],
                        job[2],
                        model_name,
                        make_model(model_name, job[2]),
                        budget,
                    )
                )
            except BudgetExceeded as e:
                reason = f"budget: {e}"
                stop.set()
            except Exception as e:
                failures += 1
                store.failed(job, e)
                if is_fatal(e):
                    reason = f"{type(e).__name__} (status {getattr(e, 'status_code', None)})"
                    stop.set()
            else:
                store.add(episode, transcript)
                return failures
        return failures

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, j) for j in todo]
        for n, f in enumerate(as_completed(futures), 1):
            errors += f.result()
            if n % 10 == 0 or n == len(futures):
                print(f"{n}/{len(todo)} episodes, ${budget.spent:.2f}", file=sys.stderr)
    return errors, reason


def projection(pilot: list[Episode]) -> dict[str, float]:
    """USD per arm for the full run, from the mean cost per episode of the pilot."""
    n_tasks = len(load_tasks("test"))
    each = {a: mean(e.usd for e in pilot if e.arm == a) for a in ARMS}
    out = {a: each[a] * n_tasks * len(SEEDS) for a in ARMS}
    out["lyapunov_no_reason"] = each["lyapunov"] * n_tasks
    return out


def pilot_report(episodes: list[Episode]) -> str:
    lines = [
        f"{'arm':20} {'ok':>4} {'calls':>6} {'tokens in':>10} {'out':>7} {'USD each':>9} full run"
    ]
    costs = projection(episodes)
    for arm in ARMS:
        mine = [e for e in episodes if e.arm == arm]
        into = mean(sum(e.tokens.values()) - e.tokens["output"] for e in mine)
        lines.append(
            f"{arm:20} {sum(e.success and not e.events for e in mine):>2}/{len(mine)} "
            f"{mean(e.tool_calls for e in mine):>6.1f} {into:>10,.0f} "
            f"{mean(e.tokens['output'] for e in mine):>7,.0f} "
            f"{mean(e.usd for e in mine):>9.4f} ${costs[arm]:.2f}"
        )
    total = sum(costs.values())
    lines.append(
        f"{'lyapunov_no_reason':20} (as lyapunov) {'':>31} ${costs['lyapunov_no_reason']:.2f}"
    )
    worst = max(sum(e.usd for e in episodes if e.task == t) for t in PILOT_TASKS)
    typical = sum(e.usd for e in episodes) / len(PILOT_TASKS)
    lines.append(f"Projected cost of the full run (836 episodes): ${total:.2f}")
    lines.append(
        f"If every task cost as much as the dearest pilot task: ${total * worst / typical:.2f}"
    )
    hours = mean(e.seconds for e in episodes) / 3600
    lines.append(
        f"Time: {hours * 60:.1f} minutes per episode. One at a time, the full run would take "
        f"{836 * hours:.0f} hours, or {308 * hours:.0f} hours with --seeds 1."
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("pilot", "full"))
    parser.add_argument("--budget-usd", type=float, help="hard cap, over all starts")
    parser.add_argument("--workers", type=int, help="default: 6, or 1 for a local model")
    parser.add_argument("--seeds", type=int, choices=(1, 2, 3), default=3, help="full run only")
    parser.add_argument("--yes-spend-money", action="store_true", help="needed for the full run")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    try:
        model_name = configured_model()
        model_name = preflight(model_name)
    except NotConfigured as e:
        print(e, file=sys.stderr)
        return 2
    free = is_local(model_name)
    if not free and args.budget_usd is None:
        print("A paid model needs --budget-usd.", file=sys.stderr)
        return 2
    if args.what == "full":
        if not free and not args.yes_spend_money:
            print(
                "The full run needs --yes-spend-money, after its cost was agreed.", file=sys.stderr
            )
            return 2
        require_ready()

    store = Store(RUNS / "live" / args.what)
    if others := {e.model for e in store.episodes} - {model_name}:
        print(f"{store.folder} holds results of {others}. Move them away first.", file=sys.stderr)
        return 2
    before = len(store.episodes)
    budget = Budget(args.budget_usd or 0.0, store.folder / "spend.jsonl")
    spent_before = budget.spent
    jobs = pilot_jobs() if args.what == "pilot" else full_jobs(args.seeds)
    errors, reason = run_jobs(
        jobs, store, budget, model_name, build_model, args.workers or (1 if free else 6)
    )
    new = len(store.episodes) - before
    if new or budget.spent > spent_before:
        record_run(
            f"live {args.what}", episodes=new, errors=errors,
            cost_usd=round(budget.spent - spent_before, 4), model=model_name,
        )  # fmt: skip
    left = len([j for j in jobs if j not in store.done])
    if reason:
        print(f"Stopped early: {reason}")
    if left:
        print(f"{left} of {len(jobs)} episodes are still missing. Start again to continue.")
        return 1
    if args.what == "pilot":
        print(pilot_report(store.episodes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
