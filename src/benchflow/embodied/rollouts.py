"""Seeded rollouts: pass@k, variance and reset reproducibility over a job.

A job run with ``bench eval run --seeds 0-4`` has one trial per (task, seed). `seed_report` groups trials by base
task (from the episode record, else the ``<task>--seed-<n>`` folder name) and reports, per task: rewards by seed,
mean, sample standard deviation, the unbiased pass@k for k = 1..n (Chen et al. 2021), and whether trials with the
same seed started from the same initial state; then the means over tasks.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from benchflow._utils.reachable_write import ReachablePath
from benchflow._utils.scoring import below_zero_caveat, verifier_status

from .sidecar import split_seed_name


def parse_seeds(text: str) -> list[int]:
    """``"0-4"`` -> [0, 1, 2, 3, 4]; ``"0,3,7"`` -> [0, 3, 7]; ``"5"`` -> [5]; ranges and lists combine.
    Seeds are non-negative integers."""
    seeds: list[int] = []
    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            a, b = int(lo), int(hi)
            if b < a:
                raise ValueError(f"empty seed range {part!r}")
            seeds += list(range(a, b + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError("no seeds given")
    if any(s < 0 for s in seeds):
        raise ValueError("seeds must be non-negative")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"repeated seeds in {text!r}")
    return seeds


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    """95% Wilson score interval for k passes out of n (well defined at 0% and 100%)."""
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def bootstrap_ci(
    values: list[float], n_boot: int = 2000, seed: int = 0
) -> list[float] | None:
    """95% percentile bootstrap interval of the mean (fixed seed: reports are reproducible)."""
    import random

    if not values:
        return None
    if len(values) == 1:
        return [values[0], values[0]]
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(n_boot))
    return [
        round(means[int(0.025 * n_boot)], 6),
        round(means[int(0.975 * n_boot) - 1], 6),
    ]


def reduce(values: list[float], how: str) -> float | None:
    """Epoch reducers: mean, median, max, min, mode."""
    if not values:
        return None
    if how == "mean":
        return statistics.fmean(values)
    if how == "median":
        return statistics.median(values)
    if how == "max":
        return max(values)
    if how == "min":
        return min(values)
    if how == "mode":
        return statistics.mode(values)
    raise ValueError(f"unknown reducer {how!r} (mean, median, max, min, mode)")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of P(at least one of k samples passes) from n samples with c passes."""
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _latest_results(job_dir: Path) -> list[tuple[Path, dict]]:
    """One result per task name, as resume and summary select them: the attempt the run kept, never
    one it retried (in a job with no attempt records: scored beats unscored, then newest).
    Retry attempts and results nested inside a trial (e.g. the episode record) are not extra trials."""
    from benchflow._utils.attempt_decision import final_attempt
    from benchflow._utils.result_paths import iter_task_result_paths

    chains: dict[str, list[tuple[tuple, Path, dict]]] = {}
    for path in iter_task_result_paths(Path(job_dir)):
        try:
            r = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(r, dict):
            continue
        task = r.get("task_name") or path.parent.name.split("__")[0]
        rank = (r.get("rewards") is not None, path.stat().st_mtime, str(path))
        chains.setdefault(task, []).append((rank, path, r))
    best = [
        kept
        for chain in chains.values()
        if (
            kept := final_attempt(
                chain,
                folder=lambda c: c[1].parent,
                earlier_rule=lambda left: max(left, key=lambda c: c[0]),
            )
        )
        is not None
    ]
    return [(p, r) for _, p, r in sorted(best, key=lambda x: str(x[1]))]


def _trial_rows(job_dir: Path) -> list[dict]:
    rows = []
    for rj, r in _latest_results(job_dir):
        name = r.get("task_name") or rj.parent.name.split("__")[0]
        base, seed = split_seed_name(name)
        ep = ReachablePath.rollout(rj.parent, "verifier") / "episode" / "result.json"
        epr: dict[str, Any] = {}
        if ep.exists():
            try:
                epr = json.loads(ep.read_text())
            except json.JSONDecodeError:
                epr = {}
        if seed is None and "seed" in epr:
            seed = int(epr["seed"])
        rewards = r.get("rewards") or {}
        reward = rewards.get("reward") if isinstance(rewards, dict) else None
        rows.append(
            {
                "trial": rj.parent.name,
                "task": base,
                "seed": seed,
                "reward": None if reward is None else float(reward),
                "error": r.get("error") or r.get("verifier_error"),
                "verifier_status": verifier_status(
                    r.get("rewards"), r.get("verifier_error")
                ),
                "outcome": epr.get("outcome"),
                "steps_used": epr.get("steps_used"),
                "return": epr.get("return"),
                "initial_state_sha256": epr.get("initial_state_sha256"),
                "mode": epr.get("embodiment_mode") or epr.get("mode") or "sim",
            }
        )
    return rows


def _seed_score(row: dict) -> float | None:
    if row.get("verifier_status") == "no_usable_reward":
        return 0.0
    return row["reward"] if not row["error"] else None


def seed_report(job_dir: str | Path, rows: list[dict] | None = None) -> dict:
    rows = _trial_rows(Path(job_dir)) if rows is None else rows
    tasks: dict[str, dict] = {}
    for row in rows:
        t = tasks.setdefault(row["task"], {"trials": []})
        t["trials"].append(row)
    out_tasks: dict[str, dict] = {}
    for name, t in sorted(tasks.items()):
        # Every trial counts (an errored one as a fail, reward 0); the
        # *_scored_only figures are over the scored trials only.
        scored = [r for r in t["trials"] if r["reward"] is not None and not r["error"]]
        rewards = [value for r in t["trials"] if (value := _seed_score(r)) is not None]
        n_scored = len(rewards)
        n = len(t["trials"])
        c = sum(1 for x in rewards if x >= 1.0)
        by_seed: dict[str, list] = {}
        hashes: dict[str, set] = {}
        for r in t["trials"]:
            key = str(r["seed"])
            by_seed.setdefault(key, []).append(r["reward"])
            if r["initial_state_sha256"]:
                hashes.setdefault(key, set()).add(r["initial_state_sha256"])
        entry: dict[str, Any] = {
            "n": n,
            "scored": n_scored,
            "errored": n - n_scored,
            "passes": c,
            "rewards_by_seed": by_seed,
            "mean": sum(rewards) / n if n else None,
            "mean_scored_only": statistics.fmean(rewards) if rewards else None,
            # The spread and the reducers describe the scored rewards.
            "std": statistics.stdev(rewards)
            if n_scored > 1
            else (0.0 if n_scored == 1 else None),
            "pass_at_k": {
                str(k): round(pass_at_k(n, c, k), 6) for k in range(1, n + 1)
            },
            "pass_at_k_scored_only": {
                str(k): round(pass_at_k(n_scored, c, k), 6)
                for k in range(1, n_scored + 1)
            },
            "pass_rate_ci95": wilson(c, n),
            "reducers": {h: reduce(rewards, h) for h in ("median", "max", "min")},
            "mode": sorted({str(r.get("mode") or "sim") for r in t["trials"]}),
            "mean_return": statistics.fmean(
                [r["return"] for r in scored if r["return"] is not None]
            )
            if any(r["return"] is not None for r in scored)
            else None,
        }
        repeated = {
            s: len(h) == 1 for s, h in hashes.items() if len(by_seed.get(s, [])) > 1
        }
        if repeated:
            entry["reset_reproducible"] = all(repeated.values())
        entry["distinct_initial_states"] = (
            len({h for hs in hashes.values() for h in hs}) or None
        )
        out_tasks[name] = entry

    def mean_of(key: str) -> float | None:
        values = [e[key] for e in out_tasks.values() if e[key] is not None]
        return statistics.fmean(values) if values else None

    def pass_at_ks(key: str) -> dict[str, float]:
        ks = sorted({int(k) for e in out_tasks.values() for k in e[key]})
        return {
            str(k): round(
                statistics.fmean(
                    [e[key][str(k)] for e in out_tasks.values() if str(k) in e[key]]
                ),
                6,
            )
            for k in ks
        }

    summary: dict[str, Any] = {
        "tasks": len(out_tasks),
        "trials": len(rows),
        "mean_reward": mean_of("mean"),
        "mean_reward_scored_only": mean_of("mean_scored_only"),
        "pass_at_k": pass_at_ks("pass_at_k"),
        "pass_at_k_scored_only": pass_at_ks("pass_at_k_scored_only"),
    }

    def solved(r: dict) -> bool:
        return r["reward"] is not None and not r["error"] and r["reward"] >= 1.0

    all_scored = [value for r in rows if (value := _seed_score(r)) is not None]
    passes = sum(1 for r in rows if solved(r))
    summary["scored"] = len(all_scored)
    summary["pass_rate"] = round(passes / len(rows), 6) if rows else None
    summary["pass_rate_ci95"] = wilson(passes, len(rows))
    summary["pass_rate_scored_only"] = (
        round(passes / len(all_scored), 6) if all_scored else None
    )
    summary["pass_rate_scored_only_ci95"] = wilson(passes, len(all_scored))
    summary["mean_reward_caveat"] = below_zero_caveat(
        all_scored, unscored=len(rows) - len(all_scored)
    )
    task_means = [e["mean"] for e in out_tasks.values() if e["mean"] is not None]
    summary["mean_reward_ci95"] = bootstrap_ci(task_means)
    by_mode: dict[str, list[dict]] = {}
    for r in rows:
        by_mode.setdefault(str(r.get("mode") or "sim"), []).append(r)
    summary["by_mode"] = {
        m: {
            "trials": len(v),
            "scored": sum(1 for r in v if _seed_score(r) is not None),
            "pass_rate": round(sum(1 for r in v if solved(r)) / len(v), 6),
            "pass_rate_ci95": wilson(sum(1 for r in v if solved(r)), len(v)),
        }
        for m, v in sorted(by_mode.items())
    }
    return {"summary": summary, "tasks": out_tasks}


def format_report(report: dict) -> str:
    lines = []
    ks = list(report["summary"]["pass_at_k"])
    head = f"{'task':<44} {'n':>3} {'pass':>4} {'mean':>6} {'std':>6} " + " ".join(
        f"{'p@' + k:>6}" for k in ks
    )
    lines.append(head)
    for name, e in report["tasks"].items():
        mean = "-" if e["mean"] is None else f"{e['mean']:.3f}"
        std = "-" if e["std"] is None else f"{e['std']:.3f}"
        pk = " ".join(
            f"{e['pass_at_k'][k]:>6.3f}" if k in e["pass_at_k"] else f"{'-':>6}"
            for k in ks
        )
        lines.append(
            f"{name[:44]:<44} {e['n']:>3} {e['passes']:>4} {mean:>6} {std:>6} {pk}"
        )
    s = report["summary"]
    mr = "-" if s["mean_reward"] is None else f"{s['mean_reward']:.3f}"
    lines.append(
        f"{'all tasks':<44} {s['trials']:>3} {'':>4} {mr:>6} {'':>6} "
        + " ".join(f"{v:>6.3f}" for v in s["pass_at_k"].values())
    )
    if any(len(e.get("rewards_by_seed") or {}) > 1 for e in report["tasks"].values()):
        lines.append(
            "p@k samples k of a task's trials across its seeds: each seed is another initial state, "
            "so it is not k tries of one episode"
        )
    if s.get("pass_rate") is not None:
        ci = s.get("pass_rate_ci95") or [None, None]
        lines.append(
            f"pass rate {s['pass_rate']:.3f} (95% Wilson interval {ci[0]:.3f}-{ci[1]:.3f})"
        )
    scored = s.get("scored")
    if scored is not None and scored < s["trials"]:
        mrs = s.get("mean_reward_scored_only")
        prs = s.get("pass_rate_scored_only")
        lines.append(
            f"scored only ({scored} of {s['trials']} trials): pass rate "
            + ("-" if prs is None else f"{prs:.3f}")
            + ", mean reward "
            + ("-" if mrs is None else f"{mrs:.3f}")
        )
    if s.get("mean_reward_caveat"):
        lines.append(s["mean_reward_caveat"])
    modes = s.get("by_mode") or {}
    if len(modes) > 1:  # one mode would repeat the pass rate line above
        for mode, m in modes.items():
            ci = m["pass_rate_ci95"]
            lines.append(
                f"  {mode}: {m['trials']} trials, pass rate {m['pass_rate']:.3f} "
                f"(95% Wilson interval {ci[0]:.3f}-{ci[1]:.3f})"
            )
    return "\n".join(lines)
