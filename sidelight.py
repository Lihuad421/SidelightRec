"""Place long-tail items while bounding discounted score loss at each prefix."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import floor, isfinite, log2
from pathlib import Path


@dataclass(frozen=True)
class Slate:
    indices: tuple[int, ...]
    requested: int
    feasible: int
    tail_counts: tuple[int, ...]
    losses: tuple[float, ...]
    baseline: tuple[int, ...]


def preference(liked_tail: int, likes: int, prior: float, strength: float = 10.0) -> float:
    """Shrink a short history toward the global share of tail interactions."""
    if not 0 <= liked_tail <= likes or not 0 <= prior <= 1 or not (0 < strength < float("inf")):
        raise ValueError("Inconsistent counts, prior or prior strength")
    return (liked_tail + strength * prior) / (likes + strength)


def prefix_value(indices, scores):
    total = 0.0
    for rank, i in enumerate(indices, 1):
        total += scores[i] / log2(rank + 1)
        yield total


def loss_trace(base, candidate, scores):
    ref = prefix_value(base, scores)
    actual = prefix_value(candidate, scores)
    return tuple(max(0.0, (b - a) / b) if b else 0.0 for b, a in zip(ref, actual, strict=True))


def rerank(
    scores: Sequence[float],
    tail: Sequence[bool],
    share: float,
    k: int = 10,
    budget: float = 0.04,
    *,
    every_prefix: bool = True,
) -> Slate:
    """Maximise deliverable quota, then DCG, then prefer smaller input indices.

    For quota q, at least floor(q*r/k) tail items must appear by position r.
    The ablation every_prefix=False enforces both constraints only at k.
    Scores must be nonnegative. Pass only eligible, unseen items.
    """
    if len(tail) != len(scores) or not 1 <= k <= len(scores):
        raise ValueError("Expected aligned scores and flags, and 1 <= k <= catalog size")
    if any(not isfinite(s) or s < 0 for s in scores) or not 0 <= budget <= 1 or not 0 <= share <= 1:
        raise ValueError("Use finite nonnegative scores and fractions in [0, 1]")
    if any(v not in (0, 1) for v in tail):
        raise ValueError("Tail flags must be binary")
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    base = tuple(order[:k])
    heads = [i for i in order if not tail[i]][:k]
    tails = [i for i in order if tail[i]][:k]
    bounds = [(1 - budget) * x for x in prefix_value(base, scores)]
    requested = floor(share * k + 0.5)

    def solve(quota):
        # State (r, t) consumes r-t heads and t tails. Two ways to reach
        # one state have identical remaining options. Keep the richer path.
        paths = {0: (0.0, ())}
        for r in range(1, k + 1):
            enforce = every_prefix or r == k
            floor_count = quota * r // k if enforce else 0
            next_paths = {}
            for count, (value, path) in paths.items():
                for add, pool, idx in ((0, heads, r - 1 - count), (1, tails, count)):
                    target = count + add
                    if target < floor_count or idx >= len(pool):
                        continue
                    item = pool[idx]
                    new = value + scores[item] / log2(r + 1)
                    if enforce and new < bounds[r - 1]:
                        continue
                    candidate = (new, path + (item,))
                    old = next_paths.get(target)
                    if old is None or new > old[0] or (new == old[0] and candidate[1] < old[1]):
                        next_paths[target] = candidate
            paths = next_paths
            if not paths:
                return None
        return min(paths.values(), key=lambda p: (-p[0], p[1]))[1]

    # Feasibility is monotone, so the base order witnesses the lower bound.
    lo, hi, best = 0, min(requested, len(tails)), base
    while lo < hi:
        mid = (lo + hi + 1) // 2
        path = solve(mid)
        if path is None:
            hi = mid - 1
        else:
            lo, best = mid, path
    counts, count = [], 0
    for i in best:
        count += int(tail[i])
        counts.append(count)
    return Slate(best, requested, lo, tuple(counts), loss_trace(base, best, scores), base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=0.04)
    parser.add_argument("--share", type=float, default=0.5)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--input", type=Path, help="JSON with arrays scores and tail")
    args = parser.parse_args()
    data = {
        "scores": [0.98, 0.94, 0.90, 0.89, 0.88, 0.87, 0.86, 0.82, 0.77, 0.63],
        "tail": [False] * 6 + [True] * 4,
    }
    if args.input:
        data = json.loads(args.input.read_text(encoding="utf-8"))
    plan = rerank(data["scores"], data["tail"], args.share, args.k, args.budget)
    print(json.dumps(asdict(plan), indent=2))


if __name__ == "__main__":
    main()
