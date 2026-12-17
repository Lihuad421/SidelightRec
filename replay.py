"""Two strictly chronological MovieLens replays, with exhaustive candidate sets."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from sidelight import loss_trace, preference, rerank

K = 10
DISCOUNT = 1 / np.log2(np.arange(2, K + 2))
ARCHIVES = {
    "ml-100k": ("u.data", "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"),
    "ml-1m": ("ratings.dat", "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"),
}


def ratings(cache, dataset):
    member, sha = ARCHIVES[dataset]
    loc = cache / (dataset + ".zip")
    if loc.exists():
        blob = loc.read_bytes()
    else:
        with urlopen(
            "https://files.grouplens.org/datasets/movielens/" + loc.name, timeout=120
        ) as raw:
            blob = raw.read()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch: {loc}")
    if not loc.exists():
        cache.mkdir(exist_ok=True, parents=True)
        loc.write_bytes(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(dataset + "/" + member).replace(b"::", b"\t")
    return np.loadtxt(io.BytesIO(raw), dtype=np.int64)


def windows(data):
    """Boundary timestamps belong entirely to the later window."""
    time = data[:, 3]
    a, b = np.quantile(time, (0.6, 0.8), method="lower")
    yield data[time < a], data[(time >= a) & (time < b)]
    yield data[time < b], data[time >= b]


def ease(history, ridge=100.0):
    """Linear item-item weights for a user-by-item implicit-feedback matrix."""
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    x = np.asarray(history, dtype=np.float64)
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += ridge
    precision = np.linalg.inv(gram)
    weights = precision / -np.diag(precision)
    np.fill_diagonal(weights, 0.0)
    return weights


def fit_catalog(train):
    users, u = np.unique(train[:, 0], return_inverse=True)
    items, i = np.unique(train[:, 1], return_inverse=True)
    seen = np.zeros((len(users), len(items)), dtype=bool)
    seen[u, i] = True
    positive = train[:, 2] >= 4
    liked = np.zeros_like(seen)
    liked[u[positive], i[positive]] = True
    warm = liked.any(axis=0)
    liked, seen, items = liked[:, warm], seen[:, warm], items[warm]
    freq = liked.sum(axis=0)
    tail = np.ones(len(freq), dtype=bool)
    tail[np.argsort(-freq, kind="stable")[: int(np.ceil(len(freq) * 0.2))]] = False
    return users, items, liked, seen, freq, tail


def metrics(slate, scores, base, tail, goal, relevant, budget):
    slate = np.array(slate, dtype=int)
    flags = tail[slate]
    hits = relevant[slate]
    n_tail = (tail & relevant).sum()
    ideal = DISCOUNT[: min(int(relevant.sum()), K)].sum()
    trace = loss_trace(base, slate, scores)
    floors = goal * np.arange(1, K + 1) // K
    return {
        "ndcg": (hits @ DISCOUNT) / ideal,
        "recall": hits.sum() / relevant.sum(),
        "tail_recall": (hits & flags).sum() / n_tail if n_tail else np.nan,
        "tail_share": flags.mean(),
        "discounted_tail_share": flags @ DISCOUNT / DISCOUNT.sum(),
        "hit_all_floors": float(np.all(flags.cumsum() >= floors)),
        "mean_prefix_deficit": np.maximum(0, floors - flags.cumsum()).mean(),
        "any_budget_breach": float(max(trace) > budget + 1e-10),
        "last_loss": trace[-1],
        "peak_loss": max(trace),
    }


def replay(train, future, budget):
    users, items, liked, seen, freq, tail = fit_catalog(train)
    weights = ease(liked)
    prior = freq[tail].sum() / freq.sum()
    labels = {}
    for u, i, stars, _ in future:
        if stars >= 4:
            labels.setdefault(u, set()).add(i)
    # The model and item grouping are frozen before we look at future labels.
    active = np.flatnonzero((liked.sum(axis=1) >= 5) & np.isin(users, list(labels)))
    estimate = liked[active].astype(float) @ weights
    samples = []
    for row, u in enumerate(active):
        mask = ~seen[u]
        candidate = items[mask]
        relevant = np.isin(candidate, list(labels[users[u]]))
        if not relevant.any() or len(candidate) < K:
            continue
        score = estimate[row, mask].clip(min=0)
        flags = tail[mask]
        share = preference(int(liked[u, tail].sum()), int(liked[u].sum()), prior)
        params = (score.tolist(), flags.tolist(), share, K, budget)
        plan = rerank(*params)
        last = rerank(*params, every_prefix=False)
        methods = {
            "popular": np.argsort(-freq[mask], kind="stable")[:K],
            "ease": plan.baseline,
            "boost": np.argsort(-(score + 0.10 * score.max() * flags), kind="stable")[:K],
            "end_only": last.indices,
            "sidelight": plan.indices,
        }
        # Sensitivity curve. The same candidates and same learned scores
        # are reused at each point. No budget is chosen on the test window.
        for rate in (0.005, 0.01, 0.02, 0.04, 0.08):
            methods[f"budget_{rate:g}"] = rerank(*params[:-1], rate).indices
        sample = {}
        for name, slate in methods.items():
            sample[name] = metrics(
                slate,
                score,
                plan.baseline,
                flags,
                plan.requested,
                relevant,
                float(name[7:]) if name.startswith("budget_") else budget,
            )
        samples.append((int(users[u]), sample))
    return samples, {
        "train_ratings": len(train),
        "future_ratings": len(future),
        "last_train_timestamp": int(train[:, 3].max()),
        "first_future_timestamp": int(future[:, 3].min()),
        "eligible_users": len(samples),
        "warm_items": len(items),
        "tail_support_users": sum(int(np.isfinite(s["ease"]["tail_recall"])) for _, s in samples),
    }


def interval(samples, metric, reference="ease"):
    """Resample users as clusters so repeats across windows stay together."""
    diffs = {}
    for uid, methods in samples:
        d = methods["sidelight"][metric] - methods[reference][metric]
        if np.isfinite(d):
            diffs.setdefault(uid, []).append(d)
    if not diffs:
        return None
    totals = np.array([sum(v) for v in diffs.values()])
    counts = np.array([len(v) for v in diffs.values()])
    rng = np.random.default_rng(73)
    draws = []
    for _ in range(2000):
        chosen = rng.integers(len(counts), size=len(counts))
        draws.append(totals[chosen].sum() / counts[chosen].sum())
    return {
        "delta": round(float(totals.sum() / counts.sum()), 6),
        "bootstrap_95": np.round(np.quantile(draws, (0.025, 0.975)), 6).tolist(),
    }


def summarize(samples):
    first = samples[0][1]
    stats = {}
    for name in first:
        stats[name] = {}
        for metric in first[name]:
            values = np.array([r[name][metric] for _, r in samples])
            stats[name][metric] = (
                round(float(np.nanmean(values)), 6) if np.isfinite(values).any() else None
            )
        stats[name]["worst_peak_loss"] = round(
            max(float(r[name]["peak_loss"]) for _, r in samples), 6
        )
    return stats


def benchmark(data, budget):
    runs, samples = [], []
    for train, future in windows(data):
        rows, info = replay(train, future, budget)
        if not rows:
            raise ValueError("No eligible users in a window")
        runs.append(
            {
                **info,
                "metrics": {
                    k: v for k, v in summarize(rows).items() if not k.startswith("budget_")
                },
            }
        )
        samples.extend(rows)
    pooled = summarize(samples)
    curve = {}
    for name in list(pooled):
        if name.startswith("budget_"):
            curve[name[7:]] = pooled.pop(name)
    return {
        "k": K,
        "budget": budget,
        "windows": runs,
        "user_windows": len(samples),
        "users": len({uid for uid, _ in samples}),
        "pooled": pooled,
        "sensitivity": curve,
        "paired_vs_ease": {k: interval(samples, k) for k in ("ndcg", "tail_recall", "tail_share")},
        "paired_vs_end": {k: interval(samples, k, "end_only") for k in ("ndcg", "hit_all_floors")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=Path(".data"), type=Path)
    parser.add_argument("--only", choices=ARCHIVES)
    parser.add_argument("--budget", default=0.04, type=float)
    parser.add_argument("--output", default=Path("rerun.json"), type=Path)
    args = parser.parse_args()
    report = {}
    for name in [args.only] if args.only else ARCHIVES:
        report[name] = benchmark(ratings(args.cache, name), args.budget)
        print(name, json.dumps(report[name]["pooled"], indent=2), flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
