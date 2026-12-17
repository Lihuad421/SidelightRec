"""Property checks for the optimizer and the time-based replay."""

from __future__ import annotations

import itertools
import random
import unittest

import numpy as np

from replay import ease, fit_catalog, windows
from sidelight import loss_trace, preference, prefix_value, rerank


def exhaustive(scores, flags, k, request, budget, every):
    """Independent oracle. No sorted group order or dominance pruning."""
    base = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    optimum = (-1, -1.0)
    for order in itertools.permutations(range(len(scores)), k):
        acceptable = range(1, k + 1) if every else [k]
        losses = loss_trace(base, order, scores)
        if any(losses[r - 1] > budget + 1e-13 for r in acceptable):
            continue
        for quota in range(request, -1, -1):
            if all(sum(flags[i] for i in order[:r]) >= quota * r // k for r in acceptable):
                optimum = max(optimum, (quota, list(prefix_value(order, scores))[-1]))
                break
    return optimum


class OptimizationTests(unittest.TestCase):
    def test_optimal_against_unrestricted_enumeration(self):
        rng = random.Random(202)
        for _ in range(48):
            scores = [rng.uniform(0.05, 1) for _ in range(6)]
            flags = [rng.randrange(2) for _ in scores]
            share = rng.random()
            budget = rng.choice([0, 0.01, 0.04, 0.2, 1])
            for every in (False, True):
                plan = rerank(scores, flags, share, 4, budget, every_prefix=every)
                quota, dcg = exhaustive(scores, flags, 4, plan.requested, budget, every)
                self.assertEqual(plan.feasible, quota)
                self.assertAlmostEqual(list(prefix_value(plan.indices, scores))[-1], dcg)

    def test_prefix_certificates(self):
        rng = random.Random(17)
        for _ in range(150):
            scores = [rng.random() for _ in range(120)]
            flags = [rng.random() < 0.34 for _ in scores]
            share, budget = rng.random(), rng.random() * 0.1
            plan = rerank(scores, flags, share, k=10, budget=budget)
            self.assertEqual(len(set(plan.indices)), 10)
            for r, (loss, count) in enumerate(zip(plan.losses, plan.tail_counts, strict=True), 1):
                self.assertLessEqual(loss, budget + 1e-12)
                self.assertGreaterEqual(count, plan.feasible * r // 10)

    def test_larger_budgets_never_lower_feasibility(self):
        scores = list(range(45, 0, -1))
        flags = [i % 5 == 0 for i in range(45)]
        quotas = [rerank(scores, flags, 1.0, budget=b).feasible for b in (0, 0.01, 0.04, 0.1, 1)]
        self.assertEqual(quotas, sorted(quotas))

    def test_count_and_feasible_quota_are_distinct(self):
        result = rerank([1, 0.7, 0.4], [1, 1, 1], 0.0, k=2)
        self.assertEqual(result.feasible, 0)
        self.assertEqual(result.tail_counts, (1, 2))

    def test_no_tail(self):
        plan = rerank([2.0, 3.0], [False, False], 1, k=2)
        self.assertEqual(plan.feasible, 0)
        self.assertEqual(plan.indices, (1, 0))

    def test_ties_zero_and_limited_inventory(self):
        plan = rerank([0.0] * 4, [0, 1, 0, 1], 1, k=3, budget=0)
        self.assertEqual(plan.feasible, 2)
        self.assertEqual(plan.indices, (0, 1, 3))
        self.assertEqual(plan.losses, (0.0, 0.0, 0.0))

    def test_front_loading(self):
        scores, flags = [1.0, 0.99, 0.98, 0.97, 0.96, 0.95], [0, 0, 0, 0, 1, 1]
        full = rerank(scores, flags, 0.5, 4, 0.05)
        end = rerank(scores, flags, 0.5, 4, 0.05, every_prefix=False)
        self.assertEqual(full.tail_counts[1], 1)
        self.assertEqual(end.tail_counts[1], 0)
        self.assertEqual(full.tail_counts[-1], end.tail_counts[-1])

    def test_scale_invariance(self):
        flags = [0, 0, 0, 1, 1]
        a = rerank([9, 8, 7, 6, 5], flags, 0.5, 3)
        b = rerank([90, 80, 70, 60, 50], flags, 0.5, 3)
        self.assertEqual(a.indices, b.indices)
        np.testing.assert_allclose(a.losses, b.losses)

    def test_reject_bad_data(self):
        for scores, flags in (([1], []), ([-0.1], [1]), ([float("inf")], [0]), ([1], [4])):
            with self.assertRaises(ValueError):
                rerank(scores, flags, 0.5, 1)
        for budget in [-1, 2, float("nan")]:
            with self.assertRaises(ValueError):
                rerank([1], [True], 0.5, 1, budget)

    def test_prior(self):
        self.assertAlmostEqual(preference(0, 0, 0.2), 0.2)
        self.assertAlmostEqual(preference(7, 10, 0.3), 0.5)
        with self.assertRaises(ValueError):
            preference(4, 3, 0.2)


class ReplayTests(unittest.TestCase):
    def test_ease_equals_per_target_ridge(self):
        x = np.random.default_rng(55).random((12, 5))
        weights = ease(x, 0.5)
        for i in range(5):
            rest = np.arange(5) != i
            z = x[:, rest]
            oracle = np.linalg.solve(z.T @ z + np.eye(4) * 0.5, z.T @ x[:, i])
            np.testing.assert_allclose(weights[rest, i], oracle)
            self.assertEqual(weights[i, i], 0)

    def test_boundary_ties_are_not_split(self):
        data = np.zeros((100, 4), dtype=int)
        data[:, 3] = np.repeat(np.arange(20), 5)
        for train, test in windows(data):
            self.assertLess(train[:, 3].max(), test[:, 3].min())

    def test_catalog_excludes_unliked_but_seen_stays_seen(self):
        train = np.array([[7, 1, 4, 1], [7, 2, 2, 1], [8, 2, 5, 2], [8, 3, 1, 2]])
        users, items, liked, seen, _, _ = fit_catalog(train)
        np.testing.assert_array_equal(items, [1, 2])
        self.assertEqual(users[0], 7)
        self.assertFalse(liked[0, 1])
        self.assertTrue(seen[0, 1])


if __name__ == "__main__":
    unittest.main()
