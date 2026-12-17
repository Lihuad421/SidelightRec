"""A small catalogue that makes leakage and metric errors easy to spot."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from replay import benchmark, interval, ratings, replay, summarize


def history():
    # Every item has six positive events. The item IDs break popularity ties.
    # Each user has also seen one low-rated item that must stay excluded.
    return np.array(
        [(u, (u + j) % 30, 5 if j < 6 else 1, j) for u in range(30) for j in range(7)],
        dtype=np.int64,
    )


class ReplayIntegration(unittest.TestCase):
    def test_unseen_means_never_rated(self):
        # User 0 disliked item 6, user 1 already liked item 2, user 2 gets a
        # cold item, and user 49 is new. Only the last record can be scored.
        future = np.array([(0, 6, 5, 8), (1, 2, 5, 8), (2, 90, 5, 8), (49, 5, 4, 8), (5, 12, 4, 8)])
        rows, meta = replay(history(), future, 0.04)
        self.assertEqual([u for u, _ in rows], [5])
        self.assertEqual(meta["warm_items"], 30)

    def test_future_ratings_do_not_determine_the_slate(self):
        a, _ = replay(history(), np.array([(6, 2, 5, 8)]), 0.04)
        b, _ = replay(history(), np.array([(6, 28, 5, 8)]), 0.04)
        self.assertNotEqual(a[0][1]["popular"]["recall"], b[0][1]["popular"]["recall"])
        for method, scores in a[0][1].items():
            for field in ("tail_share", "discounted_tail_share", "peak_loss", "hit_all_floors"):
                self.assertEqual(scores[field], b[0][1][method][field])

    def test_no_tail_positives_is_missing_not_zero(self):
        rows, _ = replay(history(), np.array([(6, 2, 5, 8)]), 0.04)
        self.assertIsNone(summarize(rows)["sidelight"]["tail_recall"])
        self.assertIsNone(interval(rows, "tail_recall"))

    def test_entire_two_window_report(self):
        events = np.array([(i, (i + j) % 30, 5, j) for j in range(15) for i in range(30)])
        report = benchmark(events, budget=0.04)
        self.assertEqual(report["users"], 30)
        self.assertEqual(report["user_windows"], 60)
        self.assertEqual(len(report["sensitivity"]), 5)
        for rate, metrics in report["sensitivity"].items():
            self.assertLessEqual(metrics["worst_peak_loss"], float(rate))
        for row in report["windows"]:
            self.assertLess(row["last_train_timestamp"], row["first_future_timestamp"])
        json.dumps(report, allow_nan=False)

    def test_corrupt_archive_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            (cache / "ml-100k.zip").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                ratings(cache, "ml-100k")


if __name__ == "__main__":
    unittest.main()
