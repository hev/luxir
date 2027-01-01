# SPDX-License-Identifier: Apache-2.0
"""Contract tests for counters, numeric edge cases and kit-climb receipts."""

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from fit import LEVELS, check_point, fit, score


class SweepTest(unittest.TestCase):
    def test_commit_required(self):
        metrics = {
            'luxir_searches_total{outcome="ok"}': 8,
            'luxir_ingest_documents_total{outcome="accepted"}': 2,
        }
        point = {"name": "rw", "n": 2, "count": 10, "metrics": metrics}
        with self.assertRaisesRegex(ValueError, "commit"):
            check_point(point)
        metrics["luxir_commit_phase_commits_total"] = 2
        check_point(point)
        point["count"] = 11
        with self.assertRaisesRegex(ValueError, "counter"):
            check_point(point)

    def test_asymptote(self):
        for alpha in (0, 0.25):
            points = [{"ops_s": n / (1 + alpha * (n - 1))} for n in LEVELS]
            env = {"alpha": alpha, "beta": 0, "n_peak": None}
            self.assertEqual(
                score(points, env), (math.inf, 4 if alpha else math.inf, 1)
            )

    @unittest.skipUnless(shutil.which("kit-climb"), "kit-climb required")
    def test_native_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            rung = Path(tmp) / "100000"
            rung.mkdir()
            for field in ("ram_bytes", "disk_bytes"):
                (rung / field).write_text("1000000")
            with (rung / "points.jsonl").open("w") as stream:
                for i in range(18):
                    for n in LEVELS:
                        point = {
                            "name": f"sample{i}",
                            "n": n,
                            "count": 1000,
                            "elapsed_s": 1,
                            "ops_s": 1000 * n / (1 + (n - 1) * (0.1 + 0.002 * n)),
                            "p50_ms": 1,
                            "p99_ms": 2,
                            "metrics": {'luxir_searches_total{outcome="ok"}': 1000},
                        }
                        print(json.dumps(point), file=stream)
            rows = list(fit(rung))
            self.assertEqual(len(rows), 18)
            for row in rows:
                self.assertEqual(row[9:12], ["0.10000", "0.002000", "21.2"])
                self.assertEqual(row[13], "1.000")


if __name__ == "__main__":
    unittest.main()
