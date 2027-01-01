# SPDX-License-Identifier: Apache-2.0
"""Fit each native closed-loop series with kit-climb and score in capacity space."""

import json
import math
import subprocess
import sys
from pathlib import Path

LEVELS = [1, 2, 4, 8, 16]


def score(points, env):
    alpha, beta = env["alpha"], env["beta"]

    def capacity(n):
        return n / (1 + (n - 1) * (alpha + beta * n))

    peak = env["n_peak"]
    if peak is None:
        maximum = 1 / alpha if alpha else math.inf
    else:
        peak = max(1, peak)
        maximum = capacity(peak)
    observed = [p["ops_s"] / points[0]["ops_s"] for p in points]
    avg = sum(observed) / len(observed)
    sst = sum((y - avg) ** 2 for y in observed)
    sse = sum((capacity(n) - y) ** 2 for n, y in zip(LEVELS, observed, strict=True))
    return peak or math.inf, maximum, 1 - sse / sst if sst else math.nan


def check_point(p):
    metrics = p["metrics"]
    writes = p["count"] // 5 if p["name"] in ("rw", "batched") else 0
    reads = metrics.get('luxir_searches_total{outcome="ok"}', 0)
    accepted = metrics.get('luxir_ingest_documents_total{outcome="accepted"}', 0)
    if not reads or reads != p["count"] - writes or accepted != writes:
        raise ValueError((p["name"], p["n"], "counter mismatch", reads, accepted))
    if writes and not any(
        k.startswith("luxir_commit_phase_commits_total") and v > 0
        for k, v in metrics.items()
    ):
        raise ValueError("missing commit evidence")


def fit(rung):
    series = {}
    for line in (rung / "points.jsonl").read_text().splitlines():
        p = json.loads(line)
        check_point(p)
        series.setdefault(p["name"], []).append(p)
    if len(series) != 18:
        raise ValueError("expected 18 series")
    peak = {k: int((rung / k).read_text()) for k in ("ram_bytes", "disk_bytes")}
    policy = rung / "policy.json"
    # Local cost placeholder. Only use the envelope, never a cloud forecast.
    policy.write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "name": "local",
                        "ram_bytes": 16 * 2**30,
                        "disk_bytes": 400 * 2**30,
                        "hourly": 1,
                    }
                ],
                "budget_usd": 100,
                "slo_ms": 100,
            }
        )
    )
    for name, pts in series.items():
        if [p["n"] for p in pts] != LEVELS:
            raise ValueError(name)
        out = rung / name
        out.mkdir(exist_ok=True)
        receipt = out / "receipt.json"
        receipt.write_text(
            json.dumps(
                [
                    {
                        "r": int(rung.name),
                        "theta": 0.2 if name == "rw" else 0,
                        "points": pts,
                        "peak": dict(peak, elapsed_s=sum(p["elapsed_s"] for p in pts)),
                    }
                ]
            )
        )
        subprocess.run(
            ["kit-climb", "decide", "-policy", policy, "-input", receipt, "-out", out],
            check=True,
        )
        decision = json.loads((out / "climb-decision.json").read_text())
        if decision.get("code") == "HaltClientSaturated":
            raise RuntimeError((name, decision))
        env = decision["envelope"]
        peak_n, maximum, r2 = score(pts, env)

        def latency(i, pts=pts):
            return "/".join(f"{pts[i][k] * 1000:.0f}" for k in ["p50_ms", "p99_ms"])

        yield [
            name,
            rung.name,
            *[f"{p['ops_s']:.1f}" for p in pts],
            latency(0),
            latency(3),
            f"{env['alpha']:.5f}",
            f"{env['beta']:.6f}",
            f"{peak_n:.1f}",
            f"{maximum:.2f}",
            f"{r2:.3f}",
            env["n_safe"],
            f"{pts[0]['metrics'].get('cpu_s', 0) * 1e6 / pts[0]['count']:.0f}",
        ]


if __name__ == "__main__":
    print(
        "|shape|rows|Q1|Q2|Q4|Q8|Q16|us1 p50/99|us8 p50/99|alpha|beta|Npeak|Cmax|R2|safe|CPU1 us|"
    )
    print("|" + "---|" * 16)
    for path in sys.argv[1:]:
        for row in fit(Path(path)):
            print("|" + "|".join(map(str, row)) + "|")
