#!/usr/bin/env python3
"""Print the report tables from results/ (or the directory given)."""
import csv
import json
import sys
from pathlib import Path

import itertools

RES = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results")
CEIL = 1000


def load(stage):
    path = RES / f"{stage}.jsonl"
    return [json.loads(l) for l in open(path)] if path.exists() else []


def at(rows, bits, nprobe, cand=None, **tags):
    for r in rows:
        if (r["bits"] == bits and r.get("nprobe") == nprobe and r.get("candidates") == cand and not r.get("reads")
                and all(r[k] == v for k, v in tags.items())):
            return r


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")
    print()


def ivf_tables():
    for rung in ("1m", "100k", "10k"):
        rows = load(rung)
        bits = sorted({r["bits"] for r in rows})
        print(f"### {rung}: TieredQIVFIndex, 1000 lists, no rescore\n")
        out = []
        for b in bits:
            build = at(rows, b, 32)["build"]
            proj = build["b_per_vec"] - build.get("id_b_per_vec", 0) + 1.66
            out.append([f"{b} ({b / 768:g} b/d)", f"{build['b_per_vec']:.1f}", f"{proj:.1f}",
                        *[f"{at(rows, b, p)['recall']:.4f}" for p in (32, 64, 128, CEIL)],
                        f"{build['vec_per_s'] / 1000:.0f}k", f"{build['peak_rss_mb'] / 1000:.1f} GB"])
        table(["code bits", "B/vec file", "B/vec ids 1.66", "R@10 np32", "np64", "np128", "all lists",
               "build vec/s", "peak RSS"], out)
        out = []
        for b in bits:
            for p in (32, 64, 128, CEIL):
                r = at(rows, b, p)
                out.append([b, p, f"{r['recall']:.4f}", f"{r['p50_us_1t']:.0f} / {r['p99_us_1t']:.0f}",
                            f"{r['qps_1t']:.0f}", f"{r['p50_us_8t']:.0f} / {r['p99_us_8t']:.0f}",
                            f"{r['qps_8t']:.0f}"])
        table(["code bits", "nprobe", "R@10", "1t p50/p99 us", "1t QPS", "8t p50/p99 us", "8t QPS"], out)


def other_tables():
    print("### 1m: refine file (1 bit per dimension in RAM)\n")
    out = []
    for r in load("refine"):
        if r.get("candidates") is None and r["nprobe"] in (32, 128, CEIL):
            b, n = r["build"], 1_000_000
            out.append([f"1b -> {r['bits'] // 768}b", f"{b['file_bytes'] / n:.1f}", f"{b['refine_bytes'] / n:.1f}",
                        r.get("reads", "page cache"), r["nprobe"], f"{r['recall']:.4f}",
                        f"{r['p50_us_1t']:.0f} / {r['p99_us_1t']:.0f}", f"{r['p50_us_8t']:.0f} / {r['p99_us_8t']:.0f}",
                        f"{r['qps_8t']:.0f}"])
    table(["split", "RAM B/vec", "disk B/vec", "reads", "nprobe", "R@10", "1t p50/p99 us", "8t p50/p99 us",
           "8t QPS"], out)
    print("### 1m: IVFGraphIndex, final=tieredq\n")
    out = [[r["bits"] // 768, f"{r['build']['b_per_vec']:.0f}", r["effort"], f"{r['recall']:.4f}",
            f"{r['p50_us_1t']:.0f} / {r['p99_us_1t']:.0f}", f"{r['qps_8t']:.0f}",
            f"{r['build']['vec_per_s'] / 1000:.0f}k", f"{r['build']['peak_rss_mb'] / 1000:.1f} GB"]
           for r in load("graph")]
    table(["final bits/dim", "B/vec", "effort", "R@10", "1t p50/p99 us", "8t QPS", "build vec/s", "peak RSS"], out)


def oos_table():
    rows = load("oos")
    print("### Fit on other rows vs fit on own rows\n")
    out = []
    for name in ("next100k", "rest900k", "clusters"):
        for b in (768, 1536, 2304):
            for p in (128, CEIL):
                o = at(rows, b, p, set=name, fit="other")["recall"]
                s = at(rows, b, p, set=name, fit="own")["recall"]
                out.append([name, b, p, f"{s:.4f}", f"{o:.4f}", f"{o - s:+.4f}"])
    table(["set", "code bits", "nprobe", "fit on own", "fit on other", "delta"], out)


def savings():
    rows = load("1m")
    print("### Matched recall at 1m: B/vec, linearly interpolated between measured budgets\n")
    # (RaBitQ layout, B/vec, R@10 by nprobe) from hev/luxir#11 (2-bit) and board #597 (3-bit).
    two, three = (216.75, {CEIL: 0.8495, 128: 0.8245}), (316.7, {CEIL: 0.913, 128: 0.880})
    out = []
    for p in (CEIL, 128):
        pts = sorted((at(rows, b, p)["build"]["b_per_vec"] - at(rows, b, p)["build"]["id_b_per_vec"] + 1.66,
                      at(rows, b, p)["recall"]) for b in {r["bits"] for r in rows})

        def need(target):
            for (b0, r0), (b1, r1) in itertools.pairwise(pts):
                if r0 <= target <= r1:
                    return b0 + (target - r0) / (r1 - r0) * (b1 - b0)

        rabitq = lambda t: two[0] + (t - two[1][p]) / (three[1][p] - two[1][p]) * (three[0] - two[0])
        cases = [("RaBitQ 2-bit's recall", two[1][p], two[0]), ("RaBitQ 3-bit's recall", three[1][p], three[0]),
                 ("0.85", 0.85, None), ("0.90", 0.90, None)]
        for label, target, ref in cases:
            note = ""
            if ref is None:
                if target <= two[1][p] + 0.001:  # 0.8495 counts as 0.85
                    ref, note = two[0], "2-bit (next measured above)"
                elif target <= three[1][p]:
                    ref, note = three[0], f"3-bit; 2b/3b interpolation {rabitq(target):.0f}"
                else:
                    out.append([p, f"R@10 {target}", "not reached", f"{need(target):.1f}", "-"])
                    continue
            t = need(target)
            saved = f"{100 * (1 - t / ref):.0f}%"
            if "interpolation" in note:
                saved += f" ({100 * (1 - t / rabitq(target)):.0f}% vs interpolated)"
            out.append([p, f"{label} ({target})", f"{ref} {note}", f"{t:.1f}", saved])
    table(["nprobe", "target", "RaBitQ B/vec", "TieredQ B/vec", "saved"], out)


def usl(points):
    """Fit C(N) = N / (1 + a (N-1) + b N (N-1)) with a, b >= 0."""
    c = {n: x / points[1] for n, x in points.items()}
    xs = [((n - 1), n * (n - 1), n / c[n] - 1) for n in c if n > 1]
    s11 = sum(u * u for u, _, _ in xs)
    s22 = sum(v * v for _, v, _ in xs)
    s12 = sum(u * v for u, v, _ in xs)
    t1 = sum(u * y for u, _, y in xs)
    t2 = sum(v * y for _, v, y in xs)
    det = s11 * s22 - s12 * s12
    a, b = (t1 * s22 - t2 * s12) / det, (t2 * s11 - t1 * s12) / det
    if a < 0:
        a, b = 0.0, max(t2 / s22, 0)
    elif b < 0:
        a, b = max(t1 / s11, 0), 0.0
    model = lambda n: n / (1 + a * (n - 1) + b * n * (n - 1))
    mean = sum(c.values()) / len(c)
    r2 = 1 - sum((c[n] - model(n)) ** 2 for n in c) / sum((v - mean) ** 2 for v in c.values())
    if b > 0:
        peak = max(1.0, ((1 - a) / b) ** 0.5)
        return a, b, f"{peak:.1f}", f"{model(peak):.1f}", r2
    return a, b, "none (beta=0)", f"{1 / a:.1f} (asymptote)" if a else "unbounded", r2


def scaling():
    best = {}
    for name in ("sweep.csv", "sweep-rabitq.csv"):
        for _, method, n, qps in csv.reader(open(RES / name)):
            key = (method, int(n))
            best[key] = max(best.get(key, 0), float(qps))
    print("### Caller sweep and USL fit at 1m, nprobe 128 (QPS, best of 3 passes of 4 s)\n")
    out = []
    for m in ("tieredq-768", "tieredq-960", "tieredq-1152", "tieredq-1536", "rabitq1", "rabitq2-gated"):
        points = {n: best[(m, n)] for n in (1, 2, 4, 8)}
        a, b, peak, cmax, r2 = usl(points)
        out.append([m, *[f"{points[n]:.0f}" for n in (1, 2, 4, 8)], f"{a:.4f}", f"{b:.5f}", peak, cmax, f"{r2:.4f}"])
    table(["config", "c=1", "c=2", "c=4", "c=8", "alpha", "beta", "N_peak", "C_max", "R^2"], out)


savings()
scaling()
oos_table()
ivf_tables()
other_tables()
