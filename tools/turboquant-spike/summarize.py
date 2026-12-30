#!/usr/bin/env python3
"""Markdown tables from the spike's CSVs.

usage: summarize.py results-10k.csv [results-100k.csv ...]

The last CSV is the one the Pareto tables are drawn from.
"""
import csv
import sys

TB32 = 32e12


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            if k != "method":
                r[k] = float(v)
    return rows


def configs(rows):
    out = {}
    for r in rows:
        out.setdefault((r["method"], int(r["dims"])), []).append(r)
    return out


def billions(b):
    return f"{TB32 / b / 1e9:.0f}B"


def first_at(runs, key, target):
    """Smallest nprobe reaching the target recall, or None."""
    return next((r for r in runs if r[key] >= target), None)


def full_table(rows):
    print("Recall at nprobe = nlist (quantization error alone) unless the column says otherwise. Latency is the "
          "smallest and largest nprobe of the sweep.\n")
    print("| method | d | code | meta | id raw / packed | ivf | all-in B | max vec 32 TB | R@10 np=32 | R@10 all "
          "| R@10 rescore np=32 | rescore all | p50/p99 us np=32 | QPS 1t / 8t np=32 | pages np=32 "
          "| p50 us all | encode kvec/s | build kvec/s | peak RSS MB |")
    print("|---|" + "--:|" * 18)
    for (m, d), runs in configs(rows).items():
        a = runs[-1]
        t = next((r for r in runs if r["nprobe"] == 32), a)
        print(f"| {m} | {d} | {a['code_b']:.0f} | {a['meta_b']:.0f} | {a['id_raw_b']:.0f} / {a['id_packed_b']:.2f} "
              f"| {a['ivf_b']:.2f} | {a['all_in_b']:.1f} | {billions(a['all_in_b'])} | {t['recall']:.3f} "
              f"| {a['recall']:.3f} | {t['recall_rescore']:.3f} | {a['recall_rescore']:.3f} "
              f"| {t['p50_us']:.0f} / {t['p99_us']:.0f} | {t['qps1']:.0f} / {t['qps_mt']:.0f} | {t['pages']:.0f} "
              f"| {a['p50_us']:.0f} | {a['encode_vps'] / 1e3:.0f} | {a['build_vps'] / 1e3:.0f} "
              f"| {a['peak_rss_mb']:.0f} |")
    print()


def pareto(rows, key, extra, label):
    """Configs not beaten on both all-in bytes and exhaustive-probe recall."""
    pts = [(runs[-1]["all_in_b"] + extra, runs[-1][key], m, d, runs) for (m, d), runs in configs(rows).items()
           if m != "FP32"]
    pts.sort(key=lambda p: (p[0], -p[1]))
    print(f"### Pareto frontier, {label}\n")
    print("| method | d | all-in B | max vec 32 TB | R@10 (all lists) | nprobe to reach 95% of it | p50 us there |")
    print("|---|--:|--:|--:|--:|--:|--:|")
    best = 0
    for b, rec, m, d, runs in pts:
        if rec <= best + 0.002:
            continue
        best = rec
        r = first_at(runs, key, 0.95 * rec)
        print(f"| {m} | {d} | {b:.1f} | {billions(b)} | {rec:.3f} | {r['nprobe']:.0f} | {r['p50_us']:.0f} |")
    print()


def thresholds(rows, key, extra, label):
    print(f"### Cheapest config per recall target, {label}\n")
    print("| target | method | d | all-in B | max vec 32 TB | nprobe | R@10 | p50 us | p99 us | pages |")
    print("|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|")
    for target in (0.85, 0.90, 0.95):
        hits = []
        for (m, d), runs in configs(rows).items():
            r = first_at(runs, key, target)
            if r and m != "FP32":
                hits.append((r["all_in_b"] + extra, r["p50_us"], m, d, r))
        if not hits:
            print(f"| {target:.2f} | none | | | | | | | | |")
            continue
        b, _, m, d, r = min(hits, key=lambda h: h[:2])
        print(f"| {target:.2f} | {m} | {d} | {b:.1f} | {billions(b)} | {r['nprobe']:.0f} | {r[key]:.3f} "
              f"| {r['p50_us']:.0f} | {r['p99_us']:.0f} | {r['pages']:.0f} |")
    print()


def under30(rows):
    print("### Every config under 30 B/vec all-in (no rescore)\n")
    print("| method | d | all-in B | R@10 (all lists) | R@10 rescore |")
    print("|---|--:|--:|--:|--:|")
    for (m, d), runs in configs(rows).items():
        a = runs[-1]
        if a["all_in_b"] < 30:
            print(f"| {m} | {d} | {a['all_in_b']:.1f} | {a['recall']:.3f} | {a['recall_rescore']:.3f} |")
    print()


def main():
    for path in sys.argv[1:]:
        rows = load(path)
        print(f"## Rung {int(rows[0]['rows']):,} rows (nlist {int(rows[0]['nlist'])})\n")
        full_table(rows)
    rows = load(sys.argv[-1])
    pareto(rows, "recall", 0, "no rescore")
    pareto(rows, "recall_rescore", 3072, "rescore top-100 (adds 3072 B FP32 per vector)")
    thresholds(rows, "recall", 0, "no rescore")
    thresholds(rows, "recall_rescore", 3072, "rescore top-100 (adds 3072 B FP32 per vector)")
    under30(rows)


if __name__ == "__main__":
    main()
