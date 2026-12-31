"""Turn bench stdout into storage, recall and USL tables."""
import math
import sys


def usl(qps):
    # Nonnegative least squares on N / C(N) - 1. Compare the interior
    # optimum with both axes in the same transformed residual space.
    capacity = [x / qps[0] for x in qps]
    points = [(n - 1, n * (n - 1), n / c - 1)
              for n, c in zip([1, 2, 4, 8], capacity, strict=True)]
    x, y, z = zip(*points)

    def dot(a, b):
        return sum(u * v for u, v in zip(a, b))

    xx, xy, yy, xz, yz = dot(x, x), dot(x, y), dot(y, y), dot(x, z), dot(y, z)
    det = xx * yy - xy * xy
    fits = [(max(0, xz / xx), 0), (0, max(0, yz / yy)),
            ((xz * yy - xy * yz) / det, (yz * xx - xy * xz) / det)]
    a, b = min((p for p in fits if min(p) >= 0),
               key=lambda p: sum((p[0]*u + p[1]*v - w)**2 for u, v, w in points))

    def model(n):
        return n / (1 + (a + b*n)*(n-1))

    residual = sum((model(2**i) - c)**2 for i, c in enumerate(capacity))
    total = sum((c - sum(capacity)/4)**2 for c in capacity)
    peak = max(1, math.sqrt(max(0, 1-a)/b)) if b else math.inf
    maximum = model(peak) if b else 1/a if a else math.inf
    return f"{a:.4f} | {b:.5f} | {peak:.1f} | {maximum:.2f} | {1-residual/total:.4f}"


builds, scans = {}, {}
for line in sys.stdin:
    kind, n, b, *data = line.split()
    if kind == "build":
        builds[n, b] = list(map(float, data))
    else:
        probe, gate, threads, recall, qps = data
        scans[n, b, gate, probe, int(threads)] = float(recall), float(qps)

print("| rows | b/dim | image B | column B/vec | 32 TB billion | vec/s | RSS MiB |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for (n, b), (size, rate, rss) in builds.items():
    stride = math.ceil(size / int(n))
    print(f"| {n} | {b} | {size:.0f} | {stride} | {32000/stride:.2f} | {rate:.0f} | {rss/1024:.1f} |")

print("\n| rows | b/dim | gate | probes | R@10 | Q1 | Q2 | Q4 | Q8 | alpha | beta | N_peak | C_max | R^2 |")
print("|" + "---:|" * 14)
for n, b in builds:
    for probe in ["64", "128", "1000"]:
        for gate in ["0", "1"]:
            if (n, b, gate, probe, 1) not in scans:
                continue
            pairs = [scans[n, b, gate, probe, c] for c in [1, 2, 4, 8]]
            assert len({hit for hit, _ in pairs}) == 1
            rates = [qps for _, qps in pairs]
            qs = " | ".join(f"{v:.0f}" for v in rates)
            print(f"| {n} | {b} | {gate} | {probe} | {pairs[0][0]:.4f} | {qs} | {usl(rates)} |")
