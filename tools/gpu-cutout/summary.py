"""Check and aggregate the readback from one complete cutout GPU run."""
import csv
import itertools
import sys
from collections import defaultdict

CASES = dict(centers=512, fixed=2048, half=2048, rotated=1024, quarter=1024,
             clamped=1024, oblique=1024, aniso4=1024)
POLICIES = ("quality", "grid", "contour")
THRESHOLDS = ("96", "128", "160")


def read_run(stream, extras):
    rows = {}
    adapters = 0
    for row in csv.reader(stream):
        if row[:1] == ["adapter"]:
            adapters += 1
            if len(row) != 4 or row[2] != "Vulkan" or row[3] == "Cpu":
                raise ValueError(f"Unexpected adapter {row}")
            continue
        if row[:1] != ["gpu"] or len(row) != 12:
            raise ValueError(f"Unexpected record {row}")
        _, name, cut, case, level, policy, *counts = row
        key = (name, cut, case, int(level), policy)
        if key in rows:
            raise ValueError(f"Duplicate row {key}")
        rows[key] = tuple(map(int, counts))
    names = {"wire", "plume"} | {f"input{i}" for i in range(extras)}
    expected = set(itertools.product(names, THRESHOLDS, CASES, range(10), POLICIES))
    if adapters != 1 or rows.keys() != expected:
        raise ValueError(f"Expected one adapter and {len(expected)} rows, got "
                         f"{adapters} adapters, {len(expected - rows.keys())} missing "
                         f"and {len(rows.keys() - expected)} unexpected rows")
    return rows


def summarize(rows):
    results = defaultdict(lambda: [0] * 9)
    for key in sorted(rows):
        name, cut, case, level, policy = key
        n, passed, out, err, fixed, new = rows[key]
        ref = rows[name, cut, case, level, "quality"]
        if (n != (CASES[case] >> level) ** 2 or (n, passed) != ref[:2]
                or min(rows[key]) < 0 or max(rows[key]) > n
                or not abs(passed - out) <= err <= min(passed + out, 2*n - passed - out)
                or (passed + out - err) % 2 or fixed > ref[3] or new > n - ref[3]
                or err + fixed != ref[3] + new
                or (policy == "quality" and (fixed or new))
                or (case == "centers" and err)):
            raise ValueError(f"Inconsistent readback at {key}")
        if policy != "contour":
            continue
        grid = rows[name, cut, case, level, "grid"][3]
        counts = (n, ref[3], grid, err, fixed, new, err < ref[3], err == ref[3], err > ref[3])
        for group in ("all", "generated" if name in ("plume", "wire") else "local",
                      f"image/{name}", f"cutoff/{cut}", f"case/{case}"):
            total = results[group]
            for i, count in enumerate(counts):
                total[i] += count
    return results


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: python3 summary.py results.csv [number-of-extra-inputs]")
    extras = int(sys.argv[2]) if len(sys.argv) == 3 else 0
    if extras < 0:
        raise SystemExit("Expected a non-negative number of extra inputs")
    with open(sys.argv[1], newline="", encoding="utf-8") as src:
        results = summarize(read_run(src, extras))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("group", "samples", "quality", "grid", "contour", "fixed",
                  "introduced", "better", "equal", "worse"))
    for name in sorted(results):
        out.writerow((name, *results[name]))
