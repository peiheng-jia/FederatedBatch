"""Rebuild the two supplementary tables from de-identified aggregate CSVs."""

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    # The BOM allows spreadsheet applications to recognize Greek letters.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def fmt(n):
    x = float(n)
    if not math.isfinite(x):
        raise ValueError("Unexpected non-finite score")
    return f"{x:.4f}".replace("-", "−")


def pm(m, sd):
    return f"{fmt(m)} ± {fmt(sd)}"


def s6(data):
    scores = read(data / "fig5b_counts_sensitivity.csv")
    keys = {(r["condition"], r["decoder"], r["metric"]): r for r in scores}
    if len(keys) != 36 or len(scores) != len(keys):
        raise ValueError("Incomplete S6 results")
    rows = [
        ["Input", "Predictor", "Pearson r", "Spearman ρ", "RMSE", "Equal-cell r", "Equal-cell RMSE"]
    ]

    def line(cond, label, name, desc):
        a, b, c = (keys[cond, name, k] for k in ("pearson", "spearman", "rmse"))
        if any((r["seed_cell_pairs"], r["distinct_cells"]) != ("210", "186") for r in (a, b, c)):
            raise ValueError("Unexpected S6 sample size")
        return [
            label,
            desc,
            *(pm(r["mean_7_seeds"], r["sd_7_seeds"]) for r in (a, b, c)),
            fmt(a["equal_distinct_cell_mean"]),
            fmt(c["equal_distinct_cell_mean"]),
        ]

    baseline = []
    for cond, label in [
        ("Vanilla FreshQueue direct embedding", "Explicit embeddings"),
        ("Aggregate A/B sigma=0", "A/B, σ = 0"),
        ("Final Joint-C50 sigma=2", "A/B, σ = 2"),
    ]:
        for name, display in [
            ("MLP", "MLP"),
            ("Ridge", "Ridge"),
            ("NearestAuxiliary", "Nearest auxiliary cell"),
        ]:
            rows.append(line(cond, label, name, display))
        baseline.append(line(cond, "No A/B input", "MeanExpression", "Auxiliary mean"))
    if baseline[0] != baseline[1] or baseline[0] != baseline[2]:
        raise ValueError("The auxiliary means disagree across interfaces")
    return rows + baseline[:1]


def s7(data):
    entries = read(data / "fig5e_summary.csv")
    metrics = {(r["metric"], r["condition"]): r for r in entries}

    def score(key, cond):
        row = metrics[key, cond]
        if row["n_seeds"] != "7":
            raise ValueError("A pilot run cannot be used for Table S7")
        return pm(row["mean"], row["sd_between_seeds"])

    out = [["Outcome", "Other-donor mean", "A/B, σ = 0", "A/B, σ = 2"]]
    pairs = read(data / "fig5e_by_seed.csv")
    for prefix, label in [("", "Single-cell"), ("mean_profile_", "Donor mean")]:
        for m, title in [("pearson", "Pearson r"), ("delta", "Δr"), ("rmse", "RMSE")]:
            if m != "delta":
                row = [score(prefix + m, c) for c in ("auxiliary_mean", "AB_sigma0", "AB_sigma2")]
            else:
                import statistics as st

                # Average paired differences within seed before estimating sample SD.
                x = {
                    (r["seed"], r["condition"]): float(r["donor_mean"])
                    for r in pairs
                    if r["metric"] == prefix + "pearson"
                }
                seeds = sorted({s for s, c in x}, key=int)
                if len(seeds) != 7:
                    raise ValueError("Incomplete paired seed results")
                row = ["0 (reference)"]
                for c in ["AB_sigma0", "AB_sigma2"]:
                    diffs = [x[s, c] - x[s, "auxiliary_mean"] for s in seeds]
                    row.append(pm(st.mean(diffs), st.stdev(diffs)))
            out.append([f"{label} {title}", *row])
    # The baseline becomes the zero vector after centering.
    out.append(
        [
            "Centered cosine similarity",
            "Undefined",
            *(score("mean_profile_centered_cosine", c) for c in ("AB_sigma0", "AB_sigma2")),
        ]
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "reference")
    p.add_argument("--out", type=Path, default=ROOT / "build")
    a = p.parse_args()
    t6, t7 = s6(a.data), s7(a.data)
    a.out.mkdir(exist_ok=True, parents=True)
    write(a.out / "Table_S6.csv", t6)
    write(a.out / "Table_S7.csv", t7)
    print("Tables S6 and S7 exported.")


if __name__ == "__main__":
    main()
