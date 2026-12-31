"""Summarize published Pancreas decoder scores (S6) and measured ABY3 runs (5D)."""

import argparse
import csv
import io
import math
import statistics as st
from collections import Counter, defaultdict
from zipfile import ZipFile

from inputs import SEEDS, inputs, source


def read(base, name):
    if base.is_dir():
        buf = (base / "results/plot_inputs/figure5" / name).read_bytes()
    else:
        prefix = (
            "final_expression_reconstruction_attack"
            if name == "reconstruction_per_cell.csv"
            else "secure_AB_spu_poc"
        )
        with ZipFile(base) as z:
            buf = z.read(f"results/{prefix}/{name}")
    return list(csv.DictReader(io.StringIO(buf.decode("utf-8-sig"))))


def save(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def summarize_scores(base):
    sets = defaultdict(list)
    for r in read(base, "reconstruction_per_cell.csv"):
        sets[r["condition"], r["decoder"]].append(r)
    require(len(sets) == 12, "Expected three conditions and four decoders")
    reference = None
    out = []
    for (cond, decoder), rows in sorted(sets.items()):
        pairs = {
            (
                int(r["seed"]),
                int(r["round"]),
                int(r["source_client"]),
                int(r["global_index"]),
                r["cell_id"],
            )
            for r in rows
        }
        if reference is None:
            reference = pairs
        require(len(rows) == len(pairs) == 210 and pairs == reference, "Unmatched targets")
        require(len({(s, g) for s, _, _, g, _ in pairs}) == 210, "Repeated target within seed")
        require(
            len({(g, cell) for _, _, _, g, cell in pairs})
            == len({g for _, _, _, g, _ in pairs})
            == len({cell for _, _, _, _, cell in pairs})
            == 186,
            "Inconsistent target indexing",
        )
        counts = Counter(p[:3] for p in pairs)
        require(
            counts == {(s, r, c): 2 for s in SEEDS for r in (4, 12, 20) for c in range(5)},
            "Each seed must have 30 targets, two per source and sampled round",
        )
        for metric in ("pearson", "spearman", "rmse"):
            by_seed, by_cell = defaultdict(list), defaultdict(list)
            for r in rows:
                value = float(r[metric])
                require(math.isfinite(value), "Non-finite metric")
                by_seed[r["seed"]].append(value)
                by_cell[r["global_index"]].append(value)
            means = [st.mean(vals) for vals in by_seed.values()]
            out.append(
                dict(
                    decoder=decoder,
                    condition=cond,
                    metric=metric,
                    seed_cell_pairs=len(rows),
                    distinct_cells=len(by_cell),
                    mean_7_seeds=format(st.mean(means), ".12g"),
                    sd_7_seeds=format(st.stdev(means), ".12g"),
                    equal_distinct_cell_mean=format(
                        st.mean(map(st.mean, by_cell.values())), ".12g"
                    ),
                )
            )
    return out


def summarize_aby3(base):
    case = "full_round4_128x102"
    times = [
        r
        for r in read(base, "runtime_benchmark.csv")
        if r["case"] == case and r["phase"] == "measured" and r["completed"].lower() == "true"
    ]
    errors = [r for r in read(base, "correctness.csv") if r["case"] == case]
    wall = {(int(r["repetition"]), r["backend"]): float(r["wall_clock_seconds"]) for r in times}
    err = {int(r["repetition"]): r for r in errors}
    require(len(wall) == len(times) == 6 and len(err) == len(errors) == 3, "Unpaired ABY3 data")
    out = []
    for i in (1, 2, 3):
        r = err[i]
        require(
            (r["anchor_count_per_target"], r["remote_cells_per_source"], r["embedding_dim"])
            == ("128", "102", "100"),
            "Wrong benchmark dimensions",
        )
        row = dict(
            run=i,
            plaintext_s=wall[i, "plaintext"],
            aby3_s=wall[i, "secretflow_spu_aby3"],
            a_error_pct=100 * float(r["a_relative_l2_error"]),
            b_error_pct=100 * float(r["b_relative_l2_error"]),
        )
        require(all(math.isfinite(v) and v > 0 for v in row.values()), "Invalid benchmark result")
        row["slowdown"] = row["aby3_s"] / row["plaintext_s"]
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    a = p.parse_args()
    base = source(a)
    scores, runs = summarize_scores(base), summarize_aby3(base)
    a.out.mkdir(exist_ok=True, parents=True)
    save(a.out / "fig5b_counts_sensitivity.csv", scores)
    save(a.out / "Fig5D_runs.csv", runs)
    print("Validated 12 matched groups of 210 observations, 186 cells and 3 paired ABY3 runs.")


if __name__ == "__main__":
    main()
