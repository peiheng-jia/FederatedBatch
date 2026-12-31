"""Check the distribution, regenerate figures/tables, and optionally compare a new run."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
EXP = ROOT / "expected"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files():
    rows = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in rows:
        expected, rel = line.split("  ", 1)
        path = ROOT / rel
        require(path.resolve().is_relative_to(ROOT), "Unexpected path")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(expected == actual, "Edited or damaged file: " + rel)
    print(f"Checked {len(rows)} files against SHA256SUMS.")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def near(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    except (ValueError, TypeError):
        return False


def compare(data):
    total = 0
    for src in sorted(REF.glob("*.csv")):
        old, new = rows(src), rows(data / src.name)
        require(len(old) == len(new), f"Row count mismatch in {src.name}")
        for n, (a, b) in enumerate(zip(old, new), 1):
            require(len(a) == len(b), f"Column count mismatch in {src.name}, row {n}")
            for label, x, y in zip(old[0], a, b):
                require(
                    near(x, y), f"Difference in {src.name}, row {n}, column {label}: {x} vs {y}"
                )
        total += len(old) - 1
    ref = json.loads((REF / "fig5e_qc.json").read_text(encoding="utf-8"))
    qc = json.loads((data / "fig5e_qc.json").read_text(encoding="utf-8"))
    for key, value in ref.items():
        if key not in ("python", "numpy", "h5py", "gradient_check_max_abs_error", "archive_sha256"):
            require(qc[key] == value, "QC mismatch: " + key)
    provenance = qc.get("source", qc)
    if provenance.get("mode") != "repository":
        require(provenance["archive_sha256"] == ref["archive_sha256"], "Archive mismatch")
    require(0 <= qc["gradient_check_max_abs_error"] < 1e-5, "Gradient check failed")
    print(f"Checked {total} data rows and Lung QC against reference values.")


def check_pairs(data):
    def read(name):
        header, *values = rows(data / (name + ".csv"))
        return [dict(zip(header, row, strict=True)) for row in values]

    summary = {(r["metric"], r["condition"]): float(r["mean"]) for r in read("fig5e_summary")}
    e = read("Fig5E_relative")
    for label, metric in (("cell", "pearson"), ("donor_mean", "mean_profile_pearson")):
        records = [r for r in e if r["profile"] == label]
        require(len(records) == 16, "Missing Figure 5E donor")
        for field, condition in (
            ("r0", "AB_sigma0"),
            ("r2", "AB_sigma2"),
            ("r_other_mean", "auxiliary_mean"),
        ):
            mean = statistics.mean(float(r[field]) for r in records)
            require(near(mean, summary[metric, condition]), "5E/S7 mismatch")
    f = read("Fig5F_paired")
    require([int(r["rank"]) for r in f] == list(range(1, 17)), "Missing Figure 5F pair")
    primary = next(r for r in read("fig5f_centered_summary") if r["draw"] == "primary")
    lower = sum(float(r["sigma2"]) < float(r["sigma0"]) for r in f)
    require(lower == int(primary["lower_donors"]), "5F pair count mismatch")
    for label in ("sigma0", "sigma2"):
        mean = statistics.mean(float(r[label]) for r in f)
        require(
            near(mean, summary["mean_profile_centered_cosine", "AB_" + label])
            and near(mean, primary[label + "_mean"]),
            "5F/S7 mismatch",
        )


def check_repository(repo):
    """Check the fixed artwork against source CSVs, then recompute 5D and S6."""
    inputs = repo / "results" / "plot_inputs" / "figure5"

    def load_csv(name):
        with (inputs / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def check_labels(name, values):
        labels = [
            "".join(t.itertext()).strip()
            for t in ElementTree.parse(EXP / name).iter("{http://www.w3.org/2000/svg}text")
        ]
        observed = [
            s
            for s in labels
            if s.replace(".", "", 1).isdigit() and "." in s and len(s.split(".")[1]) == 3
        ]
        require(observed == [f"{v:.3f}" for v in values], f"Unexpected labels in {name}")

    def means(data, field, labels, metrics, count):
        groups = [[r for r in data if r[field] == label] for label in labels]
        require(all(len(group) == count for group in groups), f"Unexpected {field} counts")
        return [statistics.mean(float(r[m]) for r in group) for m in metrics for group in groups]

    attacks = [r for r in load_csv("membership_attack.csv") if r["round"] == "all"]
    check_labels(
        "Fig5A_membership.svg",
        means(
            attacks,
            "interface",
            [
                "Vanilla FreshQueue: individual embedding exposure",
                "RoundOnce Joint-C50 aggregate A/B, sigma=0",
                "Final private RoundOnce Joint-C50 aggregate A/B, sigma=2",
            ],
            ["auroc", "attack_accuracy"],
            7,
        ),
    )
    scores = [r for r in load_csv("reconstruction_per_cell.csv") if r["decoder"] == "MLP"]
    check_labels(
        "Fig5B_reconstruction.svg",
        means(
            scores,
            "condition",
            [
                "Vanilla FreshQueue direct embedding",
                "Aggregate A/B sigma=0",
                "Final Joint-C50 sigma=2",
            ],
            ["pearson", "rmse"],
            210,
        ),
    )
    accounting = sorted(
        (float(r["sigma"]), float(r["epsilon"]))
        for r in load_csv("privacy_accounting.csv")
        if float(r["delta"]) == 1e-5
    )
    require([s for s, _ in accounting] == [0.5, 1.0, 2.0, 4.0], "Unexpected noise multipliers")
    check_labels("Fig5C_accounting.svg", [epsilon for _, epsilon in accounting])
    with tempfile.TemporaryDirectory(prefix="fb_scores_") as folder:
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "pancreas.py"), "--repo", str(repo), "--out", folder],
            check=True,
        )
        for name in ("Fig5D_runs.csv", "fig5b_counts_sensitivity.csv"):
            require(rows(Path(folder) / name) == rows(REF / name), f"Source mismatch in {name}")
    print("Checked A-C numeric labels and regenerated the inputs for D and S6.")


def render(data):
    with tempfile.TemporaryDirectory(prefix="fb_r2_") as folder:
        output = Path(folder)
        for args in [("plot.py", p) for p in "DEF"] + [("tables.py",)]:
            script, *params = args
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / script),
                    *params,
                    "--data",
                    str(data),
                    "--out",
                    folder,
                ],
                check=True,
            )
        require(len(list(output.iterdir())) == 5, "Unexpected number of output files")
        for path in output.iterdir():
            if path.suffix == ".svg":
                ElementTree.parse(path)
            if data == REF or path.suffix == ".csv":
                require(
                    path.read_bytes() == (EXP / path.name).read_bytes(),
                    f"Rendered file disagrees with expected/{path.name}",
                )
    print("Checked standalone SVGs and formatted tables S6 and S7.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Combined output of pancreas.py and lung.py")
    parser.add_argument("--repo", type=Path, help="Project root with archived Figure 5 source CSVs")
    args = parser.parse_args()
    verify_files()
    check_pairs(REF)
    render(REF)
    if args.repo:
        check_repository(args.repo.resolve())
    if args.data:
        compare(args.data)
        check_pairs(args.data)
        render(args.data)
    print("PASS")
