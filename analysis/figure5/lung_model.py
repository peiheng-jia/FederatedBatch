"""Figure 5E–F | Lung, donor-held-out expression evaluation on frozen representations.

Pinned public benchmark. No cell-level data or donor labels are written.
Python 3.12, NumPy and h5py. See README.md for assumptions and scope.
"""

import csv
import hashlib
import io
import json
import os
import time
from collections import Counter

# Set these before NumPy loads BLAS. Each noise draw already runs in parallel.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import h5py
import numpy as np
from inputs import LUNG, ROOT, SEEDS, checksum, open_source

ROUNDS = (4, 12, 20)
C, TAU, ALPHA = 1206.3391650512763, 0.2, 0.01
LABELS = ("AB_sigma0", "AB_sigma2", "auxiliary_mean")
METRICS = (
    "pearson",
    "rmse",
    "mean_profile_pearson",
    "mean_profile_rmse",
    "mean_profile_centered_cosine",
)


def check(test, why):
    if not test:
        raise ValueError(why)


def write_csv(fn, rows):
    with open(fn, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def source_inputs(z, fn):
    check(checksum(fn) == LUNG, "Different Lung H5AD")

    def hvg(s):
        return z.read(ROOT.format(s) + "features.txt").decode().splitlines()

    fs = hvg(218)
    check(len(fs) == len(set(fs)) == 2000 and all(hvg(s) == fs for s in SEEDS), "HVG mismatch")
    with h5py.File(fn, "r") as a:
        o = a["obs"]

        def category(k):
            idx = o[k][:]
            check(idx.min() >= 0, "Missing group")
            return o["__categories"][k].asstr()[:][idx]

        ids = o[o.attrs["_index"]].asstr()[:]
        donor = category("donor")
        bat = category("batch")
        check(len(set(ids)) == len(ids) == 32472, "Unexpected observation IDs")
        check(
            len(set(donor)) == len(set(bat)) == len(set(zip(donor, bat))) == 16,
            "Donor vs batch mismatch",
        )
        genes = a["var"][a["var"].attrs["_index"]].asstr()[:]
        lookup = {n: i for i, n in enumerate(genes)}
        check(len(lookup) == len(genes) == 15148, "Unexpected gene IDs")
        cols = np.full(len(genes), -1, dtype=np.int32)
        cols[[lookup[x] for x in fs]] = np.arange(len(fs))
        X = a["layers/counts"]
        check(X.attrs["encoding-type"] == "csr_matrix", "Counts should be CSR")
        ptr = X["indptr"][:].astype(np.int64)
        Y = np.zeros((len(ids), len(fs)), dtype=np.float32)
        for i in range(0, len(ids), 1024):
            j = min(i + 1024, len(ids))
            sl = slice(ptr[i], ptr[j])
            val = X["data"][sl]
            check(np.isfinite(val).all() and val.min() >= 0, "Invalid counts")
            k = cols[X["indices"][sl]]
            rows = np.repeat(np.arange(i, j), np.diff(ptr[i : j + 1]))
            total = np.bincount(rows - i, weights=val, minlength=j - i)
            check(total.min() > 0, "Empty count row")
            valid = k >= 0
            ri = rows[valid]
            np.add.at(Y, (ri, k[valid]), val[valid])
            Y[i:j] = np.log1p(Y[i:j].astype(float) * (10000 / total)[:, None])
        # Dense reference on three rows checks full library normalization and HVG order.
        for i in (0, 16236, len(ids) - 1):
            sl = slice(ptr[i], ptr[i + 1])
            counts = np.bincount(X["indices"][sl], X["data"][sl], minlength=len(genes))
            row = np.log1p(counts * 10000 / counts.sum())[[lookup[n] for n in fs]]
            check(np.max(abs(Y[i] - row)) < 1e-6, "Expression preprocessing mismatch")
    return ids, donor, bat, Y


def scenario(z, s, ids, don, bat):
    root = ROOT.format(s)

    def table(file):
        return list(csv.DictReader(io.StringIO(z.read(root + file).decode("utf-8-sig"))))

    prov = json.loads(z.read(root + "provenance.json"))
    p = json.loads(z.read(root + "partition.json"))
    check(
        prov["data_sha256"] == LUNG
        and prov["training_seed"] == s
        and prov["dp_noise_seed"] == 10000 + s,
        "Provenance mismatch",
    )
    groups = [np.flatnonzero(np.isin(bat, g)) for g in p["client_batches"]]
    check(
        len(groups) == 3 and np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(don))),
        "Incorrect client partition",
    )
    check(sum(len(set(don[g])) for g in groups) == 16, "Donor spans clients")
    check(
        [hashlib.sha256(b"".join(x.encode() + b"\0" for x in ids[g])).hexdigest() for g in groups]
        == p["client_cell_id_sha256"],
        "ID order mismatch",
    )
    emb = np.load(
        io.BytesIO(z.read(root + "federatedbatch/final_embedding.npy")), allow_pickle=False
    ).astype(float)
    check(
        emb.shape == (32472, 100)
        and np.isfinite(emb).all()
        and np.min(np.linalg.norm(emb, axis=1)) > 0,
        "Invalid embedding",
    )
    schedule = table("remote_cell_schedule.csv")
    clipping = table("federatedbatch/clipping_diagnostics.csv")
    noise = [
        x
        for x in table("federatedbatch/noise_diagnostics.csv")
        if x["record_type"] == "joint_source_release"
    ]
    check(
        Counter((x["active_round"], x["source_client"], x["cell_id"]) for x in schedule)
        == Counter((x["round"], x["source_client"], x["cell_id"]) for x in clipping),
        "Clipping record mismatch",
    )
    blocks = {(r, c): [] for r in range(4, 21) for c in range(3)}
    for row in schedule:
        r, c, j, k = [
            int(row[t])
            for t in ("active_round", "source_client", "source_local_index", "global_index")
        ]
        check(
            groups[c][j] == k and ids[k] == row["cell_id"] and int(row["training_seed"]) == s,
            "Schedule ID mismatch",
        )
        blocks[r, c].append(k)
    check(
        len(noise) == len(blocks) == 51
        and {(int(i["round"]), int(i["source_client"])) for i in noise} == set(blocks),
        "Missing source release",
    )
    for row in noise:
        check(
            int(row["joint_output_dimension"]) == 51712
            and int(row["remote_cells"]) == 102
            and float(row["noise_multiplier"]) == 2
            and abs(float(row["clipping_threshold"]) - C) < 1e-6,
            "Wrong channel",
        )
    check(all(len(v) == 102 for v in blocks.values()), "Unexpected release size")
    full = np.concatenate(list(blocks.values()))
    check(len(set(full)) == len(full) == 5202, "Repeated remote participation")
    active = Counter((don[k], r) for (r, c), ii in blocks.items() for k in ii)
    counts = Counter(don[full])
    check(len(counts) == 16, "Missing donor")
    exposure = [(counts[d], sum(active[d, r] > 0 for r in range(4, 21))) for d in sorted(counts)]
    return unit(emb), groups, blocks, np.array(exposure)


# The two identical anchor views per destination admit a lossless reduction:
# average their observed rows, count each twice in the norm. Only candidate-
# independent terms of the Gaussian least-squares criterion are dropped.
def weights(q, H):
    w = np.exp((q @ H.T) / TAU)
    norm = np.sqrt(4 * (w * w).sum(1, keepdims=True))
    scale = np.minimum(1.0, C / norm)
    return w * scale, scale


def simulate(s, r, src, H, q, draw=0):
    # The same draw is shared by all 102 evaluations of one joint release.
    # PCG64 simulation, not training-time noise or a recovered transcript.
    a, scale = weights(q, H)
    stream = [20261221, s, r, src, 2] + ([draw] if draw else [])
    rng = np.random.default_rng(np.random.SeedSequence(stream))
    noise = rng.standard_normal((2, 256 * 101)) * (2 * C)
    na = noise[:, :256].reshape(2, 2, 128).mean(1).reshape(256)
    nb = noise[:, 256:].reshape(2, 2, 128, 100).mean(1).reshape(256, 100)
    return a, na, nb, scale


def criterion(raw, H, qtrue, signal, na, nb, gradient=True):
    # One matrix per source with candidates stacked by initialization.
    lengths = np.linalg.norm(raw, axis=1, keepdims=True)
    q = raw / lengths
    a, scale = weights(q, H)
    dot = (q * qtrue).sum(1, keepdims=True)
    obs = na + (q @ nb.T) + signal * (1 + dot)
    const = 2 / (H.shape[0] * 101)
    value = const * (a * (a - obs)).sum(1)
    if not gradient:
        return value
    diff = 2 * a - obs
    projection = (diff * a).sum(1, keepdims=True) / np.sum(a * a, 1, keepdims=True)
    da = a * (diff - np.where(scale < 1.0, projection, 0.0) * a)
    g = (da @ H) / TAU - a @ nb - (a * signal).sum(1, keepdims=True) * qtrue
    g = const * (g - q * (g * q).sum(1, keepdims=True)) / lengths
    return value, g


def validate_criterion():
    rng = np.random.default_rng(2987)
    err = 0.0
    for spread in (0.03, 1.0):
        q = unit(rng.normal(size=(3, 100)))
        H = unit(q[0] + spread * rng.normal(size=(256, 100)))
        a, na, nb, scale = simulate(218, 4, 0, H, q)
        check(
            (scale[0, 0] < 1) == (spread == 0.03), "Expected clipped and unclipped gradient tests"
        )
        args = (H, q, a, na, nb)
        raw = q.copy()
        ref, grad = criterion(raw, *args)
        for _ in range(5):
            delta = unit(rng.normal(size=q.shape))
            diff = (
                criterion(raw + 1e-5 * delta, *args, False)
                - criterion(raw - 1e-5 * delta, *args, False)
            ) / 2e-5
            err = max(err, np.max(np.abs(diff - (grad * delta).sum(1))))
        # Direct evaluation in 51,712 coordinates per source, including both views.
        raw2 = unit(raw + rng.normal(size=q.shape) * 0.02)
        val = criterion(raw2, *args, False)
        full_H = np.vstack([H[:128], H[:128], H[128:], H[128:]])

        def vector(u):
            w = np.exp(full_H @ u / TAU)
            v = np.concatenate([np.r_[t, np.outer(t, u).ravel()] for t in np.split(w, 2)])
            return v * min(1, C / np.linalg.norm(v))

        noise = (
            np.random.default_rng(np.random.SeedSequence([20261221, 218, 4, 0, 2])).standard_normal(
                51712
            )
            * 2
            * C
        )
        for i in range(len(q)):
            pred = vector(raw2[i])
            full = np.mean(pred * (pred - 2 * (vector(q[i]) + noise)))
            check(abs(full - val[i]) < 1e-8, "Reduced and full observation objectives disagree")
    check(err < 2e-5, "Gradient check failed")
    return float(err)


def evaluate_block(s, r, src, groups, emb, don, ix, draw=0):
    # Frozen benchmark, known-background evaluation, after other contributions
    # have been subtracted. Only the residual is needed to calculate the score.
    anchors = []
    for t, g in enumerate(groups):
        if t == src:
            continue
        rng = np.random.default_rng(s * 1000003 + r * 1009 + t * 97 + 53)
        idx = rng.choice(g, size=128, replace=False)
        check(not set(don[ix]).intersection(don[idx]), "Shared anchor donor")
        anchors.append(emb[idx])
    H = np.concatenate(anchors)
    x = emb[ix]
    sig, na, nb, scale = simulate(s, r, src, H, x, draw)
    # The exact joint-clipped B/A ratio for known background at zero noise.
    aa = sig.sum(1, keepdims=True)
    q0 = unit((aa * x) / aa)
    check(abs(q0 - x).max() < 1e-10, "Noiseless ratio")
    # Exclude the held-out donor from the dictionary and all decoder fitting.
    sim = x @ x.T
    score = (
        (sig * sig).sum(1)[None, :]
        - ((na + x @ nb.T) * sig).sum(1)[None, :]
        - (sig @ sig.T) * (1 + sim)
    )
    score[don[ix, None] == don[ix][None, :]] = np.inf
    check(np.isfinite(score.min(1)).all(), "Empty donor-disjoint initialization")
    start = x[score.argmin(1)]
    bsum = unit(aa * x + nb.sum(0))
    rng = np.random.default_rng(np.random.SeedSequence([20261221, s, r, src, 3]))
    n = len(x)
    raw = np.concatenate([start, bsum, rng.standard_normal((2 * n, 100))])
    args = (H, np.tile(x, (4, 1)), np.tile(sig, (4, 1)), na, nb)
    m = np.zeros_like(raw)
    v = m.copy()
    for t in range(1, 451):
        _, g = criterion(raw, *args)
        # Per-cell gradient clipping spans four starts, never different cells.
        norm = np.sqrt((g * g).reshape(4, n, 100).sum(axis=(0, 2)))
        g.reshape(4, n, 100)[:] *= np.minimum(1.0, 10.0 / (norm[None, :, None] + 1e-6))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        lr = 0.05 if t <= 316 else 0.01
        raw -= (lr / (1 - 0.9**t)) * m / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    obj = criterion(raw, *args, False).reshape(4, n)
    best = np.argmin(obj, axis=0)
    q2 = unit(raw.reshape(4, n, 100)[best, np.arange(n)])
    check(np.isfinite(q2).all(), "Nonfinite simulated representation")
    return q0, q2


def pearson(y, p):
    return (unit(y - y.mean(1, keepdims=True)) * unit(p - p.mean(1, keepdims=True))).sum(1)


def ridge_evaluation(emb, Y, don, bat, ix, q0, q2):
    # Each group's sufficient statistics are formed separately. For each fold
    # sum ONLY the 15 eligible groups. All 2,000 responses share the same solve.
    levels = sorted(set(don))
    stats = []
    for d in levels:
        idx = np.flatnonzero(don == d)
        x = np.column_stack([np.ones(len(idx)), emb[idx]])
        stats.append((x.T @ x, x.T @ Y[idx].astype(float)))
    penalty = np.diag([0.0] + [ALPHA] * 100)
    all_res = []
    checks = []
    for j, d in enumerate(levels):
        select = don[ix] == d
        test = ix[select]
        train = np.flatnonzero(don != d)
        check(len(test) > 0 and not np.intersect1d(train, test).size, "Overlapping fold")
        check(not set(bat[train]).intersection(bat[test]), "Overlapping batches")
        xx = sum(s[0] for k, s in enumerate(stats) if k != j)
        xy = sum(s[1] for k, s in enumerate(stats) if k != j)
        check(xx[0, 0] == len(train), "Training cell mismatch")
        coef = np.linalg.solve(xx + penalty, xy)
        check(np.max(np.abs((xx + penalty) @ coef - xy)) < 1e-6, "Ridge residual")
        mu = xy[0] / len(train)
        if j == 0:
            # Independent explicit-fit check for a subset of output columns.
            u = emb[train]
            v = Y[train, :8].astype(float)
            uc = u - u.mean(0)
            ref = np.linalg.solve(uc.T @ uc + ALPHA * np.eye(100), uc.T @ (v - v.mean(0)))
            check(np.max(abs(ref - coef[1:, :8])) < 2e-7, "Centered ridge mismatch")
        true = Y[test].astype(float)
        avg_true = true.mean(0, keepdims=True)
        results = []
        for q in [q0, q2, None]:
            pred = np.broadcast_to(mu, true.shape) if q is None else q[select] @ coef[1:] + coef[0]
            avg_pred = pred.mean(0, keepdims=True)
            centered = (
                float((unit(avg_true - mu) * unit(avg_pred - mu)).sum())
                if q is not None
                else np.nan
            )
            results.append(
                [
                    pearson(true, pred).mean(),
                    np.sqrt(((true - pred) ** 2).mean(1)).mean(),
                    pearson(avg_true, avg_pred)[0],
                    np.sqrt(((avg_true - avg_pred) ** 2).mean()),
                    centered,
                ]
            )
        all_res.append(results)
        checks.append([len(test), len(train)])
    values = np.asarray(all_res)
    check(
        np.isfinite(values[:, :, :4]).all() and np.isfinite(values[:, :2, :]).all(),
        "Nonfinite metric",
    )
    return values, np.asarray(checks)


def run_one(path, s, common, workers, draw=0):
    from concurrent.futures import ThreadPoolExecutor

    start = time.monotonic()
    ids, don, bat, Y = common
    with open_source(path) as z:
        emb, groups, blocks, expo = scenario(z, s, ids, don, bat)
    tasks = [(r, c, np.array(blocks[r, c])) for r in ROUNDS for c in range(3)]
    ix = np.concatenate([i for _, _, i in tasks])
    check(len(ix) == len(set(ix)) == 918 and len(set(don[ix])) == 16, "Incomplete test set")

    def job(t):
        r, c, i = t
        return evaluate_block(s, r, c, groups, emb, don, i, draw)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        estimates = list(pool.map(job, tasks))
    q0, q2 = [np.concatenate(x) for x in zip(*estimates)]
    vals, checks = ridge_evaluation(emb, Y, don, bat, ix, q0, q2)
    check(checks[:, 0].sum() == 918, "Fold counts")
    audit = dict(
        seed=s,
        clients=3,
        active_rounds=17,
        verified_schedule_rows=5202,
        analysis_rounds="4/12/20",
        joint_releases=len(tasks),
        test_cells=len(ix),
        donors=len(checks),
        min_test_cells=int(checks[:, 0].min()),
        max_test_cells=int(checks[:, 0].max()),
        min_train_cells=int(checks[:, 1].min()),
        max_train_cells=int(checks[:, 1].max()),
        overlap_donors=0,
        overlap_batches=0,
        overlap_cells=0,
        max_noiseless_l2_error=float(np.linalg.norm(q0 - emb[ix], axis=1).max()),
        donor_lower_r_count=int(sum(vals[:, 1, 0] < vals[:, 0, 0])),
        donor_higher_rmse_count=int(sum(vals[:, 1, 1] > vals[:, 0, 1])),
    )
    print(
        "PASS",
        s,
        len(ix),
        "cells, 16 folds; mean donor-weighted r:",
        np.round(vals[:, :, 0].mean(0), 5),
        "elapsed",
        round(time.monotonic() - start, 1),
        "s",
        flush=True,
    )
    return vals, checks[:, 0], audit, expo, ix


def summarize(out, seeds, records, graderr, provenance):
    out.mkdir(exist_ok=True, parents=True)
    vals = np.stack([rec[0] for rec in records])
    counts = np.stack([rec[1] for rec in records])
    check(vals.shape == (len(seeds), 16, 3, 5), "Summary shape")
    seedwise = []
    stats = []
    for k, metric in enumerate(METRICS):
        for label, z in [(LABELS[i], vals[:, :, i, k]) for i in range(3)] + [
            ("sigma2_minus_sigma0", vals[:, :, 1, k] - vals[:, :, 0, k]),
            ("sigma2_minus_mean", vals[:, :, 1, k] - vals[:, :, 2, k]),
        ]:
            if np.isnan(z).all():
                continue
            check(np.isfinite(z).all(), "Unexpected missing metric")
            m = z.mean(1)
            for j, s in enumerate(seeds):
                seedwise.append(
                    dict(
                        seed=s,
                        metric=metric,
                        condition=label,
                        donor_mean=m[j],
                        donor_sd=z[j].std(ddof=1),
                        cell_weighted_sensitivity=np.average(z[j], weights=counts[j]),
                    )
                )
            sd = m.std(ddof=1) if len(m) > 1 else ""
            by_donor = z.mean(0)
            stats.append(
                dict(
                    metric=metric,
                    condition=label,
                    n_seeds=len(m),
                    mean=m.mean(),
                    sd_between_seeds=sd,
                    min_seed=m.min(),
                    max_seed=m.max(),
                    donor_median_over_seeds=np.median(by_donor),
                    donor_q25=np.quantile(by_donor, 0.25),
                    donor_q75=np.quantile(by_donor, 0.75),
                    donors_negative_if_difference=int(np.sum(by_donor < 0))
                    if "minus" in label
                    else "",
                )
            )
    exposure = np.concatenate([rec[3] for rec in records])
    meta = {
        "n_seeds": len(records),
        "n_donors": 16,
        "donor_seed_folds": int(len(exposure)),
        "n_test_cell_seed_pairs": int(counts.sum()),
        "n_distinct_test_cells": int(len(set(np.concatenate([rec[4] for rec in records])))),
        "n_source_releases_assayed": len(records) * 9,
        "schedule_cells_per_donor_seed_all_17_rounds_min_median_max": np.percentile(
            exposure[:, 0], [0, 50, 100]
        ).tolist(),
        "all_rounds_participation_histogram": dict(Counter(map(int, exposure[:, 1]))),
        "gradient_check_max_abs_error": graderr,
        "python": os.sys.version.split()[0],
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "source": provenance,
        "lung_sha256": LUNG,
    }
    write_csv(out / "fig5e_by_seed.csv", seedwise)
    write_csv(out / "fig5e_summary.csv", stats)
    write_csv(out / "fig5e_checks.csv", [rec[2] for rec in records])
    (out / "fig5e_qc.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
