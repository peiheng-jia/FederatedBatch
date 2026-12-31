"""Run the seven-seed Lung study once per noise draw and write paired plot inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inputs import ARCHIVE, SEEDS, inputs, open_source, source
from lung_model import (
    METRICS,
    check,
    np,
    run_one,
    source_inputs,
    summarize,
    validate_criterion,
    write_csv,
)


def export_panels(tensor, out):
    # Axes are noise draw, training seed, donor, condition and endpoint.
    primary = tensor[0].mean(axis=0)
    rows = []
    for k, label in ((0, "cell"), (2, "donor_mean")):
        delta = primary[:, 0, k] - primary[:, 2, k]
        for i in np.argsort(delta):
            rows.append(
                dict(
                    profile=label,
                    r0=format(primary[i, 0, k], ".16g"),
                    r2=format(primary[i, 1, k], ".16g"),
                    r_other_mean=format(primary[i, 2, k], ".16g"),
                )
            )
    write_csv(out / "Fig5E_relative.csv", rows)
    pairs = [
        dict(
            rank=rank,
            sigma0=format(primary[i, 0, 4], ".16g"),
            sigma2=format(primary[i, 1, 4], ".16g"),
        )
        for rank, i in enumerate(np.argsort(primary[:, 1, 4]), start=1)
    ]
    write_csv(out / "Fig5F_paired.csv", pairs)
    rows = []
    for name, panel in zip(("primary", "repeat1", "repeat2"), tensor[:, :, :, :2, 4]):
        means = panel.mean(axis=0)
        by_seed = panel.mean(axis=1)
        rows.append(
            dict(
                draw=name,
                sigma0_mean=by_seed[:, 0].mean(),
                sigma0_sd=by_seed[:, 0].std(ddof=1),
                sigma2_mean=by_seed[:, 1].mean(),
                sigma2_sd=by_seed[:, 1].std(ddof=1),
                lower_donors=int((means[:, 1] < means[:, 0]).sum()),
                lower_folds=int((panel[:, :, 1] < panel[:, :, 0]).sum()),
                q25=np.quantile(means[:, 1], 0.25),
                median=np.median(means[:, 1]),
                q75=np.quantile(means[:, 1], 0.75),
                absolute_cosine_mean_0=np.abs(panel[:, :, 0]).mean(),
                absolute_cosine_mean_2=np.abs(panel[:, :, 1]).mean(),
            )
        )
    write_csv(out / "fig5f_centered_summary.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--lung", type=Path, help="Lung_atlas_public.h5ad (default: REPO/data/)")
    p.add_argument("--workers-per-draw", type=int, default=2, choices=range(1, 5))
    a = p.parse_args()
    path = source(a)
    if a.archive and not a.lung:
        p.error("--archive requires --lung PATH")
    h5 = a.lung or path / "data/Lung_atlas_public.h5ad"
    err = validate_criterion()
    with open_source(path) as z:
        common = source_inputs(z, h5)
    print("Checked inputs and Gaussian objective. Running 3 draws x 7 seeds.", flush=True)

    def repeat(draw):
        return [run_one(path, s, common, a.workers_per_draw, draw=draw) for s in SEEDS]

    with ThreadPoolExecutor(max_workers=3) as pool:
        full = list(pool.map(repeat, range(3)))
    # Re-create the main result using draw 0. Donors have the same ordering
    # throughout all fits. Neither group identifiers nor predictions are exported.
    x = np.array([[v[0] for v in col] for col in full])
    check(x.shape == (3, 7, 16, 3, 5), "Unexpected fold layout")
    for col in full[1:]:
        for primary, other in zip(full[0], col):
            check(np.array_equal(primary[4], other[4]), "Changed test targets")
    for label in (0, 2):
        for variant in (1, 2):
            np.testing.assert_allclose(
                x[0, :, :, label], x[variant, :, :, label], equal_nan=True, rtol=1e-10, atol=1e-10
            )
    summarize(
        a.out,
        SEEDS,
        full[0],
        err,
        {"archive_sha256": ARCHIVE} if a.archive else {"mode": "repository"},
    )
    rows = []
    for m, metric in enumerate(METRICS[:4]):
        # Positive values favor a better reconstruction after observing the
        # noisy channel. Negative RMSE differences mean a smaller error.
        sign = 1 if "pearson" in metric else -1
        win = sign * (x[:, :, :, 1, m] - x[:, :, :, 2, m]).mean(1) > 0
        for i, stack in enumerate([x[0], x[1], x[2], x.mean(0)]):
            vals = stack[:, :, :, m]
            v = vals.mean(1)
            win_here = sign * (vals[:, :, 1] - vals[:, :, 2]).mean(0) > 0
            rows.append(
                dict(
                    metric=metric,
                    draw=["primary", "repeat_1", "repeat_2", "mean_across_draws"][i],
                    AB_sigma0=v[:, 0].mean(),
                    AB_sigma2=v[:, 1].mean(),
                    auxiliary_mean=v[:, 2].mean(),
                    sigma2_minus_sigma0=(v[:, 1] - v[:, 0]).mean(),
                    sigma2_minus_mean=(v[:, 1] - v[:, 2]).mean(),
                    donor_seed_pairs_worse_than_noiseless=int(
                        (sign * (vals[:, :, 1] - vals[:, :, 0]) < 0).sum()
                    ),
                    donors_better_than_auxiliary_mean=int(win_here.sum()),
                    donors_better_than_auxiliary_in_all_3=int(win.all(0).sum()),
                    donors_better_than_auxiliary_in_any_draw=int(win.any(0).sum()),
                )
            )
    write_csv(a.out / "fig5e_noise_sensitivity.csv", rows)
    export_panels(x, a.out)
    print("Verified all draws and 112 donor/seed folds per draw.", flush=True)


if __name__ == "__main__":
    main()
