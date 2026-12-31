"""Render Figure 5A–C from the benchmark CSVs. See analysis/figure5 for D–F."""

import argparse
from pathlib import Path
from scipy import stats

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results" / "plot_inputs" / "figure5"
OUTPUT = ROOT / "figures" / "redraw" / "figure5"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)

PURPLE = "#8B78A5"
TEAL = "#4F7F83"
RED = "#D44C3C"
INK = "#303030"
GREY = "#707070"
LIGHT = "#D9D9D9"
METHODS = ["Explicit", "Remote A/B", "FederatedBatch"]
COLORS = [PURPLE, TEAL, RED]


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")
    ax.grid(False)


def panel_label(ax, letter):
    ax.text(
        -0.15,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left",
        color=INK,
    )


def read_data():
    attack = pd.read_csv(INPUT / "membership_attack.csv")
    attack = attack[attack["round"].astype(str).eq("all")].copy()
    interface_map = {
        "Vanilla FreshQueue: individual embedding exposure": METHODS[0],
        "RoundOnce Joint-C50 aggregate A/B, sigma=0": METHODS[1],
        "Final private RoundOnce Joint-C50 aggregate A/B, sigma=2": METHODS[2],
    }
    attack["display"] = attack["interface"].map(interface_map)

    recon = pd.read_csv(INPUT / "reconstruction_per_cell.csv")
    recon = recon[recon["decoder"].eq("MLP")].copy()
    condition_map = {
        "Vanilla FreshQueue direct embedding": METHODS[0],
        "Aggregate A/B sigma=0": METHODS[1],
        "Final Joint-C50 sigma=2": METHODS[2],
    }
    recon["display"] = recon["condition"].map(condition_map)

    dp = pd.read_csv(INPUT / "privacy_accounting.csv")
    dp = dp[np.isclose(dp["delta"], 1e-5)].sort_values("sigma")

    return attack, recon, dp


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2)
    ax.grid(False)


def lab(ax, letter):
    ax.text(
        -0.16,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
        color=INK,
    )


def jit(n, w=0.11):
    if n <= 1:
        return np.zeros(n)
    return np.linspace(-w, w, n)[(np.arange(n) * 5) % n]


def panel_a_metrics(holder, attack, metrics, letter="A"):
    holder.axis("off")
    inner = GridSpecFromSubplotSpec(
        1, len(metrics), subplot_spec=holder.get_subplotspec(), wspace=0.36
    )
    axes = []
    labels = {"auroc": "AUROC", "auprc": "AUPRC", "attack_accuracy": "Accuracy"}
    for j, metric in enumerate(metrics):
        ax = holder.figure.add_subplot(inner[0, j])
        axes.append(ax)
        for i, (method, color) in enumerate(zip(METHODS, COLORS)):
            vals = attack.loc[attack["display"].eq(method), metric].to_numpy()
            ax.scatter(
                i + jit(len(vals), 0.145),
                vals,
                s=21,
                color=color,
                alpha=0.72,
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )
            mean = vals.mean()
            ci = stats.t.ppf(0.975, len(vals) - 1) * stats.sem(vals)
            low, high = np.clip([mean - ci, mean + ci], 0.0, 1.0)
            yerr = np.array([[mean - low], [high - mean]])
            ax.errorbar(
                i,
                mean,
                yerr=yerr,
                fmt="D",
                ms=5.4,
                color=color,
                mfc=color,
                mec="white",
                mew=0.5,
                capsize=2.8,
                lw=1.0,
                zorder=4,
            )
            ax.text(
                i,
                mean + (0.012 if mean < 0.98 else 0.007),
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                clip_on=False,
            )
        ax.set_xticks(range(3), METHODS)
        ax.tick_params(axis="x", labelsize=6.2, pad=3)
        plt.setp(ax.get_xticklabels(), rotation=18, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.35, 2.35)
        ax.set_title(labels[metric], loc="left", pad=4, fontweight="bold")
        ax.set_ylim(0.48, 1.055)
        if metric in ("auroc", "attack_accuracy"):
            ax.axhline(0.5, color="#C2C2C2", lw=0.65, ls=(0, (3, 2)))
        if metric == "auroc":
            ax.set_ylabel("Score")
        else:
            ax.set_yticklabels([])
        clean(ax)
    axes[0].text(
        0,
        1.16,
        "Membership inference attack",
        transform=axes[0].transAxes,
        fontsize=9.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    lab(axes[0], letter)


def box_with_mean(ax, recon, metric, ylabel, better_note):
    arrays = [recon.loc[recon["display"].eq(m), metric].dropna().to_numpy() for m in METHODS]
    bp = ax.boxplot(
        arrays,
        positions=np.arange(3),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.2},
        whiskerprops={"color": GREY, "linewidth": 0.8},
        capprops={"color": GREY, "linewidth": 0.8},
    )
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
        patch.set_edgecolor(color)
        patch.set_linewidth(0.9)
    for i, (arr, color) in enumerate(zip(arrays, COLORS)):
        ax.scatter(
            i, arr.mean(), marker="D", s=22, color="white", edgecolor=INK, linewidth=0.8, zorder=5
        )
        ax.text(i, arr.mean(), f" {arr.mean():.3f}", ha="left", va="center", fontsize=7.2)
    ax.set_xticks(range(3), METHODS)
    ax.tick_params(axis="x", labelsize=6.2, pad=3)
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", rotation_mode="anchor")
    ax.set_ylabel(ylabel)
    ax.text(
        0.99,
        1.025,
        better_note,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color=GREY,
        clip_on=False,
    )
    clean_axis(ax)


def draw_b(container, recon, label=True):
    container.axis("off")
    inner = GridSpecFromSubplotSpec(1, 2, subplot_spec=container.get_subplotspec(), wspace=0.30)
    ax1 = container.figure.add_subplot(inner[0, 0])
    ax2 = container.figure.add_subplot(inner[0, 1])
    box_with_mean(ax1, recon, "pearson", "Pearson correlation", "Lower = weaker attack")
    box_with_mean(ax2, recon, "rmse", "Reconstruction RMSE", "Higher = weaker attack")
    ax1.set_ylim(-0.05, 1.02)
    ax2.set_ylim(0.08, 0.70)
    ax1.text(
        0,
        1.14,
        "Gene-expression reconstruction",
        transform=ax1.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    if label:
        panel_label(ax1, "B")
    return ax1, ax2


def draw_c(ax, dp, label=True):
    x, y = dp["sigma"].to_numpy(), dp["epsilon"].to_numpy()
    ax.plot(x, y, color=GREY, lw=1.25, marker="o", ms=4.3, mfc="white", mec=GREY)
    for xx, yy in zip(x, y):
        ax.text(xx, yy + 0.42, f"{yy:.3f}", ha="center", va="bottom", fontsize=7.5)
    final = dp[np.isclose(dp["sigma"], 2.0)].iloc[0]
    ax.scatter(
        [final.sigma], [final.epsilon], s=48, color=RED, edgecolor="white", linewidth=0.8, zorder=5
    )
    ax.annotate(
        "Selected setting",
        xy=(final.sigma, final.epsilon),
        xytext=(2.60, 3.3),
        arrowprops={"arrowstyle": "-", "lw": 0.8, "color": RED},
        color=RED,
        fontsize=7.5,
        ha="center",
    )
    ax.set_xlabel("Gaussian noise multiplier, $\\sigma$")
    ax.set_ylabel("Privacy budget, $\\epsilon$ ($\\delta=10^{-5}$)")
    ax.set_xticks(x)
    ax.set_ylim(0, 11.2)
    ax.set_title("Differential privacy accounting", loc="left", pad=8, fontweight="bold")
    clean_axis(ax)
    if label:
        panel_label(ax, "C")


def main():
    global INPUT, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    INPUT, OUTPUT = args.input.resolve(), args.output.resolve()
    attack, recon, dp = read_data()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for letter, name in (("A", "membership"), ("B", "reconstruction"), ("C", "accounting")):
        # Use the original panel dimensions to preserve text spacing and axis limits.
        fig = plt.figure(figsize=(8.8, 6.1))
        gs = GridSpec(
            2,
            2,
            figure=fig,
            width_ratios=[1.05, 1.22],
            left=0.07,
            right=0.98,
            bottom=0.09,
            top=0.95,
            wspace=0.33,
            hspace=0.38,
        )
        if letter == "A":
            panel_a_metrics(fig.add_subplot(gs[0, 0]), attack, ["auroc", "attack_accuracy"])
        elif letter == "B":
            draw_b(fig.add_subplot(gs[0, 1]), recon)
        else:
            draw_c(fig.add_subplot(gs[1, 0]), dp)
        fig.savefig(OUTPUT / f"Figure5{letter}_{name}.svg", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
