"""Plot sync, async, Semi-MDP, and update-observing curves across 16A-16E from BRG outputs."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tyro
from matplotlib.lines import Line2D

DISPLAY_NAMES: dict[str, str] = {
    "ppo": "PPO",
    "treeqn": "TreeQN",
    "treeac": "TreeAC",
    "qrc": "QRC",
    "qrc_spr": "QRC-SPR",
    "streamq_spr": "StreamQ-SPR",
}


@dataclass(frozen=True)
class Args:
    """Command-line settings for plotting speed-ratio comparison charts from BRG logs."""

    # Algorithm directory to plot, or "all" to render separate charts for every algorithm found.
    algorithm: Literal["ppo", "treeqn", "treeac", "qrc", "qrc_spr", "streamq_spr", "all"] = "all"

    # Root directory containing {algorithm}/{sync,async,async_smdp,async_smdp_update_observing}/config-*.
    results_dir: Path = Path(__file__).resolve().parents[1] / "experiments" / "results"

    # Output directory for PDF and SVG charts (writes update_observing_{algorithm}.{pdf,svg}).
    output_dir: Path = Path(__file__).resolve().parents[1] / "figs"

    # Number of final evaluation bins averaged per seed.
    eval_tail_bins: int = 5

    # Number of bootstrap resamples for 95% confidence intervals.
    bootstrap_resamples: int = 1_000


def _load_brg_variant(variant_dir: Path) -> tuple[dict[float, np.ndarray], float]:
    """Load BRG config-*/{config.json, metrics.jsonl} (flat or per-ratio nested) into returns by ratio."""
    config_dirs = sorted(path.parent for path in variant_dir.rglob("config.json") if (path.parent / "metrics.jsonl").exists())
    if not config_dirs:
        raise FileNotFoundError(f"No BRG config.json + metrics.jsonl directories found under {variant_dir}")

    grouped: dict[float, list[tuple[int, np.ndarray]]] = defaultdict(list)
    learning_sync_ratio = 10.0

    for config_dir in config_dirs:
        cfg = json.loads((config_dir / "config.json").read_text())
        if "learning_sync_ratio" in cfg:
            learning_sync_ratio = float(cfg["learning_sync_ratio"])
        ratio_value = float(cfg.get("ratio_num", 1)) / float(cfg.get("ratio_den", 1))
        seed = int(cfg.get("seed", 0))

        returns: list[float] = []
        with (config_dir / "metrics.jsonl").open() as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                row = json.loads(text)
                val = row.get("undiscounted_return", float("nan"))
                returns.append(float("nan") if val is None else float(val))
        grouped[ratio_value].append((seed, np.asarray(returns, dtype=np.float64)))

    by_ratio: dict[float, np.ndarray] = {}
    for ratio_value, entries in grouped.items():
        entries.sort(key=lambda item: item[0])
        by_ratio[ratio_value] = np.stack([arr for _, arr in entries], axis=0)
    return by_ratio, learning_sync_ratio


def _bootstrap_mean_ci(returns: np.ndarray, tail_bins: int, resamples: int) -> tuple[float, float, float]:
    seed_final = np.nanmean(returns[:, -tail_bins:], axis=1)
    finite = seed_final[np.isfinite(seed_final)]
    rng = np.random.default_rng(0)
    samples = finite[rng.integers(0, finite.size, size=(resamples, finite.size))]
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return float(finite.mean()), float(low), float(high)


def plot_algorithm(algorithm: str, args: Args) -> Path:
    """Render one publication-ready 16A-16E comparison chart for algorithm to PDF and SVG."""
    display = DISPLAY_NAMES[algorithm]
    alg_dir = args.results_dir / algorithm
    ink, navy, rust, purple, lw = "#24323D", "#234679", "#A6502B", "#6B3FA0", 1.4
    methods = (
        ("async", display, rust, -0.05),
        ("async_smdp", f"Semi-MDP {display}", purple, 0.0),
        ("async_smdp_update_observing", f"{display} observing when the update will happen", navy, 0.05),
    )

    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{mathptmx}",
            "font.family": "serif",
            "font.size": 10.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "#FAFBFC",
            "figure.facecolor": "white",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        }
    )

    sync_by_ratio, learning_sync_ratio = _load_brg_variant(alg_dir / "sync")
    sync_returns = next(iter(sync_by_ratio.values()))
    sync_mean, _, _ = _bootstrap_mean_ci(sync_returns, args.eval_tail_bins, args.bootstrap_resamples)

    fig = plt.figure(figsize=(6.5, 2.85))
    ax = fig.add_axes((0.068, 0.315, 0.912, 0.635))
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#E4E7EB", linewidth=0.6)
    ax.set_ylim(-15.0, 575.0)
    ax.set_yticks([0, 100, 200, 300, 400, 500])

    ax.axhline(sync_mean, color=ink, lw=1.0, ls=(0, (3.2, 2.0)), alpha=0.85, zorder=2)
    ax.annotate(
        "Sync",
        xy=(4.25, sync_mean),
        xytext=(-2.0, -3.5 if sync_mean > 60.0 else 8.0),
        textcoords="offset points",
        ha="right",
        va="top" if sync_mean > 60.0 else "bottom",
        fontsize=8.0,
        color=ink,
    )

    x_learn = -float(np.log2(learning_sync_ratio))
    ax.axvline(x_learn, color="#8A96A3", lw=1.0, ls=":", zorder=1)
    place_right = x_learn < -3.2
    ax.annotate(
        "Learning\nSynced",
        xy=(x_learn, 180.0),
        xytext=(5.0 if place_right else -5.0, 0.0),
        textcoords="offset points",
        ha="left" if place_right else "right",
        va="center",
        fontsize=8.0,
        color="#52606D",
        linespacing=0.95,
    )
    ax.axvline(0.0, color="#B8C2CC", lw=0.9, ls=":", zorder=1)

    for idx, (variant_name, _label, color, offset) in enumerate(methods):
        by_ratio, _ = _load_brg_variant(alg_dir / variant_name)
        ratio_values = sorted(by_ratio.keys(), reverse=True)
        xs = -np.log2(np.asarray(ratio_values, dtype=np.float64))
        stats = [
            _bootstrap_mean_ci(by_ratio[ratio], args.eval_tail_bins, args.bootstrap_resamples)
            for ratio in ratio_values
        ]
        means = np.asarray([s[0] for s in stats])
        lows = np.maximum(means - np.asarray([s[1] for s in stats]), 0.0)
        highs = np.maximum(np.asarray([s[2] for s in stats]) - means, 0.0)
        ax.plot(xs + offset, means, color=color, lw=1.15, alpha=0.88, zorder=3)
        ax.errorbar(
            xs + offset,
            means,
            yerr=[lows, highs],
            fmt="o",
            color=color,
            ecolor=color,
            ms=4.0,
            elinewidth=1.05,
            capsize=2.2,
            zorder=4 + idx,
        )

    ax.set_xlim(-4.35, 4.35)
    ax.set_xticks(
        [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
        ["16A", "8A", "4A", "2A", "Inference\nSynced", "2E", "4E", "8E", "16E"],
    )
    ax.set_xlabel("Inference-to-environment speed ratio", labelpad=3.0)
    ax.text(0.015, 0.965, "Return", transform=ax.transAxes, ha="left", va="top", fontsize=9.5)

    handles = [Line2D([], [], color=ink, lw=lw * 0.95, ls=(0, (3.2, 2.0)))] + [
        Line2D([], [], color=c, lw=lw) for _, _, c, _ in methods
    ]
    labels = ["Sync", *(lbl for _, lbl, _, _ in methods)]
    fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.01),
        ncol=2,
        facecolor="none",
        edgecolor="none",
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=1.5,
        borderpad=0.0,
        borderaxespad=0.0,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_pdf = args.output_dir / f"update_observing_{algorithm}.pdf"
    fig.savefig(output_pdf)
    fig.savefig(output_pdf.with_suffix(".svg"))
    plt.close(fig)
    print(f"Saved {output_pdf} and {output_pdf.with_suffix('.svg')}")
    return output_pdf


def main(args: Args) -> None:
    """Render speed-ratio charts for one algorithm or all completed algorithms."""
    targets = tuple(DISPLAY_NAMES.keys()) if args.algorithm == "all" else (args.algorithm,)
    for alg in targets:
        if (args.results_dir / alg / "sync").exists():
            plot_algorithm(alg, args)


if __name__ == "__main__":
    main(tyro.cli(Args))
