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
from matplotlib.ticker import FuncFormatter, MaxNLocator

DISPLAY_NAMES: dict[str, str] = {
    "ppo": "PPO",
    "treeqn": "TreeQN",
    "treeac": "TreeAC",
    "qrc": "QRC",
    "qrc_spr": "QRC-SPR",
    "streamq_spr": "StreamQ-SPR",
}

ENV_DISPLAY_NAMES: dict[str, str] = {
    "ant": "Ant",
    "halfcheetah": "HalfCheetah",
    "hopper": "Hopper",
    "walker2d": "Walker2d",
    "humanoid": "Humanoid",
    "Asterix-MinAtar": "Asterix-MinAtar",
    "Breakout-MinAtar": "Breakout-MinAtar",
    "Freeway-MinAtar": "Freeway-MinAtar",
    "SpaceInvaders-MinAtar": "SpaceInvaders-MinAtar",
}

REQUIRED_VARIANTS: tuple[str, ...] = ("sync", "async", "async_smdp", "async_smdp_update_observing")


@dataclass(frozen=True)
class Args:
    """Command-line settings for plotting speed-ratio comparison charts from BRG logs."""

    # Algorithm directory to plot, or "all" to render separate charts for every algorithm found.
    algorithm: Literal["ppo", "treeqn", "treeac", "qrc", "qrc_spr", "streamq_spr", "all"] = "all"

    # Environment domain ("gymnax" for legacy CartPole root layout, or "brax" for results/brax/{env}/{alg}).
    env_domain: Literal["gymnax", "brax"] = "gymnax"

    # Environment name when env_domain is "brax", or "all" to plot every qualifying 32-seed game.
    env_name: str = "all"

    # Minimum completed seeds required per ratio before a game is included on charts.
    min_seeds: int = 32

    # Root directory containing results.
    results_dir: Path = Path(__file__).resolve().parents[1] / "experiments" / "results"

    # Output directory for PDF and SVG charts.
    output_dir: Path = Path(__file__).resolve().parents[1] / "figs"

    # Number of final evaluation bins averaged per seed.
    eval_tail_bins: int = 5

    # Number of bootstrap resamples for 95% confidence intervals.
    bootstrap_resamples: int = 1_000

    # Include the fourth update-observing variant alongside Sync, Async, and Semi-MDP.
    include_observe_update: bool = True

    # Optional custom filename stem overriding update_observing_{algorithm}.
    output_stem: str | None = None

    # Optional PNG preview path for visual inspection.
    preview_png: Path | None = None


def _format_magnitude(value: float, _pos: int) -> str:
    """Format axis tick values without scientific notation (e.g. 1K, 2.5K, 1M)."""
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        scaled = value / 1_000_000.0
        return f"{scaled:g}M"
    if abs_val >= 1_000:
        scaled = value / 1_000.0
        return f"{scaled:g}K"
    return f"{value:g}"


def _configure_style(ink: str) -> None:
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


def _load_brg_variant(variant_dir: Path) -> tuple[dict[float, np.ndarray], float]:
    """Load BRG config-*/{config.json, metrics.jsonl} (flat or per-ratio nested) into returns by ratio."""
    config_dirs = sorted(
        path.parent for path in variant_dir.rglob("config.json") if (path.parent / "metrics.jsonl").exists()
    )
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
        min_len = min(arr.shape[0] for _, arr in entries)
        by_ratio[ratio_value] = np.stack([arr[:min_len] for _, arr in entries], axis=0)
    return by_ratio, learning_sync_ratio


def _has_complete_seeds(alg_dir: Path, min_seeds: int, *, include_observe_update: bool = True) -> bool:
    """Verify required variants exist under alg_dir with at least min_seeds completed runs per ratio."""
    required = REQUIRED_VARIANTS if include_observe_update else REQUIRED_VARIANTS[:3]
    for variant in required:
        variant_dir = alg_dir / variant
        if not variant_dir.exists():
            return False
        try:
            by_ratio, _ = _load_brg_variant(variant_dir)
        except FileNotFoundError:
            return False
        expected_ratios = 1 if variant == "sync" else 13
        if len(by_ratio) < expected_ratios:
            return False
        for arr in by_ratio.values():
            if arr.shape[0] < min_seeds or arr.shape[1] == 0:
                return False
    return True


def _bootstrap_mean_ci(returns: np.ndarray, tail_bins: int, resamples: int) -> tuple[float, float, float]:
    seed_final = np.nanmean(returns[:, -tail_bins:], axis=1)
    finite = seed_final[np.isfinite(seed_final)]
    rng = np.random.default_rng(0)
    samples = finite[rng.integers(0, finite.size, size=(resamples, finite.size))]
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return float(finite.mean()), float(low), float(high)


def _draw_speed_ratio_panel(
    ax: plt.Axes,
    alg_dir: Path,
    display: str,
    args: Args,
    *,
    fixed_cartpole_ylim: bool = False,
    show_xlabel: bool = True,
    show_xticklabels: bool = True,
    panel_title: str | None = None,
) -> tuple[list[Line2D], list[str]]:
    """Populate one 16A-16E speed-ratio panel on ax and return legend (handles, labels)."""
    ink, navy, rust, purple, green, lw = "#24323D", "#234679", "#A6502B", "#6B3FA0", "#196951", 1.4
    if args.include_observe_update:
        methods: tuple[tuple[str, str, str, float], ...] = (
            ("async", display, rust, -0.05),
            ("async_smdp", f"Semi-MDP {display}", purple, 0.0),
            ("async_smdp_update_observing", f"{display} observing when the update will happen", navy, 0.05),
        )
    else:
        methods = (
            ("async", f"Async {display}", rust, -0.035),
            ("async_smdp", f"Semi-MDP {display}", green, 0.035),
        )

    sync_by_ratio, learning_sync_ratio = _load_brg_variant(alg_dir / "sync")
    sync_returns = next(iter(sync_by_ratio.values()))
    sync_mean, sync_lo, sync_hi = _bootstrap_mean_ci(sync_returns, args.eval_tail_bins, args.bootstrap_resamples)

    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#E4E7EB", linewidth=0.6)

    plotted_vals = [sync_mean, sync_lo, sync_hi]
    series_data = []
    for idx, (variant_name, _label, color, offset) in enumerate(methods):
        by_ratio, _ = _load_brg_variant(alg_dir / variant_name)
        ratio_values = sorted(by_ratio.keys(), reverse=True)
        xs = -np.log2(np.asarray(ratio_values, dtype=np.float64))
        stats = [
            _bootstrap_mean_ci(by_ratio[ratio], args.eval_tail_bins, args.bootstrap_resamples)
            for ratio in ratio_values
        ]
        means = np.asarray([s[0] for s in stats])
        ci_lows = np.asarray([s[1] for s in stats])
        ci_highs = np.asarray([s[2] for s in stats])
        plotted_vals.extend(ci_lows.tolist())
        plotted_vals.extend(ci_highs.tolist())
        series_data.append((idx, color, offset, xs, means, np.maximum(means - ci_lows, 0.0), np.maximum(ci_highs - means, 0.0)))

    if fixed_cartpole_ylim:
        y_min, y_max = -15.0, 575.0
        ax.set_ylim(y_min, y_max)
        ax.set_yticks([0, 100, 200, 300, 400, 500])
    else:
        data_min = float(np.nanmin(plotted_vals))
        data_max = float(np.nanmax(plotted_vals))
        span = max(data_max - data_min, 1.0)
        y_low = data_min - 0.06 * span
        y_data_top = data_max + 0.06 * span
        ax.set_ylim(y_low, y_data_top)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=False))
        ticks = [t for t in ax.get_yticks() if y_low <= t <= y_data_top]
        # Add top headroom for the upright top-left "Return" label without adding extra ticks.
        y_min, y_max = y_low, y_data_top + 0.18 * span
        ax.set_ylim(y_min, y_max)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(_format_magnitude))

    ax.axhline(sync_mean, color=ink, lw=1.0, ls=(0, (3.2, 2.0)), alpha=0.85, zorder=2)
    near_bottom = (sync_mean - y_min) < 0.18 * (y_max - y_min)
    ax.annotate(
        "Sync",
        xy=(4.25, sync_mean),
        xytext=(-2.0, 6.0 if near_bottom else -3.5),
        textcoords="offset points",
        ha="right",
        va="bottom" if near_bottom else "top",
        fontsize=8.0,
        color=ink,
    )

    x_learn = -float(np.log2(learning_sync_ratio))
    ax.axvline(x_learn, color="#8A96A3", lw=1.0, ls=":", zorder=1)
    place_right = x_learn < -3.2
    near_lo = x_learn - (0.15 if place_right else 1.4)
    near_hi = x_learn + (1.4 if place_right else 0.15)
    near_ys = [sync_mean]
    for _idx, _color, _offset, xs, means, lows, highs in series_data:
        mask = (xs >= near_lo) & (xs <= near_hi)
        if np.any(mask):
            near_ys.extend((means[mask] - lows[mask]).tolist())
            near_ys.extend((means[mask] + highs[mask]).tolist())
    y_lo_band = y_min + 0.12 * (y_max - y_min)
    y_hi_band = y_min + 0.78 * (y_max - y_min)
    bounds = sorted([y_lo_band, y_hi_band, *(y for y in near_ys if y_lo_band < y < y_hi_band)])
    best_gap_mid = max(
        ((bounds[i + 1] - bounds[i], 0.5 * (bounds[i] + bounds[i + 1])) for i in range(len(bounds) - 1)),
        default=(0.0, y_min + 0.35 * (y_max - y_min)),
    )[1]
    ax.annotate(
        "Learning\nSynced",
        xy=(x_learn, best_gap_mid),
        xytext=(5.0 if place_right else -5.0, 0.0),
        textcoords="offset points",
        ha="left" if place_right else "right",
        va="center",
        fontsize=7.8,
        color="#52606D",
        linespacing=0.95,
        bbox={"facecolor": "#FAFBFC", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
        zorder=6,
    )
    ax.axvline(0.0, color="#B8C2CC", lw=0.9, ls=":", zorder=1)

    for idx, color, offset, xs, means, lows, highs in series_data:
        ax.plot(xs + offset, means, color=color, lw=1.15, alpha=0.88, zorder=3)
        ax.errorbar(
            xs + offset,
            means,
            yerr=[lows, highs],
            fmt="o",
            color=color,
            ecolor=color,
            ms=3.8,
            elinewidth=1.0,
            capsize=2.0,
            zorder=4 + idx,
        )

    ax.set_xlim(-4.35, 4.35)
    ax.set_xticks([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    if show_xticklabels:
        ax.set_xticklabels(["16A", "8A", "4A", "2A", "Inference\nSynced", "2E", "4E", "8E", "16E"])
    else:
        ax.set_xticklabels([])
    if show_xlabel:
        ax.set_xlabel("Inference-to-environment speed ratio", labelpad=3.0)
    top_label = f"{panel_title}: Return" if panel_title is not None else "Return"
    ax.text(
        0.015,
        0.965,
        top_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        bbox={"facecolor": "#FAFBFC", "edgecolor": "none", "pad": 1.2},
        zorder=6,
    )

    handles = [Line2D([], [], color=ink, lw=lw * 0.95, ls=(0, (3.2, 2.0)))] + [
        Line2D([], [], color=c, lw=lw) for _, _, c, _ in methods
    ]
    labels = ["Sync", *(lbl for _, lbl, _, _ in methods)]
    return handles, labels


def plot_algorithm(algorithm: str, args: Args, *, env_name: str | None = None) -> Path:
    """Render one publication-ready 16A-16E comparison chart to PDF and SVG."""
    ink = "#24323D"
    _configure_style(ink)
    display = DISPLAY_NAMES[algorithm]
    is_cartpole = env_name is None
    alg_dir = args.results_dir / algorithm if is_cartpole else args.results_dir / args.env_domain / env_name / algorithm
    panel_title = None if is_cartpole else ENV_DISPLAY_NAMES.get(env_name, env_name)

    fig = plt.figure(figsize=(6.5, 2.85))
    ax = fig.add_axes((0.082 if not is_cartpole else 0.068, 0.315, 0.898 if not is_cartpole else 0.912, 0.635))
    handles, labels = _draw_speed_ratio_panel(
        ax,
        alg_dir,
        display,
        args,
        fixed_cartpole_ylim=is_cartpole,
        panel_title=panel_title,
    )
    fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.03 if not args.include_observe_update else 0.01),
        ncol=3 if not args.include_observe_update else 2,
        facecolor="none",
        edgecolor="none",
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=1.5,
        borderpad=0.0,
        borderaxespad=0.0,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    default_stem = f"update_observing_{algorithm}" if is_cartpole else f"update_observing_{env_name}_{algorithm}"
    stem = default_stem if args.output_stem is None else args.output_stem
    output_pdf = args.output_dir / f"{stem}.pdf"
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_pdf.with_suffix(".svg"), bbox_inches="tight")
    if args.preview_png is not None:
        args.preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.preview_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_pdf} and {output_pdf.with_suffix('.svg')}")
    return output_pdf


def plot_suite_overview(algorithm: str, env_names: list[str], args: Args, *, suite_stem: str) -> Path:
    """Render one multi-panel 6.5 in wide comparison chart across all completed environments in a suite."""
    ink = "#24323D"
    _configure_style(ink)
    display = DISPLAY_NAMES[algorithm]
    num_envs = len(env_names)
    panel_height = 1.65
    fig_height = num_envs * panel_height + 0.95
    fig, axes = plt.subplots(num_envs, 1, figsize=(6.5, fig_height), sharex=True)
    if num_envs == 1:
        axes = [axes]

    handles: list[Line2D] = []
    labels: list[str] = []
    for idx, env_name in enumerate(env_names):
        alg_dir = args.results_dir / args.env_domain / env_name / algorithm
        handles, labels = _draw_speed_ratio_panel(
            axes[idx],
            alg_dir,
            display,
            args,
            fixed_cartpole_ylim=False,
            show_xlabel=(idx == num_envs - 1),
            show_xticklabels=(idx == num_envs - 1),
            panel_title=ENV_DISPLAY_NAMES.get(env_name, env_name),
        )

    fig.subplots_adjust(left=0.09, right=0.985, top=0.985, bottom=0.11, hspace=0.16)
    fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.005),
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
    output_pdf = args.output_dir / f"update_observing_{suite_stem}_{algorithm}.pdf"
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_pdf.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_pdf} and {output_pdf.with_suffix('.svg')}")
    return output_pdf


def _plot_domain_suite(domain_dir: Path, targets: tuple[str, ...], args: Args, *, suite_stem: str) -> None:
    """Plot every qualifying environment in domain_dir and a combined overview when multiple qualify."""
    if not domain_dir.exists():
        raise FileNotFoundError(f"No suite results directory found at {domain_dir}")
    candidate_envs = (
        sorted(p.name for p in domain_dir.iterdir() if p.is_dir()) if args.env_name == "all" else [args.env_name]
    )
    for alg in targets:
        qualifying = [
            env_name
            for env_name in candidate_envs
            if _has_complete_seeds(
                domain_dir / env_name / alg,
                args.min_seeds,
                include_observe_update=args.include_observe_update,
            )
        ]
        for env_name in qualifying:
            plot_algorithm(alg, args, env_name=env_name)
        if len(qualifying) > 1:
            plot_suite_overview(alg, qualifying, args, suite_stem=suite_stem)


def main(args: Args) -> None:
    """Render speed-ratio charts for one algorithm or all completed algorithms."""
    targets = tuple(DISPLAY_NAMES.keys()) if args.algorithm == "all" else (args.algorithm,)
    match args.env_domain:
        case "gymnax":
            if args.env_name in ("CartPole-v1", "all"):
                for alg in targets:
                    if _has_complete_seeds(args.results_dir / alg, args.min_seeds):
                        plot_algorithm(alg, args)
                if args.env_name == "CartPole-v1" or not (args.results_dir / "gymnax").exists():
                    return
            _plot_domain_suite(args.results_dir / "gymnax", targets, args, suite_stem="minatar")
        case "brax":
            _plot_domain_suite(args.results_dir / "brax", targets, args, suite_stem="mujoco")
        case _:
            raise ValueError(f"Unsupported env_domain: {args.env_domain!r}")


if __name__ == "__main__":
    main(tyro.cli(Args))
