"""Quick HEP-style plots for CSV files produced by predict_rinv.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import AutoMinorLocator, ScalarFormatter


TRUTH_CANDIDATES = ["rinv", "rinv_true", "rinv_real"]
BINS_RINV_NARROW = np.linspace(-0.1, 1.1, 31)
BINS_RINV_WIDE = np.linspace(-1.0, 2.0, 45)


def set_hep_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 14,
            "axes.titlesize": 15,
            "axes.labelsize": 16,
            "legend.fontsize": 12,
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "axes.linewidth": 1.6,
            "lines.linewidth": 2.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "xtick.minor.size": 3,
            "ytick.minor.size": 3,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.minor.width": 1.0,
            "ytick.minor.width": 1.0,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "axes.grid": False,
        }
    )


def finalize_ax(ax, *, x_minor=5, y_minor=10, x_margins=0.05, sci_y=True) -> None:
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(x_minor))
    ax.yaxis.set_minor_locator(AutoMinorLocator(y_minor))
    ax.margins(x=x_margins)
    if sci_y:
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))


def collect_csv_files(input_csv: str, input_dir: str, pattern: str) -> list[Path]:
    files: list[Path] = []
    if input_csv:
        files.append(Path(input_csv).expanduser())
    if input_dir:
        files.extend(sorted(Path(input_dir).expanduser().glob(pattern)))
    files = [path.resolve() for path in files]
    if not files:
        raise FileNotFoundError("No prediction CSV files were provided or matched.")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def read_predictions(files: list[Path]) -> pd.DataFrame:
    frames = []
    for path in files:
        df = pd.read_csv(path)
        if "rinv_pred" not in df.columns:
            raise KeyError(f"{path} does not contain required column 'rinv_pred'.")
        df["source_file"] = path.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean_numeric_columns(
    df: pd.DataFrame, columns: list[str], ranges: dict[str, tuple[float, float]] | None = None
) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=columns)

    if ranges:
        mask = np.ones(len(out), dtype=bool)
        for col, bounds in ranges.items():
            if col in out.columns and bounds is not None:
                lo, hi = bounds
                mask &= (out[col] >= lo) & (out[col] <= hi)
        out = out[mask]
    return out


def choose_truth_column(df: pd.DataFrame, requested: str) -> str | None:
    if requested:
        if requested not in df.columns:
            raise KeyError(f"Requested truth column '{requested}' was not found.")
        return requested
    for col in TRUTH_CANDIDATES:
        if col in df.columns:
            return col
    return None


def save_figure(fig, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".png"]:
        output_path = output_stem.with_suffix(suffix)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Saved {output_path}")


def truth_label(truth_col: str) -> str:
    if truth_col == "rinv_real":
        return "Nominal truth"
    if truth_col in {"rinv", "rinv_true"}:
        return "Truth"
    return truth_col


def maybe_nominal_rinv(df: pd.DataFrame, truth_col: str | None) -> float | None:
    if truth_col != "rinv_real":
        return None
    values = pd.to_numeric(df[truth_col], errors="coerce").dropna().unique()
    if len(values) == 1:
        return float(values[0])
    return None


def plot_histogram(df: pd.DataFrame, truth_col: str | None, output_stem: Path, bins) -> None:
    cols = ["rinv_pred"] + ([truth_col] if truth_col is not None else [])
    clean = clean_numeric_columns(df, cols)
    if clean.empty:
        raise ValueError("No finite prediction values are available for plotting.")

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.hist(
        clean["rinv_pred"],
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2.2,
        color="#d62728",
        linestyle="-",
        label="ML prediction",
    )
    if truth_col is not None:
        ax.hist(
            clean[truth_col],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.2,
            color="#1f77b4",
            linestyle="--",
            label=truth_label(truth_col),
        )

    nominal = maybe_nominal_rinv(clean, truth_col)
    if nominal is not None:
        ax.axvline(nominal, color="black", linestyle=":", linewidth=1.6, label="Nominal")

    ax.set_xlabel(r"$r_{\mathrm{inv}}$")
    ax.set_ylabel("Arbitrary Units")
    ax.set_xlim(bins[0], bins[-1])
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.85,
        fancybox=False,
        edgecolor="black",
        handlelength=2.0,
    )
    finalize_ax(ax)
    fig.tight_layout()
    save_figure(fig, output_stem)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, truth_col: str, output_stem: Path) -> None:
    clean = clean_numeric_columns(df, [truth_col, "rinv_pred"])
    if clean.empty:
        return
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.scatter(
        clean[truth_col],
        clean["rinv_pred"],
        s=8,
        alpha=0.35,
        color="#d62728",
        edgecolors="none",
        label="Events",
    )
    lo = min(clean[truth_col].min(), clean["rinv_pred"].min())
    hi = max(clean[truth_col].max(), clean["rinv_pred"].max())
    ax.plot([lo, hi], [lo, hi], color="black", linestyle=":", linewidth=1.5)
    ax.set_xlabel(truth_label(truth_col))
    ax.set_ylabel(r"$r_{\mathrm{inv}}^{\mathrm{ML}}$")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    finalize_ax(ax, sci_y=False)
    fig.tight_layout()
    save_figure(fig, output_stem)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot SVJ rinv prediction CSV files.")
    parser.add_argument("--input-csv", default="", help="Single prediction CSV.")
    parser.add_argument("--input-dir", default="", help="Directory of prediction CSVs.")
    parser.add_argument("--pattern", default="*with_pred.csv", help="Glob pattern for --input-dir.")
    parser.add_argument("--output-dir", default="figures", help="Directory for output plots.")
    parser.add_argument("--truth-col", default="", help="Optional truth column override.")
    parser.add_argument(
        "--wide-bins",
        action="store_true",
        help="Use rinv bins from -1 to 2 for out-of-range analytic comparisons.",
    )
    return parser.parse_args()


def main() -> None:
    set_hep_style()
    args = parse_args()
    files = collect_csv_files(args.input_csv, args.input_dir, args.pattern)
    df = read_predictions(files)
    truth_col = choose_truth_column(df, args.truth_col)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    bins = BINS_RINV_WIDE if args.wide_bins else BINS_RINV_NARROW
    plot_histogram(df, truth_col, output_dir / "rinv_prediction_hist", bins)

    if truth_col is not None:
        plot_scatter(df, truth_col, output_dir / "rinv_truth_vs_prediction")
    else:
        print("[INFO] No truth column found; only the prediction histogram was written.")


if __name__ == "__main__":
    main()
