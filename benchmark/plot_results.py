"""
Publication-Ready Plotting Script for CSE360 Computer Architecture Benchmarks.

Project:
"Parallel Computing Architecture: Multicore CPUs, GPUs, and Modern Accelerators"

Reads saved CSV files from `CSE360_Project/saved_results/results/` and exports
both 300 DPI PNG and vector SVG figures into `CSE360_Project/saved_results/figures/`:
1. `gemm_throughput_and_runtime.{png,svg}`  : GEMM GFLOP/s & mean runtime across N
2. `poly_bandwidth_and_runtime.{png,svg}`   : Polynomial effective GB/s & mean runtime
3. `reduce_bandwidth_and_runtime.{png,svg}` : Reduction effective read GB/s & mean runtime
4. `speedup_comparison.{png,svg}`           : Multi-panel speedup vs. CPU (with 1.0x line)
5. `memory_footprint_and_vram.{png,svg}`    : Multi-panel GPU peak VRAM (FP32 vs. FP16)

The script is resilient to partial runs: if any benchmark CSV is missing or empty,
it prints a clear status message and skips only the affected plot(s).
"""

import matplotlib

# Use a non-interactive backend so figure export works reliably without opening GUI windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from common import ensure_dirs, get_figures_dir, get_results_dir
except ImportError:
    from benchmark.common import ensure_dirs, get_figures_dir, get_results_dir


# Export resolution: 300 DPI is standard print/publication quality for reports and slides.
EXPORT_DPI = 300

# Hardware caption displayed subtly beneath each figure for self-contained report context.
HARDWARE_CAPTION = (
    "Hardware: AMD Ryzen 5 3500X (6 threads, 16 GB DDR4) vs. "
    "NVIDIA GTX 1650 Super (4 GB GDDR6, Turing, no Tensor Cores)"
)

# Consistent mode ordering, readable legend labels, and a colorblind-friendly palette.
MODE_ORDER = ["cpu_fp32", "gpu_fp32", "gpu_accel"]
MODE_STYLE = {
    "cpu_fp32": {
        "label": "CPU FP32 (6 threads)",
        "color": "#2B4C7E",   # Deep slate blue
        "marker": "o",
        "linestyle": "-",
    },
    "gpu_fp32": {
        "label": "GPU FP32 (CUDA)",
        "color": "#0E9F87",   # Vibrant teal/emerald
        "marker": "s",
        "linestyle": "-",
    },
    "gpu_accel": {
        "label": "GPU FP16 (CUDA Accel)",
        "color": "#E06D3B",   # Warm coral/amber
        "marker": "^",
        "linestyle": "--",
    },
}


def setup_plot_style() -> None:
    """Configure a clean, modern seaborn/matplotlib theme for all figures."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans", "sans-serif"],
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.edgecolor": "#CCCCCC",
            "grid.color": "#E2E6EA",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DCDCDC",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def format_size_label(n: int) -> str:
    """Format large integer problem sizes compactly for x-axis tick labels."""
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1_000 and n % 1_000 == 0:
        return f"{n // 1_000}K"
    return str(n)


def ordered_modes(df: pd.DataFrame) -> list[str]:
    """Return modes present in `df` in our canonical display order."""
    present = set(df["mode"].dropna().unique())
    ordered = [m for m in MODE_ORDER if m in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def get_mode_style(mode: str) -> dict:
    """Look up consistent color/marker/linestyle for a mode, with a safe fallback."""
    if mode in MODE_STYLE:
        return MODE_STYLE[mode]
    return {"label": mode, "color": "#6C757D", "marker": "D", "linestyle": ":"}


def load_benchmark_csv(benchmark_name: str) -> pd.DataFrame | None:
    """
    Safely load `{benchmark_name}_results.csv` from the results directory.
    Returns a sorted DataFrame, or None if the file is missing or empty.
    """
    csv_path = get_results_dir() / f"{benchmark_name}_results.csv"
    if not csv_path.exists():
        print(f"[INFO] Missing {csv_path.name} — skipping {benchmark_name} plot(s).")
        return None

    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        print(f"[INFO] {csv_path.name} is empty — skipping {benchmark_name} plot(s).")
        return None

    if df.empty or "n" not in df.columns or "mode" not in df.columns:
        print(f"[INFO] {csv_path.name} has no usable benchmark rows — skipping.")
        return None

    # Sort by problem size `n` and enforce canonical mode order for clean lines/legends.
    df["n"] = pd.to_numeric(df["n"], errors="coerce")
    df = df.dropna(subset=["n"]).copy()
    df["n"] = df["n"].astype(int)

    mode_rank = {m: i for i, m in enumerate(MODE_ORDER)}
    df["_mode_order"] = df["mode"].map(lambda m: mode_rank.get(m, len(MODE_ORDER)))
    df = df.sort_values(["_mode_order", "n"]).drop(columns=["_mode_order"]).reset_index(drop=True)
    return df


def ensure_effective_bandwidth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure `effective_gb_s` exists, deriving it from `vector_memory_mb` and `mean_ms`
    if a CSV omitted the precomputed column.
    """
    if "effective_gb_s" in df.columns and df["effective_gb_s"].notna().any():
        return df

    df = df.copy()
    if "vector_memory_mb" in df.columns and "mean_ms" in df.columns:
        bytes_moved = df["vector_memory_mb"] * (1024 ** 2)
        seconds = df["mean_ms"] / 1000.0
        df["effective_gb_s"] = (bytes_moved / 1e9) / seconds.replace(0, pd.NA)
    else:
        df["effective_gb_s"] = pd.NA
    return df


def should_use_log_y(series: pd.Series) -> bool:
    """Use a log y-axis when positive values span more than an order of magnitude."""
    positive = series.dropna()
    positive = positive[positive > 0]
    if len(positive) < 2:
        return False
    return (positive.max() / positive.min()) >= 10.0


def save_figure(fig: plt.Figure, filename: str) -> None:
    """
    Save figure as both a 300 DPI PNG and a scalable vector SVG with a tight
    bounding box, then close it to free memory.
    """
    png_path = get_figures_dir() / filename
    svg_path = png_path.with_suffix(".svg")

    fig.savefig(png_path, dpi=EXPORT_DPI, bbox_inches="tight", pad_inches=0.2)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"[OK] Saved {png_path}")
    print(f"[OK] Saved {svg_path}")


def plot_two_panel_metric_and_runtime(
    df: pd.DataFrame,
    metric_col: str,
    metric_title: str,
    metric_ylabel: str,
    xlabel: str,
    suptitle: str,
    filename: str,
    use_compact_xticks: bool = False,
) -> None:
    """
    Generic two-panel layout used for GEMM, Polynomial, and Reduction figures:
    - Left panel : Primary performance metric (GFLOP/s or Effective GB/s) vs. size N
    - Right panel: Mean execution time (ms, log y-scale when appropriate) vs. size N
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    sizes = sorted(df["n"].unique())
    x_positions = list(range(len(sizes)))
    size_to_x = {s: i for i, s in enumerate(sizes)}
    x_labels = [format_size_label(s) if use_compact_xticks else str(s) for s in sizes]

    modes = ordered_modes(df)

    # Left panel: Throughput or Effective Bandwidth
    ax_left = axes[0]
    for mode in modes:
        sub = df[df["mode"] == mode]
        style = get_mode_style(mode)
        xs = [size_to_x[n] for n in sub["n"]]
        ax_left.plot(
            xs,
            sub[metric_col],
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.2,
            markersize=7,
        )

    ax_left.set_title(metric_title, pad=10)
    ax_left.set_xlabel(xlabel)
    ax_left.set_ylabel(metric_ylabel)
    ax_left.set_xticks(x_positions)
    ax_left.set_xticklabels(x_labels)
    ax_left.set_ylim(bottom=0)
    sns.despine(ax=ax_left)

    # Right panel: Mean Runtime (ms)
    ax_right = axes[1]
    for mode in modes:
        sub = df[df["mode"] == mode]
        style = get_mode_style(mode)
        xs = [size_to_x[n] for n in sub["n"]]
        ax_right.plot(
            xs,
            sub["mean_ms"],
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.2,
            markersize=7,
        )

    ax_right.set_title("Mean Execution Time (Lower is Better)", pad=10)
    ax_right.set_xlabel(xlabel)
    ax_right.set_ylabel("Mean Runtime (ms)")
    ax_right.set_xticks(x_positions)
    ax_right.set_xticklabels(x_labels)
    if should_use_log_y(df["mean_ms"]):
        ax_right.set_yscale("log")
        ax_right.set_ylabel("Mean Runtime (ms, log scale)")
    sns.despine(ax=ax_right)

    # Single shared legend centered above both panels for clean presentation layout.
    handles, labels = ax_left.get_legend_handles_labels()
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=len(modes),
        frameon=True,
    )
    fig.text(
        0.5,
        -0.02,
        HARDWARE_CAPTION,
        ha="center",
        fontsize=9,
        color="#555555",
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.89])
    save_figure(fig, filename)


def plot_speedup_comparison(datasets: dict[str, pd.DataFrame]) -> None:
    """
    Create a side-by-side comparison of GPU speedup vs. 6-thread CPU across all
    available benchmarks, with a dashed 1.0x reference line highlighting where
    small-input launch overhead transitions into large-input GPU acceleration.
    """
    benchmark_specs = [
        ("gemm", "GEMM (C = A @ B)", "Matrix Size N (N x N)", False),
        ("poly", "Polynomial (a*x^2 + b*x + c)", "Vector Length N", True),
        ("reduce", "Vector Reduction (x.sum())", "Vector Length N", True),
    ]
    available = [
        (key, title, xlabel, compact)
        for key, title, xlabel, compact in benchmark_specs
        if key in datasets and "speedup_vs_cpu" in datasets[key].columns
    ]

    if not available:
        print("[INFO] No datasets with `speedup_vs_cpu` found — skipping speedup comparison.")
        return

    n_panels = len(available)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.8), squeeze=False)
    axes_flat = axes[0]

    legend_handles: dict[str, object] = {}

    for ax, (key, title, xlabel, compact) in zip(axes_flat, available):
        df = datasets[key].dropna(subset=["speedup_vs_cpu"])
        sizes = sorted(df["n"].unique())
        x_positions = list(range(len(sizes)))
        size_to_x = {s: i for i, s in enumerate(sizes)}
        x_labels = [format_size_label(s) if compact else str(s) for s in sizes]

        # Plot GPU modes primarily; fall back to all modes if only CPU data exists.
        modes = [m for m in ordered_modes(df) if m != "cpu_fp32"]
        if not modes:
            modes = ordered_modes(df)

        for mode in modes:
            sub = df[df["mode"] == mode]
            style = get_mode_style(mode)
            xs = [size_to_x[n] for n in sub["n"]]
            (line,) = ax.plot(
                xs,
                sub["speedup_vs_cpu"],
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.2,
                markersize=7,
            )
            legend_handles[style["label"]] = line

        # Dashed 1.0x line clearly marks break-even vs. 6-thread CPU baseline.
        baseline = ax.axhline(
            1.0,
            color="#495057",
            linestyle=":",
            linewidth=1.5,
            label="1.0x CPU FP32 Baseline",
        )
        legend_handles["1.0x CPU FP32 Baseline"] = baseline

        ax.set_title(title, pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Speedup vs. CPU (x)")
        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels)

        if should_use_log_y(df[df["mode"].isin(modes)]["speedup_vs_cpu"]):
            ax.set_yscale("log")
            ax.set_ylabel("Speedup vs. CPU (x, log scale)")
        else:
            ax.set_ylim(bottom=0)

        sns.despine(ax=ax)

    fig.suptitle(
        "GPU Speedup vs. 6-Thread CPU Across Workload Classes",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.legend(
        list(legend_handles.values()),
        list(legend_handles.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=len(legend_handles),
        frameon=True,
    )
    fig.text(
        0.5,
        -0.02,
        HARDWARE_CAPTION,
        ha="center",
        fontsize=9,
        color="#555555",
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.88])
    save_figure(fig, "speedup_comparison.png")


def plot_memory_footprint_and_vram(datasets: dict[str, pd.DataFrame]) -> None:
    """
    Create a 3-panel side-by-side figure comparing GPU peak VRAM usage (`peak_vram_mb`)
    between `gpu_fp32` (32-bit floats) and `gpu_accel` (16-bit floats) across GEMM,
    Polynomial, and Vector Reduction.

    Why this matters on a 4 GB GTX 1650 Super:
    - VRAM is a hard capacity ceiling (4 GB total, shared with OS/display buffers).
    - Switching from FP32 to FP16 cuts tensor storage roughly in half (~50% VRAM savings),
      which lets larger problem sizes fit in GPU memory without triggering Out-Of-Memory
      errors and directly reduces memory bandwidth pressure.
    """
    benchmark_specs = [
        ("gemm", "GEMM Peak VRAM", "Matrix Size N (N x N)", False),
        ("poly", "Polynomial Peak VRAM", "Vector Length N", True),
        ("reduce", "Vector Reduction Peak VRAM", "Vector Length N", True),
    ]
    gpu_modes = ["gpu_fp32", "gpu_accel"]

    available = []
    for key, title, xlabel, compact in benchmark_specs:
        if key not in datasets:
            print(f"[INFO] {key} dataset unavailable — omitting from memory_footprint_and_vram.png.")
            continue
        df = datasets[key]
        if "peak_vram_mb" not in df.columns:
            print(f"[INFO] {key} has no `peak_vram_mb` column — omitting from memory figure.")
            continue
        gpu_df = df[df["mode"].isin(gpu_modes) & (df["peak_vram_mb"] > 0)].copy()
        if gpu_df.empty:
            print(f"[INFO] {key} has no GPU VRAM rows (> 0 MB) — omitting from memory figure.")
            continue
        available.append((key, title, xlabel, compact, gpu_df))

    if not available:
        print("[INFO] No GPU VRAM data found across benchmarks — skipping memory_footprint_and_vram.png.")
        return

    n_panels = len(available)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.8), squeeze=False)
    axes_flat = axes[0]

    legend_handles: dict[str, object] = {}

    for ax, (_key, title, xlabel, compact, gpu_df) in zip(axes_flat, available):
        sizes = sorted(gpu_df["n"].unique())
        x_positions = list(range(len(sizes)))
        size_to_x = {s: i for i, s in enumerate(sizes)}
        x_labels = [format_size_label(s) if compact else str(s) for s in sizes]

        for mode in ordered_modes(gpu_df):
            sub = gpu_df[gpu_df["mode"] == mode]
            style = get_mode_style(mode)
            xs = [size_to_x[n] for n in sub["n"]]
            (line,) = ax.plot(
                xs,
                sub["peak_vram_mb"],
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.2,
                markersize=7,
            )
            legend_handles[style["label"]] = line

        ax.set_title(title, pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Peak VRAM (MB)")
        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(bottom=0)
        sns.despine(ax=ax)

    fig.suptitle(
        "GPU Peak VRAM Usage: FP32 vs. FP16 (~50% Memory Savings on 4 GB Card)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.legend(
        list(legend_handles.values()),
        list(legend_handles.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=len(legend_handles),
        frameon=True,
    )
    fig.text(
        0.5,
        -0.02,
        HARDWARE_CAPTION,
        ha="center",
        fontsize=9,
        color="#555555",
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.88])
    save_figure(fig, "memory_footprint_and_vram.png")


def main() -> None:
    ensure_dirs()
    setup_plot_style()

    print("=== Generating CSE360 Benchmark Figures (300 DPI PNG + SVG) ===")
    print(f"Results dir: {get_results_dir()}")
    print(f"Figures dir: {get_figures_dir()}\n")

    datasets: dict[str, pd.DataFrame] = {}

    # 1. GEMM: Compute-bound throughput (GFLOP/s) and runtime
    gemm_df = load_benchmark_csv("gemm")
    if gemm_df is not None:
        datasets["gemm"] = gemm_df
        plot_two_panel_metric_and_runtime(
            df=gemm_df,
            metric_col="gflops",
            metric_title="GEMM Compute Throughput (Higher is Better)",
            metric_ylabel="Throughput (GFLOP/s)",
            xlabel="Matrix Size N (N x N)",
            suptitle="Dense Matrix Multiplication (GEMM): Compute Throughput & Runtime",
            filename="gemm_throughput_and_runtime.png",
            use_compact_xticks=False,
        )

    # 2. Element-wise Polynomial: Memory-bandwidth-bound effective GB/s and runtime
    poly_df = load_benchmark_csv("poly")
    if poly_df is not None:
        poly_df = ensure_effective_bandwidth(poly_df)
        datasets["poly"] = poly_df
        plot_two_panel_metric_and_runtime(
            df=poly_df,
            metric_col="effective_gb_s",
            metric_title="Effective Memory Bandwidth (Higher is Better)",
            metric_ylabel="Effective Bandwidth (GB/s)",
            xlabel="Vector Length N",
            suptitle="Element-wise Polynomial (y = ax² + bx + c): Bandwidth & Runtime",
            filename="poly_bandwidth_and_runtime.png",
            use_compact_xticks=True,
        )

    # 3. Vector Reduction: Read bandwidth + tree-reduction sync overhead and runtime
    reduce_df = load_benchmark_csv("reduce")
    if reduce_df is not None:
        reduce_df = ensure_effective_bandwidth(reduce_df)
        datasets["reduce"] = reduce_df
        plot_two_panel_metric_and_runtime(
            df=reduce_df,
            metric_col="effective_gb_s",
            metric_title="Effective Read Bandwidth (Higher is Better)",
            metric_ylabel="Effective Read Bandwidth (GB/s)",
            xlabel="Vector Length N",
            suptitle="Vector Reduction (x.sum()): Read Bandwidth & Runtime",
            filename="reduce_bandwidth_and_runtime.png",
            use_compact_xticks=True,
        )

    # 4. Cross-workload Speedup Comparison
    plot_speedup_comparison(datasets)

    # 5. GPU Peak VRAM Comparison (FP32 vs. FP16 across all three workloads)
    plot_memory_footprint_and_vram(datasets)

    print("\nDone.")


if __name__ == "__main__":
    main()
