"""
Vector Reduction Benchmark: S = sum_{i=0}^{N-1} x_i (`x.sum()`) for 1D vectors of length N.

Part of the CSE360 Computer Architecture project:
"Parallel Computing Architecture: Multicore CPUs, GPUs, and Modern Accelerators"

What this benchmark measures (and how it contrasts with GEMM and Polynomial):
- Reduction collapses N input elements into a single scalar sum (the core step of
  computing a sample mean or norm). It performs only ~N additions (O(1) FLOPs per
  element) while streaming the entire vector `x` from memory, making it
  *memory-bandwidth-bound* at large N.
- Unlike purely independent element-wise ops (poly_bench.py), parallel reduction
  requires *tree-reduction and synchronization/coordination* across CPU threads or
  GPU warps and thread blocks to combine partial sums into one final scalar.
- At small N, kernel launch and reduction-tree synchronization overhead dominate;
  at large N, memory read bandwidth (CPU DDR4 vs. GPU GDDR6) dominates.
- Precision trade-off: `float16` (`gpu_accel`) halves memory read traffic on the
  GTX 1650 Super (Turing TU116, no Tensor Cores), but summing millions of FP16
  values can accumulate rounding error/drift compared to FP32—a classic speed vs.
  numerical precision trade-off in computer architecture.

Modes evaluated:
1. cpu_fp32  : 6-thread CPU (AMD Ryzen 5 3500X) using float32.
2. gpu_fp32  : CUDA GPU (NVIDIA GTX 1650 Super) using float32.
3. gpu_accel : CUDA GPU using float16 (half precision).
"""

import torch

try:
    from common import (
        configure_cpu_threads,
        ensure_dirs,
        get_system_info,
        measure_execution,
        save_benchmark_results,
    )
except ImportError:
    from benchmark.common import (
        configure_cpu_threads,
        ensure_dirs,
        get_system_info,
        measure_execution,
        save_benchmark_results,
    )


# 1D vector lengths spanning latency/sync-dominated (small N) to
# memory-bandwidth-dominated (large N) regimes, sized safely for 4 GB VRAM.
VECTOR_SIZES = [10_000, 100_000, 1_000_000, 10_000_000, 50_000_000]

CPU_THREADS = 6
WARMUP_RUNS = 3
TIMED_RUNS = 10

# Leave headroom on a 4 GB card for CUDA context, partial-sum buffers, and display usage.
VRAM_SAFETY_FRACTION = 0.80


def estimate_input_bytes(n: int, dtype: torch.dtype) -> int:
    """
    Estimate bytes read for the 1D input vector `x` (output is a single scalar).
    """
    bytes_per_element = torch.tensor([], dtype=dtype).element_size()
    return n * bytes_per_element


def compute_reduce_flops(n: int) -> int:
    """
    Theoretical FLOPs for summing N elements: N - 1 additions.
    """
    return max(n - 1, 0)


def run_single_mode(
    n: int,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> dict | None:
    """
    Allocate 1D vector `x` on `device`, time `x.sum()`, and return a result
    record dictionary. Returns None if skipped safely (e.g., VRAM limit or OOM).
    """
    approx_bytes_read = estimate_input_bytes(n, dtype)
    vector_mem_mb = approx_bytes_read / (1024 ** 2)

    if device.type == "cuda":
        total_vram_mb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
        if vector_mem_mb > total_vram_mb * VRAM_SAFETY_FRACTION:
            print(
                f"  [SKIP] {mode} N={n}: estimated {vector_mem_mb:.1f} MB exceeds "
                f"safe VRAM budget ({total_vram_mb * VRAM_SAFETY_FRACTION:.1f} MB)."
            )
            return None

    x = None
    try:
        torch.manual_seed(42)
        x = torch.randn((n,), device=device, dtype=dtype)

        with torch.no_grad():
            # Note: `x.sum()` on float16 may accumulate rounding drift on very large N
            # compared to float32, trading numerical precision for 2x lower memory traffic.
            stats = measure_execution(
                lambda: x.sum(),
                device=device,
                warmup=warmup,
                runs=runs,
            )

    except torch.cuda.OutOfMemoryError:
        print(f"  [WARN] {mode} N={n}: CUDA OutOfMemoryError — skipping this size.")
        return None
    except RuntimeError as exc:
        print(f"  [WARN] {mode} N={n}: RuntimeError ({exc}) — skipping this mode/size.")
        return None
    finally:
        del x
        if device.type == "cuda":
            torch.cuda.empty_cache()

    flops = compute_reduce_flops(n)
    mean_sec = stats["mean_ms"] / 1000.0
    gflops = (flops / 1e9) / mean_sec if mean_sec > 0 else 0.0

    # Effective read bandwidth (GB/s): streaming `x` from memory is the dominant cost
    # at large N, while tree-reduction synchronization limits scaling at small N.
    effective_gb_s = (approx_bytes_read / 1e9) / mean_sec if mean_sec > 0 else 0.0

    record = {
        "benchmark": "reduce",
        "mode": mode,
        "device": device.type,
        "dtype": str(dtype).replace("torch.", ""),
        "n": n,
        "flops": flops,
        "vector_memory_mb": round(vector_mem_mb, 3),
        "gflops": round(gflops, 3),
        "effective_gb_s": round(effective_gb_s, 3),
        "speedup_vs_cpu": None,  # Filled in once cpu_fp32 baseline for this N is known
    }
    record.update(stats)
    return record


def print_table_header() -> None:
    """Print a compact summary table header."""
    print(
        f"{'N':>10} | {'Mode':<10} | {'Dtype':<7} | {'Mean (ms)':>10} | "
        f"{'GFLOP/s':>8} | {'Eff GB/s':>9} | {'Speedup':>8} | {'VRAM (MB)':>9}"
    )
    print("-" * 92)


def print_table_row(record: dict) -> None:
    """Print one completed benchmark row."""
    speedup = record["speedup_vs_cpu"]
    speedup_str = f"{speedup:.2f}x" if speedup is not None else "N/A"
    print(
        f"{record['n']:>10} | {record['mode']:<10} | {record['dtype']:<7} | "
        f"{record['mean_ms']:>10.3f} | {record['gflops']:>8.2f} | "
        f"{record['effective_gb_s']:>9.2f} | {speedup_str:>8} | {record['peak_vram_mb']:>9.2f}"
    )


def main() -> None:
    ensure_dirs()
    active_threads = configure_cpu_threads(CPU_THREADS)
    sys_info = get_system_info()
    cuda_available = sys_info["cuda_available"]

    print("=== Vector Reduction Benchmark (S = x.sum(), 1D length N) ===")
    print(f"CPU : {sys_info['cpu_name']} ({active_threads} threads active)")
    if cuda_available:
        print(f"GPU : {sys_info['gpu_name']} ({sys_info['gpu_vram_gb']} GB VRAM)")
        if sys_info.get("gpu_notes"):
            print(f"Note: {sys_info['gpu_notes']}")
    else:
        print("GPU : CUDA not available — running CPU mode only.")
    print(f"Sizes: {VECTOR_SIZES} | Warmup: {WARMUP_RUNS} | Timed runs: {TIMED_RUNS}\n")

    # Keep execution modes consistent with gemm_bench.py and poly_bench.py.
    modes = [("cpu_fp32", torch.device("cpu"), torch.float32)]
    if cuda_available:
        modes.append(("gpu_fp32", torch.device("cuda"), torch.float32))
        modes.append(("gpu_accel", torch.device("cuda"), torch.float16))

    records: list[dict] = []
    print_table_header()

    for n in VECTOR_SIZES:
        cpu_mean_ms = None

        for mode_name, device, dtype in modes:
            rec = run_single_mode(n=n, mode=mode_name, device=device, dtype=dtype)
            if rec is None:
                continue

            if mode_name == "cpu_fp32":
                cpu_mean_ms = rec["mean_ms"]
                rec["speedup_vs_cpu"] = 1.0
            elif cpu_mean_ms is not None and rec["mean_ms"] > 0:
                rec["speedup_vs_cpu"] = round(cpu_mean_ms / rec["mean_ms"], 3)

            records.append(rec)
            print_table_row(rec)

        print("-" * 92)

    extra_meta = {
        "operation": "x.sum() (scalar reduction)",
        "vector_sizes": VECTOR_SIZES,
        "cpu_threads": active_threads,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": TIMED_RUNS,
        "gpu_accel_description": (
            "CUDA FP16 (torch.float16) reduction; halves memory read traffic on "
            "GTX 1650 Super (Turing TU116, no Tensor Cores), with potential FP16 "
            "rounding drift on large N compared to FP32."
        ),
    }
    csv_path, json_path = save_benchmark_results(
        "reduce",
        records,
        system_info=sys_info,
        extra_meta=extra_meta,
    )
    print(f"\nSaved CSV : {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
