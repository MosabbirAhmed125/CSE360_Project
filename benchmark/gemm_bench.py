"""
GEMM (General Matrix Multiplication) Benchmark: C = A @ B for N x N matrices.

Part of the CSE360 Computer Architecture project:
"Parallel Computing Architecture: Multicore CPUs, GPUs, and Modern Accelerators"

What this benchmark measures:
- Dense matrix multiplication is the canonical *compute-bound* parallel workload
  at large matrix sizes: arithmetic work grows as O(N^3) while memory traffic
  grows as O(N^2), giving a high arithmetic intensity (FLOPs per byte).
- At small N (e.g., 128, 256), GPU kernel launch latency and synchronization
  overhead can outweigh the actual math, so a fast multicore CPU can match or
  even beat the GPU.
- At large N (e.g., 1024–4096), thousands of GPU CUDA cores stay saturated and
  throughput scales dramatically compared to a 6-core CPU.

Modes evaluated:
1. cpu_fp32  : 6-thread CPU (AMD Ryzen 5 3500X) using float32.
2. gpu_fp32  : CUDA GPU (NVIDIA GTX 1650 Super) using float32.
3. gpu_accel : CUDA GPU using float16 (half precision).
               Note: The GTX 1650 Super uses Turing (TU116) *without* Tensor Cores,
               so FP16 executes on standard CUDA cores rather than dedicated matrix
               units. Even without Tensor Cores, FP16 cuts matrix memory footprint
               and bandwidth in half and uses Turing's dedicated FP16 pipelines,
               giving a useful contrast against RTX Tensor Core accelerators.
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


# Square matrix dimensions spanning latency-dominated (small N) to
# compute-dominated (large N) regimes, sized safely for 4 GB VRAM.
MATRIX_SIZES = [128, 256, 512, 1024, 2048, 4096]

CPU_THREADS = 6
WARMUP_RUNS = 3
TIMED_RUNS = 10

# Leave headroom on a 4 GB card for CUDA context, cuBLAS workspace, and display usage.
VRAM_SAFETY_FRACTION = 0.80


def estimate_gemm_memory_mb(n: int, dtype: torch.dtype) -> float:
    """
    Estimate memory required for three N x N matrices (A, B, and output C) in MB.
    """
    bytes_per_element = torch.tensor([], dtype=dtype).element_size()
    total_bytes = 3 * n * n * bytes_per_element
    return total_bytes / (1024 ** 2)


def compute_gemm_flops(n: int) -> int:
    """
    Theoretical FLOPs for dense N x N matrix multiplication (C = A @ B).

    Each of the N^2 output elements is a dot product of length N:
    N multiplications + N additions = 2 * N floating-point ops per element,
    so total work = 2 * N^3 FLOPs.
    """
    return 2 * (n ** 3)


def run_single_mode(
    n: int,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> dict | None:
    """
    Allocate A and B on `device`, time `torch.matmul(A, B)`, and return a result
    record dictionary. Returns None if skipped safely (e.g., VRAM limit or OOM).
    """
    matrix_mem_mb = estimate_gemm_memory_mb(n, dtype)

    # Pre-check against GPU VRAM budget so we skip gracefully on 4 GB cards.
    if device.type == "cuda":
        total_vram_mb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
        if matrix_mem_mb > total_vram_mb * VRAM_SAFETY_FRACTION:
            print(
                f"  [SKIP] {mode} N={n}: estimated {matrix_mem_mb:.1f} MB exceeds "
                f"safe VRAM budget ({total_vram_mb * VRAM_SAFETY_FRACTION:.1f} MB)."
            )
            return None

    a = None
    b = None
    try:
        # Use fixed generator seed per size for reproducible input distributions.
        torch.manual_seed(42)
        a = torch.randn((n, n), device=device, dtype=dtype)
        b = torch.randn((n, n), device=device, dtype=dtype)

        # Disable autograd since we are benchmarking raw forward GEMM compute.
        with torch.no_grad():
            stats = measure_execution(
                lambda: torch.matmul(a, b),
                device=device,
                warmup=warmup,
                runs=runs,
            )

    except torch.cuda.OutOfMemoryError:
        print(f"  [WARN] {mode} N={n}: CUDA OutOfMemoryError — skipping this size.")
        return None
    except RuntimeError as exc:
        # Clean fallback if FP16 matmul is unsupported on a particular driver/GPU.
        print(f"  [WARN] {mode} N={n}: RuntimeError ({exc}) — skipping this mode/size.")
        return None
    finally:
        # Release tensors and cached CUDA blocks before the next run so VRAM stays clean.
        del a, b
        if device.type == "cuda":
            torch.cuda.empty_cache()

    flops = compute_gemm_flops(n)
    mean_sec = stats["mean_ms"] / 1000.0
    gflops = (flops / 1e9) / mean_sec if mean_sec > 0 else 0.0

    record = {
        "benchmark": "gemm",
        "mode": mode,
        "device": device.type,
        "dtype": str(dtype).replace("torch.", ""),
        "n": n,
        "flops": flops,
        "matrix_memory_mb": round(matrix_mem_mb, 3),
        "gflops": round(gflops, 3),
        "speedup_vs_cpu": None,  # Filled in once cpu_fp32 baseline for this N is known
    }
    record.update(stats)
    return record


def print_table_header() -> None:
    """Print a compact summary table header."""
    print(
        f"{'N':>6} | {'Mode':<10} | {'Dtype':<7} | {'Mean (ms)':>10} | "
        f"{'GFLOP/s':>9} | {'Speedup':>8} | {'VRAM (MB)':>9}"
    )
    print("-" * 76)


def print_table_row(record: dict) -> None:
    """Print one completed benchmark row."""
    speedup = record["speedup_vs_cpu"]
    speedup_str = f"{speedup:.2f}x" if speedup is not None else "N/A"
    print(
        f"{record['n']:>6} | {record['mode']:<10} | {record['dtype']:<7} | "
        f"{record['mean_ms']:>10.3f} | {record['gflops']:>9.2f} | "
        f"{speedup_str:>8} | {record['peak_vram_mb']:>9.2f}"
    )


def main() -> None:
    ensure_dirs()
    active_threads = configure_cpu_threads(CPU_THREADS)
    sys_info = get_system_info()
    cuda_available = sys_info["cuda_available"]

    print("=== GEMM Benchmark (C = A @ B, N x N) ===")
    print(f"CPU : {sys_info['cpu_name']} ({active_threads} threads active)")
    if cuda_available:
        print(f"GPU : {sys_info['gpu_name']} ({sys_info['gpu_vram_gb']} GB VRAM)")
        if sys_info.get("gpu_notes"):
            print(f"Note: {sys_info['gpu_notes']}")
    else:
        print("GPU : CUDA not available — running CPU mode only.")
    print(f"Sizes: {MATRIX_SIZES} | Warmup: {WARMUP_RUNS} | Timed runs: {TIMED_RUNS}\n")

    # Define execution modes consistently across all project benchmarks.
    modes = [("cpu_fp32", torch.device("cpu"), torch.float32)]
    if cuda_available:
        modes.append(("gpu_fp32", torch.device("cuda"), torch.float32))
        modes.append(("gpu_accel", torch.device("cuda"), torch.float16))

    records: list[dict] = []
    print_table_header()

    for n in MATRIX_SIZES:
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

        print("-" * 76)

    extra_meta = {
        "matrix_sizes": MATRIX_SIZES,
        "cpu_threads": active_threads,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": TIMED_RUNS,
        "gpu_accel_description": (
            "CUDA FP16 (torch.float16) matmul; on GTX 1650 Super (Turing TU116), "
            "runs on CUDA cores without Tensor Cores."
        ),
    }
    csv_path, json_path = save_benchmark_results(
        "gemm",
        records,
        system_info=sys_info,
        extra_meta=extra_meta,
    )
    print(f"\nSaved CSV : {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
