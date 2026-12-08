"""
Shared benchmark utilities for the CSE360 Computer Architecture project:
"Parallel Computing Architecture: Multicore CPUs, GPUs, and Modern Accelerators"

Target hardware context:
- CPU: AMD Ryzen 5 3500X (6 physical cores / 6 threads)
- GPU: NVIDIA GeForce GTX 1650 Super (4 GB GDDR6 VRAM, Turing TU116 architecture)
       Note: Unlike RTX 20-series Turing cards, the GTX 1650 Super has NO Tensor Cores,
       so FP16 workloads execute on standard CUDA cores rather than dedicated matrix units.
- RAM: 16 GB DDR4

This module provides simple, reusable helpers for:
- Managing output directories under `CSE360_Project/saved_results/`
- Collecting hardware and software metadata
- Configuring PyTorch CPU threading
- Synchronizing CPU/GPU execution and measuring runtime + peak VRAM accurately
- Saving tidy CSV files (for pandas/seaborn) and full JSON files (with raw timings & metadata)
"""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import time

import psutil
import torch


# Resolve all paths relative to the project root (`CSE360_Project/`) so scripts
# produce consistent output locations regardless of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED_RESULTS_DIR = PROJECT_ROOT / "saved_results"
RESULTS_DIR = SAVED_RESULTS_DIR / "results"
FIGURES_DIR = SAVED_RESULTS_DIR / "figures"


def get_results_dir() -> Path:
    """Return the CSV/JSON results directory, creating it if needed."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def get_figures_dir() -> Path:
    """Return the figures/plots directory, creating it if needed."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


def ensure_dirs() -> tuple[Path, Path]:
    """Create both output directories (`results` and `figures`) if missing."""
    return get_results_dir(), get_figures_dir()


def _get_cpu_name() -> str:
    """Best-effort lookup of a human-readable CPU model string."""
    # On Windows, platform.processor() often returns an architecture identifier
    # rather than the marketing name; the registry holds the friendly CPU name.
    if platform.system() == "Windows":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if name:
                    return str(name).strip()
        except OSError:
            pass

    return platform.processor() or platform.uname().processor or "Unknown CPU"


def get_system_info() -> dict:
    """
    Collect lightweight hardware and software metadata for benchmark reproducibility.

    Includes CPU core counts, total RAM, Python/PyTorch versions, and CUDA GPU
    properties when available.
    """
    vm = psutil.virtual_memory()
    cuda_available = torch.cuda.is_available()

    info = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cpu_name": _get_cpu_name(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True) or os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "cuda_available": cuda_available,
        "gpu_name": None,
        "gpu_vram_gb": 0.0,
        "gpu_compute_capability": None,
        "gpu_notes": None,
    }

    if cuda_available:
        device_idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_idx)
        gpu_name = torch.cuda.get_device_name(device_idx)

        info["gpu_name"] = gpu_name
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"

        # Document the Turing GTX 16-series quirk directly in the saved metadata
        # so anyone reading the JSON later remembers why FP16 lacks Tensor Core speedup.
        if "1650" in gpu_name or "1660" in gpu_name:
            info["gpu_notes"] = (
                "Turing architecture (GTX 16-series) without Tensor Cores; "
                "FP16 executes on standard CUDA cores."
            )

    return info


def configure_cpu_threads(num_threads: int = 6) -> int:
    """
    Configure the number of CPU threads used by PyTorch (and OpenMP/MKL).

    Defaults to 6 threads to match the 6 physical cores on the Ryzen 5 3500X.
    The requested count is clamped safely to [1, available_logical_cores].
    Returns the active PyTorch thread count.
    """
    available_cores = os.cpu_count() or 1
    clamped = max(1, min(int(num_threads), available_cores))

    # Set OpenMP/MKL thread environment variables only if the user hasn't
    # already overridden them in the shell before launching Python.
    os.environ.setdefault("OMP_NUM_THREADS", str(clamped))
    os.environ.setdefault("MKL_NUM_THREADS", str(clamped))

    torch.set_num_threads(clamped)
    return torch.get_num_threads()


def sync_device(device: torch.device | str) -> None:
    """
    Block the host CPU until all queued operations on `device` have finished.

    Why this matters:
    PyTorch launches CUDA kernels asynchronously—Python returns immediately
    after *queuing* work on the GPU, not after the GPU finishes computing it.
    Calling `torch.cuda.synchronize()` before starting and stopping our timer
    ensures we measure actual GPU execution time instead of kernel launch overhead.
    On CPU, execution is already synchronous, so this is a no-op.
    """
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def measure_execution(
    fn,
    device: torch.device | str,
    warmup: int = 3,
    runs: int = 10,
) -> dict:
    """
    Benchmark a zero-argument callable `fn` on CPU or CUDA.

    Steps:
    1. Warmup runs: Trigger lazy CUDA context creation, cuBLAS/kernel JIT
       compilation, and PyTorch's caching memory allocator so one-time startup
       costs do not skew the timed runs.
    2. Reset peak VRAM tracking: On a 4 GB card like the GTX 1650 Super,
       tracking `peak_vram_mb` tells us how close a workload gets to OOM and
       helps explain memory-pressure behavior across matrix/vector sizes.
    3. Timed runs: Synchronize before and after each call to `fn()` using
       `time.perf_counter()` for high-resolution wall-clock timing in ms.

    Returns a dictionary containing summary stats (`mean_ms`, `median_ms`,
    `min_ms`, `max_ms`, `std_ms`), `runs`, `raw_ms`, and `peak_vram_mb`.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()

    # 1. Warmup phase (results discarded)
    for _ in range(warmup):
        fn()
        sync_device(dev)

    # 2. Reset CUDA peak memory stats right before the timed measurement window
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    # 3. Timed measurement loop
    raw_ms: list[float] = []
    for _ in range(runs):
        sync_device(dev)
        start = time.perf_counter()
        fn()
        sync_device(dev)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        raw_ms.append(round(elapsed_ms, 6))

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 3)
        if is_cuda
        else 0.0
    )

    return {
        "mean_ms": round(statistics.mean(raw_ms), 6),
        "median_ms": round(statistics.median(raw_ms), 6),
        "min_ms": round(min(raw_ms), 6),
        "max_ms": round(max(raw_ms), 6),
        "std_ms": round(statistics.stdev(raw_ms), 6) if len(raw_ms) > 1 else 0.0,
        "runs": len(raw_ms),
        "peak_vram_mb": peak_vram_mb,
        "raw_ms": raw_ms,
    }


def save_benchmark_results(
    benchmark_name: str,
    records: list[dict],
    system_info: dict | None = None,
    extra_meta: dict | None = None,
) -> tuple[Path, Path]:
    """
    Save benchmark results to both CSV and JSON under `saved_results/results/`.

    - `{benchmark_name}_results.csv`: Flat, tidy table for pandas/seaborn plots.
      The `raw_ms` list is omitted from CSV (replaced by summary stats + `runs`
      count) so every cell stays scalar.
    - `{benchmark_name}_results.json`: Full structured record including
      `system_info`, `extra_meta`, timestamp, and per-run `raw_ms` arrays.

    Returns `(csv_path, json_path)`.
    """
    results_dir = get_results_dir()
    csv_path = results_dir / f"{benchmark_name}_results.csv"
    json_path = results_dir / f"{benchmark_name}_results.json"

    if system_info is None:
        system_info = get_system_info()

    # Write full structured JSON (keeps raw_ms and all metadata intact)
    json_payload = {
        "benchmark": benchmark_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "system_info": system_info,
        "extra_meta": extra_meta or {},
        "records": records,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    # Prepare tidy rows for CSV (drop list-valued raw_ms, ensure `runs` count exists)
    csv_rows: list[dict] = []
    fieldnames: list[str] = []
    seen_fields: set[str] = set()

    for record in records:
        row = {k: v for k, v in record.items() if k != "raw_ms"}
        if "runs" not in row and isinstance(record.get("raw_ms"), list):
            row["runs"] = len(record["raw_ms"])

        for key in row:
            if key not in seen_fields:
                seen_fields.add(key)
                fieldnames.append(key)
        csv_rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        if fieldnames:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    return csv_path, json_path
