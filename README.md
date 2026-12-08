# Parallel Computing Architecture: Multicore CPUs, GPUs, and Modern Accelerators

**CSE360 Computer Architecture Project** — Empirical benchmarking of parallel execution across a multicore CPU and a consumer CUDA GPU using three canonical workload classes: dense matrix multiplication (compute-bound), element-wise polynomial evaluation (memory-bandwidth-bound), and vector reduction (bandwidth- and synchronization-bound).

---

## 1. Project Overview & Mathematical Workloads

Each benchmark scales problem size $N$ from small, latency-dominated inputs to large, throughput-dominated inputs to expose architectural trade-offs between CPU and GPU execution:

| Benchmark | Script | Mathematical Operation | Theoretical Work | Architectural Regime |
| :--- | :--- | :--- | :--- | :--- |
| **GEMM** | `benchmark/gemm_bench.py` | $C = A \cdot B$ ($N \times N$ matrices) | $2N^3$ FLOPs | **Compute-bound** at large $N$ ($O(N^3)$ math on $O(N^2)$ data) |
| **Element-wise Polynomial** | `benchmark/poly_bench.py` | $y = a x^2 + b x + c$ (1D vector, length $N$) | $4N$ FLOPs | **Memory-bandwidth-bound** ($O(1)$ math per element streamed) |
| **Vector Reduction** | `benchmark/reduce_bench.py` | $S = \sum_{i=0}^{N-1} x_i$ (`x.sum()`, length $N$) | $N - 1$ FLOPs | **Bandwidth- & synchronization-bound** (streaming read + tree reduction) |

---

## 2. Test Hardware & Execution Modes

### Hardware Environment
- **CPU:** AMD Ryzen 5 3500X (6 physical cores / 6 threads)
- **System RAM:** 16 GB DDR4
- **GPU:** NVIDIA GeForce GTX 1650 Super (4 GB GDDR6 VRAM, Turing TU116 architecture, **no Tensor Cores**)
- **Software Stack:** Python 3, PyTorch (CUDA), `psutil`, `pandas`, `matplotlib`, `seaborn`

### Execution Modes
All three benchmarks evaluate the same three modes consistently:
1. **`cpu_fp32`**: 6-thread CPU (`torch.float32`, configured via `configure_cpu_threads(6)`).
2. **`gpu_fp32`**: CUDA GPU (`torch.float32`).
3. **`gpu_accel`**: CUDA GPU (`torch.float16`). Because the GTX 1650 Super is a Turing TU116 card **without Tensor Cores**, FP16 executes on standard CUDA cores rather than dedicated matrix units—cutting tensor memory footprint and memory traffic roughly in half (~50% VRAM savings) without RTX-class Tensor Core GEMM acceleration.

---

## 3. Repository Structure

```text
CSE360_Project/
├── README.md
├── benchmark/
│   ├── common.py                           # Shared timing, CUDA sync, VRAM tracking, metadata & CSV/JSON export
│   ├── gemm_bench.py                       # Dense N x N GEMM benchmark (N = 128 .. 4096)
│   ├── poly_bench.py                       # Element-wise polynomial benchmark (N = 10K .. 50M)
│   ├── reduce_bench.py                     # Scalar vector reduction benchmark (N = 10K .. 50M)
│   └── plot_results.py                     # 300-DPI seaborn/matplotlib figure generator
└── saved_results/
    ├── results/
    │   ├── gemm_results.csv                # Tidy GEMM summary table
    │   ├── gemm_results.json               # Full GEMM metadata + per-run raw timings
    │   ├── poly_results.csv                # Tidy Polynomial summary table
    │   ├── poly_results.json               # Full Polynomial metadata + per-run raw timings
    │   ├── reduce_results.csv              # Tidy Reduction summary table
    │   └── reduce_results.json             # Full Reduction metadata + per-run raw timings
    └── figures/
        ├── gemm_throughput_and_runtime.png # GEMM GFLOP/s & mean runtime (300 DPI)
        ├── poly_bandwidth_and_runtime.png  # Polynomial effective GB/s & mean runtime (300 DPI)
        ├── reduce_bandwidth_and_runtime.png# Reduction effective read GB/s & mean runtime (300 DPI)
        ├── speedup_comparison.png          # Multi-panel GPU speedup vs. 6-thread CPU (with 1.0x baseline)
        └── memory_footprint_and_vram.png   # Multi-panel GPU peak VRAM: FP32 vs. FP16 (~50% savings)
```

---

## 4. How to Run

Run all commands from the `CSE360_Project/` root directory.

### Syntax Check
```bash
python -m py_compile benchmark/common.py benchmark/gemm_bench.py benchmark/poly_bench.py benchmark/reduce_bench.py benchmark/plot_results.py
```

### Run Benchmarks & Generate Figures Sequentially
```bash
python benchmark/gemm_bench.py
python benchmark/poly_bench.py
python benchmark/reduce_bench.py
python benchmark/plot_results.py
```

Each benchmark runs warmup iterations, synchronizes CUDA streams (`torch.cuda.synchronize`) before and after every timed iteration, tracks peak CUDA memory (`torch.cuda.max_memory_allocated`), and saves both CSV and JSON outputs into `saved_results/results/`. `plot_results.py` reads the available CSVs and exports 300-DPI PNG figures into `saved_results/figures/`.

---

## 5. Metrics & Key Takeaways

### Recorded Metrics
- **`mean_ms`** (plus `median_ms`, `min_ms`, `max_ms`, `std_ms`): Synchronized wall-clock execution time in milliseconds.
- **`gflops`**: Achieved floating-point throughput ($\text{GFLOP/s} = \frac{\text{FLOPs} / 10^9}{\text{mean\_ms} / 1000}$).
- **`effective_gb_s`**: Effective algorithmic memory bandwidth in GB/s for streaming workloads (`poly` and `reduce`).
- **`speedup_vs_cpu`**: Ratio of `cpu_fp32` mean runtime to the mode's mean runtime ($> 1.0\times$ means faster than the 6-thread CPU).
- **`peak_vram_mb`**: Peak CUDA memory allocated during timed runs (important for staying within the 4 GB VRAM budget).

### High-Level Takeaways
- **Small-input overhead vs. large-input scaling:** At small $N$ (e.g., $N = 128$ GEMM or $N = 10\text{K}$ vectors), GPU kernel launch and synchronization overhead can make the 6-thread CPU competitive or faster. At large $N$, massive GPU parallelism dominates.
- **Compute-bound vs. memory-bandwidth-bound behavior:** GEMM scales strongly in `GFLOP/s` as $N$ grows because $O(N^3)$ arithmetic reuses $O(N^2)$ data. Polynomial and Reduction saturate memory bandwidth (`effective_gb_s`) instead, reflecting the GDDR6 vs. DDR4 bandwidth advantage and reduction-tree synchronization overhead.
- **FP16 (`gpu_accel`) on GTX 1650 Super (no Tensor Cores):** `gpu_accel` consistently cuts peak GPU VRAM roughly in half (~50% savings) and helps bandwidth-bound workloads move half as many bytes, while **not** outperforming `gpu_fp32` in GEMM `GFLOP/s` the way an RTX Tensor Core GPU would—directly illustrating the architectural impact of dedicated matrix accelerators.
