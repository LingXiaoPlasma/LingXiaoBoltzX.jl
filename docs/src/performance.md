# Computational Performance

`LingXiaoBoltzX.jl` is engineered for high CPU throughput, low memory allocations, and rapid interactive startup.

---

## 1. Key Performance Optimizations

- **Stride-1 Velocity SIMD Layout**: `PhasePatch.f` has shape `(Pv, Pv, Pv, P^ND, max_blocks)` so the `β` (`vx`) inner loop operates on statically sized `SVector{Pv, FT}` registers with `@muladd` FMA fusion.
- **Unified Static Multi-Threading**: Vlasov stage updates, dense moment reductions, Zhang–Shu/subcell limiters, and ghost face exchanges parallelize across blocks or spatial cells via `Polyester.@batch` (`@_cpu_batch`) gated by minimum batch thresholds (`_MIN_VLASOV_BATCH = 32`, `_MIN_LIMITER_BATCH = 64`, `_MIN_FACE_BATCH = 512`). `Threads.@threads` is avoided inside hot loops to eliminate per-call `Task` allocations and thread-pool contention.
- **Direct Intra-Rank Face Copy**: `exchange_vlasov_ghosts!` copies boundary face traces directly between patches residing on the same MPI rank without packing through `trace_mf`.
- **Fused Field RK Loops**: `_fused_field_rk_update!` combines multi-component `(Bx, By, Bz, psi)` SSP-RK3 updates in a single FAB pass.
- **Zero-Copy AMReX Views**: `AMReX.array4(mf, mfi)` wraps C++ `FArrayBox` pointers in 4D `OffsetArray`s with zero data copying.

---

## 2. Fast Compilation & TTFX via `PrecompileTools.jl`

`src/precompile.jl` uses `PrecompileTools.@setup_workload` / `@compile_workload` to precompile both:
1. Pure-Julia inner kernels (`_vlasov_patch_stage!`, `_compute_moments_dense_patch!`, `_sbp_fab_loop!`, `_ohm_fab_loop!`, per-patch positivity limiters, AMR prolongation/restriction, and physics helpers) on exact runtime `OffsetArray` / `PhasePatch` types.
2. High-level driver method signatures (`step!`, `ssp_rk3_hybrid_step!`, `vlasov_stage_update!`, `compute_moments!`, `solve_fields_subcycled!`, `exchange_vlasov_ghosts!`, etc.) via `Base.precompile` — **without** calling `AMReX.amrex_init()` during package precompilation.

Measured fresh-session Time-To-First-Execution (TTFX) on Julia 1.13.3 (1D3V `P=4` + 2D3V `P=3` Alfvén wave `Simulation` + `step!`):

| Metric | Before `PrecompileTools` | After `PrecompileTools` | Speedup |
| :--- | :---: | :---: | :---: |
| `using AMReX, LingXiaoBoltzX` | 3.39 s | 2.21 s | 1.5× |
| First 1D3V `Simulation` + `step!` (`P=4`) | 9.23 s | 1.08 s | **8.5×** |
| First 2D3V `Simulation` + `step!` (`P=3`) | 6.49 s | 0.70 s | **9.3×** |
| **Total cold-start TTFX** | **19.10 s** | **3.99 s** | **4.8×** |

---

## 3. Threading, OpenMP (`OMP_NUM_THREADS`) & MPI Setup

Because `jlamrex_jll` (`AMReX_jll`) is built with OpenMP (`libgomp`) while Julia kernels parallelize with `Polyester.@batch` (`@_cpu_batch`), both runtimes compete for CPU cores unless OpenMP is pinned to a single thread:

- **OpenMP oversubscription pitfall (`OMP_NUM_THREADS`)**: When `OMP_NUM_THREADS` is unset, `libgomp` initializes at `jlamrex_jll` / `AMReX_jll` `dlopen` time (`using AMReX`) using all logical CPUs on the host. In mixed Julia + AMReX runs, leaving OpenMP unpinned caused a **50–70× slowdown** in `Field Subcycle` (`328–515 ms/call` vs `49–235 µs/call` on 1 thread). Because `libgomp` reads the environment before user code executes, calling `ENV["OMP_NUM_THREADS"] = "1"` *after* `AMReX` loads has no effect on its own.
- **Built-in safeguard + recommended shell launch**: `LingXiaoBoltzX.__init__()` sets `ENV["OMP_NUM_THREADS"] = "1"` and calls `omp_set_num_threads(1)` via `Libdl` on loaded `libgomp`/`libomp` when `OMP_NUM_THREADS` is unset. Nevertheless, export both `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` in the shell (especially if `AMReX` is loaded before `LingXiaoBoltzX` or under MPI launchers).
- **Explicit Julia thread budget (single-rank and MPI)**: Pass `-t <N>` explicitly rather than relying on `--threads=auto` on high-vCPU or multi-rank runs, obeying `N_ranks × N_julia_threads <= physical_cores`:
  ```bash
  # Single-rank multi-threaded workstation run
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia -t 4 --project=LingXiaoBoltzX.jl your_script.jl
  ```
  For single-node multi-rank MPI runs, start with `-t 1` per rank so `N_ranks` processes do not oversubscribe cores or memory.
- **Workstation / WSL memory discipline**: On RAM-constrained or WSL hosts, avoid launching multiple heavy Julia processes concurrently and cap precompilation and heap growth when needed (`JULIA_NUM_PRECOMPILE_TASKS=2 --heap-size-hint=4G`, or `--heap-size-hint=2G` per rank for 2-rank MPI).

---

## 4. Profiling with `TimerOutputs.jl` & Benchmarks

Every `Simulation` embeds a `TimerOutput` (`sim.timer`) that records fine-grained phase-space, moment, halo-exchange, limiter, and field-solver timings:

```julia
reset_timer!(sim.timer)
run_simulation!(sim; t_end = 0.5, dt = 0.01)
print_timer(sim.timer)
```

Run the included 1D3V/2D3V single-patch and multi-patch benchmark suite with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia -t 4 --project=LingXiaoBoltzX.jl benchmark/compare_lingxiaoboltz.jl
```
