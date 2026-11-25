# Computational Performance

`LingXiaoBoltzX.jl` is engineered for high CPU throughput, low memory allocations, and rapid interactive startup.

---

## 1. Key Performance Optimizations

- **Stride-1 Velocity SIMD Layout**: `PhasePatch.f` has shape `(Pv, Pv, Pv, P^ND, max_blocks)` so the `β` (`vx`) inner loop operates on statically sized `SVector{Pv, FT}` registers with `@muladd` FMA fusion.
- **Unified Static Multi-Threading**: All Vlasov stage updates, dense moment reductions, and Zhang–Shu/subcell limiters parallelize across blocks or spatial cells using `Threads.@threads :static` for minimal scheduling overhead.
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

## 3. Profiling with `TimerOutputs.jl` & Benchmarks

Every `Simulation` embeds a `TimerOutput` (`sim.timer`) that records fine-grained phase-space, moment, halo-exchange, limiter, and field-solver timings:

```julia
reset_timer!(sim.timer)
run_simulation!(sim; t_end = 0.5, dt = 0.01)
print_timer(sim.timer)
```

Run the included 1D3V/2D3V single-patch and multi-patch benchmark suite with:

```bash
julia --threads=auto --project=LingXiaoBoltzX.jl benchmark/compare_lingxiaoboltz.jl
```
