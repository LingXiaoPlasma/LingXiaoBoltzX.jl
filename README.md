# LingXiaoBoltzX.jl

AMReX-backed **1D3V / 2D3V / 3D3V** nodal Gauss–Lobatto–Legendre (GLL) Discontinuous Galerkin (DG) hybrid-Vlasov solver built on [`AMReX.jl`](../AMReX.jl).

## Key Features

- **Block-Structured AMR & Temporal Subcycling**: Dynamic multi-level `AMReX.AmrCore` mesh refinement, `FillPatch`, flux/moment refluxing, and Berger–Colella level subcycling.
- **Velocity-Space Block Sparsity & Positivity Preservation**: Dynamic halo-block activation/pruning, Zhang–Shu/subcell/moment-preserving limiters, and memory-reduced low-storage RK stepping.
- **Generalized Ohm's Law & M–I Coupling**: Hall + hyperresistive/explicit/implicit electron closures, $\mathbf{B}_0 + \mathbf{B}_1$ field splitting, and ionospheric conductance coupling.
- **MPI & CUDA Support**: ABI-portable non-blocking MPI via `AMReX.jl` and NVIDIA CUDA GPU acceleration via `AMReX.jl` + `KernelAbstractions.jl` (`CUDA.jl`).

## Running Tests

```bash
# Single-rank full test suite
julia --project=LingXiaoBoltzX.jl -e 'using Pkg; Pkg.test()'

# 2-rank MPI parity suite
julia --project=LingXiaoBoltzX.jl -e '
using AMReX
run(`$(AMReX.AMReX_jll.MPICH_jll.mpiexec()) -n 2 $(Base.julia_cmd()) --project=LingXiaoBoltzX.jl LingXiaoBoltzX.jl/test/test_mpi_parity.jl`)
'
```

## NVIDIA CUDA GPU Support

`LingXiaoBoltzX.jl` keeps its package dependencies CPU-only (`CUDA.jl` is not a direct dependency). To run on an NVIDIA GPU:

1. Create a user environment with `LingXiaoBoltzX`, `AMReX`, `CUDA`, `KernelAbstractions`, and dependencies, and point `AMReX.jl` to a CUDA-enabled AMReX build via `AMReX.set_amrex_prefix!` (stored only in that user environment's `LocalPreferences.toml`).
2. Initialize AMReX with an explicit GPU arena size so device VRAM is shared cleanly between AMReX and `CUDA.jl`:

```julia
using AMReX, CUDA, LingXiaoBoltzX

AMReX.amrex_init(; arena_init_size = 2 * 1024^3)  # e.g. 2 GiB on a 12 GiB GPU
sim = Simulation(; dim = 2, N_cells = (16, 16), ...)
```

3. Run the GPU-vs-CPU parity test suite (`test/test_gpu_backend.jl`) inside that GPU environment:

```bash
julia --project=/path/to/gpu_env LingXiaoBoltzX.jl/test/test_gpu_backend.jl
```
