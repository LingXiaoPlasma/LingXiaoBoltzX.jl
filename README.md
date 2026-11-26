# LingXiaoBoltzX.jl

AMReX-backed **1D3V / 2D3V / 3D3V** nodal Gauss–Lobatto–Legendre (GLL) Discontinuous Galerkin (DG) hybrid-Vlasov solver built on [`AMReX.jl`](../AMReX.jl).

## Key Features

- **Block-Structured AMR & Temporal Subcycling**: Dynamic multi-level `AMReX.AmrCore` mesh refinement, `FillPatch`, flux/moment refluxing, and Berger–Colella level subcycling.
- **Velocity-Space Block Sparsity & Positivity Preservation**: Dynamic halo-block activation/pruning, Zhang–Shu/subcell/moment-preserving limiters, and memory-reduced low-storage RK stepping.
- **Generalized Ohm's Law, Curvilinear Mapping, & M–I Coupling**: Hall + hyperresistive/explicit/implicit electron closures, $\mathbf{B}_0 + \mathbf{B}_1$ field splitting, and ionospheric conductance coupling.
- **MPI & CUDA Support**: ABI-portable non-blocking MPI via `AMReX.jl` and optional GPU acceleration via `LingXiaoBoltzXCUDAExt`.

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
