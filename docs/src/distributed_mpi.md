# Distributed MPI & Multi-Patch Execution

In `LingXiaoBoltzX.jl`, spatial domain decomposition and distributed MPI parallelism are handled transparently by **`AMReX.jl`** (`AmrCore`, `BoxArray`, `DistributionMapping`, and `fill_boundary!`). Unlike pure-Julia `LingXiaoBoltz.jl`, no manual `DomainPartition2D` / `DomainPartition3D` setup is required.

---

## 1. Multi-Patch Decomposition (`max_grid_size`)

Control how AMReX decomposes the spatial domain into rectangular boxes (FABs/patches) using `max_grid_size`:

```julia
sim = Simulation(;
    dim = 2,
    N_cells = (16, 16),
    x_bounds = ((0.0, 10.0), (0.0, 10.0)),
    Nv = (4, 4, 4),
    P = 3,
    max_grid_size = (8, 8, 1),   # 4 spatial patches distributed across MPI ranks
)
```

Every MPI rank allocates `PhasePatch` buffers **only** for the AMReX FABs owned by that rank (`sim.phase[lev + 1].patches`).

---

## 2. Inter-Patch & Cross-Rank Halo Exchange

- **Fields (`DGHybridFields`)**: `fill_field_ghosts!` invokes `AMReX.fill_boundary!(mf, geom)`, exchanging `nghost = 1` DG guard elements across all intra-rank patches, periodic boundaries, and MPI ranks in C++.
- **Phase Space (`PhaseSpaceLevel`)**: `exchange_vlasov_ghosts!` uses a two-tier strategy:
  1. **Direct intra-rank face copy**: When neighboring patches reside on the same MPI rank, face traces are copied directly between `PhasePatch` buffers with zero intermediate packing.
  2. **Velocity-chunked AMReX trace `MultiFab`**: For cross-rank MPI neighbors, face traces are packed in velocity chunks (`chunk_v`, default `8`) into `ps.trace_mf`, exchanged via `AMReX.fill_boundary!`, and unpacked into `patch.f_bc`.

---

## 3. Running with MPI

Launch any `LingXiaoBoltzX.jl` script with `mpiexec` (using the MPI library linked by `jlamrex_jll` / `MPIPreferences`):

```bash
mpiexec -n 2 julia --project=LingXiaoBoltzX.jl test/test_mpi_parity.jl
```

`compute_diagnostics(sim)` automatically performs global MPI reductions (`AMReX.reduce_real_sum`, `AMReX.reduce_real_min`, `AMReX.reduce_real_max`) so mass, kinetic energy, magnetic energy, electric energy, and `f_min` are domain-wide totals identical across 1-rank and multi-rank runs (verified in `test/test_mpi_parity.jl`).
