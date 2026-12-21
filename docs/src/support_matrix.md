# Support Matrix

This page summarizes the verified capabilities and current restrictions of `LingXiaoBoltzX.jl`.

Cell markers:
- **`✓`**: implemented, wired into `Simulation` / `step!`, and covered by the test suite.
- **`exp`**: prototype or standalone API not yet wired into all `Simulation` / `step!` paths.
- **`—`**: not implemented.

---

## 1. Polynomial Degree & Precision

`P` is the spatial GLL node count per axis (polynomial degree `p = P - 1`, default `P = 4`); `Pv` is the velocity GLL node count (defaults to `Pv = P`).

| Layer | `P=2` | `P=3` | `P=4` | `P=5` | Notes / Tests |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `GLLBasis{P, FT}` (`Float64` / `Float32`) | ✓ | ✓ | ✓ | ✓ | Cached in `_BASIS_CACHE_F64` / `_BASIS_CACHE_F32`; `test_basis_and_operators.jl` |
| Decoupled velocity degree `(P, Pv)` | ✓ | ✓ | ✓ | ✓ | Supported in 1D3V, 2D3V, and 3D3V `Simulation` |
| 1D3V / 2D3V / 3D3V Vlasov & Moments | ✓ | ✓ | ✓ | ✓ | `test_1d3v_hybrid.jl`, `test_2d3v_3d3v_hybrid.jl` |
| Limiters (`:zhang_shu`, `:subcell`, `:moment_preserving`) | ✓ | ✓ | ✓ | ✓ | `test_limiters_and_cfl.jl` |
| 2-Level Spatial AMR (Prolongation, $L^2$ Restriction, Mortars) | ✓ | ✓ | ✓ | ✓ | `test_amr.jl` |
| `PrecompileTools` workload (`src/precompile.jl`) | — | ✓ (2D) | ✓ (1D/2D/3D) | — | Pure-Julia kernels + high-level driver signatures |

---

## 2. Physics Capabilities by Dimension

| Capability | 1D3V | 2D3V | 3D3V | Test Coverage |
| :--- | :---: | :---: | :---: | :--- |
| Nodal GLL DG Vlasov advection (`PhasePatch`) | ✓ | ✓ | ✓ | `test_1d3v_hybrid.jl`, `test_2d3v_3d3v_hybrid.jl` |
| Generalized Ohm's law + Dedner GLM | ✓ | ✓ | ✓ | `test_1d3v_hybrid.jl`, `test_2d3v_3d3v_hybrid.jl` |
| Field solvers (`:explicit_rk3`, `:implicit_midpoint`) | ✓ | ✓ | ✓ | `test_closures_and_fields.jl` |
| Electron closures (`:isothermal`, `:adiabatic`, `:pe`, `:cgl`, `:inertial`) | ✓ | ✓ | ✓ | `test_closures_and_fields.jl`, `test_physics_decks.jl` |
| Resistivity `eta`, hyper-resistivity `eta_h`, electron-neutral drag `nu_en` | ✓ | ✓ | ✓ | `test_closures_and_fields.jl`, `test_physics_decks.jl` |
| Background field splitting (`UniformBackgroundField`, `DipoleField`, `LineDipole2D`) | ✓ | ✓ | ✓ | `test_closures_and_fields.jl` |
| Electrostatic `:poisson_rk2` (1D DG / AMReX `MLPoisson`) | ✓ | ✓ | ✓ | `test_closures_and_fields.jl`, `test_physics_decks.jl` |
| Collisional `:quasineutral` solver | ✓ | ✓ | ✓ | `test_closures_and_fields.jl` |
| Block-sparse velocity space (`sparse = true`, `adapt_sparse = true`) | ✓ | ✓ | ✓ | `test_1d3v_hybrid.jl`, `test_2d3v_3d3v_hybrid.jl` |
| Multi-level Spatial AMR (`max_level ≥ 1`, mortars, refluxing, `amr_subcycle`, `regrid_simulation!`) | ✓ | ✓ | ✓ | `test_amr.jl`, `test_mpi_parity.jl` |
| Domain BCs (`:periodic`, `:outflow`, `:inflow`, `:reflecting`, `:conducting_wall`) | ✓ | ✓ | ✓ | `test_additional_physics.jl` |
| Immersed AMReX `iMultiFab` obstacles (`Spherical`, `Cylindrical`, `Ellipsoidal`) | ✓ | ✓ | ✓ | `test_additional_physics.jl` |
| Collisions (`BGK`, `Dougherty`, `Coulomb`) & `IonNeutralSource` | ✓ | ✓ | ✓ | `test_additional_physics.jl` |
| Multi-species kinetic ions (`Proton`, `Alpha`, `Oxygen`, custom `IonSpecies`) | ✓ | ✓ | ✓ | `test_additional_physics.jl` |
| 3D Magnetosphere–Ionosphere coupling (`IonosphereCoupler`) | — | — | ✓ | `test_additional_physics.jl` |

---

## 3. Time Steppers & CFL Alleviation

| Stepper | Keyword | Dimensions | Notes |
| :--- | :--- | :--- | :--- |
| 3-stage SSP-RK3 | `stepper = :ssprk3` | 1D3V / 2D3V / 3D3V | Default; full hybrid + AMR + multi-species |
| 2-register Low-Storage SSP-RK2 | `stepper = :lowstorage_rk2` | 1D3V / 2D3V / 3D3V | Reduced phase-space memory footprint |
| Electrostatic Vlasov–Poisson RK2 | `stepper = :poisson_rk2` | 1D3V / 2D3V / 3D3V | Exact 1D DG or AMReX `MLPoisson` |
| Collisional Quasineutral RK2 | `stepper = :quasineutral` | 1D3V / 2D3V / 3D3V | E-region / magnetized ionospheric closure |
| IMEX ARK2 | `stepper = :imex_ark2` | 1D3V / 2D3V / 3D3V | Implicit velocity gyro-rotation + explicit advection |
| Velocity-Shell Local Time Stepping | `stepper = :lts` | 1D3V / 2D3V / 3D3V | Core/tail velocity-shell partitioning (`r_core`) |
| Strang-Split Boris Rotation | `stepper = :boris_strang` | 1D3V / 2D3V / 3D3V | Exact semi-Lagrangian Rodrigues rotation |
| Strang-Split SLDG | `stepper = :sldg` | 1D3V / 2D3V / 3D3V | Exact $L^2$-projected 1D SLDG spatial & $\mathbf{E}_{\text{rem}}$ sweeps + Rodrigues gyro-rotation (CPU + MPI + AMR; GPU follow-up) |

---

## 4. Parallelism, Backends & I/O

| Feature | Status | Details |
| :--- | :---: | :--- |
| Multi-threaded CPU (`Threads.@threads :static`) | ✓ | Default backend; SIMD stride-1 along `vx` |
| Multi-patch & Distributed MPI (`AMReX.jl`) | ✓ | Verified on 1 and 2 MPI ranks (`test/test_mpi_parity.jl`) |
| GPU (`KernelAbstractions.jl` + `AMReXCUDAExt` + `LingXiaoBaseCUDAExt`) | ✓ (CUDA, local-only) | Full 1D3V/2D3V/3D3V GPU solver: `PhasePatch` (`CuArray`), CSR moments/limiters/collisions (`BGK`, `Dougherty`), `:ssprk3`/`:lowstorage_rk2`/`:implicit_midpoint`/`:imex_ark2`/`:lts`/`:boris_strang`/`:poisson_rk2`/`:quasineutral`, 2-level AMR mortars, obstacles, multi-species, `Float64` & `Float32`/`F32_AMReX32`, multi-rank MPI (`amrex_gpu_aware_mpi()` direct or host-staged). Verified locally on RTX 5070 under `CUDA.allowscalar(false)` (`test/test_gpu_backend.jl`, no GPU runner in default PR CI) |
| Native AMReX plotfiles (`write_dg_plotfile`) | ✓ | Cell-averaged fields + moments for ParaView/VisIt/yt (`test_io.jl`) |
| VisMF + JLD2 Checkpoints (`save_checkpoint`, `load_checkpoint!`) | ✓ | Exact restart of AMReX `MultiFab`s and `PhasePatch` buffers (`test_checkpoint_and_vdf.jl`) |
| 3D VDF VTK Export (`write_vtk_vdf`) | ✓ | Rectilinear `.vtr` export via `WriteVTK.jl` (`test_checkpoint_and_vdf.jl`) |
