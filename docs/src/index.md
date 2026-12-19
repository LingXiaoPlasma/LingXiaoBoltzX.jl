```@raw html
---
layout: home

hero:
  name: "LingXiaoBoltzX.jl"
  text: "AMReX-Backed High-Order DG Hybrid Vlasov Solver"
  tagline: "Noise-free nodal Gauss-Lobatto-Legendre Discontinuous Galerkin kinetic-ion / fluid-electron plasma simulations with multi-level spatial AMR and MPI via AMReX.jl."
  image:
    src: /logo.svg
    alt: LingXiaoPlasma logo
  actions:
    - theme: brand
      text: Getting Started
      link: /getting_started
    - theme: brand
      text: Verification Demos
      link: /demos/alfven_wave
    - theme: alt
      text: Spatial AMR
      link: /spatial_amr
    - theme: alt
      text: API Reference
      link: /api

features:
  - title: AMReX-Backed Multi-Patch & Spatial AMR
    details: Spatial domain decomposition, multi-patch MPI parallelism, 2-level AmrCore adaptive mesh refinement with exact GLL prolongation/L² restriction, and native plotfile I/O managed by AMReX.jl.
  - title: High-Order Nodal GLL DG Engine
    details: Degree-parameterized tensor-product GLL elements (P ∈ {2,3,4,5}, decoupled Pv) with SBP-SAT field operators, SIMD-vectorized per-patch PhasePatch buffers, and Zhang-Shu / subcell / moment-preserving limiters.
  - title: Rich Space Plasma Physics
    details: Generalized Ohm's law with Dedner GLM, :isothermal/:adiabatic/:pe/:cgl/:inertial electron closures, BGK/Dougherty/Coulomb collisions, AMReX iMultiFab obstacles, multi-species ions, and 3D ionosphere coupling.
  - title: CFL Alleviation & Fast Startup
    details: SSP-RK3, low-storage RK2, Vlasov–Poisson, quasineutral, IMEX-ARK2, velocity-shell LTS, and Boris–Strang steppers — plus PrecompileTools.jl workloads and KernelAbstractions.jl GPU kernels.
---
```

# Overview

Welcome to the documentation for **`LingXiaoBoltzX.jl`** (**灵鸮 / 凌霄**, *Língxiāo* on **AMReX**), a high-order nodal Gauss–Lobatto–Legendre (GLL) Discontinuous Galerkin (DG) hybrid kinetic-ion / fluid-electron Vlasov–Maxwell solver built on top of [`AMReX.jl`](https://github.com/henry2004y/AMReX.jl).

## What is LingXiaoBoltzX.jl?

`LingXiaoBoltzX.jl` brings the noise-free Eulerian kinetic plasma formulation of `LingXiaoBoltz.jl` onto the block-structured **`AMReX.jl`** infrastructure:

- **Spatial Domain & AMR (`AMReX.AmrCore`)**: Spatial domain decomposition, multi-patch MPI parallelism, 2:1 spatial Adaptive Mesh Refinement (AMR), and native plotfile/VisMF I/O are delegated to `AMReX.jl`.
- **Macroscopic Fields (`AMReX.MultiFab`)**: Electromagnetic fields and moments (`Bx, By, Bz, psi, Ex, Ey, Ez, Phi, n, ux, uy, uz, Pe, Pe_par, Pe_perp, B0`) live in AMReX `MultiFab`s (`ncomp = P^ND`, `nghost = 1` element) with zero-copy `OffsetArray` views and automatic `AMReX.fill_boundary!` ghost exchanges.
- **Phase-Space Distribution (`PhasePatch`)**: The 4D/5D/6D ion distribution function `f(x, v)` lives in per-patch contiguous Julia `PhasePatch` buffers (`(Pv, Pv, Pv, P^ND, max_blocks)`), supporting dense and block-sparse velocity space and `Float32`/`Float64` precision. Boundary face traces are exchanged across patches and MPI ranks via a velocity-chunked AMReX trace `MultiFab` (with direct intra-rank face copying for same-rank neighbors).

## Quick Example: 1D3V Circularly Polarized Alfvén Wave

```julia
using AMReX
using LingXiaoBoltzX

AMReX.amrex_init(false)
try
    sim = Simulation(;
        dim = 1,
        N_cells = (16,),
        x_bounds = ((0.0, 2π),),
        Nv = (6, 6, 6),
        v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
        P = 4,
        max_grid_size = 8,
        Bx0 = 1.0,
        n_subcycles = 4,
    )
    init_alfven_wave_1d!(sim; dB = 0.15, vth = 0.4)

    cb = SummaryCallback(5)
    run_simulation!(sim; t_end = 1.0, dt = 0.02, callbacks = [cb])
    println(compute_diagnostics(sim))
finally
    AMReX.amrex_finalize()
end
```

## Current Limitations

- **Fluid-Electron & Non-Relativistic Regime**: Solves hybrid kinetic-ion / fluid-electron Vlasov–Maxwell (Darwin / Generalized Ohm's law without displacement current) and electrostatic Vlasov–Poisson / collisional quasineutral equations. Neutral interactions use prescribed backgrounds (`BGKCollisionOperator`, `IonNeutralSource`).
- **Cartesian AMR Geometry**: `AMReX.AmrCore` provides Cartesian multi-level block-structured AMR with immersed AMReX `iMultiFab` cut-cell obstacles; curvilinear coordinate mappings are not implemented.
- **GPU Backend Scope**: `ka_vlasov_stage_update_1d!` provides a portable `KernelAbstractions.jl` kernel with a `CUDA.jl` weakdep extension (`LingXiaoBaseCUDAExt`); full multi-dimensional coupled GPU execution is not yet wired into `step!`.

See the [Support Matrix](support_matrix.md) for the complete capability table and verification status.
