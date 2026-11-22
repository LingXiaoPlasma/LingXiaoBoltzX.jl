"""
    LingXiaoXDG

High-order nodal Gauss-Lobatto-Legendre (GLL) Discontinuous Galerkin (DG) hybrid
kinetic-ion / fluid-electron Vlasov-Maxwell solver built on top of `AMReX.jl`.

Architecture:
- Spatial domain decomposition, multi-patch MPI parallelism, AMR hierarchy (`AmrCore`),
  and native plotfile I/O are managed by `AMReX.jl`.
- Macroscopic electromagnetic fields and moments (`Bx, By, Bz, psi, Ex, Ey, Ez, n, u, Pe`)
  live in AMReX `MultiFab`s (`ncomp = P^ND`, `nghost = 1` element) with zero-copy
  `OffsetArray` views and automatic `AMReX.fill_boundary!` ghost exchanges.
- The 4D/5D/6D phase-space distribution `f` lives in per-patch contiguous Julia
  `PhasePatch` buffers (supporting dense and block-sparse velocity space and
  `Float32`/`Float64` precision), exchanging boundary face traces across patches and
  MPI ranks via a velocity-chunked AMReX trace `MultiFab`.
"""
module LingXiaoXDG

using AMReX
using FastGaussQuadrature
using LinearAlgebra
using MuladdMacro: @muladd
using OffsetArrays
using PolynomialBases
using StaticArrays
using TimerOutputs: TimerOutput, @timeit, reset_timer!, print_timer

include("basis.jl")
include("grid.jl")
include("fields.jl")
include("phase_space.jl")
include("field_solver.jl")
include("vlasov_kernels.jl")
include("amr.jl")
include("time_integration.jl")
include("io.jl")
include("simulation.jl")

export GLLBasis, gll_basis
export DGGrid, finest_level, n_levels, ndim_spatial, total_spatial_cells
export DGHybridFields, fill_field_ghosts!, node_index_1d, node_index_2d, node_index_3d
export PhasePatch, PhaseSpaceLevel, exchange_vlasov_ghosts!, active_block_ratio
export activate_halo_blocks!, prune_empty_blocks!
export spatial_derivative_mf!, compute_current_density!, compute_ohm_electric_field!,
       faraday_glm_rhs!, solve_fields_subcycled!
export vlasov_stage_update!, compute_moments!, zhang_shu_limiter!
export prolongate_dg_1d!, restrict_dg_1d!, prolongate_dg_2d!, restrict_dg_2d!,
       average_down_dg_fields!, average_down_dg_vlasov!,
       fill_coarse_fine_mortar_fields!, fill_coarse_fine_mortar_vlasov!,
       regrid_simulation!
export compute_vlasov_dt, ssp_rk3_hybrid_step!, ssp_rk2_lowstorage_hybrid_step!
export SimulationDiagnostics, compute_diagnostics, write_dg_plotfile
export Simulation, step!, run_simulation!,
       init_maxwellian!, init_alfven_wave_1d!, init_alfven_wave_2d!, init_alfven_wave_3d!

end # module LingXiaoXDG
