"""
    LingXiaoBoltzX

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
module LingXiaoBoltzX

using AMReX: AMReX, MPIDistVector, build_amrcore, cache_level_geometries, ensure_amrex_init,
    finest_level, n_levels, solve_cell_poisson_mlmg!
using Adapt: Adapt
using Exosphere: ExosphereProfile, exosphere_profile
using JLD2: JLD2
using KernelAbstractions
using Krylov: Krylov
using LinearAlgebra: LAPACK, LinearAlgebra, I, Symmetric, cholesky, cross, dot, issuccess, norm
using LingXiaoBase: @_cpu_batch, AbstractAMReXGrid, AbstractCallback, AbstractObstacle, AbstractPlasmaSimulation,
    AbstractPlasmaSpecies, AbstractPlasmaUnits, AbstractUnitSystem, CylinderShape, EllipsoidShape, GLLBasis, GLLMortar,
    HybridUnits, LingXiaoBase, NormalizedUnits, SphereShape, cell_node_coord, contains_point, cuda_backend, geo_shape,
    gll_basis, gll_mortar, ndim_spatial, node_index_1d, node_index_2d, node_index_3d, reallocate_fields!,
    signed_distance, spatial_node_weights, step!, surface_normal, to_normalized_B, to_normalized_E,
    to_normalized_density, to_normalized_length, to_normalized_time, to_normalized_velocity,
    to_si_B, to_si_E, to_si_density, to_si_length, to_si_time, to_si_velocity,
    total_spatial_cells, units
using LingXiaoIO: LingXiaoIO
using MagnetostaticsCore: AbstractMagneticField
using MuladdMacro: @muladd
using PrecompileTools: @setup_workload, @compile_workload
using StaticArrays
using TimerOutputs: TimerOutput, @timeit, reset_timer!, print_timer
using WriteVTK: WriteVTK

include("normalization.jl")
include("grid.jl")
include("fields.jl")
include("field_splitting.jl")
include("phase_space.jl")
include("gpu/utils.jl")
include("boundaries.jl")
include("obstacles.jl")
include("electron_closure.jl")
include("field_solver.jl")
include("poisson_solvers.jl")
include("vlasov_kernels.jl")
include("collisions.jl")
include("multispecies.jl")
include("gpu/vlasov_gpu.jl")
include("gpu/fields_gpu.jl")
include("ionosphere_coupling.jl")
include("amr.jl")
include("time_integration.jl")
include("cfl_alleviation.jl")
include("io.jl")
include("gpu/physics_amr_gpu.jl")
include("simulation.jl")

export GLLBasis, GLLMortar, gll_basis, gll_mortar
export HybridUnits, to_normalized_velocity, to_si_velocity, to_normalized_length, to_si_length,
    to_normalized_time, to_si_time, to_normalized_B, to_si_B, to_normalized_E, to_si_E,
    to_normalized_density, to_si_density
export ka_vlasov_stage_update_1d!, cuda_backend
export DGGrid, finest_level, n_levels, ndim_spatial, total_spatial_cells
export DGHybridFields, fill_field_ghosts!, node_index_1d, node_index_2d, node_index_3d
export AbstractBackgroundField, UniformBackgroundField, DipoleField, LineDipole2D,
    evaluate_background_field, fill_background_field!
export FaceBC, DomainBoundaries, BoundaryCondition1D, DomainBoundaries2D, DomainBoundaries3D,
    apply_domain_boundaries_fields!, apply_domain_boundaries_E!, apply_domain_boundaries_vlasov!
export AbstractObstacle, SphericalObstacle, CylindricalObstacle, EllipsoidalObstacle,
    is_inside_obstacle, obstacle_distance, obstacle_normal, build_obstacle_masks,
    apply_obstacle_fields!, apply_obstacle_particles!
export AbstractCollisionOperator, BGKCollisionOperator, bgk_collision_step!,
    bgk_etd2rk_stage1!, bgk_etd2rk_stage2!,
    DoughertyCollisionOperator, compute_dougherty_collisions!, dougherty_collision_step!,
    compute_entropy, verify_h_theorem, measure_temperature_relaxation,
    CoulombCollisionOperator, compute_coulomb_collisions!, coulomb_collision_step!,
    ExosphereProfile, exosphere_profile, IonNeutralSource, ion_source_step!
export IonSpecies, Proton, Alpha, Oxygen, MultiSpeciesState, compute_multispecies_moments!,
    compute_pressure_moments!
export AbstractConductanceModel, UniformConductance, SolarEUVConductance,
    MoenBrekkeEUVConductance, AuroralConductance, CustomConductance,
    IonosphereConfig, IonosphereSolver, IonosphereCoupler,
    update_ionosphere!, apply_ionosphere_fields_3d!, apply_ionosphere_particles_3d!,
    solve_ionosphere!, reset_ionosphere!, ionosphere_field_view,
    eval_ionosphere_E, eval_ionosphere_u_exb, dipole_B0, cross_polar_cap_potential
export ElectronClosureWorkspace, electron_mobility_tensor, initialize_electron_pressure!,
    advance_electron_pressure_pe!, advance_electron_pressure_cgl!, isotropize_cgl_pressure!,
    cgl_pressure_divergence!, apply_inertial_screening!
export PhasePatch, PhaseSpaceLevel, exchange_vlasov_ghosts!, active_block_ratio
export activate_halo_blocks!, prune_empty_blocks!, set_cells_maxwellian!, reallocate_fields!, units,
    ensure_patch_capacity!, rebuild_csr!
export spatial_derivative_mf!, compute_current_density!, compute_ohm_electric_field!,
    faraday_glm_rhs!, solve_fields_subcycled!, solve_fields_implicit_midpoint!,
    compute_faraday_nsub
export solve_poisson_1d!, solve_poisson_amrex!, solve_poisson!, solve_quasineutral!
export vlasov_stage_update!, compute_moments!, zhang_shu_limiter!,
    subcell_limiter!, moment_preserving_limiter!, apply_limiter!
export VelocityShells, classify_velocity_shells, rodrigues_rotate,
    boris_rotation_step!, boris_strang_hybrid_step!, compute_boris_dt, lts_hybrid_step!,
    ARKTableau, ars222, ars443, IMEXWorkspace, create_imex_workspace, imex_ark2_hybrid_step!
export prolongate_dg_1d!, restrict_dg_1d!, prolongate_dg_2d!, restrict_dg_2d!,
    prolongate_dg_3d!, restrict_dg_3d!, prolongate_dg_child!,
    prolongate_dg_fields!, prolongate_vlasov_from_coarse!,
    average_down_dg_fields!, average_down_dg_vlasov!,
    fill_coarse_fine_mortar_fields!, fill_coarse_fine_mortar_vlasov!,
    AMRMortarPlan, build_amr_mortar_plan, SubcycleFieldFluxReg,
    reflux_coarse_fine_vlasov!, reflux_coarse_fine_fields!, regrid_simulation!,
    compute_level_vlasov_dt, compute_subcycle_dt, subcycle_amr_step!,
    tag_by_current!, tag_by_density_gradient!, tag_by_modal_sensor!, RegridCallback
export compute_vlasov_dt, ssp_rk3_hybrid_step!, ssp_rk2_lowstorage_hybrid_step!,
    electrostatic_rk2_step!
export SimulationDiagnostics, compute_diagnostics, write_dg_plotfile,
    save_checkpoint, load_checkpoint!, write_vtk_vdf,
    AbstractCallback, SummaryCallback, PlotfileCallback, CheckpointCallback
export Simulation, step!, run_simulation!,
    init_maxwellian!, init_alfven_wave_1d!, init_alfven_wave_2d!, init_alfven_wave_3d!

include("precompile.jl")

function __init__()
    if !haskey(ENV, "OMP_NUM_THREADS")
        ENV["OMP_NUM_THREADS"] = "1"
        AMReX.set_omp_num_threads!(1)
    end
    return nothing
end

end # module LingXiaoBoltzX
