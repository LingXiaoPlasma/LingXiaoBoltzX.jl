module LingXiaoBoltzXKAExt

using Adapt: Adapt
using AMReX: AMReX, finest_level, n_levels
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, @groupsize, @localmem, @synchronize, @uniform
using LinearAlgebra: LinearAlgebra, dot, norm
using LingXiaoBase: GLLBasis, GLLMortar, cuda_backend, ndim_spatial, node_index_1d, node_index_2d,
    node_index_3d, spatial_node_weights
using LingXiaoBoltzX: LingXiaoBoltzX,
    AMRMortarPlan, AbstractBackgroundField, DGGrid, DGHybridFields, DipoleField,
    DomainBoundaries, F2CRefluxEntry, InsulatingObstacleCache, LineDipole2D,
    MultiSpeciesState, PhasePatch, PhaseSpaceLevel, SimulationDiagnostics, VelocityShells,
    _MatrixFreeOp, _bgk_gaussian_factors, _build_1d_mass_and_kdiag, _cg_coord,
    _cgl_marginal_targets, _characteristic_length, _chol_solve, _choose_wg, _choose_wg_1d, _dense_block_idx, _etd2rk_coefs,
    _eval_rate, _face_cell_for_axis, _face_cell_index_x, _face_cell_index_y,
    _face_cell_index_z, _fill_sensor_static_ghosts!, _is_gpu_mf, _is_gpu_ps, _is_pe_closure,
    _krylov_gmres, _krylov_gmres_oneshot_solve!, _modal_hi_and_sensor_1d,
    _modal_hi_and_sensor_2d, _modal_hi_and_sensor_3d,
    _mp_normalize_dv2, _patch_buf, _sensor_speed_1d_at, _sensor_speed_nd_at,
    _spatial_coords_of_node, _spatial_weight, _upwind_scalar, _v_linear,
    _vel_coord_axis, _vol_node_from_face, _with_gpu_stream, allocate_field_mf,
    build_amr_mortar_plan, compute_current_density!, evaluate_background_field
using MuladdMacro: @muladd
using StaticArrays: MMatrix, MVector, SMatrix, SVector

import LingXiaoBoltzX:
    _is_gpu_backend,
    _is_gpu_patch_type,
    _ka_zeros,
    _ka_adapt,
    _sync_backend,
    _mf_max_fab_dims,
    _gpu_backend_from_grid,
    _gpu_decode_cell_ijk,
    ka_vlasov_stage_update_1d!,
    _gpu_accumulate_subcycle_field_flux!,
    _gpu_accumulate_subcycle_vlasov_flux!,
    _gpu_activate_halo_blocks!,
    _gpu_add_upwind_dissipation_mf!,
    _gpu_add_upwind_sensor_mf!,
    _gpu_advance_electron_pressure_cgl!,
    _gpu_advance_electron_pressure_pe!,
    _gpu_advect_axis!,
    _gpu_apply_brinkman_fields!,
    _gpu_apply_domain_boundaries_E!,
    _gpu_apply_domain_boundaries_fields!,
    _gpu_apply_domain_boundaries_vlasov!,
    _gpu_apply_inertial_screening!,
    _gpu_apply_obstacle_particles!,
    _gpu_apply_subcycle_vlasov_reflux!,
    _gpu_average_down_dg_fields!,
    _gpu_average_down_dg_vlasov!,
    _gpu_bgk_collision_step!,
    _gpu_bgk_etd2rk_stage1!,
    _gpu_bgk_etd2rk_stage2!,
    _gpu_boris_rotation_step!,
    _gpu_build_obstacle_masks,
    _gpu_cgl_pressure_divergence!,
    _gpu_classify_velocity_shells,
    _gpu_compact_patch!,
    _gpu_compute_coulomb_collisions!,
    _gpu_compute_diagnostics_typed,
    _gpu_compute_dougherty_collisions!,
    _gpu_compute_moments!,
    _gpu_compute_multispecies_moments!,
    _gpu_compute_ohm_electric_field!,
    _gpu_compute_pressure_moments!,
    _gpu_copy_patch_blocks!,
    _gpu_copy_vlasov_overlap!,
    _gpu_coulomb_collision_step!,
    _gpu_dougherty_collision_step!,
    _gpu_eval_rpsi_2d!,
    _gpu_eval_rpsi_3d!,
    _gpu_exchange_vlasov_ghosts!,
    _gpu_faraday_cfl_bounds,
    _gpu_fill_background_field!,
    _gpu_fill_coarse_fine_mortar_fields!,
    _gpu_fill_coarse_fine_mortar_vlasov!,
    _gpu_fill_electron_velocity_and_ohm!,
    _gpu_fill_field_ghosts!,
    _gpu_fill_mortar_vlasov_time_interp!,
    _gpu_fused_field_rk_update!,
    _gpu_imex_eval_lv_level!,
    _gpu_initialize_electron_pressure!,
    _gpu_insulating_build_and_solve!,
    _gpu_ion_source_step!,
    _gpu_isotropize_cgl_pressure!,
    _gpu_level_max_B_tot,
    _gpu_mid_patch_blocks!,
    _gpu_moment_preserving_limiter!,
    _gpu_patch_blend3!,
    _gpu_patch_lincomb2!,
    _gpu_prolongate_dg_fields!,
    _gpu_prolongate_vlasov_from_coarse!,
    _gpu_prune_empty_blocks!,
    _gpu_reflux_coarse_fine_fields!,
    _gpu_reflux_coarse_fine_vlasov!,
    _gpu_set_cells_maxwellian!,
    _gpu_snapshot_vlasov_level,
    _gpu_solve_fields_implicit_midpoint!,
    _gpu_solve_imex_velocity_level!,
    _gpu_solve_inertial_helmholtz!,
    _gpu_solve_poisson_1d!,
    _gpu_solve_poisson_amrex!,
    _gpu_solve_poisson_dg_krylov!,
    _gpu_solve_quasineutral!,
    _gpu_spatial_derivative_mf!,
    _gpu_subcell_limiter!,
    _gpu_tag_by_current!,
    _gpu_tag_by_density_gradient!,
    _gpu_tag_by_modal_sensor!,
    _gpu_vlasov_dt_field_bounds,
    _gpu_vlasov_stage_impl!,
    _gpu_write_dg_plotfile,
    _gpu_zhang_shu_limiter!

@inline _is_gpu_backend(::KernelAbstractions.CPU)::Bool = false
@inline _is_gpu_patch_type(::Type{<:PhasePatch{ND, FT, KernelAbstractions.CPU}}) where {ND, FT} = false
@inline _is_gpu_patch_type(::Type{<:PhasePatch{ND, FT, B}}) where {ND, FT, B <: KernelAbstractions.Backend} =
    isconcretetype(B) ? true : nothing

@inline _ka_zeros(backend, ::Type{T}, dims...) where {T} = KernelAbstractions.zeros(backend, T, dims...)
@inline _ka_adapt(backend, x) = Adapt.adapt(backend, x)

include("ka/utils.jl")
include("ka/vlasov_gpu.jl")
include("ka/fields_gpu.jl")
include("ka/physics_amr_gpu.jl")

end # module LingXiaoBoltzXKAExt
