# ==============================================================================
# Zero-dependency CPU backend & extension hooks for LingXiaoBoltzX
# (implemented by LingXiaoBoltzXKAExt, LingXiaoBoltzXKrylovExt,
#  LingXiaoBoltzXIonosphereExt, and LingXiaoBoltzXKAIonosphereExt).
# ==============================================================================

"""
    HostBackend()

Zero-dependency default CPU backend token used when `KernelAbstractions` is not loaded.
"""
struct HostBackend end

@inline _is_gpu_backend(::HostBackend)::Bool = false
@inline _is_gpu_backend(::Any)::Bool = true

const _GPU_STREAM_DEPTH = Ref{Int}(0)

@inline function _with_gpu_stream(f::F, grid; sync_on_exit::Bool = false) where {F}
    grid.is_gpu || return f()
    if _GPU_STREAM_DEPTH[] > 0
        res = f()
        sync_on_exit && AMReX.sync_julia_stream!()
        return res
    end
    _GPU_STREAM_DEPTH[] += 1
    try
        return AMReX.with_julia_stream(f; sync_on_exit = sync_on_exit)
    finally
        _GPU_STREAM_DEPTH[] -= 1
    end
end

@inline _is_gpu_mf(mf) = false
@inline _is_gpu_mf(mf::AMReX.JlMultiFabAllocated) = AMReX.is_device_accessible(mf)
@inline _is_gpu_mf(mf::AMReX.JliMultiFabAllocated) = AMReX.is_device_accessible(mf)

@inline function _choose_wg(nx::Int, ny::Int, nz::Int; max_threads::Int = 256)
    wx = min(max(nx, 1), max_threads)
    rem = max_threads ÷ wx
    wy = min(max(ny, 1), max(rem, 1))
    rem2 = max_threads ÷ (wx * wy)
    wz = min(max(nz, 1), max(rem2, 1))
    return (wx, wy, wz)
end

@inline _choose_wg(dims::NTuple{3, Int}; max_threads::Int = 256) =
    _choose_wg(dims[1], dims[2], dims[3]; max_threads = max_threads)

@inline _choose_wg_1d(n::Int; max_threads::Int = 256) = min(max(n, 1), max_threads)

function _ka_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "GPU execution for `LingXiaoBoltzX.$fn` requires `KernelAbstractions` and `Adapt` " *
                "(and `using CUDA` for NVIDIA GPUs) to activate `LingXiaoBoltzXKAExt`.",
        ),
    )
end

function _krylov_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoBoltzX.$fn` requires `Krylov` (`using Krylov`) to activate `LingXiaoBoltzXKrylovExt`.",
        ),
    )
end

function _iono_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoBoltzX.$fn` requires `IonosphereElectrodynamics` (`using IonosphereElectrodynamics`) " *
                "to activate `LingXiaoBoltzXIonosphereExt`.",
        ),
    )
end

_ka_zeros(args...) = _ka_ext_missing("_ka_zeros")
_ka_adapt(args...) = _ka_ext_missing("_ka_adapt")
_sync_backend(args...) = _ka_ext_missing("_sync_backend")
_mf_max_fab_dims(args...) = _ka_ext_missing("_mf_max_fab_dims")
_gpu_backend_from_grid(args...) = _ka_ext_missing("_gpu_backend_from_grid")
_gpu_decode_cell_ijk(args...) = _ka_ext_missing("_gpu_decode_cell_ijk")
ka_vlasov_stage_update_1d!(args...; kwargs...) = _ka_ext_missing("ka_vlasov_stage_update_1d!")

# Krylov hooks (implemented in ext/LingXiaoBoltzXKrylovExt.jl)
_krylov_gmres(args...; kwargs...) = _krylov_ext_missing("_krylov_gmres")
_krylov_gmres_workspace(args...; kwargs...) = _krylov_ext_missing("_krylov_gmres_workspace")
_krylov_gmres_ws_solve!(args...; kwargs...) = _krylov_ext_missing("_krylov_gmres_ws_solve!")
_krylov_gmres_oneshot_solve!(args...; kwargs...) = _krylov_ext_missing("_krylov_gmres_oneshot_solve!")

# Ionosphere configuration wrapper (specialized for IonosphereConfig in LingXiaoBoltzXIonosphereExt)
@inline _wrap_ionosphere_cfg(x) = x

# All GPU extension hook stubs (specialized on concrete types in LingXiaoBoltzXKAExt /
# LingXiaoBoltzXKAIonosphereExt to avoid method overwrites).
for _fn in (
    :_gpu_accumulate_subcycle_field_flux!,
    :_gpu_accumulate_subcycle_vlasov_flux!,
    :_gpu_activate_halo_blocks!,
    :_gpu_add_upwind_dissipation_mf!,
    :_gpu_add_upwind_sensor_mf!,
    :_gpu_advance_electron_pressure_cgl!,
    :_gpu_advance_electron_pressure_pe!,
    :_gpu_advect_axis!,
    :_gpu_apply_brinkman_fields!,
    :_gpu_apply_domain_boundaries_E!,
    :_gpu_apply_domain_boundaries_fields!,
    :_gpu_apply_domain_boundaries_vlasov!,
    :_gpu_apply_inertial_screening!,
    :_gpu_apply_ionosphere_fields_3d!,
    :_gpu_apply_ionosphere_particles_3d!,
    :_gpu_apply_obstacle_particles!,
    :_gpu_apply_subcycle_vlasov_reflux!,
    :_gpu_average_down_dg_fields!,
    :_gpu_average_down_dg_vlasov!,
    :_gpu_bgk_collision_step!,
    :_gpu_bgk_etd2rk_stage1!,
    :_gpu_bgk_etd2rk_stage2!,
    :_gpu_boris_rotation_step!,
    :_gpu_build_obstacle_masks,
    :_gpu_cgl_pressure_divergence!,
    :_gpu_classify_velocity_shells,
    :_gpu_compact_patch!,
    :_gpu_compute_coulomb_collisions!,
    :_gpu_compute_diagnostics_typed,
    :_gpu_compute_dougherty_collisions!,
    :_gpu_compute_moments!,
    :_gpu_compute_multispecies_moments!,
    :_gpu_compute_ohm_electric_field!,
    :_gpu_compute_pressure_moments!,
    :_gpu_copy_patch_blocks!,
    :_gpu_copy_vlasov_overlap!,
    :_gpu_coulomb_collision_step!,
    :_gpu_dougherty_collision_step!,
    :_gpu_eval_rpsi_2d!,
    :_gpu_eval_rpsi_3d!,
    :_gpu_exchange_vlasov_ghosts!,
    :_gpu_faraday_cfl_bounds,
    :_gpu_fill_background_field!,
    :_gpu_fill_coarse_fine_mortar_fields!,
    :_gpu_fill_coarse_fine_mortar_vlasov!,
    :_gpu_fill_electron_velocity_and_ohm!,
    :_gpu_fill_field_ghosts!,
    :_gpu_fill_mortar_vlasov_time_interp!,
    :_gpu_fused_field_rk_update!,
    :_gpu_imex_eval_lv_level!,
    :_gpu_initialize_electron_pressure!,
    :_gpu_insulating_build_and_solve!,
    :_gpu_ion_source_step!,
    :_gpu_isotropize_cgl_pressure!,
    :_gpu_level_max_B_tot,
    :_gpu_mid_patch_blocks!,
    :_gpu_moment_preserving_limiter!,
    :_gpu_patch_blend3!,
    :_gpu_patch_lincomb2!,
    :_gpu_prolongate_dg_fields!,
    :_gpu_prolongate_vlasov_from_coarse!,
    :_gpu_prune_empty_blocks!,
    :_gpu_reflux_coarse_fine_fields!,
    :_gpu_reflux_coarse_fine_vlasov!,
    :_gpu_set_cells_maxwellian!,
    :_gpu_snapshot_vlasov_level,
    :_gpu_solve_fields_implicit_midpoint!,
    :_gpu_solve_imex_velocity_level!,
    :_gpu_solve_inertial_helmholtz!,
    :_gpu_solve_poisson_1d!,
    :_gpu_solve_poisson_amrex!,
    :_gpu_solve_poisson_dg_krylov!,
    :_gpu_solve_quasineutral!,
    :_gpu_spatial_derivative_mf!,
    :_gpu_subcell_limiter!,
    :_gpu_tag_by_current!,
    :_gpu_tag_by_density_gradient!,
    :_gpu_tag_by_modal_sensor!,
    :_gpu_update_ionosphere!,
    :_gpu_vlasov_dt_field_bounds,
    :_gpu_vlasov_stage_impl!,
    :_gpu_write_dg_plotfile,
    :_gpu_zhang_shu_limiter!,
)
    @eval $_fn(args...; kwargs...) = _ka_ext_missing($(string(_fn)))
end
