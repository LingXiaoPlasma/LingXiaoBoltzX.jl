module LingXiaoBoltzXKAIonosphereExt

using Adapt: Adapt
using AMReX: AMReX, n_levels
using IonosphereElectrodynamics:
    dipole_B0, dipole_fac_sample_point, eval_ionosphere_E, ionosphere_field_view, solve_ionosphere!
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, @groupsize, @localmem, @synchronize, @uniform
using LinearAlgebra: cross, dot, norm
using LingXiaoBase: GLLBasis, node_index_3d
using LingXiaoBoltzX: LingXiaoBoltzX,
    DGGrid, DGHybridFields, IonosphereCoupler, PhaseSpaceLevel,
    _choose_wg, _choose_wg_1d, _gpu_backend_from_grid, _gpu_decode_cell_ijk,
    _mf_max_fab_dims, _spatial_coords_of_node, _sync_backend, _with_gpu_stream
using StaticArrays: SVector

import LingXiaoBoltzX:
    _gpu_apply_ionosphere_fields_3d!,
    _gpu_apply_ionosphere_particles_3d!,
    _gpu_update_ionosphere!

const _PHYS_WG = 64

include("ka/ionosphere_gpu.jl")

end # module LingXiaoBoltzXKAIonosphereExt
