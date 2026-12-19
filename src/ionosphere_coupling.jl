# ==============================================================================
# 3D Magnetosphere-Ionosphere (MI) Thin-Shell Electrostatic Coupling (Stubs)
# Implemented in `ext/LingXiaoBoltzXIonosphereExt.jl` when `IonosphereElectrodynamics`
# is loaded (and GPU kernels in `ext/LingXiaoBoltzXKAIonosphereExt.jl`).
# ==============================================================================

"""
    IonosphereCoupler(
        cfg::IonosphereConfig;
        r_ib = nothing,
        r_iono = nothing,
        r_fac = nothing,
        r_core = nothing,
        dipole_moment = nothing,
        center = nothing,
    )

3D AMReX thin-shell ionospheric potential adapter wrapping
`IonosphereElectrodynamics.IonosphereSolver` with multi-level GLL total-``\\mathbf{B}``
FAC extraction, MPI reduction across AMReX ranks, and dipole-mapped ``\\mathbf{E}_{\\text{IB}}``
injection on interior `MultiFab` nodes.

Requires `using IonosphereElectrodynamics` to load `LingXiaoBoltzXIonosphereExt`.
"""
mutable struct IonosphereCoupler{FT <: AbstractFloat, C, S}
    const solver::S
    const r_ib::FT
    const r_fac::FT
    const r_core::FT
    const u_max::FT
    const damp_radial_B1::Bool
    const particle_bc::Symbol
    const n_ib::FT
    const T_ib::FT
    const couple_every::Int
    const update_per_stage::Bool
    step_counter::Int
    initialized::Bool
end

IonosphereCoupler(args...; kwargs...) = _iono_ext_missing("IonosphereCoupler")
update_ionosphere!(args...; kwargs...) = _iono_ext_missing("update_ionosphere!")
apply_ionosphere_fields_3d!(args...; kwargs...) = _iono_ext_missing("apply_ionosphere_fields_3d!")
apply_ionosphere_particles_3d!(args...; kwargs...) = _iono_ext_missing("apply_ionosphere_particles_3d!")
