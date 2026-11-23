# ==============================================================================
# Hybrid Plasma Dimensionless Normalization & SI Unit Converters
# ==============================================================================

"""
    HybridUnits(; B0=1e-9, n0=5e6, m_i=1.67262192369e-27, q_i=1.602176634e-19, mu0=4π*1e-7, T=Float64)

Hybrid plasma Alfvénic normalization container storing reference SI scales:
magnetic field `B0`, density `n0`, ion mass `m_i`, ion charge `q_i`, Alfvén speed `vA`,
ion gyrofrequency `Omega_ci`, ion inertial length `di`, electric field `E0`, current density `J0`,
and magnetic pressure `P0`.
"""
struct HybridUnits{T <: AbstractFloat}
    B0::T
    n0::T
    m_i::T
    q_i::T
    vA::T
    Omega_ci::T
    di::T
    E0::T
    J0::T
    P0::T
end

function HybridUnits(;
        B0::Real = 1.0e-9,
        n0::Real = 5.0e6,
        m_i::Real = 1.67262192369e-27,
        q_i::Real = 1.602176634e-19,
        mu0::Real = 4π * 1.0e-7,
        T::Type{<:AbstractFloat} = Float64,
    )
    B0_T = T(B0); n0_T = T(n0); mi_T = T(m_i); qi_T = T(q_i); mu0_T = T(mu0)
    vA = B0_T / sqrt(mu0_T * n0_T * mi_T)
    Omega_ci = qi_T * B0_T / mi_T
    di = vA / Omega_ci
    E0 = vA * B0_T
    J0 = B0_T / (mu0_T * di)
    P0 = (B0_T^2) / mu0_T
    return HybridUnits{T}(B0_T, n0_T, mi_T, qi_T, vA, Omega_ci, di, E0, J0, P0)
end

"Convert velocity from SI (m/s) to Alfvén-normalized units (`v / vA`)."
to_normalized_velocity(u_si, u::HybridUnits) = u_si / u.vA
"Convert velocity from Alfvén-normalized units to SI (m/s)."
to_si_velocity(u_norm, u::HybridUnits) = u_norm * u.vA
"Convert length from SI (m) to ion-inertial-length units (`x / di`)."
to_normalized_length(x_si, u::HybridUnits) = x_si / u.di
"Convert length from ion-inertial-length units to SI (m)."
to_si_length(x_norm, u::HybridUnits) = x_norm * u.di
"Convert time from SI (s) to inverse ion-gyrofrequency units (`t * Omega_ci`)."
to_normalized_time(t_si, u::HybridUnits) = t_si * u.Omega_ci
"Convert time from inverse ion-gyrofrequency units to SI (s)."
to_si_time(t_norm, u::HybridUnits) = t_norm / u.Omega_ci
"Convert magnetic field from SI (T) to normalized units (`B / B0`)."
to_normalized_B(B_si, u::HybridUnits) = B_si / u.B0
"Convert magnetic field from normalized units to SI (T)."
to_si_B(B_norm, u::HybridUnits) = B_norm * u.B0
"Convert electric field from SI (V/m) to normalized units (`E / E0`)."
to_normalized_E(E_si, u::HybridUnits) = E_si / u.E0
"Convert electric field from normalized units to SI (V/m)."
to_si_E(E_norm, u::HybridUnits) = E_norm * u.E0
"Convert number density from SI (m⁻³) to normalized units (`n / n0`)."
to_normalized_density(n_si, u::HybridUnits) = n_si / u.n0
"Convert number density from normalized units to SI (m⁻³)."
to_si_density(n_norm, u::HybridUnits) = n_norm * u.n0
