# ==============================================================================
# Hybrid Plasma Dimensionless Normalization & SI Unit Converters
# ==============================================================================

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

to_normalized_velocity(u_si, u::HybridUnits) = u_si / u.vA
to_si_velocity(u_norm, u::HybridUnits) = u_norm * u.vA
to_normalized_length(x_si, u::HybridUnits) = x_si / u.di
to_si_length(x_norm, u::HybridUnits) = x_norm * u.di
to_normalized_time(t_si, u::HybridUnits) = t_si * u.Omega_ci
to_si_time(t_norm, u::HybridUnits) = t_norm / u.Omega_ci
to_normalized_B(B_si, u::HybridUnits) = B_si / u.B0
to_si_B(B_norm, u::HybridUnits) = B_norm * u.B0
to_normalized_E(E_si, u::HybridUnits) = E_si / u.E0
to_si_E(E_norm, u::HybridUnits) = E_norm * u.E0
to_normalized_density(n_si, u::HybridUnits) = n_si / u.n0
to_si_density(n_norm, u::HybridUnits) = n_norm * u.n0
