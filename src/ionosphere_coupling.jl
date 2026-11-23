# ==============================================================================
# 3D Magnetosphere-Ionosphere (MI) Thin-Shell Electrostatic Coupling
# ==============================================================================

"Abstract supertype for height-integrated ionospheric Pedersen/Hall conductance models."
abstract type AbstractConductanceModel end

"Spatially uniform Pedersen (`sigma_P`) and Hall (`sigma_H`) ionospheric conductance."
struct UniformConductance <: AbstractConductanceModel
    sigma_P::Float64
    sigma_H::Float64
end
UniformConductance(sigma_P::Real, sigma_H::Real = 0.0) = UniformConductance(Float64(sigma_P), Float64(sigma_H))

"Solar zenith-angle dependent dayside/nightside EUV ionospheric conductance model."
struct SolarEUVConductance <: AbstractConductanceModel
    sigma_P_day::Float64
    sigma_H_day::Float64
    sigma_P_night::Float64
    sigma_H_night::Float64
    sun_dir::SVector{3, Float64}
    exponent::Float64
end
function SolarEUVConductance(;
        sigma_P_day::Real = 10.0, sigma_H_day::Real = 15.0,
        sigma_P_night::Real = 1.0, sigma_H_night::Real = 0.5,
        sun_dir = (-1.0, 0.0, 0.0), exponent::Real = 0.5,
    )
    s = SVector{3, Float64}(Float64(sun_dir[1]), Float64(sun_dir[2]), Float64(sun_dir[3]))
    return SolarEUVConductance(Float64(sigma_P_day), Float64(sigma_H_day), Float64(sigma_P_night), Float64(sigma_H_night), s / norm(s), Float64(exponent))
end

"User-defined callable ionospheric conductance model `fn(θ, φ, t) -> (Σ_P, Σ_H)`."
struct CustomConductance{F} <: AbstractConductanceModel
    fn::F
end

@inline _eval_cond(m::UniformConductance, θ, φ, r_hat, t) = (m.sigma_P, m.sigma_H)
@inline function _eval_cond(m::SolarEUVConductance, θ, φ, r_hat, t)
    c = max(0.0, dot(r_hat, m.sun_dir))
    return (
        hypot(m.sigma_P_night, m.sigma_P_day * c^m.exponent),
        hypot(m.sigma_H_night, m.sigma_H_day * c^m.exponent),
    )
end
@inline _eval_cond(m::CustomConductance, θ, φ, r_hat, t) = m.fn(θ, φ, t)

"""
    IonosphereCoupler

3D thin-shell ionospheric potential solver on a `(n_theta × n_phi)` spherical shell
at radius `R_iono` coupled to the inner magnetospheric boundary `R_inner`.
Solves `∇_⊥ · (Σ · ∇_⊥ Φ) = J_∥` via `Krylov.gmres` and maps `E = -∇_⊥ Φ` back
onto the inner boundary of the 3D AMReX `MultiFab`s.
"""
mutable struct IonosphereCoupler{C <: AbstractConductanceModel}
    center::SVector{3, Float64}
    R_inner::Float64
    R_iono::Float64
    conductance::C
    n_theta::Int
    n_phi::Int
    theta::Vector{Float64}
    phi::Vector{Float64}
    J_fac::Matrix{Float64}
    Phi_iono::Matrix{Float64}
    E_theta::Matrix{Float64}
    E_phi::Matrix{Float64}
end

function IonosphereCoupler(;
        center = (0.0, 0.0, 0.0),
        R_inner::Real = 2.0,
        R_iono::Real = 1.0,
        conductance::AbstractConductanceModel = UniformConductance(5.0, 0.0),
        n_theta::Int = 16,
        n_phi::Int = 32,
    )
    dθ = π / (n_theta + 1)
    dφ = 2π / n_phi
    theta = [i * dθ for i in 1:n_theta]
    phi = [(j - 1) * dφ for j in 1:n_phi]
    return IonosphereCoupler(
        SVector{3, Float64}(Float64(center[1]), Float64(center[2]), Float64(center[3])),
        Float64(R_inner), Float64(R_iono), conductance, n_theta, n_phi,
        theta, phi,
        zeros(n_theta, n_phi), zeros(n_theta, n_phi),
        zeros(n_theta, n_phi), zeros(n_theta, n_phi),
    )
end

"""
    cross_polar_cap_potential(iono::IonosphereCoupler) -> Float64

Return the Cross Polar Cap Potential (CPCP = `max(Phi_iono) - min(Phi_iono)`).
"""
cross_polar_cap_potential(iono::IonosphereCoupler)::Float64 =
    maximum(iono.Phi_iono) - minimum(iono.Phi_iono)

"""
    update_ionosphere!(iono, fields, basis, grid, t=0.0, lev=0)

Extract field-aligned currents `J_∥` at `r ≈ R_inner` from `fields.Jx, Jy, Jz`,
solve the spherical thin-shell potential equation `∇_⊥ · (Σ · ∇_⊥ Φ) = J_∥`,
and compute ionospheric electric field `(E_theta, E_phi) = -∇_⊥ Φ`.
"""
function update_ionosphere!(
        iono::IonosphereCoupler,
        fields::DGHybridFields{3},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{3},
        t::Real = 0.0,
        lev::Int = 0,
    ) where {P}
    L = lev + 1
    nt, np = iono.n_theta, iono.n_phi
    dθ = π / (nt + 1)
    dφ = 2π / np
    R = iono.R_iono

    compute_current_density!(fields, basis, grid, lev)

    # Sample radial/FAC current near r = R_inner onto (theta, phi) bins
    fill!(iono.J_fac, 0.0)
    counts = zeros(Int, nt, np)
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    dr_shell = max(dx[1], dx[2], dx[3])
    ξx = basis.ξ
    nn = P^3

    AMReX.each_fab(fields.Jx[L]) do mfi, vbx, jx_a
        jy_a = AMReX.array4(fields.Jy[L], mfi)
        jz_a = AMReX.array4(fields.Jz[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, sp in 1:nn
            x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(3))
            rxp = x - iono.center[1]; ryp = y - iono.center[2]; rzp = z - iono.center[3]
            r = sqrt(rxp * rxp + ryp * ryp + rzp * rzp)
            abs(r - iono.R_inner) > dr_shell && continue
            r < 1.0e-12 && continue
            θ = acos(clamp(rzp / r, -1.0, 1.0))
            φ = mod(atan(ryp, rxp), 2π)
            it = clamp(round(Int, θ / dθ), 1, nt)
            ip = clamp(floor(Int, φ / dφ) + 1, 1, np)
            jr = (jx_a[i, j, k, sp] * rxp + jy_a[i, j, k, sp] * ryp + jz_a[i, j, k, sp] * rzp) / r
            iono.J_fac[it, ip] += jr
            counts[it, ip] += 1
        end
    end
    @inbounds for ip in 1:np, it in 1:nt
        counts[it, ip] > 0 && (iono.J_fac[it, ip] /= counts[it, ip])
    end

    # Enforce zero net current for solvability
    iono.J_fac .-= sum(iono.J_fac) / (nt * np)

    # Precompute conductance arrays on shell
    sP = Matrix{Float64}(undef, nt, np)
    sH = Matrix{Float64}(undef, nt, np)
    for ip in 1:np, it in 1:nt
        θ = iono.theta[it]; φ = iono.phi[ip]
        r_hat = SVector{3, Float64}(sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ))
        sP[it, ip], sH[it, ip] = _eval_cond(iono.conductance, θ, φ, r_hat, Float64(t))
    end

    # Solve -∇_⊥ · (Σ · ∇_⊥ Φ) = J_fac matrix-free with Krylov.gmres
    N = nt * np
    rhs = vec(copy(iono.J_fac))
    inv_R2 = inv(R * R)

    function matvec!(y, x)
        Φ = reshape(x, nt, np)
        Y = reshape(y, nt, np)
        mean_x = sum(x) / N
        @inbounds for ip in 1:np, it in 1:nt
            θ = iono.theta[it]
            st = max(sin(θ), 1.0e-6)
            ip_p = ip == np ? 1 : ip + 1
            ip_m = ip == 1 ? np : ip - 1
            Φ_c = Φ[it, ip]
            Φ_tp = it == nt ? Φ_c : Φ[it + 1, ip]
            Φ_tm = it == 1  ? Φ_c : Φ[it - 1, ip]
            Φ_pp = Φ[it, ip_p]; Φ_pm = Φ[it, ip_m]

            d2θ = (Φ_tp - 2.0 * Φ_c + Φ_tm) / (dθ * dθ)
            dθ1 = (Φ_tp - Φ_tm) / (2.0 * dθ)
            d2φ = (Φ_pp - 2.0 * Φ_c + Φ_pm) / (dφ * dφ)
            lap = inv_R2 * (d2θ + (cos(θ) / st) * dθ1 + d2φ / (st * st))
            Y[it, ip] = -sP[it, ip] * lap + mean_x
        end
        return y
    end

    op = _MatrixFreeOp(N, matvec!)
    sol, _ = Krylov.gmres(op, rhs; rtol = 1.0e-8, atol = 1.0e-12, itmax = 300)
    sol .-= sum(sol) / N
    iono.Phi_iono .= reshape(sol, nt, np)

    # Compute E = -∇_⊥ Φ
    @inbounds for ip in 1:np, it in 1:nt
        θ = iono.theta[it]; st = max(sin(θ), 1.0e-6)
        ip_p = ip == np ? 1 : ip + 1; ip_m = ip == 1 ? np : ip - 1
        Φ_tp = it == nt ? iono.Phi_iono[it, ip] : iono.Phi_iono[it + 1, ip]
        Φ_tm = it == 1  ? iono.Phi_iono[it, ip] : iono.Phi_iono[it - 1, ip]
        iono.E_theta[it, ip] = -(Φ_tp - Φ_tm) / (2.0 * R * dθ)
        iono.E_phi[it, ip]   = -(iono.Phi_iono[it, ip_p] - iono.Phi_iono[it, ip_m]) / (2.0 * R * st * dφ)
    end
    return iono
end

"""
    apply_ionosphere_fields_3d!(fields, iono, basis, grid, lev=0)

Map the solved ionospheric electric field `(E_theta, E_phi)` back onto interior
nodes `r <= R_inner` of the 3D AMReX `MultiFab`s `Ex, Ey, Ez`.
"""
function apply_ionosphere_fields_3d!(
        fields::DGHybridFields{3},
        iono::IonosphereCoupler,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{3},
        lev::Int = 0,
    ) where {P}
    L = lev + 1
    nt, np = iono.n_theta, iono.n_phi
    dθ = π / (nt + 1); dφ = 2π / np
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis.ξ
    nn = P^3

    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_a
        ey_a = AMReX.array4(fields.Ey[L], mfi)
        ez_a = AMReX.array4(fields.Ez[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, sp in 1:nn
            x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(3))
            rxp = x - iono.center[1]; ryp = y - iono.center[2]; rzp = z - iono.center[3]
            r = sqrt(rxp * rxp + ryp * ryp + rzp * rzp)
            r > iono.R_inner && continue
            if r < 1.0e-12
                ex_a[i, j, k, sp] = 0.0; ey_a[i, j, k, sp] = 0.0; ez_a[i, j, k, sp] = 0.0
                continue
            end
            θ = acos(clamp(rzp / r, -1.0, 1.0))
            φ = mod(atan(ryp, rxp), 2π)
            it = clamp(round(Int, θ / dθ), 1, nt)
            ip = clamp(floor(Int, φ / dφ) + 1, 1, np)
            et = iono.E_theta[it, ip]; ep = iono.E_phi[it, ip]
            ct = cos(θ); st = sin(θ); cp = cos(φ); sp_φ = sin(φ)
            ex_a[i, j, k, sp] = et * ct * cp - ep * sp_φ
            ey_a[i, j, k, sp] = et * ct * sp_φ + ep * cp
            ez_a[i, j, k, sp] = -et * st
        end
    end
    return nothing
end
