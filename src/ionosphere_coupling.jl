# ==============================================================================
# 3D Magnetosphere-Ionosphere (MI) Thin-Shell Electrostatic Coupling
# ==============================================================================

using IonosphereElectrodynamics:
    IonosphereElectrodynamics,
    AbstractConductanceModel,
    AuroralConductance,
    CustomConductance,
    DipoleFrame,
    IonosphereConfig,
    IonosphereFieldView,
    IonosphereSolver,
    MoenBrekkeEUVConductance,
    SolarEUVConductance,
    UniformConductance,
    cross_polar_cap_potential,
    dipole_B0,
    dipole_fac_sample_point,
    eval_ionosphere_E,
    eval_ionosphere_u_exb,
    ionosphere_field_view,
    reset_ionosphere!,
    solve_ionosphere!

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
[`IonosphereElectrodynamics.IonosphereSolver`](@ref) with multi-level GLL total-``\\mathbf{B}``
FAC extraction, MPI reduction across AMReX ranks, and dipole-mapped ``\\mathbf{E}_{\\text{IB}}``
injection on interior `MultiFab` nodes.
"""
mutable struct IonosphereCoupler{FT <: AbstractFloat, C <: AbstractConductanceModel}
    const solver::IonosphereSolver{FT, C}
    const r_ib::FT
    const r_fac::FT
    const r_core::FT
    const u_max::FT
    const damp_radial_B1::Bool
    const couple_every::Int
    step_counter::Int
    initialized::Bool
end

function IonosphereCoupler(
        cfg::IonosphereConfig{FT_cfg, C};
        r_ib::Union{Nothing, Real} = nothing,
        r_iono::Union{Nothing, Real} = nothing,
        r_fac::Union{Nothing, Real} = nothing,
        r_core::Union{Nothing, Real} = nothing,
        dipole_moment = nothing,
        center = nothing,
    ) where {FT_cfg <: AbstractFloat, C <: AbstractConductanceModel}
    FT = FT_cfg
    r_ib_f = r_ib !== nothing ? FT(r_ib) : (cfg.r_ib !== nothing ? FT(cfg.r_ib) : FT(2.0))
    (isfinite(r_ib_f) && r_ib_f > zero(FT)) ||
        throw(ArgumentError("r_ib must be finite and > 0 (got $r_ib_f)"))

    r_io = r_iono !== nothing ? FT(r_iono) : (cfg.r_iono !== nothing ? FT(cfg.r_iono) : min(one(FT), r_ib_f))
    (isfinite(r_io) && r_io > zero(FT) && r_io <= r_ib_f) ||
        throw(ArgumentError("r_iono ($r_io) must satisfy 0 < r_iono <= r_ib ($r_ib_f)"))

    r_fa = r_fac !== nothing ? FT(r_fac) : (cfg.r_fac !== nothing ? FT(cfg.r_fac) : r_ib_f)
    (isfinite(r_fa) && r_fa >= r_ib_f) ||
        throw(ArgumentError("r_fac ($r_fa) must be finite and >= r_ib ($r_ib_f)"))

    r_co = r_core !== nothing ? FT(r_core) : (cfg.r_core !== nothing ? FT(cfg.r_core) : FT(0.35) * r_ib_f)
    (isfinite(r_co) && zero(FT) <= r_co < r_ib_f) ||
        throw(ArgumentError("r_core ($r_co) must satisfy 0 <= r_core < r_ib ($r_ib_f)"))

    lat_deg = if cfg.lat_boundary_deg !== nothing
        cfg.lat_boundary_deg
    elseif r_io < r_ib_f
        FT(90) - rad2deg(asin(sqrt(r_io / r_ib_f)))
    else
        zero(FT)
    end

    solver = IonosphereSolver(
        cfg;
        r_iono = r_io,
        dipole_moment = dipole_moment,
        center = center,
        lat_boundary_deg = lat_deg,
        FT = FT,
    )

    return IonosphereCoupler{FT, C}(
        solver,
        r_ib_f,
        r_fa,
        r_co,
        FT(cfg.u_max),
        cfg.damp_radial_B1,
        cfg.couple_every,
        0,
        false,
    )
end

IonosphereElectrodynamics.cross_polar_cap_potential(iono::IonosphereCoupler) =
    cross_polar_cap_potential(iono.solver)

function IonosphereElectrodynamics.reset_ionosphere!(iono::IonosphereCoupler)
    reset_ionosphere!(iono.solver)
    iono.step_counter = 0
    iono.initialized = false
    return iono
end

@inline function _gll_lagrange_weights(ξ::SVector{P, Float64}, x::Float64) where {P}
    return SVector{P, Float64}(
        ntuple(Val(P)) do k
            wk = 1.0
            @inbounds for j in 1:P
                j == k && continue
                wk *= (x - ξ[j]) / (ξ[k] - ξ[j])
            end
            wk
        end
    )
end

@inline function _eval_gll_3d(
        arr, ci::Int, cj::Int, ck::Int,
        wx::SVector{P, Float64}, wy::SVector{P, Float64}, wz::SVector{P, Float64},
    ) where {P}
    val = 0.0
    @inbounds for az in 1:P
        wz_a = wz[az]
        for ay in 1:P
            wyz = wy[ay] * wz_a
            for ax in 1:P
                sp = node_index_3d(ax, ay, az, P)
                val += wx[ax] * wyz * Float64(arr[ci, cj, ck, sp])
            end
        end
    end
    return val
end

"""
    update_ionosphere!(iono, fields, basis, grid, t=0.0)

Extract total-``\\mathbf{B}`` field-aligned currents ``J_\\parallel`` at `r = iono.r_fac`
across all AMR levels (finest level winning where overlapping) with MPI reduction,
solve ``\\nabla_h \\cdot (\\boldsymbol{\\Sigma} \\cdot \\nabla_h \\Phi) = J_r^{\\text{outward}}``
via [`IonosphereElectrodynamics.solve_ionosphere!`](@ref), and return `iono`.
"""
function update_ionosphere!(
        iono::IonosphereCoupler{FT},
        fields::DGHybridFields{3},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{3},
        t::Real = 0.0,
    ) where {FT, P}
    sol = iono.solver
    frame = sol.frame
    nt, np = sol.n_theta, sol.n_phi
    nlev = n_levels(grid)

    for lev in 0:(nlev - 1)
        compute_current_density!(fields, basis, grid, lev)
    end

    fill!(sol.jr_outward, zero(FT))
    filled = falses(nt, np)
    n_pts = nt * np
    reduce_buf = zeros(Float64, 2 * n_pts)
    n_procs = AMReX.parallel_nprocs()
    ξx = SVector{P, Float64}(basis.ξ)
    has_B0 = fields.has_B0
    r_fac = Float64(iono.r_fac)

    # Traverse finest -> coarsest so refined patches supply highest-accuracy FAC
    for lev in (nlev - 1):-1:0
        L = lev + 1
        fill!(reduce_buf, 0.0)
        geom = AMReX.geometry(grid, lev)
        plo = AMReX.prob_lo_tuple(geom)
        dx = AMReX.cell_sizes(geom)

        # Collect owning patches on this rank (fast single check per active shell point against each local box)
        AMReX.each_fab(fields.Jx[L]) do mfi, vbx, jx_a
            jy_a = AMReX.array4(fields.Jy[L], mfi)
            jz_a = AMReX.array4(fields.Jz[L], mfi)
            bx_a = AMReX.array4(fields.Bx[L], mfi)
            by_a = AMReX.array4(fields.By[L], mfi)
            bz_a = AMReX.array4(fields.Bz[L], mfi)
            b0x_a = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : jx_a
            b0y_a = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : jx_a
            b0z_a = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : jx_a
            rx, ry, rz = AMReX.bounds(vbx)

            @inbounds for j in 1:np
                ph = FT(sol.phi[j])
                for i in 1:nt
                    filled[i, j] && continue
                    in_active = (sol.i_min_N <= i <= sol.i_max_N) || (sol.i_min_S <= i <= sol.i_max_S)
                    in_active || continue

                    th_i = FT(sol.theta[i])
                    valid, x_fac, _, _, b_iono_mag, br_over_b_iono =
                        dipole_fac_sample_point(frame, th_i, ph, FT(r_fac))
                    valid || continue

                    sx = (Float64(x_fac[1]) - plo[1]) / dx[1]
                    sy = (Float64(x_fac[2]) - plo[2]) / dx[2]
                    sz = (Float64(x_fac[3]) - plo[3]) / dx[3]
                    ci = floor(Int, sx)
                    cj = floor(Int, sy)
                    ck = floor(Int, sz)
                    (ci in rx && cj in ry && ck in rz) || continue

                    ξ1 = clamp(2.0 * (sx - ci) - 1.0, -1.0, 1.0)
                    ξ2 = clamp(2.0 * (sy - cj) - 1.0, -1.0, 1.0)
                    ξ3 = clamp(2.0 * (sz - ck) - 1.0, -1.0, 1.0)
                    wx = _gll_lagrange_weights(ξx, ξ1)
                    wy = _gll_lagrange_weights(ξx, ξ2)
                    wz = _gll_lagrange_weights(ξx, ξ3)

                    jx = _eval_gll_3d(jx_a, ci, cj, ck, wx, wy, wz)
                    jy = _eval_gll_3d(jy_a, ci, cj, ck, wx, wy, wz)
                    jz = _eval_gll_3d(jz_a, ci, cj, ck, wx, wy, wz)
                    b1x = _eval_gll_3d(bx_a, ci, cj, ck, wx, wy, wz)
                    b1y = _eval_gll_3d(by_a, ci, cj, ck, wx, wy, wz)
                    b1z = _eval_gll_3d(bz_a, ci, cj, ck, wx, wy, wz)

                    if has_B0
                        b0x = _eval_gll_3d(b0x_a, ci, cj, ck, wx, wy, wz)
                        b0y = _eval_gll_3d(b0y_a, ci, cj, ck, wx, wy, wz)
                        b0z = _eval_gll_3d(b0z_a, ci, cj, ck, wx, wy, wz)
                    else
                        b0v = dipole_B0(frame, SVector{3, FT}(x_fac[1], x_fac[2], x_fac[3]))
                        b0x, b0y, b0z = Float64(b0v[1]), Float64(b0v[2]), Float64(b0v[3])
                    end

                    bx_t = b0x + b1x
                    by_t = b0y + b1y
                    bz_t = b0z + b1z
                    bmag = sqrt(bx_t * bx_t + by_t * by_t + bz_t * bz_t)
                    bmag > 1.0e-30 || continue

                    jpar_fac = (jx * bx_t + jy * by_t + jz * bz_t) / bmag
                    jr = jpar_fac * (Float64(b_iono_mag) / bmag) * Float64(br_over_b_iono)
                    k_lin = (j - 1) * nt + i
                    reduce_buf[k_lin] += jr
                    reduce_buf[n_pts + k_lin] += 1.0
                end
            end
        end

        if n_procs > 1
            AMReX.parallel_reduce_sum_real_vec!(reduce_buf)
        end

        @inbounds for j in 1:np, i in 1:nt
            filled[i, j] && continue
            k_lin = (j - 1) * nt + i
            cnt = reduce_buf[n_pts + k_lin]
            if cnt > 0.0
                sol.jr_outward[i, j] = FT(reduce_buf[k_lin] / cnt)
                filled[i, j] = true
            end
        end
    end

    solve_ionosphere!(sol; t = FT(t))
    iono.initialized = true
    return iono
end

# Preserve compatibility with explicit 6-arg call `update_ionosphere!(iono, fields, basis, grid, t, lev)`
update_ionosphere!(
    iono::IonosphereCoupler, fields::DGHybridFields{3}, basis::GLLBasis{P, Float64},
    grid::DGGrid{3}, t::Real, lev::Int,
) where {P} = update_ionosphere!(iono, fields, basis, grid, t)

"""
    apply_ionosphere_fields_3d!(fields, iono, basis, grid, lev=0)

Enforce the M-I coupled electric field ``\\mathbf{E}_{\\text{IB}}`` (via
[`IonosphereElectrodynamics.eval_ionosphere_E`](@ref) + analytic 3D corotation),
``\\psi \\to 0``, and optional radial ``B_{1r}`` damping inside `r < iono.r_ib` using a
smooth ``C^1`` interior mollifier across AMR level `lev`.
"""
function apply_ionosphere_fields_3d!(
        fields::DGHybridFields{3},
        iono::IonosphereCoupler{FT},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{3},
        lev::Int = 0,
    ) where {FT, P}
    L = lev + 1
    sol = iono.solver
    frame = sol.frame
    view = ionosphere_field_view(sol)
    omega_corot = view.omega_corot
    has_corot = !iszero(omega_corot)
    r_ib = Float64(iono.r_ib)
    r_iono = frame.r_iono
    r_core = Float64(iono.r_core)
    r_taper_hi = min(r_ib, r_core + 0.25 * r_ib)
    damp_br = iono.damp_radial_B1

    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    delta = min(r_ib, 1.5 * max(dx[1], dx[2], dx[3]))
    ξx = basis.ξ
    nn = P^3

    has_B0 = fields.has_B0

    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_a
        ey_a = AMReX.array4(fields.Ey[L], mfi)
        ez_a = AMReX.array4(fields.Ez[L], mfi)
        psi_a = AMReX.array4(fields.psi[L], mfi)
        bx_a = AMReX.array4(fields.Bx[L], mfi)
        by_a = AMReX.array4(fields.By[L], mfi)
        bz_a = AMReX.array4(fields.Bz[L], mfi)
        b0x_a = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : ex_a
        b0y_a = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : ex_a
        b0z_a = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : ex_a
        rx, ry, rz = AMReX.bounds(vbx)

        @inbounds for k in rz, j in ry, i in rx
            x0 = plo[1] + i * dx[1]
            y0 = plo[2] + j * dx[2]
            z0 = plo[3] + k * dx[3]
            cx = clamp(Float64(frame.center[1]), x0, x0 + dx[1]) - Float64(frame.center[1])
            cy = clamp(Float64(frame.center[2]), y0, y0 + dx[2]) - Float64(frame.center[2])
            cz = clamp(Float64(frame.center[3]), z0, z0 + dx[3]) - Float64(frame.center[3])
            (cx * cx + cy * cy + cz * cz) >= r_ib * r_ib && continue

            for sp in 1:nn
                x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(3))
                pos = SVector{3, FT}(FT(x), FT(y), FT(z))
                rv = pos - frame.center
                r = Float64(norm(rv))
                r >= r_ib && continue

                depth = r_ib - r
                chi = depth >= delta ? 1.0 : 0.5 * (1.0 + cos(pi * ((delta - depth) / delta)))
                w = 1.0 - chi

                w_core = if r <= r_core || r <= 1.0e-12
                    0.0
                elseif r >= r_taper_hi || r_taper_hi <= r_core
                    1.0
                else
                    s = (r - r_core) / (r_taper_hi - r_core)
                    0.5 * (1.0 - cos(pi * s))
                end

                r_hat = r > 1.0e-12 ? (rv / FT(r)) : SVector{3, FT}(zero(FT), zero(FT), one(FT))
                if w_core > 0.0
                    r_eff = max(FT(r), r_iono)
                    pos_eff = frame.center + r_eff * r_hat
                    E_conv = eval_ionosphere_E(view, pos_eff)
                    E_cor = if has_corot
                        b0_pos = has_B0 ? SVector{3, FT}(FT(b0x_a[i, j, k, sp]), FT(b0y_a[i, j, k, sp]), FT(b0z_a[i, j, k, sp])) :
                            dipole_B0(frame, pos)
                        u_cor = cross(omega_corot, rv)
                        -cross(u_cor, b0_pos)
                    else
                        zero(SVector{3, FT})
                    end
                    E_vec = FT(w_core) * (E_conv + E_cor)
                else
                    E_vec = zero(SVector{3, FT})
                end

                ex_a[i, j, k, sp] = w * ex_a[i, j, k, sp] + chi * Float64(E_vec[1])
                ey_a[i, j, k, sp] = w * ey_a[i, j, k, sp] + chi * Float64(E_vec[2])
                ez_a[i, j, k, sp] = w * ez_a[i, j, k, sp] + chi * Float64(E_vec[3])
                psi_a[i, j, k, sp] *= w

                if damp_br && r > 1.0e-12
                    rx_u, ry_u, rz_u = Float64(r_hat[1]), Float64(r_hat[2]), Float64(r_hat[3])
                    br = bx_a[i, j, k, sp] * rx_u + by_a[i, j, k, sp] * ry_u + bz_a[i, j, k, sp] * rz_u
                    c_br = chi * br
                    bx_a[i, j, k, sp] -= c_br * rx_u
                    by_a[i, j, k, sp] -= c_br * ry_u
                    bz_a[i, j, k, sp] -= c_br * rz_u
                end
            end
        end
    end
    return nothing
end
