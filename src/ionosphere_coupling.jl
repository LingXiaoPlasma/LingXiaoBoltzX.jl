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
    const particle_bc::Symbol
    const n_ib::FT
    const T_ib::FT
    const couple_every::Int
    const update_per_stage::Bool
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
        cfg.particle_bc,
        FT(cfg.n_ib),
        FT(cfg.T_ib),
        cfg.couple_every,
        cfg.update_per_stage,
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
    grid.is_gpu && return _gpu_update_ionosphere!(iono, fields, basis, grid, t)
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
    grid.is_gpu && return _gpu_apply_ionosphere_fields_3d!(fields, iono, basis, grid, lev)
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

function _fill_tilted_1d!(
        g::Matrix{Float64},
        v_nodes::Matrix{Float64},
        active_mask::BitVector,
        u_d::Float64,
        dv_d::Float64,
        T_ib::Float64,
        wv::SVector{Pv, Float64},
    ) where {Pv}
    T_eff = max(T_ib, 0.15 * (dv_d / Pv)^2)
    inv_2Teff = inv(2.0 * T_eff)
    nv_loc = size(g, 2)
    v_lo = Inf
    v_hi = -Inf
    @inbounds for iv in 1:nv_loc
        active_mask[iv] || continue
        for β in 1:Pv
            v = v_nodes[β, iv]
            v_lo = min(v_lo, v)
            v_hi = max(v_hi, v)
            d = v - u_d
            g[β, iv] = exp(-(d * d) * inv_2Teff)
        end
    end
    if u_d > v_lo && u_d < v_hi
        max_span = max(abs(v_hi - u_d), abs(u_d - v_lo), eps(Float64))
        step_lim = inv(max_span)
        λ = 0.0
        for _ in 1:30
            m0 = 0.0; m1 = 0.0; m2 = 0.0
            @inbounds for iv in 1:nv_loc
                active_mask[iv] || continue
                for β in 1:Pv
                    dv_k = v_nodes[β, iv] - u_d
                    w = wv[β] * g[β, iv] * exp(clamp(λ * dv_k, -40.0, 40.0))
                    m0 += w
                    m1 += w * dv_k
                    m2 += w * dv_k * dv_k
                end
            end
            m0 <= floatmin(Float64) && break
            mean_err = m1 / m0
            abs(mean_err) <= 1.0e-12 && break
            var_v = m2 / m0 - mean_err * mean_err
            var_v <= floatmin(Float64) && break
            λ -= clamp(mean_err / var_v, -step_lim, step_lim)
        end
        @inbounds for iv in 1:nv_loc
            active_mask[iv] || continue
            for β in 1:Pv
                g[β, iv] *= exp(clamp(λ * (v_nodes[β, iv] - u_d), -40.0, 40.0))
            end
        end
    end
    return nothing
end

"""
    apply_ionosphere_particles_3d!(ps, iono, basis_x, basis_v, grid, lev=0)

Enforce the ionospheric inner-boundary particle condition inside `r < iono.r_ib` across
AMR level `lev`:
- `:absorbing`: zero `f` inside `r < iono.r_ib`.
- `:ionosphere`: inject a tilted discrete Maxwellian with exact discrete density
  `iono.n_ib`, temperature `iono.T_ib`, and dipole-mapped ``\\mathbf{E}_{\\text{IB}} \\times \\mathbf{B}_0 / |\\mathbf{B}_0|^2``
  bulk drift (with analytic 3D corotation).
"""
function apply_ionosphere_particles_3d!(
        ps::PhaseSpaceLevel{3, FT_f},
        iono::IonosphereCoupler{FT},
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{3},
        lev::Int = 0,
    ) where {FT_f, FT, P, Pv}
    _is_gpu_ps(ps) && return _gpu_apply_ionosphere_particles_3d!(ps, iono, basis_x, basis_v, grid, lev)
    sol = iono.solver
    frame = sol.frame
    view = ionosphere_field_view(sol)
    omega_corot = view.omega_corot
    has_corot = !iszero(omega_corot)
    r_ib = Float64(iono.r_ib)
    r_ib_sq = r_ib * r_ib
    r_core = Float64(iono.r_core)
    r_taper_hi = min(r_ib, r_core + 0.25 * r_ib)
    r_iono = frame.r_iono
    u_max = Float64(iono.u_max)
    n_ib = Float64(iono.n_ib)
    T_ib = Float64(iono.T_ib)

    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis_x.ξ
    nn = P^3
    cx0, cy0, cz0 = Float64(frame.center[1]), Float64(frame.center[2]), Float64(frame.center[3])

    if iono.particle_bc === :absorbing
        for patch in values(ps.patches)
            patch.n_active == 0 && continue
            coords = patch.block_coords
            f = patch.f
            @inbounds for b in 1:patch.n_active
                ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
                x0 = plo[1] + ci * dx[1]
                y0 = plo[2] + cj * dx[2]
                z0 = plo[3] + ck * dx[3]
                dx_c = clamp(cx0, x0, x0 + dx[1]) - cx0
                dy_c = clamp(cy0, y0, y0 + dx[2]) - cy0
                dz_c = clamp(cz0, z0, z0 + dx[3]) - cz0
                (dx_c * dx_c + dy_c * dy_c + dz_c * dz_c) >= r_ib_sq && continue
                for sp in 1:nn
                    x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(3))
                    ((x - cx0)^2 + (y - cy0)^2 + (z - cz0)^2) < r_ib_sq || continue
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        f[β, γ, δ, sp, b] = zero(FT_f)
                    end
                end
            end
        end
        return nothing
    end

    nvx, nvy, nvz = grid.Nv
    ξv = basis_v.ξ
    wv = SVector{Pv, Float64}(basis_v.w)
    dv1, dv2, dv3 = Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3])
    vmin1, vmin2, vmin3 = Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3])
    Jv = (0.5 * dv1) * (0.5 * dv2) * (0.5 * dv3)

    vx_nodes = zeros(Float64, Pv, max(1, nvx))
    vy_nodes = zeros(Float64, Pv, max(1, nvy))
    vz_nodes = zeros(Float64, Pv, max(1, nvz))
    @inbounds for ivx in 1:nvx, β in 1:Pv
        vx_nodes[β, ivx] = vmin1 + dv1 * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
    end
    @inbounds for ivy in 1:nvy, γ in 1:Pv
        vy_nodes[γ, ivy] = vmin2 + dv2 * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
    end
    @inbounds for ivz in 1:nvz, δ in 1:Pv
        vz_nodes[δ, ivz] = vmin3 + dv3 * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
    end

    gx = zeros(Float64, Pv, max(1, nvx))
    gy = zeros(Float64, Pv, max(1, nvy))
    gz = zeros(Float64, Pv, max(1, nvz))
    act_x = falses(max(1, nvx))
    act_y = falses(max(1, nvy))
    act_z = falses(max(1, nvz))

    for patch in values(ps.patches)
        patch.n_active == 0 && continue
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        ilo, jlo, klo = first(rx), first(ry), first(rz)
        nx, ny = length(rx), length(ry)
        offsets = patch.cell_offsets
        blocks = patch.cell_blocks
        coords = patch.block_coords
        f = patch.f

        @inbounds for ck in rz, cj in ry, ci in rx
            ic = (ci - ilo) + nx * ((cj - jlo) + ny * (ck - klo)) + 1
            r0 = offsets[ic]; r1 = offsets[ic + 1] - 1
            r0 > r1 && continue

            x0 = plo[1] + ci * dx[1]
            y0 = plo[2] + cj * dx[2]
            z0 = plo[3] + ck * dx[3]
            dx_c = clamp(cx0, x0, x0 + dx[1]) - cx0
            dy_c = clamp(cy0, y0, y0 + dx[2]) - cy0
            dz_c = clamp(cz0, z0, z0 + dx[3]) - cz0
            (dx_c * dx_c + dy_c * dy_c + dz_c * dz_c) >= r_ib_sq && continue

            fill!(act_x, false); fill!(act_y, false); fill!(act_z, false)
            for idx_b in r0:r1
                b = blocks[idx_b]
                act_x[Int(coords[4, b])] = true
                act_y[Int(coords[5, b])] = true
                act_z[Int(coords[6, b])] = true
            end

            for sp in 1:nn
                x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(3))
                pos = SVector{3, FT}(FT(x), FT(y), FT(z))
                rv = pos - frame.center
                r = Float64(norm(rv))
                r >= r_ib && continue

                w_core = if r <= r_core || r <= 1.0e-12
                    0.0
                elseif r >= r_taper_hi || r_taper_hi <= r_core
                    1.0
                else
                    s = (r - r_core) / (r_taper_hi - r_core)
                    0.5 * (1.0 - cos(pi * s))
                end

                ux = 0.0; uy = 0.0; uz = 0.0
                if w_core > 0.0 && r > 1.0e-12
                    r_hat = rv / FT(r)
                    r_eff = max(FT(r), r_iono)
                    pos_eff = frame.center + r_eff * r_hat
                    E_conv = eval_ionosphere_E(view, pos_eff)
                    B0 = dipole_B0(frame, pos)
                    E_cor = if has_corot
                        u_cor = cross(omega_corot, rv)
                        -cross(u_cor, B0)
                    else
                        zero(SVector{3, FT})
                    end
                    E_vec = FT(w_core) * (E_conv + E_cor)
                    b2 = Float64(dot(B0, B0))
                    if b2 > 1.0e-30
                        u_vec = cross(E_vec, B0) / FT(b2)
                        ux, uy, uz = Float64(u_vec[1]), Float64(u_vec[2]), Float64(u_vec[3])
                        um = hypot(ux, uy, uz)
                        if um > u_max
                            s_u = u_max / um
                            ux *= s_u; uy *= s_u; uz *= s_u
                        end
                    end
                end

                _fill_tilted_1d!(gx, vx_nodes, act_x, ux, dv1, T_ib, wv)
                _fill_tilted_1d!(gy, vy_nodes, act_y, uy, dv2, T_ib, wv)
                _fill_tilted_1d!(gz, vz_nodes, act_z, uz, dv3, T_ib, wv)

                n_disc = 0.0
                for idx_b in r0:r1
                    b = blocks[idx_b]
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv
                        wzd = wv[δ] * gz[δ, ivz]
                        for γ in 1:Pv
                            wyz = wv[γ] * gy[γ, ivy] * wzd
                            for β in 1:Pv
                                n_disc += wv[β] * gx[β, ivx] * wyz
                            end
                        end
                    end
                end
                n_disc *= Jv
                scale = n_disc > 1.0e-12 ? (n_ib / n_disc) : 0.0

                for idx_b in r0:r1
                    b = blocks[idx_b]
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv
                        gz_v = gz[δ, ivz] * scale
                        for γ in 1:Pv
                            gyz_v = gy[γ, ivy] * gz_v
                            for β in 1:Pv
                                f[β, γ, δ, sp, b] = FT_f(gx[β, ivx] * gyz_v)
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end
