# ==============================================================================
# Electron Pressure Closures (:pe, :cgl), Collisional Drag & :inertial Screening
# ==============================================================================

"""
    electron_mobility_tensor(Bx, By, Bz, alpha_e) -> SMatrix{3, 3, Float64, 9}

Analytic inverse of `α_e I + (·) × B`, where `α_e = (m_e / m_i) ν_en > 0`,
encoding parallel, Pedersen, and Hall electron mobilities for arbitrary 3D `B`.
"""
@inline function electron_mobility_tensor(bx::Float64, by::Float64, bz::Float64, alpha_e::Float64)
    alpha_e > 0.0 || throw(ArgumentError("electron_mobility_tensor requires alpha_e > 0"))
    a2 = alpha_e * alpha_e
    b2 = bx * bx + by * by + bz * bz
    inv_d = inv(alpha_e * (a2 + b2))
    return SMatrix{3, 3, Float64, 9}(
        (a2 + bx * bx) * inv_d,
        (by * bx + alpha_e * bz) * inv_d,
        (bz * bx - alpha_e * by) * inv_d,
        (bx * by - alpha_e * bz) * inv_d,
        (a2 + by * by) * inv_d,
        (bz * by + alpha_e * bx) * inv_d,
        (bx * bz + alpha_e * by) * inv_d,
        (by * bz - alpha_e * bx) * inv_d,
        (a2 + bz * bz) * inv_d,
    )
end

electron_mobility_tensor(bx::Real, by::Real, bz::Real, alpha_e::Real) =
    electron_mobility_tensor(Float64(bx), Float64(by), Float64(bz), Float64(alpha_e))

"""
    initialize_electron_pressure!(fields, grid, Te; gamma_e=5/3, electron_model=:isothermal, n_floor=1e-4)

Initialize `Pe` (and `Pe_par`, `Pe_perp` for `:cgl`) across all AMR levels from `n` and `Te`.
"""
function initialize_electron_pressure!(
        fields::DGHybridFields{ND},
        grid::DGGrid{ND},
        Te::Real;
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        n_floor::Real = 1.0e-4,
    ) where {ND}
    if grid.is_gpu
        return _gpu_initialize_electron_pressure!(
            fields, grid, Te;
            gamma_e = gamma_e, electron_model = electron_model, n_floor = n_floor,
        )
    end
    Te_f = Float64(Te)
    ge_f = Float64(gamma_e)
    nf_f = Float64(n_floor)
    nn = fields.n_nodes
    for lev in 0:finest_level(grid)
        L = lev + 1
        AMReX.each_fab(fields.Pe[L]) do mfi, vbx, pe_arr
            n_arr = AMReX.array4(fields.n[L], mfi)
            ppar = AMReX.array4(fields.Pe_par[L], mfi)
            pperp = AMReX.array4(fields.Pe_perp[L], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                nv = max(n_arr[i, j, k, c], nf_f)
                pv = electron_model === :adiabatic ? (Te_f * nv^ge_f) : (Te_f * nv)
                pe_arr[i, j, k, c] = pv
                ppar[i, j, k, c] = Te_f * nv
                pperp[i, j, k, c] = Te_f * nv
            end
        end
    end
    return fields
end

# Compute u_e = u_i - J / n and (when compute_qohm) Q_ohm = (gamma_e - 1) * eta * |J|^2
function _fill_electron_velocity_and_ohm!(
        uex::MF, uey::MF, uez::MF,
        Q_ohm::Union{Nothing, MF},
        fields::DGHybridFields{ND}, lev::Int, n_floor::Float64, ohm_coef::Float64,
        ::Val{GPU} = Val(false),
    ) where {ND, MF <: AMReX.JlMultiFab, GPU}
    if GPU
        return _gpu_fill_electron_velocity_and_ohm!(uex, uey, uez, Q_ohm, fields, lev, n_floor, ohm_coef)
    end
    L = lev + 1
    nn = fields.n_nodes
    AMReX.each_fab(uex) do mfi, vbx, ux_e
        uy_e = AMReX.array4(uey, mfi)
        uz_e = AMReX.array4(uez, mfi)
        ux_i = AMReX.array4(fields.ux[L], mfi)
        uy_i = AMReX.array4(fields.uy[L], mfi)
        uz_i = AMReX.array4(fields.uz[L], mfi)
        jx = AMReX.array4(fields.Jx[L], mfi)
        jy = AMReX.array4(fields.Jy[L], mfi)
        jz = AMReX.array4(fields.Jz[L], mfi)
        n_a = AMReX.array4(fields.n[L], mfi)
        qa = Q_ohm === nothing ? ux_e : AMReX.array4(Q_ohm, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            inv_n = inv(max(n_a[i, j, k, c], n_floor))
            jxv = jx[i, j, k, c]; jyv = jy[i, j, k, c]; jzv = jz[i, j, k, c]
            ux_e[i, j, k, c] = ux_i[i, j, k, c] - jxv * inv_n
            uy_e[i, j, k, c] = uy_i[i, j, k, c] - jyv * inv_n
            uz_e[i, j, k, c] = uz_i[i, j, k, c] - jzv * inv_n
            if Q_ohm !== nothing
                qa[i, j, k, c] = ohm_coef * (jxv * jxv + jyv * jyv + jzv * jzv)
            end
        end
    end
    return nothing
end

@inline function _advect_axis!(
        rhs_A::MF,
        A::MF,
        ue_mf::MF,
        d_tmp::MF,
        basis::GLLBasis{P, Float64},
        geom::G,
        per::NTuple{3, Bool},
        nn::Int,
        vnd::Val{ND},
        vax::Val{AX},
        vg::Val{GPU} = Val(false),
    ) where {ND, AX, P, MF <: AMReX.JlMultiFab, G <: AMReX.JlGeometry, GPU}
    if GPU
        return _gpu_advect_axis!(rhs_A, A, ue_mf, d_tmp, basis, geom, per, nn, vnd, vax)
    end
    _cpu_spatial_derivative_mf!(d_tmp, A, basis, geom, vnd, vax; is_periodic = per, fill_ghosts = false)
    AMReX.each_fab(rhs_A) do mfi, vbx, ra
        da = AMReX.array4(d_tmp, mfi)
        ua = AMReX.array4(ue_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            ra[i, j, k, c] -= ua[i, j, k, c] * da[i, j, k, c]
        end
    end
    return nothing
end

# Compute -u_e · ∇A into rhs_A using SBP-SAT derivatives on MultiFabs
function _advect_scalar_rhs!(
        rhs_A::MF,
        A::MF,
        uex::MF, uey::MF, uez::MF,
        d_tmp::MF,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND, GPU},
        lev::Int,
    ) where {ND, P, MF <: AMReX.JlMultiFab, GPU}
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = P^ND
    vg = Val(GPU)
    _fill_field_ghosts!(A, geom, P, Val(ND), vg; is_periodic = per)
    AMReX.set_val!(rhs_A, 0.0)
    _advect_axis!(rhs_A, A, uex, d_tmp, basis, geom, per, nn, Val(ND), Val(1), vg)
    ND >= 2 && _advect_axis!(rhs_A, A, uey, d_tmp, basis, geom, per, nn, Val(ND), Val(2), vg)
    ND >= 3 && _advect_axis!(rhs_A, A, uez, d_tmp, basis, geom, per, nn, Val(ND), Val(3), vg)
    return nothing
end

"""
    advance_electron_pressure_pe!(fields, basis, grid, dt, lev=0; gamma_e=5/3, eta=0.0, n_sub=2, n_floor=1e-4)

Advance dynamic scalar electron pressure
`∂_t Pe + u_e · ∇Pe + γ_e Pe (∇ · u_e) = (γ_e - 1) η |J|^2`
using SSP-RK2 substeps on AMReX `MultiFab`s with persistent `closure_ws` scratch storage.
"""
function advance_electron_pressure_pe!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        dt::Real,
        lev::Int = 0;
        gamma_e::Real = 5 / 3,
        eta::Real = 0.0,
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
    ) where {ND, P}
    if grid.is_gpu
        return _gpu_advance_electron_pressure_pe!(
            fields, basis, grid, dt, lev;
            gamma_e = gamma_e, eta = eta, n_sub = n_sub, n_floor = n_floor,
        )
    end
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    ge = Float64(gamma_e)
    ohm_coef = (ge - 1.0) * Float64(eta)
    nf = Float64(n_floor)
    dt_sub = Float64(dt) / max(1, n_sub)

    compute_current_density!(fields, basis, grid, lev)
    ws = _get_closure_scratch!(fields, grid, lev, 7)
    uex, uey, uez, div_ue, Q_ohm, Pe0, rhs = ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7]
    _fill_electron_velocity_and_ohm!(uex, uey, uez, Q_ohm, fields, lev, nf, ohm_coef)

    # Precompute ∇ · u_e
    AMReX.set_val!(div_ue, 0.0)
    d_tmp = fields.d1[L]
    _cpu_spatial_derivative_mf!(d_tmp, uex, basis, geom, Val(ND), Val(1); is_periodic = per)
    AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
    if ND >= 2
        _cpu_spatial_derivative_mf!(d_tmp, uey, basis, geom, Val(ND), Val(2); is_periodic = per)
        AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
    end
    if ND >= 3
        _cpu_spatial_derivative_mf!(d_tmp, uez, basis, geom, Val(ND), Val(3); is_periodic = per)
        AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
    end

    Pe = fields.Pe[L]
    for _ in 1:max(1, n_sub)
        AMReX.copy!(Pe0, Pe, 0, 0, nn, 0)
        # Stage 1
        _advect_scalar_rhs!(rhs, Pe, uex, uey, uez, d_tmp, basis, grid, lev)
        AMReX.each_fab(Pe) do mfi, vbx, pa
            ra = AMReX.array4(rhs, mfi)
            da = AMReX.array4(div_ue, mfi)
            qa = AMReX.array4(Q_ohm, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                pv = pa[i, j, k, c]
                pa[i, j, k, c] = max(0.0, pv + dt_sub * (ra[i, j, k, c] - ge * pv * da[i, j, k, c] + qa[i, j, k, c]))
            end
        end
        # Stage 2
        _advect_scalar_rhs!(rhs, Pe, uex, uey, uez, d_tmp, basis, grid, lev)
        AMReX.each_fab(Pe) do mfi, vbx, pa
            p0 = AMReX.array4(Pe0, mfi)
            ra = AMReX.array4(rhs, mfi)
            da = AMReX.array4(div_ue, mfi)
            qa = AMReX.array4(Q_ohm, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                p1 = pa[i, j, k, c]
                pa[i, j, k, c] = max(0.0, 0.5 * p0[i, j, k, c] + 0.5 * (p1 + dt_sub * (ra[i, j, k, c] - ge * p1 * da[i, j, k, c] + qa[i, j, k, c])))
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# CGL Firehose/Mirror Marginal Targets & Relaxation
# ------------------------------------------------------------------------------

@inline function _cgl_marginal_targets(ppar::Float64, pperp::Float64, B2::Float64)
    p_iso = (ppar + 2.0 * pperp) / 3.0
    # 1. Firehose threshold: P_par - P_perp > B^2
    if ppar - pperp > B2
        pperp_t = max(p_iso - B2 / 3.0, 0.0)
        ppar_t = max(3.0 * p_iso - 2.0 * pperp_t, 0.0)
        return ppar_t, pperp_t, true
    end
    # 2. Mirror threshold: 2 P_perp (P_perp - P_par) > B^2 P_par
    if pperp > ppar && 2.0 * pperp * (pperp - ppar) > B2 * ppar
        b = 3.0 * p_iso - B2
        disc = max(b * b + 18.0 * B2 * p_iso, 0.0)
        pperp_t = (b + sqrt(disc)) / 6.0
        ppar_t = max(3.0 * p_iso - 2.0 * pperp_t, 0.0)
        return ppar_t, pperp_t, true
    end
    return ppar, pperp, false
end

"""
    isotropize_cgl_pressure!(fields, grid, dt, lev=0; rate=0.0, mode=:marginal)

Relax CGL electron pressures `(Pe_par, Pe_perp)` toward marginal firehose/mirror stability
(`mode = :marginal`) or full isotropy (`mode = :isotropic`) at exponential rate `rate`,
preserving `Pe = (Pe_par + 2 * Pe_perp) / 3`.
"""
function isotropize_cgl_pressure!(
        fields::DGHybridFields{ND},
        grid::DGGrid{ND},
        dt::Real,
        lev::Int = 0;
        rate::Real = 0.0,
        mode::Symbol = :marginal,
    ) where {ND}
    if grid.is_gpu
        return _gpu_isotropize_cgl_pressure!(fields, grid, dt, lev; rate = rate, mode = mode)
    end
    mode in (:marginal, :isotropic) || throw(ArgumentError("Unsupported cgl_isotropization_mode :$mode"))
    iso = Float64(rate)
    dt_f = Float64(dt)
    (iso <= 0.0 || dt_f <= 0.0) && return nothing

    L = lev + 1
    nn = fields.n_nodes
    has_B0 = fields.has_B0
    is_marginal = mode === :marginal
    decay = exp(-iso * dt_f)
    one_m_decay = -expm1(-iso * dt_f)

    AMReX.each_fab(fields.Pe_par[L]) do mfi, vbx, ppar
        pperp = AMReX.array4(fields.Pe_perp[L], mfi)
        pe = AMReX.array4(fields.Pe[L], mfi)
        bx = AMReX.array4(fields.Bx[L], mfi)
        by = AMReX.array4(fields.By[L], mfi)
        bz = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            p1 = ppar[i, j, k, c]
            p2 = pperp[i, j, k, c]
            if is_marginal
                btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                B2 = btx * btx + bty * bty + btz * btz
                pt1, pt2, unstable = _cgl_marginal_targets(p1, p2, B2)
                if unstable
                    p1 = decay * p1 + one_m_decay * pt1
                    p2 = decay * p2 + one_m_decay * pt2
                end
            else
                piso = (p1 + 2.0 * p2) / 3.0
                p1 = decay * p1 + one_m_decay * piso
                p2 = decay * p2 + one_m_decay * piso
            end
            ppar[i, j, k, c] = p1
            pperp[i, j, k, c] = p2
            pe[i, j, k, c] = (p1 + 2.0 * p2) / 3.0
        end
    end
    return nothing
end

"""
    advance_electron_pressure_cgl!(fields, basis, grid, dt, lev=0; n_sub=2, n_floor=1e-4, isotropization_rate=0.0, isotropization_mode=:marginal)

Advance double-adiabatic (CGL) electron pressures `Pe_par`, `Pe_perp` by advecting
the invariants `A_par = Pe_par B² / n³` and `A_perp = Pe_perp / (n B)` with `u_e`,
plus optional firehose/mirror marginal or isotropic relaxation (`closure_ws` cached).
"""
function advance_electron_pressure_cgl!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        dt::Real,
        lev::Int = 0;
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        isotropization_rate::Real = 0.0,
        isotropization_mode::Symbol = :marginal,
    ) where {ND, P}
    if grid.is_gpu
        return _gpu_advance_electron_pressure_cgl!(
            fields, basis, grid, dt, lev;
            n_sub = n_sub, n_floor = n_floor, isotropization_rate = isotropization_rate,
            isotropization_mode = isotropization_mode,
        )
    end
    L = lev + 1
    nn = fields.n_nodes
    nf = Float64(n_floor)
    dt_sub = Float64(dt) / max(1, n_sub)
    iso = Float64(isotropization_rate)

    compute_current_density!(fields, basis, grid, lev)
    ws = _get_closure_scratch!(fields, grid, lev, 8)
    uex, uey, uez, Apar, Aperp, Bmag, A0, rhs = ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7], ws[8]
    _fill_electron_velocity_and_ohm!(uex, uey, uez, nothing, fields, lev, nf, 0.0)

    has_B0 = fields.has_B0
    AMReX.each_fab(Bmag) do mfi, vbx, bm
        bx = AMReX.array4(fields.Bx[L], mfi)
        by = AMReX.array4(fields.By[L], mfi)
        bz = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz
        na = AMReX.array4(fields.n[L], mfi)
        ppar = AMReX.array4(fields.Pe_par[L], mfi)
        pperp = AMReX.array4(fields.Pe_perp[L], mfi)
        ap = AMReX.array4(Apar, mfi)
        aq = AMReX.array4(Aperp, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
            bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
            btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
            b = max(sqrt(btx * btx + bty * bty + btz * btz), 1.0e-12)
            nv = max(na[i, j, k, c], nf)
            bm[i, j, k, c] = b
            ap[i, j, k, c] = ppar[i, j, k, c] * (b * b) / (nv * nv * nv)
            aq[i, j, k, c] = pperp[i, j, k, c] / (nv * b)
        end
    end

    d_tmp = fields.d1[L]
    for A in (Apar, Aperp)
        for _ in 1:max(1, n_sub)
            AMReX.copy!(A0, A, 0, 0, nn, 0)
            _advect_scalar_rhs!(rhs, A, uex, uey, uez, d_tmp, basis, grid, lev)
            AMReX.saxpy!(A, dt_sub, rhs, 0, 0, nn, 0)
            _advect_scalar_rhs!(rhs, A, uex, uey, uez, d_tmp, basis, grid, lev)
            AMReX.lincomb!(A, 0.5, A0, 0, 0.5, A, 0, 0, nn, 0)
            AMReX.saxpy!(A, 0.5 * dt_sub, rhs, 0, 0, nn, 0)
        end
    end

    # Recover Pe_par, Pe_perp, Pe = (Pe_par + 2 Pe_perp)/3 + optional marginal/isotropic relaxation
    AMReX.each_fab(fields.Pe_par[L]) do mfi, vbx, ppar
        pperp = AMReX.array4(fields.Pe_perp[L], mfi)
        pe = AMReX.array4(fields.Pe[L], mfi)
        bm = AMReX.array4(Bmag, mfi)
        na = AMReX.array4(fields.n[L], mfi)
        ap = AMReX.array4(Apar, mfi)
        aq = AMReX.array4(Aperp, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            b = bm[i, j, k, c]
            nv = max(na[i, j, k, c], nf)
            p1 = max(0.0, ap[i, j, k, c] * (nv * nv * nv) / (b * b))
            p2 = max(0.0, aq[i, j, k, c] * (nv * b))
            ppar[i, j, k, c] = p1
            pperp[i, j, k, c] = p2
            pe[i, j, k, c] = (p1 + 2.0 * p2) / 3.0
        end
    end
    iso > 0.0 && isotropize_cgl_pressure!(fields, grid, dt, lev; rate = iso, mode = isotropization_mode)
    return nothing
end

"""
    cgl_pressure_divergence!(divPx, divPy, divPz, fields, basis, grid, lev=0)

Compute `∇ · P_e` where `P_e = P_perp I + (P_par - P_perp) b̂ b̂` on AMReX `MultiFab`s
using persistent `closure_ws` scratch storage.
"""
function cgl_pressure_divergence!(
        divPx::AMReX.JlMultiFab,
        divPy::AMReX.JlMultiFab,
        divPz::AMReX.JlMultiFab,
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0,
    ) where {ND, P}
    if grid.is_gpu
        return _gpu_cgl_pressure_divergence!(divPx, divPy, divPz, fields, basis, grid, lev)
    end
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    has_B0 = fields.has_B0

    ws = _get_closure_scratch!(fields, grid, lev, 7)
    Pxx, Pxy, Pxz, Pyy, Pyz, Pzz, tmp = ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7]

    AMReX.each_fab(Pxx) do mfi, vbx, pxx
        pxy = AMReX.array4(Pxy, mfi); pxz = AMReX.array4(Pxz, mfi)
        pyy = AMReX.array4(Pyy, mfi); pyz = AMReX.array4(Pyz, mfi); pzz = AMReX.array4(Pzz, mfi)
        bx = AMReX.array4(fields.Bx[L], mfi); by = AMReX.array4(fields.By[L], mfi); bz = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz
        ppar = AMReX.array4(fields.Pe_par[L], mfi)
        pperp = AMReX.array4(fields.Pe_perp[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
            bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
            btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
            b2 = btx * btx + bty * bty + btz * btz
            inv_b2 = b2 > 1.0e-24 ? inv(b2) : 0.0
            dp = (ppar[i, j, k, c] - pperp[i, j, k, c]) * inv_b2
            pq = pperp[i, j, k, c]
            pxx[i, j, k, c] = pq + dp * btx * btx
            pyy[i, j, k, c] = pq + dp * bty * bty
            pzz[i, j, k, c] = pq + dp * btz * btz
            pxy[i, j, k, c] = dp * btx * bty
            pxz[i, j, k, c] = dp * btx * btz
            pyz[i, j, k, c] = dp * bty * btz
        end
    end

    _cpu_spatial_derivative_mf!(divPx, Pxx, basis, geom, Val(ND), Val(1); is_periodic = per)
    _cpu_spatial_derivative_mf!(divPy, Pxy, basis, geom, Val(ND), Val(1); is_periodic = per)
    _cpu_spatial_derivative_mf!(divPz, Pxz, basis, geom, Val(ND), Val(1); is_periodic = per)
    if ND >= 2
        _cpu_spatial_derivative_mf!(tmp, Pxy, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPx, 1.0, tmp, 0, 0, nn, 0)
        _cpu_spatial_derivative_mf!(tmp, Pyy, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPy, 1.0, tmp, 0, 0, nn, 0)
        _cpu_spatial_derivative_mf!(tmp, Pyz, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPz, 1.0, tmp, 0, 0, nn, 0)
    end
    if ND >= 3
        _cpu_spatial_derivative_mf!(tmp, Pxz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPx, 1.0, tmp, 0, 0, nn, 0)
        _cpu_spatial_derivative_mf!(tmp, Pyz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPy, 1.0, tmp, 0, 0, nn, 0)
        _cpu_spatial_derivative_mf!(tmp, Pzz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPz, 1.0, tmp, 0, 0, nn, 0)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# W-Inner-Product Vector :inertial Helmholtz CG Solver & Scalar Screening API
# ------------------------------------------------------------------------------

function _w_dot_mf(
        u::MF1, v::MF2, nw::SVector{NN, Float64}, dot_buf::Base.RefValue{Float64},
    )::Float64 where {NN, MF1 <: AMReX.JlMultiFab, MF2 <: AMReX.JlMultiFab}
    dot_buf[] = 0.0
    AMReX.each_fab(u) do mfi, vbx, ua
        va = AMReX.array4(v, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        s = dot_buf[]
        @inbounds for c in 1:NN, k in rz, j in ry, i in rx
            s += nw[c] * ua[i, j, k, c] * va[i, j, k, c]
        end
        dot_buf[] = s
    end
    return Float64(AMReX.parallel_reduce_sum_real(dot_buf[]))
end

function _w_dot_vec3_mf(
        ux::MF1, uy::MF1, uz::MF1,
        vx::MF2, vy::MF2, vz::MF2,
        nw::SVector{NN, Float64}, dot_buf::Base.RefValue{Float64},
    )::Float64 where {NN, MF1 <: AMReX.JlMultiFab, MF2 <: AMReX.JlMultiFab}
    dot_buf[] = 0.0
    AMReX.each_fab(ux) do mfi, vbx, uxa
        uya = AMReX.array4(uy, mfi); uza = AMReX.array4(uz, mfi)
        vxa = AMReX.array4(vx, mfi); vya = AMReX.array4(vy, mfi); vza = AMReX.array4(vz, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        s = dot_buf[]
        @inbounds for c in 1:NN, k in rz, j in ry, i in rx
            s += nw[c] * (
                uxa[i, j, k, c] * vxa[i, j, k, c] +
                    uya[i, j, k, c] * vya[i, j, k, c] +
                    uza[i, j, k, c] * vza[i, j, k, c]
            )
        end
        dot_buf[] = s
    end
    return Float64(AMReX.parallel_reduce_sum_real(dot_buf[]))
end

function _curl_mf!(
        cx::MF, cy::MF, cz::MF,
        ux::MF, uy::MF, uz::MF,
        d1::MF, d2::MF,
        basis::GLLBasis{P, Float64},
        geom::G,
        per::NTuple{3, Bool},
        nn::Int,
        vnd::Val{ND},
        vg::Val{GPU} = Val(false),
    ) where {ND, P, MF <: AMReX.JlMultiFab, G <: AMReX.JlGeometry, GPU}
    _fill_field_ghosts!(ux, geom, P, vnd, vg; is_periodic = per)
    _fill_field_ghosts!(uy, geom, P, vnd, vg; is_periodic = per)
    _fill_field_ghosts!(uz, geom, P, vnd, vg; is_periodic = per)
    if ND == 2
        _spatial_derivative_mf!(cx, uz, basis, geom, Val(2), Val(2), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(cy, uz, basis, geom, Val(2), Val(1), vg; is_periodic = per, fill_ghosts = false)
        AMReX.scale!(cy, -1.0)
        _spatial_derivative_mf!(d1, uy, basis, geom, Val(2), Val(1), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, ux, basis, geom, Val(2), Val(2), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(cz, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
    else
        _spatial_derivative_mf!(d1, uz, basis, geom, Val(3), Val(2), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, uy, basis, geom, Val(3), Val(3), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(cx, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)

        _spatial_derivative_mf!(d1, ux, basis, geom, Val(3), Val(3), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, uz, basis, geom, Val(3), Val(1), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(cy, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)

        _spatial_derivative_mf!(d1, uy, basis, geom, Val(3), Val(1), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, ux, basis, geom, Val(3), Val(2), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(cz, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
    end
    return nothing
end

@inline function _fill_inertial_coef!(
        coef::MF,
        n_mf::MF,
        me::Float64,
        nf::Float64,
        nn::Int,
    ) where {MF <: AMReX.JlMultiFab}
    AMReX.each_fab(coef) do mfi, vbx, ca
        na = AMReX.array4(n_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            ca[i, j, k, c] = me / max(na[i, j, k, c], nf)
        end
    end
    return nothing
end

function _apply_helmholtz_1d!(
        out::MF,
        u::MF,
        coef::MF,
        t1::MF,
        t2::MF,
        basis::GLLBasis{P, Float64},
        geom::G,
        per::NTuple{3, Bool},
        nn::Int,
    ) where {P, MF <: AMReX.JlMultiFab, G <: AMReX.JlGeometry}
    _cpu_spatial_derivative_mf!(t1, u, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
    AMReX.each_fab(t1) do mfi, vbx, t1a
        ca = AMReX.array4(coef, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            t1a[i, j, k, c] *= ca[i, j, k, c]
        end
    end
    _cpu_spatial_derivative_mf!(t2, t1, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
    AMReX.lincomb!(out, 1.0, u, 0, -1.0, t2, 0, 0, nn, 0)
    return nothing
end

function _apply_helmholtz_nd!(
        ox::MF, oy::MF, oz::MF,
        ux::MF, uy::MF, uz::MF,
        cx::MF, cy::MF, cz::MF,
        coef::MF, d1::MF, d2::MF,
        basis::GLLBasis{P, Float64}, geom::G, per::NTuple{3, Bool},
        nn::Int, vnd::Val{ND},
    ) where {ND, P, MF <: AMReX.JlMultiFab, G <: AMReX.JlGeometry}
    _curl_mf!(cx, cy, cz, ux, uy, uz, d1, d2, basis, geom, per, nn, vnd)
    AMReX.each_fab(cx) do mfi, vbx, cxa
        cya = AMReX.array4(cy, mfi); cza = AMReX.array4(cz, mfi)
        ca = AMReX.array4(coef, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            cv = ca[i, j, k, c]
            cxa[i, j, k, c] *= cv
            cya[i, j, k, c] *= cv
            cza[i, j, k, c] *= cv
        end
    end
    _curl_mf!(ox, oy, oz, cx, cy, cz, d1, d2, basis, geom, per, nn, vnd)
    AMReX.saxpy!(ox, 1.0, ux, 0, 0, nn, 0)
    AMReX.saxpy!(oy, 1.0, uy, 0, 0, nn, 0)
    AMReX.saxpy!(oz, 1.0, uz, 0, 0, nn, 0)
    return nothing
end

function _solve_inertial_helmholtz_1d!(
        fields::DGHybridFields{1},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{1},
        lev::Int,
        me::Float64,
        nf::Float64,
        rtol::Float64,
        maxiter::Int,
    ) where {P}
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nw = spatial_node_weights(basis, Val(1))
    dot_buf = fields.closure_ws.dot_buf

    ws = _get_closure_scratch!(fields, grid, lev, 6)
    coef, r, p, Ap, t1, t2 = ws[1], ws[2], ws[3], ws[4], ws[5], ws[6]
    _fill_inertial_coef!(coef, fields.n[L], me, nf, nn)
    rBy, rBz = fields.rhs_By[L], fields.rhs_Bz[L]
    Ey_mf, Ez_mf = fields.Ey[L], fields.Ez[L]

    for dBc in (rBy, rBz)
        rhs_n2 = _w_dot_mf(dBc, dBc, nw, dot_buf)
        tol_sq = (rtol * rtol) * max(1.0, rhs_n2)
        _apply_helmholtz_1d!(Ap, dBc, coef, t1, t2, basis, geom, per, nn)
        AMReX.lincomb!(r, 1.0, dBc, 0, -1.0, Ap, 0, 0, nn, 0)
        AMReX.copy!(p, r, 0, 0, nn, 0)
        rsold = _w_dot_mf(r, r, nw, dot_buf)
        for _ in 1:maxiter
            rsold <= tol_sq && break
            _apply_helmholtz_1d!(Ap, p, coef, t1, t2, basis, geom, per, nn)
            pAp = _w_dot_mf(p, Ap, nw, dot_buf)
            pAp <= 0.0 && break
            alpha = rsold / pAp
            AMReX.saxpy!(dBc, alpha, p, 0, 0, nn, 0)
            AMReX.saxpy!(r, -alpha, Ap, 0, 0, nn, 0)
            rsnew = _w_dot_mf(r, r, nw, dot_buf)
            rsnew <= tol_sq && break
            beta = rsnew / rsold
            AMReX.lincomb!(p, 1.0, r, 0, beta, p, 0, 0, nn, 0)
            rsold = rsnew
        end
    end

    # Update Ey -= (m_e / n) ∂_x dBz, Ez += (m_e / n) ∂_x dBy
    _cpu_spatial_derivative_mf!(t1, rBz, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
    _cpu_spatial_derivative_mf!(t2, rBy, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
    AMReX.each_fab(Ey_mf) do mfi, vbx, ey_a
        ez_a = AMReX.array4(Ez_mf, mfi)
        ca = AMReX.array4(coef, mfi)
        t1a = AMReX.array4(t1, mfi); t2a = AMReX.array4(t2, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            cv = ca[i, j, k, c]
            ey_a[i, j, k, c] -= cv * t1a[i, j, k, c]
            ez_a[i, j, k, c] += cv * t2a[i, j, k, c]
        end
    end
    return nothing
end

function _solve_inertial_helmholtz_nd!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int,
        me::Float64,
        nf::Float64,
        rtol::Float64,
        maxiter::Int,
    ) where {ND, P}
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nw = spatial_node_weights(basis, Val(ND))
    dot_buf = fields.closure_ws.dot_buf

    ws = _get_closure_scratch!(fields, grid, lev, 13)
    coef = ws[1]
    rx_mf, ry_mf, rz_mf = ws[2], ws[3], ws[4]
    px_mf, py_mf, pz_mf = ws[5], ws[6], ws[7]
    Apx, Apy, Apz = ws[8], ws[9], ws[10]
    cx, cy, cz = ws[11], ws[12], ws[13]
    d1, d2 = fields.d1[L], fields.d2[L]

    _fill_inertial_coef!(coef, fields.n[L], me, nf, nn)
    rBx, rBy, rBz = fields.rhs_Bx[L], fields.rhs_By[L], fields.rhs_Bz[L]
    Ex_mf, Ey_mf, Ez_mf = fields.Ex[L], fields.Ey[L], fields.Ez[L]

    rhs_n2 = _w_dot_vec3_mf(rBx, rBy, rBz, rBx, rBy, rBz, nw, dot_buf)
    tol_sq = (rtol * rtol) * max(1.0, rhs_n2)

    _apply_helmholtz_nd!(Apx, Apy, Apz, rBx, rBy, rBz, cx, cy, cz, coef, d1, d2, basis, geom, per, nn, Val(ND))
    AMReX.lincomb!(rx_mf, 1.0, rBx, 0, -1.0, Apx, 0, 0, nn, 0)
    AMReX.lincomb!(ry_mf, 1.0, rBy, 0, -1.0, Apy, 0, 0, nn, 0)
    AMReX.lincomb!(rz_mf, 1.0, rBz, 0, -1.0, Apz, 0, 0, nn, 0)
    AMReX.copy!(px_mf, rx_mf, 0, 0, nn, 0)
    AMReX.copy!(py_mf, ry_mf, 0, 0, nn, 0)
    AMReX.copy!(pz_mf, rz_mf, 0, 0, nn, 0)

    rsold = _w_dot_vec3_mf(rx_mf, ry_mf, rz_mf, rx_mf, ry_mf, rz_mf, nw, dot_buf)
    for _ in 1:maxiter
        rsold <= tol_sq && break
        _apply_helmholtz_nd!(Apx, Apy, Apz, px_mf, py_mf, pz_mf, cx, cy, cz, coef, d1, d2, basis, geom, per, nn, Val(ND))
        pAp = _w_dot_vec3_mf(px_mf, py_mf, pz_mf, Apx, Apy, Apz, nw, dot_buf)
        pAp <= 0.0 && break
        alpha = rsold / pAp
        AMReX.saxpy!(rBx, alpha, px_mf, 0, 0, nn, 0)
        AMReX.saxpy!(rBy, alpha, py_mf, 0, 0, nn, 0)
        AMReX.saxpy!(rBz, alpha, pz_mf, 0, 0, nn, 0)
        AMReX.saxpy!(rx_mf, -alpha, Apx, 0, 0, nn, 0)
        AMReX.saxpy!(ry_mf, -alpha, Apy, 0, 0, nn, 0)
        AMReX.saxpy!(rz_mf, -alpha, Apz, 0, 0, nn, 0)
        rsnew = _w_dot_vec3_mf(rx_mf, ry_mf, rz_mf, rx_mf, ry_mf, rz_mf, nw, dot_buf)
        rsnew <= tol_sq && break
        beta = rsnew / rsold
        AMReX.lincomb!(px_mf, 1.0, rx_mf, 0, beta, px_mf, 0, 0, nn, 0)
        AMReX.lincomb!(py_mf, 1.0, ry_mf, 0, beta, py_mf, 0, 0, nn, 0)
        AMReX.lincomb!(pz_mf, 1.0, rz_mf, 0, beta, pz_mf, 0, 0, nn, 0)
        rsold = rsnew
    end

    # Update E += (m_e / n) * (∇ × dB)
    _curl_mf!(cx, cy, cz, rBx, rBy, rBz, d1, d2, basis, geom, per, nn, Val(ND))
    AMReX.each_fab(Ex_mf) do mfi, vbx, ex_a
        ey_a = AMReX.array4(Ey_mf, mfi); ez_a = AMReX.array4(Ez_mf, mfi)
        cxa = AMReX.array4(cx, mfi); cya = AMReX.array4(cy, mfi); cza = AMReX.array4(cz, mfi)
        ca = AMReX.array4(coef, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            cv = ca[i, j, k, c]
            ex_a[i, j, k, c] += cv * cxa[i, j, k, c]
            ey_a[i, j, k, c] += cv * cya[i, j, k, c]
            ez_a[i, j, k, c] += cv * cza[i, j, k, c]
        end
    end
    return nothing
end

"""
    _solve_inertial_helmholtz!(fields, basis, grid, lev, electron_mass; n_floor=1e-4, rtol=1e-12, maxiter=128)

Solve `(I + ∇ × ((m_e / n) ∇ ×)) dB = rhs_B` in-place on `fields.rhs_Bx/By/Bz[lev+1]`
using GLL W-inner-product Conjugate Gradient (MPI-safe, zero per-step `MultiFab` allocs
via `closure_ws`), and add `+(m_e / n) (∇ × dB)` into `fields.Ex, Ey, Ez`.
"""
function _solve_inertial_helmholtz!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int,
        electron_mass::Real;
        n_floor::Real = 1.0e-4,
        rtol::Real = 1.0e-12,
        maxiter::Int = 128,
    ) where {ND, P}
    me = Float64(electron_mass)
    me <= 0.0 && return nothing
    if grid.is_gpu
        return _gpu_solve_inertial_helmholtz!(fields, basis, grid, lev, me, Float64(n_floor), Float64(rtol), maxiter)
    end
    if ND == 1
        return _solve_inertial_helmholtz_1d!(fields, basis, grid, lev, me, Float64(n_floor), Float64(rtol), maxiter)
    end
    return _solve_inertial_helmholtz_nd!(fields, basis, grid, lev, me, Float64(n_floor), Float64(rtol), maxiter)
end

# Helper: pack/unpack a single MultiFab's valid cells into a flat Vector{Float64} (for Krylov.jl)
function _mf_to_vec!(v::AbstractVector{Float64}, mf::AMReX.JlMultiFab, nn::Int)
    idx_ref = Ref(0)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        k_idx = idx_ref[]
        @inbounds for k in rz, j in ry, i in rx, c in 1:nn
            k_idx += 1
            v[k_idx] = arr[i, j, k, c]
        end
        idx_ref[] = k_idx
    end
    return v
end

function _vec_to_mf!(mf::AMReX.JlMultiFab, v::AbstractVector{Float64}, nn::Int)
    idx_ref = Ref(0)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        k_idx = idx_ref[]
        @inbounds for k in rz, j in ry, i in rx, c in 1:nn
            k_idx += 1
            arr[i, j, k, c] = v[k_idx]
        end
        idx_ref[] = k_idx
    end
    return mf
end

function _local_mf_len(mf::AMReX.JlMultiFab, nn::Int)::Int
    tot_ref = Ref(0)
    AMReX.each_fab(mf) do _, vbx, _
        rx, ry, rz = AMReX.bounds(vbx)
        tot_ref[] += length(rx) * length(ry) * length(rz) * nn
    end
    return tot_ref[]
end

# Compute SBP-SAT Laplacian ∇²U into lapU on MultiFabs
function _sbp_laplacian_mf!(
        lapU::AMReX.JlMultiFab,
        U::AMReX.JlMultiFab,
        tmp1::AMReX.JlMultiFab,
        tmp2::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND, GPU},
        lev::Int,
    ) where {ND, P, GPU}
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = P^ND
    vg = Val(GPU)
    AMReX.set_val!(lapU, 0.0)
    _fill_field_ghosts!(U, geom, P, Val(ND), vg; is_periodic = per)
    _spatial_derivative_mf!(tmp1, U, basis, geom, Val(ND), Val(1), vg; is_periodic = per, fill_ghosts = false)
    _spatial_derivative_mf!(tmp2, tmp1, basis, geom, Val(ND), Val(1), vg; is_periodic = per, fill_ghosts = true)
    AMReX.saxpy!(lapU, 1.0, tmp2, 0, 0, nn, 0)
    if ND >= 2
        _spatial_derivative_mf!(tmp1, U, basis, geom, Val(ND), Val(2), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(tmp2, tmp1, basis, geom, Val(ND), Val(2), vg; is_periodic = per, fill_ghosts = true)
        AMReX.saxpy!(lapU, 1.0, tmp2, 0, 0, nn, 0)
    end
    if ND >= 3
        _spatial_derivative_mf!(tmp1, U, basis, geom, Val(ND), Val(3), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(tmp2, tmp1, basis, geom, Val(ND), Val(3), vg; is_periodic = per, fill_ghosts = true)
        AMReX.saxpy!(lapU, 1.0, tmp2, 0, 0, nn, 0)
    end
    return nothing
end

"""
    apply_inertial_screening!(E_mf, n_mf, basis, grid, lev, electron_mass; n_floor=1e-4, rtol=1e-10)

Solve the scalar electron-inertia Helmholtz screening equation `(1 - (m_e / n) ∇²) E = E_rhs`
in-place on AMReX `MultiFab` `E_mf` using matrix-free `Krylov.gmres`.
"""
function apply_inertial_screening!(
        E_mf::AMReX.JlMultiFab,
        n_mf::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int,
        electron_mass::Real;
        n_floor::Real = 1.0e-4,
        rtol::Real = 1.0e-10,
    ) where {ND, P}
    me = Float64(electron_mass)
    me <= 0.0 && return nothing
    if grid.is_gpu
        return _gpu_apply_inertial_screening!(E_mf, n_mf, basis, grid, lev, electron_mass; n_floor = n_floor, rtol = rtol)
    end
    nn = P^ND
    nf = Float64(n_floor)
    n_dof = _local_mf_len(E_mf, nn)
    rhs_v = Vector{Float64}(undef, n_dof)
    _mf_to_vec!(rhs_v, E_mf, nn)

    u_mf = allocate_field_mf(grid, lev, nn, 1)
    lap_mf = allocate_field_mf(grid, lev, nn, 1)
    t1 = allocate_field_mf(grid, lev, nn, 1)
    t2 = allocate_field_mf(grid, lev, nn, 1)

    function matvec!(y, x)
        _vec_to_mf!(u_mf, x, nn)
        _sbp_laplacian_mf!(lap_mf, u_mf, t1, t2, basis, grid, lev)
        idx_ref = Ref(0)
        AMReX.each_fab(u_mf) do mfi, vbx, ua
            la = AMReX.array4(lap_mf, mfi)
            na = AMReX.array4(n_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            k_idx = idx_ref[]
            @inbounds for k in rz, j in ry, i in rx, c in 1:nn
                k_idx += 1
                y[k_idx] = ua[i, j, k, c] - (me / max(na[i, j, k, c], nf)) * la[i, j, k, c]
            end
            idx_ref[] = k_idx
        end
        return y
    end

    op = _MatrixFreeOp(n_dof, matvec!)
    sol, _ = _krylov_gmres(op, rhs_v; rtol = rtol, atol = 1.0e-14, itmax = 200)
    _vec_to_mf!(E_mf, sol, nn)
    return nothing
end

# Lightweight matrix-free LinearAlgebra.mul! wrapper for Krylov.jl
struct _MatrixFreeOp{F}
    n::Int
    f!::F
end
Base.size(op::_MatrixFreeOp) = (op.n, op.n)
Base.size(op::_MatrixFreeOp, d::Int) = op.n
Base.eltype(::_MatrixFreeOp) = Float64
LinearAlgebra.mul!(y::AbstractVector, op::_MatrixFreeOp, x::AbstractVector) = op.f!(y, x)
