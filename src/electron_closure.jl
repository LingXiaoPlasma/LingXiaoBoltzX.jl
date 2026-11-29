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

# Helper: compute electron velocity u_e = u_i - J / n into 3 MultiFabs
function _fill_electron_velocity!(
        uex::AMReX.JlMultiFab, uey::AMReX.JlMultiFab, uez::AMReX.JlMultiFab,
        fields::DGHybridFields{ND}, lev::Int, n_floor::Float64,
    ) where {ND}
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
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            inv_n = inv(max(n_a[i, j, k, c], n_floor))
            ux_e[i, j, k, c] = ux_i[i, j, k, c] - jx[i, j, k, c] * inv_n
            uy_e[i, j, k, c] = uy_i[i, j, k, c] - jy[i, j, k, c] * inv_n
            uz_e[i, j, k, c] = uz_i[i, j, k, c] - jz[i, j, k, c] * inv_n
        end
    end
    return nothing
end

@inline function _advect_axis!(
        rhs_A::AMReX.JlMultiFab,
        A::AMReX.JlMultiFab,
        ue_mf::AMReX.JlMultiFab,
        d_tmp::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        geom::AMReX.JlGeometry,
        per::NTuple{3, Bool},
        nn::Int,
        vnd::Val{ND},
        vax::Val{AX},
    ) where {ND, AX, P}
    spatial_derivative_mf!(d_tmp, A, basis, geom, vnd, vax; is_periodic = per, fill_ghosts = false)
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
        rhs_A::AMReX.JlMultiFab,
        A::AMReX.JlMultiFab,
        uex::AMReX.JlMultiFab, uey::AMReX.JlMultiFab, uez::AMReX.JlMultiFab,
        d_tmp::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int,
    ) where {ND, P}
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = P^ND
    fill_field_ghosts!(A, geom, P, Val(ND); is_periodic = per)
    AMReX.set_val!(rhs_A, 0.0)
    _advect_axis!(rhs_A, A, uex, d_tmp, basis, geom, per, nn, Val(ND), Val(1))
    ND >= 2 && _advect_axis!(rhs_A, A, uey, d_tmp, basis, geom, per, nn, Val(ND), Val(2))
    ND >= 3 && _advect_axis!(rhs_A, A, uez, d_tmp, basis, geom, per, nn, Val(ND), Val(3))
    return nothing
end

"""
    advance_electron_pressure_pe!(fields, basis, grid, dt, lev=0; gamma_e=5/3, n_sub=2, n_floor=1e-4)

Advance dynamic scalar electron pressure `∂_t Pe + u_e · ∇Pe + γ_e Pe (∇ · u_e) = 0`
using SSP-RK2 substeps on AMReX `MultiFab`s.
"""
function advance_electron_pressure_pe!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        dt::Real,
        lev::Int = 0;
        gamma_e::Real = 5 / 3,
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
    ) where {ND, P}
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    ge = Float64(gamma_e)
    nf = Float64(n_floor)
    dt_sub = Float64(dt) / max(1, n_sub)

    compute_current_density!(fields, basis, grid, lev)
    uex = allocate_field_mf(grid, lev, nn, 1)
    uey = allocate_field_mf(grid, lev, nn, 1)
    uez = allocate_field_mf(grid, lev, nn, 1)
    _fill_electron_velocity!(uex, uey, uez, fields, lev, nf)

    # Precompute ∇ · u_e
    div_ue = allocate_field_mf(grid, lev, nn, 1)
    d_tmp = fields.d1[L]
    spatial_derivative_mf!(d_tmp, uex, basis, geom, Val(ND), Val(1); is_periodic = per)
    AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
    if ND >= 2
        spatial_derivative_mf!(d_tmp, uey, basis, geom, Val(ND), Val(2); is_periodic = per)
        AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
    end
    if ND >= 3
        spatial_derivative_mf!(d_tmp, uez, basis, geom, Val(ND), Val(3); is_periodic = per)
        AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
    end

    Pe = fields.Pe[L]
    Pe0 = allocate_field_mf(grid, lev, nn, 1)
    rhs = allocate_field_mf(grid, lev, nn, 1)

    for _ in 1:max(1, n_sub)
        AMReX.copy!(Pe0, Pe, 0, 0, nn, 0)
        # Stage 1
        _advect_scalar_rhs!(rhs, Pe, uex, uey, uez, d_tmp, basis, grid, lev)
        AMReX.each_fab(Pe) do mfi, vbx, pa
            ra = AMReX.array4(rhs, mfi)
            da = AMReX.array4(div_ue, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                pa[i, j, k, c] = max(0.0, pa[i, j, k, c] + dt_sub * (ra[i, j, k, c] - ge * pa[i, j, k, c] * da[i, j, k, c]))
            end
        end
        # Stage 2
        _advect_scalar_rhs!(rhs, Pe, uex, uey, uez, d_tmp, basis, grid, lev)
        AMReX.each_fab(Pe) do mfi, vbx, pa
            p0 = AMReX.array4(Pe0, mfi)
            ra = AMReX.array4(rhs, mfi)
            da = AMReX.array4(div_ue, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                p1 = pa[i, j, k, c]
                pa[i, j, k, c] = max(0.0, 0.5 * p0[i, j, k, c] + 0.5 * (p1 + dt_sub * (ra[i, j, k, c] - ge * p1 * da[i, j, k, c])))
            end
        end
    end
    return nothing
end

"""
    advance_electron_pressure_cgl!(fields, basis, grid, dt, lev=0; n_sub=2, n_floor=1e-4, isotropization_rate=0.0)

Advance double-adiabatic (CGL) electron pressures `Pe_par`, `Pe_perp` by advecting
the invariants `A_par = Pe_par B² / n³` and `A_perp = Pe_perp / (n B)` with `u_e`,
plus optional firehose/mirror isotropization relaxation.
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
    ) where {ND, P}
    L = lev + 1
    nn = fields.n_nodes
    nf = Float64(n_floor)
    dt_sub = Float64(dt) / max(1, n_sub)
    iso = Float64(isotropization_rate)

    compute_current_density!(fields, basis, grid, lev)
    uex = allocate_field_mf(grid, lev, nn, 1)
    uey = allocate_field_mf(grid, lev, nn, 1)
    uez = allocate_field_mf(grid, lev, nn, 1)
    _fill_electron_velocity!(uex, uey, uez, fields, lev, nf)

    Apar = allocate_field_mf(grid, lev, nn, 1)
    Aperp = allocate_field_mf(grid, lev, nn, 1)
    Bmag = allocate_field_mf(grid, lev, nn, 1)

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

    A0 = allocate_field_mf(grid, lev, nn, 1)
    rhs = allocate_field_mf(grid, lev, nn, 1)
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

    # Recover Pe_par, Pe_perp, Pe = (Pe_par + 2 Pe_perp)/3 + optional isotropization
    decay = iso > 0.0 ? exp(-iso * Float64(dt)) : 1.0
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
            piso = (p1 + 2.0 * p2) / 3.0
            if iso > 0.0
                p1 = piso + (p1 - piso) * decay
                p2 = piso + (p2 - piso) * decay
            end
            ppar[i, j, k, c] = p1
            pperp[i, j, k, c] = p2
            pe[i, j, k, c] = piso
        end
    end
    return nothing
end

"""
    cgl_pressure_divergence!(divPx, divPy, divPz, fields, basis, grid, lev=0)

Compute `∇ · P_e` where `P_e = P_perp I + (P_par - P_perp) b̂ b̂` on AMReX `MultiFab`s.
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
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    has_B0 = fields.has_B0

    # Symmetric tensor components Pxx, Pxy, Pxz, Pyy, Pyz, Pzz
    Pxx = allocate_field_mf(grid, lev, nn, 1)
    Pxy = allocate_field_mf(grid, lev, nn, 1)
    Pxz = allocate_field_mf(grid, lev, nn, 1)
    Pyy = allocate_field_mf(grid, lev, nn, 1)
    Pyz = allocate_field_mf(grid, lev, nn, 1)
    Pzz = allocate_field_mf(grid, lev, nn, 1)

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

    tmp = allocate_field_mf(grid, lev, nn, 1)
    # divPx = ∂Pxx/∂x + ∂Pxy/∂y + ∂Pxz/∂z
    spatial_derivative_mf!(divPx, Pxx, basis, geom, Val(ND), Val(1); is_periodic = per)
    spatial_derivative_mf!(divPy, Pxy, basis, geom, Val(ND), Val(1); is_periodic = per)
    spatial_derivative_mf!(divPz, Pxz, basis, geom, Val(ND), Val(1); is_periodic = per)
    if ND >= 2
        spatial_derivative_mf!(tmp, Pxy, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPx, 1.0, tmp, 0, 0, nn, 0)
        spatial_derivative_mf!(tmp, Pyy, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPy, 1.0, tmp, 0, 0, nn, 0)
        spatial_derivative_mf!(tmp, Pyz, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPz, 1.0, tmp, 0, 0, nn, 0)
    end
    if ND >= 3
        spatial_derivative_mf!(tmp, Pxz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPx, 1.0, tmp, 0, 0, nn, 0)
        spatial_derivative_mf!(tmp, Pyz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPy, 1.0, tmp, 0, 0, nn, 0)
        spatial_derivative_mf!(tmp, Pzz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPz, 1.0, tmp, 0, 0, nn, 0)
    end
    return nothing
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
        grid::DGGrid{ND},
        lev::Int,
    ) where {ND, P}
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = P^ND
    AMReX.set_val!(lapU, 0.0)
    fill_field_ghosts!(U, geom, P, Val(ND); is_periodic = per)
    spatial_derivative_mf!(tmp1, U, basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
    spatial_derivative_mf!(tmp2, tmp1, basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = true)
    AMReX.saxpy!(lapU, 1.0, tmp2, 0, 0, nn, 0)
    if ND >= 2
        spatial_derivative_mf!(tmp1, U, basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(tmp2, tmp1, basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = true)
        AMReX.saxpy!(lapU, 1.0, tmp2, 0, 0, nn, 0)
    end
    if ND >= 3
        spatial_derivative_mf!(tmp1, U, basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(tmp2, tmp1, basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = true)
        AMReX.saxpy!(lapU, 1.0, tmp2, 0, 0, nn, 0)
    end
    return nothing
end

"""
    apply_inertial_screening!(E_mf, n_mf, basis, grid, lev, electron_mass; n_floor=1e-4, rtol=1e-10)

Solve the electron-inertia Helmholtz screening equation `(1 - (m_e / n) ∇²) E = E_rhs`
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
    sol, _ = Krylov.gmres(op, rhs_v; rtol = rtol, atol = 1.0e-14, itmax = 200)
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
