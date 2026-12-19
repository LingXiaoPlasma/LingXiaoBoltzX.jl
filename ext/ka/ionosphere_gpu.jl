# ------------------------------------------------------------------------------
# 3. 3D Ionosphere Coupling (GPU)
# ------------------------------------------------------------------------------

@inline function _gpu_gll_lagrange_weights(ξ::SVector{P, Float64}, x::Float64) where {P}
    return SVector{P, Float64}(
        ntuple(Val(P)) do a
            wa = 1.0
            xa = ξ[a]
            @inbounds for m in 1:P
                m == a && continue
                wa *= (x - ξ[m]) / (xa - ξ[m])
            end
            wa
        end
    )
end

@kernel function _gpu_iono_sample_fac_kernel!(
        jr_acc, cnt_acc,
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(jx_d), @Const(jy_d), @Const(jz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(fac_meta), @Const(filled_mask),
        frame, ξx::SVector{P, Float64},
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        has_B0::Bool, nt::Int, np::Int,
    ) where {P}
    i, j = @index(Global, NTuple)
    @inbounds if i <= nt && j <= np && filled_mask[i, j] == UInt8(0)
        k_lin = (j - 1) * nt + i
        b_iono_mag = fac_meta[4, k_lin]
        if b_iono_mag >= 0.0
            xf1 = fac_meta[1, k_lin]; xf2 = fac_meta[2, k_lin]; xf3 = fac_meta[3, k_lin]
            br_over_b_iono = fac_meta[5, k_lin]
            sx = (xf1 - plo[1]) * inv_dx[1]
            sy = (xf2 - plo[2]) * inv_dx[2]
            sz = (xf3 - plo[3]) * inv_dx[3]
            ci = floor(Int, sx); cj = floor(Int, sy); ck = floor(Int, sz)
            ξ1 = clamp(2.0 * (sx - ci) - 1.0, -1.0, 1.0)
            ξ2 = clamp(2.0 * (sy - cj) - 1.0, -1.0, 1.0)
            ξ3 = clamp(2.0 * (sz - ck) - 1.0, -1.0, 1.0)
            wx = _gpu_gll_lagrange_weights(ξx, ξ1)
            wy = _gpu_gll_lagrange_weights(ξx, ξ2)
            wz = _gpu_gll_lagrange_weights(ξx, ξ3)

            n_fabs = bx_d.n_fabs
            found = false
            for fab in 1:n_fabs
                if !found
                    e = bx_d.entries[fab]
                    nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                    ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
                    if ci >= ilo && ci < ilo + nx && cj >= jlo && cj < jlo + ny && ck >= klo && ck < klo + nz
                        found = true
                        bx_a = e.arr; by_a = by_d.entries[fab].arr; bz_a = bz_d.entries[fab].arr
                        jx_a = jx_d.entries[fab].arr; jy_a = jy_d.entries[fab].arr; jz_a = jz_d.entries[fab].arr
                        b0x_a = b0x_d.entries[fab].arr; b0y_a = b0y_d.entries[fab].arr; b0z_a = b0z_d.entries[fab].arr
                        b1x = 0.0; b1y = 0.0; b1z = 0.0
                        jx = 0.0; jy = 0.0; jz = 0.0
                        b0x = 0.0; b0y = 0.0; b0z = 0.0
                        sp = 0
                        for az in 1:P, ay in 1:P
                            wyz = wy[ay] * wz[az]
                            for ax in 1:P
                                sp += 1
                                wt = wx[ax] * wyz
                                b1x += wt * Float64(bx_a[ci, cj, ck, sp])
                                b1y += wt * Float64(by_a[ci, cj, ck, sp])
                                b1z += wt * Float64(bz_a[ci, cj, ck, sp])
                                jx += wt * Float64(jx_a[ci, cj, ck, sp])
                                jy += wt * Float64(jy_a[ci, cj, ck, sp])
                                jz += wt * Float64(jz_a[ci, cj, ck, sp])
                                if has_B0
                                    b0x += wt * Float64(b0x_a[ci, cj, ck, sp])
                                    b0y += wt * Float64(b0y_a[ci, cj, ck, sp])
                                    b0z += wt * Float64(b0z_a[ci, cj, ck, sp])
                                end
                            end
                        end
                        if !has_B0
                            FT_f = typeof(frame.center[1])
                            b0v = dipole_B0(frame, SVector{3, FT_f}(FT_f(xf1), FT_f(xf2), FT_f(xf3)))
                            b0x = Float64(b0v[1]); b0y = Float64(b0v[2]); b0z = Float64(b0v[3])
                        end
                        bx_t = b0x + b1x; by_t = b0y + b1y; bz_t = b0z + b1z
                        bmag = sqrt(bx_t * bx_t + by_t * by_t + bz_t * bz_t)
                        if bmag > 1.0e-30
                            jpar_fac = (jx * bx_t + jy * by_t + jz * bz_t) / bmag
                            jr = jpar_fac * (b_iono_mag / bmag) * br_over_b_iono
                            jr_acc[i, j] += jr
                            cnt_acc[i, j] += 1.0
                        end
                    end
                end
            end
        end
    end
end

function _gpu_update_ionosphere!(
        iono::IonosphereCoupler{FT}, fields::DGHybridFields{3}, basis::GLLBasis{P, Float64},
        grid::DGGrid{3}, t::Real = 0.0,
    ) where {FT, P}
    sol = iono.solver
    frame = sol.frame
    nt, np = length(sol.theta), length(sol.phi)
    n_pts = nt * np
    nlev = n_levels(grid)
    n_procs = AMReX.parallel_nprocs()
    has_B0 = fields.has_B0
    r_fac = Float64(iono.r_fac)
    ξx = SVector{P, Float64}(basis.ξ)

    filled = falses(nt, np)
    fill!(sol.jr_outward, zero(FT))
    reduce_buf = zeros(Float64, 2 * n_pts)

    fac_meta_h = fill(-1.0, 5, n_pts)
    @inbounds for j in 1:np
        ph = FT(sol.phi[j])
        for i in 1:nt
            in_active = (sol.i_min_N <= i <= sol.i_max_N) || (sol.i_min_S <= i <= sol.i_max_S)
            in_active || continue
            th_i = FT(sol.theta[i])
            valid, x_fac, _, _, b_iono_mag, br_over_b_iono =
                dipole_fac_sample_point(frame, th_i, ph, FT(r_fac))
            valid || continue
            k_lin = (j - 1) * nt + i
            fac_meta_h[1, k_lin] = Float64(x_fac[1])
            fac_meta_h[2, k_lin] = Float64(x_fac[2])
            fac_meta_h[3, k_lin] = Float64(x_fac[3])
            fac_meta_h[4, k_lin] = Float64(b_iono_mag)
            fac_meta_h[5, k_lin] = Float64(br_over_b_iono)
        end
    end

    backend = _gpu_backend_from_grid(grid)
    fac_meta_d = Adapt.adapt(backend, fac_meta_h)
    jr_d = KernelAbstractions.zeros(backend, Float64, nt, np)
    cnt_d = KernelAbstractions.zeros(backend, Float64, nt, np)
    wg = _choose_wg(nt, np, 1)

    _with_gpu_stream(grid; sync_on_exit = false) do
        for lev in (nlev - 1):-1:0
            L = lev + 1
            compute_current_density!(fields, basis, grid, lev)
            geom = AMReX.geometry(grid, lev)
            plo = AMReX.prob_lo_tuple(geom)
            inv_dx = AMReX.inv_cell_sizes(geom)

            fill!(jr_d, 0.0); fill!(cnt_d, 0.0)
            filled_d = Adapt.adapt(backend, UInt8.(filled))
            b0_x_mf = has_B0 ? fields.B0x[L] : fields.Bx[L]
            b0_y_mf = has_B0 ? fields.B0y[L] : fields.By[L]
            b0_z_mf = has_B0 ? fields.B0z[L] : fields.Bz[L]

            _gpu_iono_sample_fac_kernel!(backend, (wg[1], wg[2]))(
                jr_d, cnt_d,
                _mf_desc(fields.Bx[L]), _mf_desc(fields.By[L]), _mf_desc(fields.Bz[L]),
                _mf_desc(fields.Jx[L]), _mf_desc(fields.Jy[L]), _mf_desc(fields.Jz[L]),
                _mf_desc(b0_x_mf), _mf_desc(b0_y_mf), _mf_desc(b0_z_mf),
                fac_meta_d, filled_d, frame, ξx, plo, inv_dx, has_B0, nt, np;
                ndrange = (nt, np),
            )
            AMReX.sync_julia_stream!()
            jr_h = Array(jr_d); cnt_h = Array(cnt_d)
            @inbounds for j in 1:np, i in 1:nt
                k_lin = (j - 1) * nt + i
                reduce_buf[k_lin] = jr_h[i, j]
                reduce_buf[n_pts + k_lin] = cnt_h[i, j]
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
    end

    solve_ionosphere!(sol; t = FT(t))
    iono.initialized = true
    return iono
end

@kernel function _gpu_apply_iono_fields_3d_kernel!(
        @Const(ex_d), @Const(ey_d), @Const(ez_d), @Const(psi_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        view_dev, frame, omega_corot::SVector{3, FT}, has_corot::Bool, has_B0::Bool,
        damp_br::Bool, r_ib::Float64, r_iono::FT, r_core::Float64, r_taper_hi::Float64,
        delta::Float64, ξx::SVector{P, Float64}, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
    ) where {FT, P}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ex_d.n_fabs
        if n_fabs > 0
            mnz = ex_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ex_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    x0 = plo[1] + i * dx[1]; y0 = plo[2] + j * dx[2]; z0 = plo[3] + k * dx[3]
                    cx = clamp(Float64(frame.center[1]), x0, x0 + dx[1]) - Float64(frame.center[1])
                    cy = clamp(Float64(frame.center[2]), y0, y0 + dx[2]) - Float64(frame.center[2])
                    cz = clamp(Float64(frame.center[3]), z0, z0 + dx[3]) - Float64(frame.center[3])
                    if (cx * cx + cy * cy + cz * cz) < r_ib * r_ib
                        ex_a = e.arr; ey_a = ey_d.entries[fab].arr; ez_a = ez_d.entries[fab].arr
                        psi_a = psi_d.entries[fab].arr
                        bx_a = bx_d.entries[fab].arr; by_a = by_d.entries[fab].arr; bz_a = bz_d.entries[fab].arr
                        b0x_a = b0x_d.entries[fab].arr; b0y_a = b0y_d.entries[fab].arr; b0z_a = b0z_d.entries[fab].arr
                        nn = P * P * P
                        for sp in 1:nn
                            x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(3))
                            pos = SVector{3, FT}(FT(x), FT(y), FT(z))
                            rv = pos - frame.center
                            r = Float64(norm(rv))
                            if r < r_ib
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
                                E_vec = if w_core > 0.0
                                    r_eff = max(FT(r), r_iono)
                                    pos_eff = frame.center + r_eff * r_hat
                                    E_conv = eval_ionosphere_E(view_dev, pos_eff)
                                    E_cor = if has_corot
                                        b0_pos = has_B0 ? SVector{3, FT}(FT(b0x_a[i, j, k, sp]), FT(b0y_a[i, j, k, sp]), FT(b0z_a[i, j, k, sp])) :
                                            dipole_B0(frame, pos)
                                        u_cor = cross(omega_corot, rv)
                                        -cross(u_cor, b0_pos)
                                    else
                                        zero(SVector{3, FT})
                                    end
                                    FT(w_core) * (E_conv + E_cor)
                                else
                                    zero(SVector{3, FT})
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
                end
            end
        end
    end
end

function _gpu_apply_ionosphere_fields_3d!(
        fields::DGHybridFields{3}, iono::IonosphereCoupler{FT},
        basis::GLLBasis{P, Float64}, grid::DGGrid{3}, lev::Int = 0,
    ) where {FT, P}
    L = lev + 1
    sol = iono.solver
    frame = sol.frame
    view = ionosphere_field_view(sol)
    backend = _gpu_backend_from_grid(grid)
    view_dev = Adapt.adapt(backend, view)
    omega_corot = SVector{3, FT}(view.omega_corot)
    has_corot = !iszero(omega_corot)
    r_ib = Float64(iono.r_ib); r_iono = FT(frame.r_iono)
    r_core = Float64(iono.r_core); r_taper_hi = min(r_ib, r_core + 0.25 * r_ib)
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom); dx = AMReX.cell_sizes(geom)
    delta = min(r_ib, 1.5 * max(dx[1], dx[2], dx[3]))
    has_B0 = fields.has_B0
    b0x_mf = has_B0 ? fields.B0x[L] : fields.Ex[L]
    b0y_mf = has_B0 ? fields.B0y[L] : fields.Ex[L]
    b0z_mf = has_B0 ? fields.B0z[L] : fields.Ex[L]
    ex_d = _mf_desc(fields.Ex[L])
    ex_d.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(fields.Ex[L])
    _with_gpu_stream(grid; sync_on_exit = false) do
        _gpu_apply_iono_fields_3d_kernel!(backend, _choose_wg(mx, my, mz))(
            ex_d, _mf_desc(fields.Ey[L]), _mf_desc(fields.Ez[L]), _mf_desc(fields.psi[L]),
            _mf_desc(fields.Bx[L]), _mf_desc(fields.By[L]), _mf_desc(fields.Bz[L]),
            _mf_desc(b0x_mf), _mf_desc(b0y_mf), _mf_desc(b0z_mf),
            view_dev, frame, omega_corot, has_corot, has_B0,
            iono.damp_radial_B1, r_ib, r_iono, r_core, r_taper_hi, delta,
            basis.ξ, plo, dx;
            ndrange = (mx, my, mz * ex_d.n_fabs),
        )
    end
    return nothing
end

@kernel function _gpu_iono_particles_absorbing_kernel!(
        f_arr, @Const(coords), frame, ξx::SVector{P, Float64},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, r_ib_sq::Float64,
    ) where {P}
    β, γ, δ, sp, b = @index(Global, NTuple)
    @inbounds begin
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        x0 = plo[1] + ci * dx[1]; y0 = plo[2] + cj * dx[2]; z0 = plo[3] + ck * dx[3]
        cx0 = Float64(frame.center[1]); cy0 = Float64(frame.center[2]); cz0 = Float64(frame.center[3])
        dx_c = clamp(cx0, x0, x0 + dx[1]) - cx0
        dy_c = clamp(cy0, y0, y0 + dx[2]) - cy0
        dz_c = clamp(cz0, z0, z0 + dx[3]) - cz0
        if (dx_c * dx_c + dy_c * dy_c + dz_c * dz_c) < r_ib_sq
            x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(3))
            if ((x - cx0)^2 + (y - cy0)^2 + (z - cz0)^2) < r_ib_sq
                f_arr[β, γ, δ, sp, b] = zero(eltype(f_arr))
            end
        end
    end
end

@inline function _gpu_tilted_1d_lambda(
        act_flags, v_lo::Float64, dv_d::Float64, nv_d::Int, u_d::Float64,
        T_eff::Float64, ξv::SVector{Pv, Float64}, wv::SVector{Pv, Float64},
    )::Float64 where {Pv}
    inv_2T = inv(2.0 * T_eff)
    v_min_act = Inf
    v_max_act = -Inf
    @inbounds for iv in 1:nv_d
        act_flags[iv] || continue
        for β in 1:Pv
            v = v_lo + dv_d * ((iv - 1) + 0.5 * (ξv[β] + 1.0))
            v < v_min_act && (v_min_act = v)
            v > v_max_act && (v_max_act = v)
        end
    end
    (u_d > v_min_act && u_d < v_max_act) || return 0.0
    max_span = max(abs(v_max_act - u_d), abs(u_d - v_min_act), eps(Float64))
    step_lim = inv(max_span)
    λ = 0.0
    @inbounds for _ in 1:30
        m0 = 0.0; m1 = 0.0; m2 = 0.0
        for iv in 1:nv_d
            act_flags[iv] || continue
            for β in 1:Pv
                v = v_lo + dv_d * ((iv - 1) + 0.5 * (ξv[β] + 1.0))
                dv_k = v - u_d
                g0 = exp(-(dv_k * dv_k) * inv_2T + clamp(λ * dv_k, -40.0, 40.0))
                w = wv[β] * g0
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
    return λ
end

@kernel function _gpu_iono_particles_inject_kernel!(
        f_arr, @Const(coords), @Const(offsets), @Const(cblocks),
        view_dev, frame, omega_corot::SVector{3, FT}, has_corot::Bool,
        ξx::SVector{P, Float64}, ξv::SVector{Pv, Float64}, wv::SVector{Pv, Float64},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        vmin::NTuple{3, Float64}, dv::NTuple{3, Float64}, Nv::NTuple{3, Int}, Jv::Float64,
        r_ib::Float64, r_ib_sq::Float64, r_iono::FT, r_core::Float64, r_taper_hi::Float64,
        u_max::Float64, n_ib::Float64, T_ib::Float64,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
    ) where {FT, P, Pv}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))
    sm_z = @localmem Float64 (64,)
    sm_lam = @localmem Float64 (3,)
    act_x = @localmem Bool (128,)
    act_y = @localmem Bool (128,)
    act_z = @localmem Bool (128,)

    FT_f = eltype(f_arr)
    nn = P * P * P
    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        n_sp_cells = length(rx) * length(ry) * length(rz)
        if ic <= n_sp_cells
            r0 = offsets[ic]; r1 = offsets[ic + 1] - 1
            if r0 <= r1
                ci, cj, ck = _gpu_decode_cell_ijk(ic, rx, ry, rz)
                x0 = plo[1] + ci * dx[1]; y0 = plo[2] + cj * dx[2]; z0 = plo[3] + ck * dx[3]
                cx0 = Float64(frame.center[1]); cy0 = Float64(frame.center[2]); cz0 = Float64(frame.center[3])
                dx_c = clamp(cx0, x0, x0 + dx[1]) - cx0
                dy_c = clamp(cy0, y0, y0 + dx[2]) - cy0
                dz_c = clamp(cz0, z0, z0 + dx[3]) - cz0
                if (dx_c * dx_c + dy_c * dy_c + dz_c * dz_c) < r_ib_sq
                    x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(3))
                    rv = SVector{3, FT}(FT(x), FT(y), FT(z)) - frame.center
                    r = Float64(norm(rv))
                    if r < r_ib
                        w_core = if r <= r_core || r <= 1.0e-12
                            0.0
                        elseif r >= r_taper_hi || r_taper_hi <= r_core
                            1.0
                        else
                            s = (r - r_core) / (r_taper_hi - r_core)
                            0.5 * (1.0 - cos(pi * s))
                        end
                        r_hat = r > 1.0e-12 ? (rv / FT(r)) : SVector{3, FT}(zero(FT), zero(FT), one(FT))
                        ux = 0.0; uy = 0.0; uz = 0.0
                        if w_core > 0.0
                            r_eff = max(FT(r), r_iono)
                            pos_eff = frame.center + r_eff * r_hat
                            E_conv = eval_ionosphere_E(view_dev, pos_eff)
                            b0 = dipole_B0(frame, SVector{3, FT}(FT(x), FT(y), FT(z)))
                            E_cor = has_corot ? (-cross(cross(omega_corot, rv), b0)) : zero(SVector{3, FT})
                            E_tot = E_conv + E_cor
                            b0_sq = Float64(dot(b0, b0))
                            if b0_sq > 1.0e-30
                                u_exb = cross(E_tot, b0) / FT(b0_sq)
                                ux = w_core * Float64(u_exb[1])
                                uy = w_core * Float64(u_exb[2])
                                uz = w_core * Float64(u_exb[3])
                                umag = sqrt(ux * ux + uy * uy + uz * uz)
                                if umag > u_max && umag > 0.0
                                    sc = u_max / umag
                                    ux *= sc; uy *= sc; uz *= sc
                                end
                            end
                        end

                        Tx = max(T_ib, 0.15 * (dv[1] / Pv)^2)
                        Ty = max(T_ib, 0.15 * (dv[2] / Pv)^2)
                        Tz = max(T_ib, 0.15 * (dv[3] / Pv)^2)
                        i2Tx = 0.5 / Tx; i2Ty = 0.5 / Ty; i2Tz = 0.5 / Tz

                        stride = r1 - r0 + 1
                        if tid == 1
                            nvx = min(Nv[1], 128); nvy = min(Nv[2], 128); nvz = min(Nv[3], 128)
                            for iv in 1:nvx
                                act_x[iv] = false
                            end
                            for iv in 1:nvy
                                act_y[iv] = false
                            end
                            for iv in 1:nvz
                                act_z[iv] = false
                            end
                            for p in r0:r1
                                b = cblocks[p]
                                ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
                                ivx <= 128 && (act_x[ivx] = true)
                                ivy <= 128 && (act_y[ivy] = true)
                                ivz <= 128 && (act_z[ivz] = true)
                            end
                            sm_lam[1] = _gpu_tilted_1d_lambda(act_x, vmin[1], dv[1], nvx, ux, Tx, ξv, wv)
                            sm_lam[2] = _gpu_tilted_1d_lambda(act_y, vmin[2], dv[2], nvy, uy, Ty, ξv, wv)
                            sm_lam[3] = _gpu_tilted_1d_lambda(act_z, vmin[3], dv[3], nvz, uz, Tz, ξv, wv)
                        end
                        @synchronize
                        λx = sm_lam[1]; λy = sm_lam[2]; λz = sm_lam[3]

                        Pv2 = Pv * Pv; Pv3 = Pv2 * Pv
                        acc_z = 0.0
                        for off in 0:wg:(stride * Pv3 - 1)
                            lidx = off + tid - 1
                            if lidx < stride * Pv3
                                p_off = lidx ÷ Pv3
                                v_lin = lidx - p_off * Pv3
                                δ = v_lin ÷ Pv2 + 1
                                rem_xy = v_lin - (δ - 1) * Pv2
                                γ = rem_xy ÷ Pv + 1
                                β = rem_xy - (γ - 1) * Pv + 1
                                b = cblocks[r0 + p_off]
                                vx = vmin[1] + dv[1] * (Float64(Int(coords[4, b]) - 1) + 0.5 * (ξv[β] + 1.0))
                                vy = vmin[2] + dv[2] * (Float64(Int(coords[5, b]) - 1) + 0.5 * (ξv[γ] + 1.0))
                                vz = vmin[3] + dv[3] * (Float64(Int(coords[6, b]) - 1) + 0.5 * (ξv[δ] + 1.0))
                                ex = exp(
                                    -(vx - ux)^2 * i2Tx + clamp(λx * (vx - ux), -40.0, 40.0) -
                                        (vy - uy)^2 * i2Ty + clamp(λy * (vy - uy), -40.0, 40.0) -
                                        (vz - uz)^2 * i2Tz + clamp(λz * (vz - uz), -40.0, 40.0)
                                )
                                acc_z += (wv[β] * wv[γ] * wv[δ]) * ex
                            end
                        end
                        sm_z[tid] = acc_z * Jv
                        @synchronize
                        red_s = wg ÷ 2
                        while red_s > 0
                            if tid <= red_s
                                sm_z[tid] += sm_z[tid + red_s]
                            end
                            @synchronize
                            red_s ÷= 2
                        end
                        inv_Z = sm_z[1] > 1.0e-30 ? (n_ib / sm_z[1]) : 0.0
                        for off in 0:wg:(stride * Pv3 - 1)
                            lidx = off + tid - 1
                            if lidx < stride * Pv3
                                p_off = lidx ÷ Pv3
                                v_lin = lidx - p_off * Pv3
                                δ = v_lin ÷ Pv2 + 1
                                rem_xy = v_lin - (δ - 1) * Pv2
                                γ = rem_xy ÷ Pv + 1
                                β = rem_xy - (γ - 1) * Pv + 1
                                b = cblocks[r0 + p_off]
                                vx = vmin[1] + dv[1] * (Float64(Int(coords[4, b]) - 1) + 0.5 * (ξv[β] + 1.0))
                                vy = vmin[2] + dv[2] * (Float64(Int(coords[5, b]) - 1) + 0.5 * (ξv[γ] + 1.0))
                                vz = vmin[3] + dv[3] * (Float64(Int(coords[6, b]) - 1) + 0.5 * (ξv[δ] + 1.0))
                                ex = exp(
                                    -(vx - ux)^2 * i2Tx + clamp(λx * (vx - ux), -40.0, 40.0) -
                                        (vy - uy)^2 * i2Ty + clamp(λy * (vy - uy), -40.0, 40.0) -
                                        (vz - uz)^2 * i2Tz + clamp(λz * (vz - uz), -40.0, 40.0)
                                )
                                f_arr[β, γ, δ, sp, b] = FT_f(inv_Z * ex)
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_apply_ionosphere_particles_3d!(
        ps::PhaseSpaceLevel{3, FT_f}, iono::IonosphereCoupler{FT},
        basis_x::GLLBasis{P}, basis_v::GLLBasis{Pv}, grid::DGGrid{3}, lev::Int = 0,
    ) where {FT_f, FT, P, Pv}
    sol = iono.solver
    frame = sol.frame
    r_ib = Float64(iono.r_ib); r_ib_sq = r_ib * r_ib
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom); dx = AMReX.cell_sizes(geom)
    ξx = SVector{P, Float64}(basis_x.ξ)
    nn = P * P * P

    if iono.particle_bc === :absorbing
        _with_gpu_stream(grid; sync_on_exit = false) do
            for patch in ps.patch_list
                patch.n_active == 0 && continue
                wg_blk = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
                _gpu_iono_particles_absorbing_kernel!(patch.backend, wg_blk)(
                    patch.f, patch.block_coords, frame, ξx, plo, dx, r_ib_sq;
                    ndrange = (Pv, Pv, Pv, nn, patch.n_active),
                )
            end
        end
        return nothing
    end

    view = ionosphere_field_view(sol)
    backend = _gpu_backend_from_grid(grid)
    view_dev = Adapt.adapt(backend, view)
    omega_corot = SVector{3, FT}(view.omega_corot)
    has_corot = !iszero(omega_corot)
    r_iono = FT(frame.r_iono); r_core = Float64(iono.r_core)
    r_taper_hi = min(r_ib, r_core + 0.25 * r_ib)
    u_max = Float64(iono.u_max); n_ib = Float64(iono.n_ib); T_ib = Float64(iono.T_ib)
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    wv = SVector{Pv, Float64}(basis_v.w)
    dv = (Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3]))
    vmin = (Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3]))
    Jv = (0.5 * dv[1]) * (0.5 * dv[2]) * (0.5 * dv[3])

    _with_gpu_stream(grid; sync_on_exit = false) do
        for patch in ps.patch_list
            patch.n_active == 0 && continue
            n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
            _gpu_iono_particles_inject_kernel!(patch.backend, _PHYS_WG)(
                patch.f, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
                view_dev, frame, omega_corot, has_corot,
                ξx, ξv, wv, plo, dx, vmin, dv, grid.Nv, Jv,
                r_ib, r_ib_sq, r_iono, r_core, r_taper_hi, u_max, n_ib, T_ib,
                patch.rx, patch.ry, patch.rz;
                ndrange = _PHYS_WG * nn * n_sp_cells,
            )
            _sync_backend(patch.backend)
        end
    end
    return nothing
end


