# ==============================================================================
# CFL Alleviation Steppers: :imex_ark2 (ARS(2,2,2)), :lts (Heun), :boris_strang
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. Exact Rodrigues Rotation & Lagrange Evaluation (for :boris_strang)
# ------------------------------------------------------------------------------

"Apply exact Boris/Rodrigues velocity rotation around `B` for `qm_dt = (q/m) dt`."
@inline function rodrigues_rotate(v::SVector{3, Float64}, B::SVector{3, Float64}, qm_dt::Float64)::SVector{3, Float64}
    bmag = norm(B)
    bmag < 1.0e-15 && return v
    # Boris / exact Rodrigues rotation around b̂ by angle θ = -qm * |B| * dt
    t = (0.5 * qm_dt) .* B
    s = (2.0 / (1.0 + dot(t, t))) .* t
    v_prime = v + cross(v, t)
    return v + cross(v_prime, s)
end

@inline function _lagrange_eval_1d(vals, ξ_nodes::SVector{P, FT}, x::Float64) where {P, FT}
    res = 0.0
    @inbounds for j in 1:P
        xj = Float64(ξ_nodes[j])
        lj = 1.0
        for k in 1:P
            k == j && continue
            xk = Float64(ξ_nodes[k])
            lj *= (x - xk) / (xj - xk)
        end
        res += Float64(vals[j]) * lj
    end
    return res
end

"Compute capped E×B drift velocity `vE` and residual electric field `E_rem = E + vE × B`."
@inline function _exb_drift(E::SVector{3, Float64}, B::SVector{3, Float64}, vE_cap::Float64)
    b2 = dot(B, B)
    if b2 > 1.0e-12
        vE_raw = cross(E, B) / b2
        vE_n = norm(vE_raw)
        vE = vE_n > vE_cap ? (vE_cap / vE_n) * vE_raw : vE_raw
    else
        vE = SVector{3, Float64}(0.0, 0.0, 0.0)
    end
    E_rem = E + cross(vE, B)
    return vE, E_rem
end

function _conserve_mass_patch_cpu!(
        f, f_tmp, coords, wv::SVector{Pv, FT},
        i0::Int, j0::Int, k0::Int,
        nx::Int, ny::Int, nz::Int, nn::Int, n_act::Int,
    ) where {Pv, FT}
    n_src = zeros(Float64, nn, nx, ny, nz)
    n_dst = zeros(Float64, nn, nx, ny, nz)
    @inbounds for b in 1:n_act
        il = Int(coords[1, b]) - i0 + 1
        jl = Int(coords[2, b]) - j0 + 1
        kl = Int(coords[3, b]) - k0 + 1
        for sp in 1:nn
            ss = 0.0; sd = 0.0
            for δ in 1:Pv
                wz = Float64(wv[δ])
                for γ in 1:Pv
                    wyz = Float64(wv[γ]) * wz
                    for β in 1:Pv
                        w = Float64(wv[β]) * wyz
                        ss += w * Float64(f_tmp[β, γ, δ, sp, b])
                        sd += w * Float64(f[β, γ, δ, sp, b])
                    end
                end
            end
            n_src[sp, il, jl, kl] += ss
            n_dst[sp, il, jl, kl] += sd
        end
    end
    scale = ones(FT, nn, nx, ny, nz)
    @inbounds for kl in 1:nz, jl in 1:ny, il in 1:nx, sp in 1:nn
        ns = n_src[sp, il, jl, kl]
        nd = n_dst[sp, il, jl, kl]
        if nd > 1.0e-12 && ns > 1.0e-12
            scale[sp, il, jl, kl] = FT(clamp(ns / nd, 0.85, 1.15))
        end
    end
    @_cpu_batch for b in 1:n_act
        @inbounds begin
            il = Int(coords[1, b]) - i0 + 1
            jl = Int(coords[2, b]) - j0 + 1
            kl = Int(coords[3, b]) - k0 + 1
            for sp in 1:nn
                fac = scale[sp, il, jl, kl]
                fac == one(FT) && continue
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f[β, γ, δ, sp, b] *= fac
                end
            end
        end
    end
    return nothing
end

@inline function _boris_rotate_block!(
        b::Int, f, f_tmp, coords, bidx, em, p,
    )
    bx_a, by_a, bz_a, b0x, b0y, b0z, ex_a, ey_a, ez_a = em
    has_B0, use_exb, vE_cap, ξv, vmin, dv, dv_inv, qm_dt, i0, j0, k0, nvx, nvy, nvz, nn = p
    FT = eltype(f)
    Pv = length(ξv)
    @inbounds begin
        ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
        il = ci - i0 + 1
        jl = cj - j0 + 1
        kl = ck - k0 + 1
        for sp in 1:nn
            B = SVector{3, Float64}(
                bx_a[ci, cj, ck, sp] + (has_B0 ? b0x[ci, cj, ck, sp] : 0.0),
                by_a[ci, cj, ck, sp] + (has_B0 ? b0y[ci, cj, ck, sp] : 0.0),
                bz_a[ci, cj, ck, sp] + (has_B0 ? b0z[ci, cj, ck, sp] : 0.0),
            )
            norm(B) < 1.0e-15 && continue
            vE = if use_exb
                E = SVector{3, Float64}(ex_a[ci, cj, ck, sp], ey_a[ci, cj, ck, sp], ez_a[ci, cj, ck, sp])
                _exb_drift(E, B, vE_cap)[1]
            else
                SVector{3, Float64}(0.0, 0.0, 0.0)
            end
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                v = SVector{3, Float64}(
                    vmin[1] + dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5),
                    vmin[2] + dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5),
                    vmin[3] + dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5),
                )
                # Back-trace characteristic by -dt in E×B frame
                v_src = vE + rodrigues_rotate(v - vE, B, -qm_dt)
                fx = (v_src[1] - vmin[1]) * dv_inv[1]
                fy = (v_src[2] - vmin[2]) * dv_inv[2]
                fz = (v_src[3] - vmin[3]) * dv_inv[3]
                ix_s = floor(Int, fx) + 1
                iy_s = floor(Int, fy) + 1
                iz_s = floor(Int, fz) + 1
                if !(1 <= ix_s <= nvx && 1 <= iy_s <= nvy && 1 <= iz_s <= nvz)
                    f[β, γ, δ, sp, b] = zero(FT)
                    continue
                end
                bs = Int(bidx[ix_s, iy_s, iz_s, il, jl, kl])
                if bs == 0
                    f[β, γ, δ, sp, b] = zero(FT)
                    continue
                end
                ξ1 = 2.0 * (fx - (ix_s - 1)) - 1.0
                ξ2 = 2.0 * (fy - (iy_s - 1)) - 1.0
                ξ3 = 2.0 * (fz - (iz_s - 1)) - 1.0
                w1 = ntuple(
                    j -> begin
                        xj = Float64(ξv[j]); lj = 1.0
                        for k in 1:Pv
                            k == j && continue; lj *= (ξ1 - Float64(ξv[k])) / (xj - Float64(ξv[k]))
                        end
                        lj
                    end, Val(Pv)
                )
                w2 = ntuple(
                    j -> begin
                        xj = Float64(ξv[j]); lj = 1.0
                        for k in 1:Pv
                            k == j && continue; lj *= (ξ2 - Float64(ξv[k])) / (xj - Float64(ξv[k]))
                        end
                        lj
                    end, Val(Pv)
                )
                w3 = ntuple(
                    j -> begin
                        xj = Float64(ξv[j]); lj = 1.0
                        for k in 1:Pv
                            k == j && continue; lj *= (ξ3 - Float64(ξv[k])) / (xj - Float64(ξv[k]))
                        end
                        lj
                    end, Val(Pv)
                )
                val = 0.0
                for k3 in 1:Pv
                    s2 = 0.0
                    for k2 in 1:Pv
                        s1 = 0.0
                        for k1 in 1:Pv
                            s1 += w1[k1] * Float64(f_tmp[k1, k2, k3, sp, bs])
                        end
                        s2 += w2[k2] * s1
                    end
                    val += w3[k3] * s2
                end
                f[β, γ, δ, sp, b] = FT(val)
            end
        end
    end
    return nothing
end

function _boris_rotate_patch_cpu!(
        f, f_tmp, coords, bidx,
        bx_a, by_a, bz_a, b0x, b0y, b0z, has_B0::Bool,
        ex_a, ey_a, ez_a, use_exb::Bool, vE_cap::Float64,
        ξv::SVector{Pv, FT}, vmin::SVector{3, Float64}, dv::SVector{3, Float64}, dv_inv::SVector{3, Float64},
        qm_dt::Float64, i0::Int, j0::Int, k0::Int,
        nvx::Int, nvy::Int, nvz::Int, nn::Int, n_act::Int,
    ) where {Pv, FT}
    em = (bx_a, by_a, bz_a, b0x, b0y, b0z, ex_a, ey_a, ez_a)
    p = (has_B0, use_exb, vE_cap, ξv, vmin, dv, dv_inv, qm_dt, i0, j0, k0, nvx, nvy, nvz, nn)
    @_cpu_batch for b in 1:n_act
        _boris_rotate_block!(b, f, f_tmp, coords, bidx, em, p)
    end
    return nothing
end

@inline function _bspline3_weights(t::FT) where {FT}
    om = one(FT) - t
    t2 = t * t
    t3 = t2 * t
    inv6 = FT(1 / 6)
    return (
        om * om * om * inv6,
        (FT(3) * t3 - FT(6) * t2 + FT(4)) * inv6,
        (-FT(3) * t3 + FT(3) * t2 + FT(3) * t + one(FT)) * inv6,
        t3 * inv6,
    )
end

@inline function _bspline_prefilter_1d!(v::Vector{FT}, wc::Vector{FT}, n::Int) where {FT}
    @inbounds begin
        wc[1] = zero(FT)
        four = FT(4)
        six = FT(6)
        one_ft = one(FT)
        for i in 2:(n - 1)
            denom = four - wc[i - 1]
            wc[i] = one_ft / denom
            v[i] = (six * v[i] - v[i - 1]) / denom
        end
        for i in (n - 1):-1:2
            v[i] -= wc[i] * v[i + 1]
        end
    end
    return nothing
end

function _bspline_prefilter_3d!(c::Array{FT, 3}, line::Vector{FT}, wc::Vector{FT}) where {FT}
    nx, ny, nz = size(c)
    @inbounds for k in 1:nz, j in 1:ny
        for i in 1:nx
            line[i] = c[i, j, k]
        end
        _bspline_prefilter_1d!(line, wc, nx)
        for i in 1:nx
            c[i, j, k] = line[i]
        end
    end
    @inbounds for k in 1:nz, i in 1:nx
        for j in 1:ny
            line[j] = c[i, j, k]
        end
        _bspline_prefilter_1d!(line, wc, ny)
        for j in 1:ny
            c[i, j, k] = line[j]
        end
    end
    @inbounds for j in 1:ny, i in 1:nx
        for k in 1:nz
            line[k] = c[i, j, k]
        end
        _bspline_prefilter_1d!(line, wc, nz)
        for k in 1:nz
            c[i, j, k] = line[k]
        end
    end
    return nothing
end

function _boris_rotate_patch_qmsl_pv2_cpu!(
        f::Array{FT, 5}, f_tmp::Array{FT, 5}, bidx::Array{Int32, 6},
        bx_a, by_a, bz_a, b0x, b0y, b0z, has_B0::Bool,
        ex_a, ey_a, ez_a, use_exb::Bool, vE_cap::Float64,
        vmin::SVector{3, Float64}, dv::SVector{3, Float64}, dv_inv::SVector{3, Float64},
        qm_dt::Float64, i0::Int, j0::Int, k0::Int,
        nx::Int, ny::Int, nz::Int, nvx::Int, nvy::Int, nvz::Int, nn::Int,
        conserve_mass::Bool,
    ) where {FT}
    n_cells = nx * ny * nz
    nxy = nx * ny
    vmin1, vmin2, vmin3 = vmin[1], vmin[2], vmin[3]
    dv1, dv2, dv3 = dv[1], dv[2], dv[3]
    dvi1, dvi2, dvi3 = dv_inv[1], dv_inv[2], dv_inv[3]
    nvx_f, nvy_f, nvz_f = Float64(nvx), Float64(nvy), Float64(nvz)
    nmax = max(nvx, nvy, nvz) + 1
    nt = Threads.maxthreadid()

    orig_t = [zeros(FT, nvx + 1, nvy + 1, nvz + 1, nn) for _ in 1:nt]
    cnt_t = [zeros(UInt8, nvx + 1, nvy + 1, nvz + 1) for _ in 1:nt]
    nod_t = [zeros(FT, nvx + 1, nvy + 1, nvz + 1) for _ in 1:nt]
    out_t = [zeros(FT, nvx + 1, nvy + 1, nvz + 1, nn) for _ in 1:nt]
    line_t = [zeros(FT, nmax) for _ in 1:nt]
    wc_t = [zeros(FT, nmax) for _ in 1:nt]
    nsrc_t = [zeros(Float64, nn) for _ in 1:nt]
    ndst_t = [zeros(Float64, nn) for _ in 1:nt]
    skip_t = [falses(nn) for _ in 1:nt]

    @_cpu_batch for cell_idx in 1:n_cells
        tid = Threads.threadid()
        orig = orig_t[tid]
        cnt = cnt_t[tid]
        nod = nod_t[tid]
        out = out_t[tid]
        line = line_t[tid]
        wc = wc_t[tid]
        nsrc = nsrc_t[tid]
        ndst = ndst_t[tid]
        sk = skip_t[tid]

        kl = ((cell_idx - 1) ÷ nxy) + 1
        rem_xy = (cell_idx - 1) % nxy
        jl = (rem_xy ÷ nx) + 1
        il = (rem_xy % nx) + 1
        ci = i0 + il - 1
        cj = j0 + jl - 1
        ck = k0 + kl - 1

        @inbounds begin
            fill!(orig, zero(FT))
            fill!(cnt, UInt8(0))
            fill!(nsrc, 0.0)
            fill!(ndst, 0.0)

            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                b = Int(bidx[ivx, ivy, ivz, il, jl, kl])
                b == 0 && continue
                for d in 1:2, c in 1:2, a in 1:2
                    cnt[ivx + a - 1, ivy + c - 1, ivz + d - 1] += UInt8(1)
                end
                for sp in 1:nn
                    s_loc = 0.0
                    for d in 1:2, c in 1:2, a in 1:2
                        fv = f_tmp[a, c, d, sp, b]
                        s_loc += Float64(fv)
                        orig[ivx + a - 1, ivy + c - 1, ivz + d - 1, sp] += fv
                    end
                    nsrc[sp] += s_loc
                end
            end

            for sp in 1:nn
                B = SVector{3, Float64}(
                    Float64(bx_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0x[ci, cj, ck, sp]) : 0.0),
                    Float64(by_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0y[ci, cj, ck, sp]) : 0.0),
                    Float64(bz_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0z[ci, cj, ck, sp]) : 0.0),
                )
                if norm(B) < 1.0e-15
                    sk[sp] = true
                    continue
                end
                sk[sp] = false
                vEx = 0.0
                vEy = 0.0
                vEz = 0.0
                if use_exb
                    E = SVector{3, Float64}(Float64(ex_a[ci, cj, ck, sp]), Float64(ey_a[ci, cj, ck, sp]), Float64(ez_a[ci, cj, ck, sp]))
                    vE = _exb_drift(E, B, vE_cap)[1]
                    vEx, vEy, vEz = vE[1], vE[2], vE[3]
                end

                # Exact Boris back-trace weights matching `rodrigues_rotate(v - vE, B, -qm_dt)`
                t_vec = (-0.5 * qm_dt) .* B
                s_vec = (2.0 / (1.0 + dot(t_vec, t_vec))) .* t_vec
                tx_b, ty_b, tz_b = t_vec[1], t_vec[2], t_vec[3]
                sx_b, sy_b, sz_b = s_vec[1], s_vec[2], s_vec[3]

                for K in 1:(nvz + 1), J in 1:(nvy + 1), I in 1:(nvx + 1)
                    mc = cnt[I, J, K]
                    v = mc > UInt8(0) ? orig[I, J, K, sp] / FT(mc) : zero(FT)
                    orig[I, J, K, sp] = v
                    nod[I, J, K] = v
                end
                _bspline_prefilter_3d!(nod, line, wc)

                for K in 1:(nvz + 1)
                    vz_r = vmin3 + dv3 * (K - 1) - vEz
                    for J in 1:(nvy + 1)
                        vy_r = vmin2 + dv2 * (J - 1) - vEy
                        for I in 1:(nvx + 1)
                            vx_r = vmin1 + dv1 * (I - 1) - vEx
                            vx_p = vx_r + (vy_r * tz_b - vz_r * ty_b)
                            vy_p = vy_r + (vz_r * tx_b - vx_r * tz_b)
                            vz_p = vz_r + (vx_r * ty_b - vy_r * tx_b)
                            vx_s = vEx + vx_r + (vy_p * sz_b - vz_p * sy_b)
                            vy_s = vEy + vy_r + (vz_p * sx_b - vx_p * sz_b)
                            vz_s = vEz + vz_r + (vx_p * sy_b - vy_p * sx_b)

                            fx = (vx_s - vmin1) * dvi1
                            fy = (vy_s - vmin2) * dvi2
                            fz = (vz_s - vmin3) * dvi3
                            if !(0.0 <= fx <= nvx_f && 0.0 <= fy <= nvy_f && 0.0 <= fz <= nvz_f)
                                out[I, J, K, sp] = zero(FT)
                                continue
                            end
                            ix_s = clamp(floor(Int, fx) + 1, 1, nvx)
                            iy_s = clamp(floor(Int, fy) + 1, 1, nvy)
                            iz_s = clamp(floor(Int, fz) + 1, 1, nvz)
                            wx = _bspline3_weights(FT(fx - (ix_s - 1)))
                            wy = _bspline3_weights(FT(fy - (iy_s - 1)))
                            wz = _bspline3_weights(FT(fz - (iz_s - 1)))
                            val = zero(FT)
                            for m3 in 1:4
                                kk = clamp(iz_s + m3 - 2, 1, nvz + 1)
                                s2 = zero(FT)
                                for m2 in 1:4
                                    jj = clamp(iy_s + m2 - 2, 1, nvy + 1)
                                    s1 = zero(FT)
                                    for m1 in 1:4
                                        ii = clamp(ix_s + m1 - 2, 1, nvx + 1)
                                        s1 += wx[m1] * nod[ii, jj, kk]
                                    end
                                    s2 += wy[m2] * s1
                                end
                                val += wz[m3] * s2
                            end
                            v00 = orig[ix_s, iy_s, iz_s, sp]
                            lo = v00
                            hi = v00
                            for dk in 0:1, dj in 0:1, di in 0:1
                                v0 = orig[ix_s + di, iy_s + dj, iz_s + dk, sp]
                                lo = min(lo, v0)
                                hi = max(hi, v0)
                            end
                            out[I, J, K, sp] = clamp(val, lo, hi)
                        end
                    end
                end
            end

            if conserve_mass
                for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                    b = Int(bidx[ivx, ivy, ivz, il, jl, kl])
                    b == 0 && continue
                    for sp in 1:nn
                        sk[sp] && continue
                        s_d = 0.0
                        for d in 1:2, c in 1:2, a in 1:2
                            s_d += Float64(out[ivx + a - 1, ivy + c - 1, ivz + d - 1, sp])
                        end
                        ndst[sp] += s_d
                    end
                end
            end

            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                b = Int(bidx[ivx, ivy, ivz, il, jl, kl])
                b == 0 && continue
                for sp in 1:nn
                    sk[sp] && continue
                    fac = (conserve_mass && ndst[sp] > 1.0e-12 && nsrc[sp] > 1.0e-12) ?
                        FT(clamp(nsrc[sp] / ndst[sp], 0.85, 1.15)) : one(FT)
                    for d in 1:2, c in 1:2, a in 1:2
                        f[a, c, d, sp, b] = out[ivx + a - 1, ivy + c - 1, ivz + d - 1, sp] * fac
                    end
                end
            end
        end
    end
    return nothing
end

"""
    boris_rotation_step!(ps, fields, basis_v, grid, dt; qm_override=nothing, use_exb=false, vE_cap=Inf, conserve_mass=false, interp=:auto)

Exact semi-Lagrangian Boris/Rodrigues velocity-space gyro-rotation `f(x, v) <- f(x, R(-dt) v)`.
Uses quasi-monotone 3D cubic B-spline interpolation (`:qmsl_bspline`) when `Pv == 2` on CPU
(when `interp === :auto` or `:qmsl_bspline`) and 3D tensor-product GLL Lagrange interpolation otherwise.
"""
function boris_rotation_step!(
        ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real;
        qm_override::Union{Nothing, Real} = nothing,
        use_exb::Bool = false,
        vE_cap::Real = Inf,
        conserve_mass::Bool = false,
        interp::Symbol = :auto,
    ) where {ND, FT, Pv}
    interp in (:auto, :qmsl_bspline, :gll) ||
        throw(ArgumentError("Unsupported interp = $(repr(interp)); expected :auto, :qmsl_bspline, or :gll"))
    _is_gpu_ps(ps) && return _gpu_boris_rotation_step!(ps, fields, basis_v, grid, dt; qm_override = qm_override)
    L = ps.lev + 1
    dt_f = Float64(dt)
    qm_dt = (qm_override === nothing ? grid.qm : Float64(qm_override)) * dt_f
    qm_dt == 0.0 && return nothing
    ξv = basis_v.ξ
    wv = basis_v.w
    nvx, nvy, nvz = grid.Nv
    nn = grid.P^ND
    has_B0 = fields.has_B0
    vmin = grid.vmin
    dv = grid.dv
    dv_inv = grid.dv_inv
    vE_cap_f = Float64(vE_cap)
    use_qmsl = Pv == 2 && interp !== :gll && nvx >= 2 && nvy >= 2 && nvz >= 2

    AMReX.each_fab(fields.Bx[L]) do mfi, vbx, bx_a
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        n_act = patch.n_active
        n_act == 0 && return
        by_a = AMReX.array4(fields.By[L], mfi)
        bz_a = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx_a
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by_a
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz_a
        ex_a = AMReX.array4(fields.Ex[L], mfi)
        ey_a = AMReX.array4(fields.Ey[L], mfi)
        ez_a = AMReX.array4(fields.Ez[L], mfi)

        coords = patch.block_coords
        f = patch.f
        f_tmp = (!isempty(patch.rhs) && size(patch.rhs) == size(f)) ? copyto!(patch.rhs, f) : copy(f)

        rx, ry, rz = patch.rx, patch.ry, patch.rz
        i0, j0, k0 = first(rx), first(ry), first(rz)
        bidx = zeros(Int32, nvx, nvy, nvz, length(rx), length(ry), length(rz))
        @inbounds for b in 1:n_act
            il = Int(coords[1, b]) - i0 + 1
            jl = Int(coords[2, b]) - j0 + 1
            kl = Int(coords[3, b]) - k0 + 1
            bidx[Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b]), il, jl, kl] = Int32(b)
        end

        if use_qmsl
            _boris_rotate_patch_qmsl_pv2_cpu!(
                f, f_tmp, bidx,
                bx_a, by_a, bz_a, b0x, b0y, b0z, has_B0,
                ex_a, ey_a, ez_a, use_exb, vE_cap_f,
                vmin, dv, dv_inv,
                qm_dt, i0, j0, k0,
                length(rx), length(ry), length(rz), nvx, nvy, nvz, nn,
                conserve_mass,
            )
        else
            _boris_rotate_patch_cpu!(
                f, f_tmp, coords, bidx,
                bx_a, by_a, bz_a, b0x, b0y, b0z, has_B0,
                ex_a, ey_a, ez_a, use_exb, vE_cap_f,
                ξv, vmin, dv, dv_inv,
                qm_dt, i0, j0, k0,
                nvx, nvy, nvz, nn, n_act,
            )
            conserve_mass && _conserve_mass_patch_cpu!(
                f, f_tmp, coords, wv,
                i0, j0, k0, length(rx), length(ry), length(rz), nn, n_act,
            )
        end
    end
    return nothing
end

"""
    compute_boris_dt(sim; c_cfl=sim.cfl) -> Float64

Compute the global MPI-consistent CFL time step for `:boris_strang`, omitting the
`v × B` Lorentz rotation constraint (handled analytically by E×B-frame Rodrigues rotation)
and excluding solid obstacle interiors (`cell_type == 2`).
"""
function compute_boris_dt(sim; c_cfl::Real = sim.cfl)::Float64
    grid = sim.grid
    ND = ndim_spatial(grid)
    p = max(grid.P, grid.Pv) - 1
    v_abs_max = max(
        abs(grid.vmin[1]), abs(grid.vmax[1]),
        abs(grid.vmin[2]), abs(grid.vmax[2]),
        abs(grid.vmin[3]), abs(grid.vmax[3]),
    )
    vE_cap = 0.75 * v_abs_max

    lev_max = finest_level(grid)
    inv_dx = AMReX.inv_cell_sizes(grid, lev_max)
    nn = sim.fields.n_nodes

    loc_emax = 0.0
    if grid.is_gpu
        loc_emax, _ = _gpu_vlasov_dt_field_bounds(sim)
    else
        masks = sim.obstacle_masks
        has_mask = masks !== nothing
        has_B0 = sim.fields.has_B0
        for lev in 0:lev_max
            L = lev + 1
            mask_mf = has_mask ? masks[L] : nothing
            AMReX.each_fab(sim.fields.Ex[L]) do mfi, vbx, ex
                ey = AMReX.array4(sim.fields.Ey[L], mfi)
                ez = AMReX.array4(sim.fields.Ez[L], mfi)
                bx = AMReX.array4(sim.fields.Bx[L], mfi)
                by = AMReX.array4(sim.fields.By[L], mfi)
                bz = AMReX.array4(sim.fields.Bz[L], mfi)
                b0x = has_B0 ? AMReX.array4(sim.fields.B0x[L], mfi) : bx
                b0y = has_B0 ? AMReX.array4(sim.fields.B0y[L], mfi) : by
                b0z = has_B0 ? AMReX.array4(sim.fields.B0z[L], mfi) : bz
                ct_a = mask_mf !== nothing ? AMReX.iarray4(mask_mf, mfi) : nothing
                rx, ry, rz = AMReX.bounds(vbx)
                emax_f = loc_emax
                @inbounds for k in rz, j in ry, i in rx
                    ct_a !== nothing && ct_a[i, j, k, 1] == Int32(2) && continue
                    for c in 1:nn
                        E = SVector{3, Float64}(ex[i, j, k, c], ey[i, j, k, c], ez[i, j, k, c])
                        B = SVector{3, Float64}(
                            bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0),
                            by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0),
                            bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0),
                        )
                        _, E_rem = _exb_drift(E, B, vE_cap)
                        emax_f = max(emax_f, abs(E_rem[1]), abs(E_rem[2]), abs(E_rem[3]))
                    end
                end
                loc_emax = emax_f
            end
        end
    end

    emax = Float64(AMReX.parallel_reduce_max_real(loc_emax))
    qm_max = sim.multispecies !== nothing ?
        maximum(sp -> abs(sp.qm), sim.multispecies.species) : abs(grid.qm)
    a_max = qm_max * emax

    rate_x = 0.0
    for d in 1:ND
        rate_x += v_abs_max * inv_dx[d]
    end
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = max(rate_x + rate_v, 1.0e-12)
    return (Float64(c_cfl) / (2 * p + 1)) / denom
end

function _apply_E_rem_level!(fields::DGHybridFields{ND}, L::Int, nn::Int, vE_cap::Float64) where {ND}
    has_B0 = fields.has_B0
    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex
        ey = AMReX.array4(fields.Ey[L], mfi)
        ez = AMReX.array4(fields.Ez[L], mfi)
        bx = AMReX.array4(fields.Bx[L], mfi)
        by = AMReX.array4(fields.By[L], mfi)
        bz = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, c in 1:nn
            E = SVector{3, Float64}(ex[i, j, k, c], ey[i, j, k, c], ez[i, j, k, c])
            B = SVector{3, Float64}(
                bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0),
                by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0),
                bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0),
            )
            _, E_rem = _exb_drift(E, B, vE_cap)
            ex[i, j, k, c] = E_rem[1]
            ey[i, j, k, c] = E_rem[2]
            ez[i, j, k, c] = E_rem[3]
        end
    end
    return nothing
end

"""
    boris_strang_hybrid_step!(sim, dt; pre_ohm_fn=nothing, post_ohm_fn=nothing, pin_phase_fn=nothing)

Strang-split E×B-frame Boris-rotation hybrid step:
`B(dt/2)` -> `BorisRotate(dt/2)` -> `Explicit Vlasov (x + E_rem, dt)` -> `BorisRotate(dt/2)` -> `B(dt/2)`.
"""
function boris_strang_hybrid_step!(
        sim, dt::Real;
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        pin_phase_fn = nothing,
    )
    return _with_gpu_stream(sim.grid; sync_on_exit = false) do
        _boris_strang_hybrid_step_impl!(sim, Float64(dt), pre_ohm_fn, post_ohm_fn, pin_phase_fn)
    end
end

function _boris_es_advect_rk2!(
        sim, dt_sub::Float64, vE_cap::Float64, use_exb::Bool, pin_phase_fn, t_start::Float64,
    )
    grid = sim.grid
    nlev = n_levels(grid)
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)

    # Replace E with E_rem = E + vE × B_tot and zero B temporarily during Vlasov RK2
    nn = sim.fields.n_nodes
    saved_B = [(copy_mf(sim.fields.Bx[l], grid, l - 1), copy_mf(sim.fields.By[l], grid, l - 1), copy_mf(sim.fields.Bz[l], grid, l - 1)) for l in 1:nlev]
    saved_E = use_exb ? [(copy_mf(sim.fields.Ex[l], grid, l - 1), copy_mf(sim.fields.Ey[l], grid, l - 1), copy_mf(sim.fields.Ez[l], grid, l - 1)) for l in 1:nlev] : nothing
    if use_exb
        for l in 1:nlev
            _apply_E_rem_level!(sim.fields, l, nn, vE_cap)
        end
    end
    saved_has_B0 = sim.fields.has_B0
    sim.fields.has_B0 = false
    for l in 1:nlev
        AMReX.set_val!(sim.fields.Bx[l], 0.0); AMReX.set_val!(sim.fields.By[l], 0.0); AMReX.set_val!(sim.fields.Bz[l], 0.0)
    end

    # 2-stage SSP-RK2 on spatial advection + E_rem acceleration
    lim_val = Val(sim.limiter_mode)
    if pin_phase_fn !== nothing
        for s in 1:n_sp, lev in 0:(nlev - 1)
            ps = ms === nothing ? sim.phase[lev + 1] : ms.phases[s][lev + 1]
            _copy_patch_f_to_f0!(ps)
        end
    end
    for (stage_idx, (cb, cs, cdt)) in enumerate(((0.0, 1.0, dt_sub), (0.5, 0.5, 0.5 * dt_sub)))
        if pin_phase_fn !== nothing
            pin_phase_fn(stage_idx == 1 ? t_start : t_start + dt_sub)
        end
        _exchange_all_vlasov_ghosts!(sim)
        for s in 1:n_sp
            pl = ms === nothing ? sim.phase : ms.phases[s]
            qm_s = ms === nothing ? nothing : ms.species[s].qm
            for lev in 0:(nlev - 1)
                ct_imf = _obstacle_mask_for_level(sim, lev)
                vlasov_stage_update!(
                    pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                    cb, cs, cdt; dest_field = :rhs, src_field = :f, base_field = :f0,
                    qm_override = qm_s, cell_type_imf = ct_imf,
                )
            end
            if _has_amr(sim)
                for lev in (nlev - 1):-1:1
                    reflux_coarse_fine_vlasov!(
                        pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, cdt;
                        dest_field = :rhs, src_field = :f,
                    )
                end
            end
            for lev in 0:(nlev - 1)
                ps = pl[lev + 1]
                if stage_idx == 1 && pin_phase_fn === nothing
                    _rotate_patch_f_to_f0_rhs_to_f!(ps)
                else
                    _swap_patch_f_rhs!(ps)
                end
                sim.use_limiter && _apply_limiter!(ps, sim.basis_x, sim.basis_v, grid, lim_val)
            end
        end
    end

    # Restore B and E
    for l in 1:nlev
        AMReX.copy!(sim.fields.Bx[l], saved_B[l][1], 0, 0, nn, 0)
        AMReX.copy!(sim.fields.By[l], saved_B[l][2], 0, 0, nn, 0)
        AMReX.copy!(sim.fields.Bz[l], saved_B[l][3], 0, 0, nn, 0)
        if saved_E !== nothing
            AMReX.copy!(sim.fields.Ex[l], saved_E[l][1], 0, 0, nn, 0)
            AMReX.copy!(sim.fields.Ey[l], saved_E[l][2], 0, 0, nn, 0)
            AMReX.copy!(sim.fields.Ez[l], saved_E[l][3], 0, 0, nn, 0)
        end
    end
    grid.is_gpu && AMReX.sync_julia_stream!()
    GC.@preserve saved_B saved_E nothing
    sim.fields.has_B0 = saved_has_B0
    return nothing
end

function _boris_strang_hybrid_step_impl!(sim, dt_f::Float64, pre_ohm_fn, post_ohm_fn, pin_phase_fn)
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    v_abs_max = max(
        abs(grid.vmin[1]), abs(grid.vmax[1]),
        abs(grid.vmin[2]), abs(grid.vmax[2]),
        abs(grid.vmin[3]), abs(grid.vmax[3]),
    )
    vE_cap = 0.75 * v_abs_max
    use_exb = !grid.is_gpu

    _advance_fields_half!(sim, 0.5 * dt_f, n_half; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    _sync_amr_levels!(sim)

    # First Strang half-step: spatial advection + E_rem acceleration (dt/2)
    _boris_es_advect_rk2!(sim, 0.5 * dt_f, vE_cap, use_exb, pin_phase_fn, sim.t)

    # Center moments and Ohm E at t + dt/2, then apply single full-step E×B-frame Boris rotation (dt)
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    nlev > 1 && _sync_amr_em_fields!(sim)

    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            boris_rotation_step!(
                pl[lev + 1], sim.fields, sim.basis_v, grid, dt_f;
                qm_override = qm_s, use_exb = use_exb, vE_cap = vE_cap, conserve_mass = use_exb,
            )
            sim.use_limiter && _apply_limiter!(pl[lev + 1], sim.basis_x, sim.basis_v, grid, Val(sim.limiter_mode))
        end
    end

    # Refresh moments and Ohm E after Boris rotation for second Adv+ES half-step (dt/2)
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    nlev > 1 && _sync_amr_em_fields!(sim)
    _boris_es_advect_rk2!(sim, 0.5 * dt_f, vE_cap, use_exb, pin_phase_fn, sim.t + 0.5 * dt_f)

    _apply_boundary_hooks_after_vlasov!(sim, dt_f)
    _recompute_all_moments!(sim)
    _advance_fields_half!(sim, 0.5 * dt_f, n_half; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)

    if sim.bcs !== nothing
        for lev in 0:(nlev - 1)
            apply_domain_boundaries_fields!(sim.fields, grid, sim.bcs, lev)
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end

# ------------------------------------------------------------------------------
# 4. Full Palindromic Strang-Split SLDG Hybrid Stepper (:sldg)
# ------------------------------------------------------------------------------

"""
    compute_sldg_dt(sim; c_cfl=sim.cfl) -> Float64

Compute the global MPI-consistent time step for `stepper = :sldg` using only the
finest-level per-axis spatial advection speed (no `(2p + 1)` DG factor, no dimensional
sum penalty, and no velocity CFL restriction):

    dt = (2 * c_cfl) / max_{d=1..ND}(v_abs_max_d / dx_d)

With `c_cfl = 0.8`, each spatial half-step runs at `CFL_x^{half} = 0.8` (`CFL_x^{full} = 1.6`)
in a single 1-element ghost sweep per axis.
"""
function compute_sldg_dt(sim; c_cfl::Real = sim.cfl)::Float64
    grid = sim.grid
    ND = ndim_spatial(grid)
    lev_max = finest_level(grid)
    inv_dx = AMReX.inv_cell_sizes(grid, lev_max)
    rate_x = 0.0
    for d in 1:ND
        v_abs_max_d = max(abs(grid.vmin[d]), abs(grid.vmax[d]))
        rate_x = max(rate_x, v_abs_max_d * inv_dx[d])
    end
    denom = max(rate_x, 1.0e-12)
    return (2.0 * Float64(c_cfl)) / denom
end

function _get_sldg_workspace!(sim, lev::Int, ps::PhaseSpaceLevel{ND, FT}) where {ND, FT}
    return get!(sim.sldg_ws, lev) do
        create_sldg_level_workspace(ps, sim.grid)
    end
end

function _sldg_spatial_half_step!(
        sim, pl, sl_bx::SLDGBasis{P, FT}, dt_half::Float64, axes_order,
    ) where {P, FT}
    grid = sim.grid
    nlev = n_levels(grid)
    Pv = grid.Pv
    ws_levs = [_get_sldg_workspace!(sim, lev, pl[lev + 1]) for lev in 0:(nlev - 1)]

    if nlev == 1
        ps = pl[1]
        ws = ws_levs[1]
        geom = AMReX.geometry(grid, 0)
        ct_imf = _obstacle_mask_for_level(sim, 0)
        for ax in axes_order
            sldg_spatial_sweep_axis!(
                ps, ws, sl_bx, sim.basis_v, grid, ax, dt_half;
                geom = geom, bc_type = sim.bc_type, bcs = sim.bcs, cell_type_imf = ct_imf,
            )
        end
        return nothing
    end

    plans = [
        lev == 0 ? nothing : get!(sim.amr_mortar_plans, lev) do
                build_amr_mortar_plan(grid, lev)
        end for lev in 0:(nlev - 1)
    ]
    geoms = [AMReX.geometry(grid, lev) for lev in 0:(nlev - 1)]
    ct_imfs = [_obstacle_mask_for_level(sim, lev) for lev in 0:(nlev - 1)]

    for ax in axes_order
        vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
        v_abs_max_ax = max(abs(grid.vmin[ax]), abs(grid.vmax[ax]))
        inv_dx_finest = AMReX.inv_cell_sizes(grid, nlev - 1)[ax]
        n_sub = max(1, ceil(Int, v_abs_max_ax * abs(dt_half) * inv_dx_finest))
        dt_s = dt_half / n_sub
        tbls = [
            _build_sldg_spatial_table(
                sl_bx, sim.basis_v, grid.vmin[ax], grid.dv[ax], grid.Nv[ax],
                dt_s, AMReX.inv_cell_sizes(grid, lev)[ax],
            ) for lev in 0:(nlev - 1)
        ]

        for _ in 1:n_sub
            for lev in 0:(nlev - 1)
                exchange_sldg_axis_ghosts!(
                    pl[lev + 1], ws_levs[lev + 1], geoms[lev + 1], grid, ax;
                    bc_type = sim.bc_type,
                )
                if sim.bcs !== nothing
                    apply_sldg_domain_bcs_axis!(
                        pl[lev + 1], ws_levs[lev + 1], geoms[lev + 1],
                        sim.basis_v, grid, sim.bcs, ax,
                    )
                end
            end
            for lev in 1:(nlev - 1)
                fill_sldg_coarse_fine_ghosts_axis!(
                    pl[lev + 1], pl[lev], ws_levs[lev + 1], sim.basis_x, grid, ax;
                    plan = plans[lev + 1],
                )
            end
            for lev in 0:(nlev - 1)
                _sldg_spatial_apply_tbl!(
                    pl[lev + 1], ws_levs[lev + 1], tbls[lev + 1], vax,
                    Val(P), Val(Pv), ct_imfs[lev + 1],
                )
            end
            for lev in (nlev - 1):-1:1
                dx_c = AMReX.cell_sizes(grid, lev - 1)[ax]
                dx_f = AMReX.cell_sizes(grid, lev)[ax]
                _apply_sldg_reflux_axis!(
                    pl[lev], pl[lev + 1], ws_levs[lev], ws_levs[lev + 1],
                    tbls[lev], tbls[lev + 1], sl_bx, sim.basis_x, grid, ax,
                    dx_c, dx_f, plans[lev + 1],
                )
            end
            for lev in 0:(nlev - 1)
                _swap_patch_f_rhs!(pl[lev + 1])
            end
            for lev in (nlev - 1):-1:1
                average_down_dg_vlasov!(pl[lev], pl[lev + 1], sim.basis_x, grid)
            end
        end
    end
    return nothing
end

"""
    sldg_hybrid_step!(sim, dt; pre_ohm_fn=nothing, post_ohm_fn=nothing, pin_phase_fn=nothing)

Full palindromic 2nd-order Strang-split Semi-Lagrangian Discontinuous Galerkin (SLDG)
hybrid-Vlasov step:

`B(dt/2)` -> `X_fwd(dt/2)` -> `V_E(dt/2)` -> `BorisRot(dt)` -> `V_E(dt/2)` -> `X_rev(dt/2)` -> `Hooks` -> `B(dt/2)`.

Spatial translation and residual `E_rem = E + vE × B` velocity shifts use exact
`L²`-projected 1D SLDG sweeps, while magnetic gyro-rotation uses exact E×B-frame
Rodrigues rotation (`boris_rotation_step!`). Currently CPU + MPI + AMR.
"""
function sldg_hybrid_step!(
        sim, dt::Real;
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        pin_phase_fn = nothing,
    )
    sim.grid.is_gpu && throw(
        ArgumentError(
            "stepper = :sldg is not yet implemented for GPU backends; use CPU or stepper = :boris_strang",
        ),
    )
    return _sldg_hybrid_step_impl!(sim, Float64(dt), pre_ohm_fn, post_ohm_fn, pin_phase_fn)
end

function _sldg_hybrid_step_impl!(sim, dt_f::Float64, pre_ohm_fn, post_ohm_fn, pin_phase_fn)
    grid = sim.grid
    ND = ndim_spatial(grid)
    FT = eltype(sim.basis_x.ξ)
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    v_abs_max = max(
        abs(grid.vmin[1]), abs(grid.vmax[1]),
        abs(grid.vmin[2]), abs(grid.vmax[2]),
        abs(grid.vmin[3]), abs(grid.vmax[3]),
    )
    vE_cap = 0.75 * v_abs_max
    sl_bx = sldg_basis(Val(grid.P), FT)
    sl_bv = sldg_basis(Val(grid.Pv), FT)
    axes_fwd = ntuple(identity, Val(ND))
    axes_rev = ntuple(d -> ND + 1 - d, Val(ND))
    lim_val = Val(sim.limiter_mode)

    # 1. Half-step Faraday + GLM
    _advance_fields_half!(sim, 0.5 * dt_f, n_half; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    _sync_amr_levels!(sim)

    # 2. First spatial half-step X_fwd(dt/2): x -> y -> z
    pin_phase_fn !== nothing && pin_phase_fn(sim.t)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        _sldg_spatial_half_step!(sim, pl, sl_bx, 0.5 * dt_f, axes_fwd)
        if sim.use_limiter
            for lev in 0:(nlev - 1)
                _apply_limiter!(pl[lev + 1], sim.basis_x, sim.basis_v, grid, lim_val)
            end
        end
    end

    # 3. Center moments and Ohm E at t + dt/2
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    nlev > 1 && _sync_amr_em_fields!(sim)

    # 4. Centered velocity block: V_E(dt/2) -> BorisRot(dt) -> V_E(dt/2)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            ps = pl[lev + 1]
            ws = _get_sldg_workspace!(sim, lev, ps)
            ct_imf = _obstacle_mask_for_level(sim, lev)
            sldg_velocity_E_sweep!(
                ps, ws, sim.fields, sl_bv, grid, 0.5 * dt_f;
                qm_override = qm_s, use_exb = true, vE_cap = vE_cap,
                cell_type_imf = ct_imf, adapt_sparse = sim.adapt_sparse,
                f_spawn = sim.f_spawn, reverse_order = false,
            )
            boris_rotation_step!(
                ps, sim.fields, sim.basis_v, grid, dt_f;
                qm_override = qm_s, use_exb = true, vE_cap = vE_cap, conserve_mass = true,
            )
            sldg_velocity_E_sweep!(
                ps, ws, sim.fields, sl_bv, grid, 0.5 * dt_f;
                qm_override = qm_s, use_exb = true, vE_cap = vE_cap,
                cell_type_imf = ct_imf, adapt_sparse = sim.adapt_sparse,
                f_spawn = sim.f_spawn, reverse_order = true,
            )
            sim.use_limiter && _apply_limiter!(ps, sim.basis_x, sim.basis_v, grid, lim_val)
        end
    end

    # 5. Refresh moments and Ohm E after velocity block
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    nlev > 1 && _sync_amr_em_fields!(sim)

    # 6. Second spatial half-step X_rev(dt/2): z -> y -> x
    pin_phase_fn !== nothing && pin_phase_fn(sim.t + 0.5 * dt_f)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        _sldg_spatial_half_step!(sim, pl, sl_bx, 0.5 * dt_f, axes_rev)
        if sim.use_limiter
            for lev in 0:(nlev - 1)
                _apply_limiter!(pl[lev + 1], sim.basis_x, sim.basis_v, grid, lim_val)
            end
        end
    end

    # 7. Collisions, sources, obstacles, ionosphere, domain BCs, and moments
    _apply_collisions_and_sources!(sim, dt_f; include_bgk = true)
    _apply_boundary_hooks_after_vlasov!(sim, dt_f)
    _recompute_all_moments!(sim)

    # 8. Second half-step Faraday + GLM
    _advance_fields_half!(sim, 0.5 * dt_f, n_half; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    if sim.bcs !== nothing
        for lev in 0:(nlev - 1)
            apply_domain_boundaries_fields!(sim.fields, grid, sim.bcs, lev)
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end

function copy_mf(src::AMReX.JlMultiFab, grid::DGGrid{ND}, lev::Int) where {ND}
    nn = Int(AMReX.n_comp(src))
    dst = allocate_field_mf(grid, lev, nn, 1)
    AMReX.copy!(dst, src, 0, 0, nn, 0)
    return dst
end

# ------------------------------------------------------------------------------
# 2. 2nd-Order Multi-Rate Heun Velocity-Shell Local Time Stepping (:lts)
# ------------------------------------------------------------------------------

"Partition of active phase-space blocks into slow-core and fast-tail velocity shells for `:lts`."
struct VelocityShells
    r_core::Float64
    core_blocks::Dict{Int, Vector{Int}}
    tail_blocks::Dict{Int, Vector{Int}}
end

"Classify active blocks in `ps` into core (`|v| <= r_core`) and tail (`|v| > r_core`) velocity shells."
function classify_velocity_shells(ps::PhaseSpaceLevel{ND}, grid::DGGrid{ND}; r_core::Real = 1.5)::VelocityShells where {ND}
    _is_gpu_ps(ps) && return _gpu_classify_velocity_shells(ps, grid; r_core = r_core)
    r2 = Float64(r_core)^2
    core = Dict{Int, Vector{Int}}()
    tail = Dict{Int, Vector{Int}}()
    for (gid, patch) in ps.patches
        cb = Int[]; tb = Int[]
        coords = patch.block_coords
        @inbounds for b in 1:patch.n_active
            vx = grid.vmin[1] + grid.dv[1] * (Int(coords[4, b]) - 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (Int(coords[5, b]) - 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (Int(coords[6, b]) - 0.5)
            if vx * vx + vy * vy + vz * vz <= r2
                push!(cb, b)
            else
                push!(tb, b)
            end
        end
        core[gid] = cb; tail[gid] = tb
    end
    return VelocityShells(Float64(r_core), core, tail)
end

function _copy_patch_blocks!(
        ps::PhaseSpaceLevel,
        block_lists::Dict{Int, Vector{Int}},
        dst_sym::Symbol,
        src_sym::Symbol,
    )
    _is_gpu_ps(ps) && return _gpu_copy_patch_blocks!(ps, block_lists, dst_sym, src_sym)
    for (gid, patch) in ps.patches
        blist = block_lists[gid]
        isempty(blist) && continue
        dst = _patch_buf(patch, dst_sym)
        src = _patch_buf(patch, src_sym)
        stride = length(dst) ÷ size(dst, 5)
        @inbounds for b in blist
            base = stride * (b - 1)
            for k in 1:stride
                dst[base + k] = src[base + k]
            end
        end
    end
    return nothing
end

function _mid_patch_blocks!(
        ps::PhaseSpaceLevel{ND, FT},
        block_lists::Dict{Int, Vector{Int}},
        dst_sym::Symbol,
        a_sym::Symbol,
        b_sym::Symbol,
    ) where {ND, FT}
    _is_gpu_ps(ps) && return _gpu_mid_patch_blocks!(ps, block_lists, dst_sym, a_sym, b_sym)
    half = FT(0.5)
    for (gid, patch) in ps.patches
        blist = block_lists[gid]
        isempty(blist) && continue
        dst = _patch_buf(patch, dst_sym)
        a = _patch_buf(patch, a_sym)
        b_arr = _patch_buf(patch, b_sym)
        stride = length(dst) ÷ size(dst, 5)
        @inbounds for b in blist
            base = stride * (b - 1)
            for k in 1:stride
                dst[base + k] = half * (a[base + k] + b_arr[base + k])
            end
        end
    end
    return nothing
end

"""
    lts_hybrid_step!(sim, dt; r_core=sim.r_core)

Second-order multi-rate Heun (SSP-RK2) Velocity-Shell Local Time Stepping:
1. Core predictor `fc = f^n + Δt L(f^n)` and linear midpoint `f_core(t + Δt/2) = (f^n + fc)/2`.
2. Two SSP-RK2 (Heun) tail substeps of `h = Δt / 2` with refreshed ghost traces, moments,
   and Ohm's law electric field at each stage (seeing linearly interpolated core neighbors).
3. Core SSP-RK2 corrector seeing the final tail state `tail(t + Δt)`.
Coupled symmetrically via Strang-split Faraday subcycling.
"""
function lts_hybrid_step!(sim, dt::Real; r_core::Real = sim.r_core)
    return _with_gpu_stream(sim.grid; sync_on_exit = false) do
        _lts_hybrid_step_impl!(sim, Float64(dt), r_core)
    end
end

function _lts_hybrid_step_impl!(sim, dt_f::Float64, r_core::Real)
    h = 0.5 * dt_f
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)

    _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    _sync_amr_levels!(sim)

    shells_by = [
        [classify_velocity_shells((ms === nothing ? sim.phase : ms.phases[s])[l], grid; r_core = r_core) for l in 1:nlev]
            for s in 1:n_sp
    ]

    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        for l in 1:nlev
            _copy_patch_f_to_f0!(pl[l])
        end
    end

    # 1. Core predictor into rhs[core] = fc, then f[core] = (f0 + fc)/2
    _exchange_all_vlasov_ghosts!(sim)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            ps = pl[lev + 1]
            sh = shells_by[s][lev + 1]
            ct_imf = _obstacle_mask_for_level(sim, lev)
            vlasov_stage_update_subset!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 1.0, dt_f, sh.core_blocks;
                dest_field = :rhs, src_field = :f, base_field = :f0,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
            _mid_patch_blocks!(ps, sh.core_blocks, :f, :f0, :rhs)
            # 2a. Tail first Heun predictor directly into f[tail] = tail(t) + h L(f0)
            vlasov_stage_update_subset!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 1.0, h, sh.tail_blocks;
                dest_field = :f, src_field = :f0, base_field = :f0,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
        end
    end
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim)
    _sync_amr_levels!(sim)

    # 2b. Tail first Heun corrector at t + h -> rhs[tail], copy to f[tail]
    _exchange_all_vlasov_ghosts!(sim)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            ps = pl[lev + 1]
            sh = shells_by[s][lev + 1]
            ct_imf = _obstacle_mask_for_level(sim, lev)
            vlasov_stage_update_subset!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                0.5, 0.5, 0.5 * h, sh.tail_blocks;
                dest_field = :rhs, src_field = :f, base_field = :f0,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
            _copy_patch_blocks!(ps, sh.tail_blocks, :f, :rhs)
        end
    end
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim)
    _sync_amr_levels!(sim)

    # 3a. Tail second Heun predictor into rhs[tail] (rhs[core] still holds fc!)
    _exchange_all_vlasov_ghosts!(sim)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            ps = pl[lev + 1]
            sh = shells_by[s][lev + 1]
            ct_imf = _obstacle_mask_for_level(sim, lev)
            vlasov_stage_update_subset!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 1.0, h, sh.tail_blocks;
                dest_field = :rhs, src_field = :f, base_field = :f,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
            # Swap f <-> rhs so f holds (tail_pred_2, fc) and rhs holds (tail(t+h), core_mid)
            _swap_patch_f_rhs!(ps)
        end
    end
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim)
    _sync_amr_levels!(sim)

    # 3b. Tail second Heun corrector into rhs[tail] using base=:rhs, src=:f
    _exchange_all_vlasov_ghosts!(sim)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            ps = pl[lev + 1]
            sh = shells_by[s][lev + 1]
            ct_imf = _obstacle_mask_for_level(sim, lev)
            vlasov_stage_update_subset!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                0.5, 0.5, 0.5 * h, sh.tail_blocks;
                dest_field = :rhs, src_field = :f, base_field = :rhs,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
            # Copy fc (in f[core]) into rhs[core], then swap f <-> rhs so f holds (tail(t+dt), fc)
            _copy_patch_blocks!(ps, sh.core_blocks, :rhs, :f)
            _swap_patch_f_rhs!(ps)
        end
    end
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim)
    _sync_amr_levels!(sim)

    # 4. Core corrector seeing final tail(t+dt)
    _exchange_all_vlasov_ghosts!(sim)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            ps = pl[lev + 1]
            sh = shells_by[s][lev + 1]
            ct_imf = _obstacle_mask_for_level(sim, lev)
            vlasov_stage_update_subset!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                0.5, 0.5, 0.5 * dt_f, sh.core_blocks;
                dest_field = :rhs, src_field = :f, base_field = :f0,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
            _copy_patch_blocks!(ps, sh.core_blocks, :f, :rhs)
            sim.use_limiter && _apply_limiter!(ps, sim.basis_x, sim.basis_v, grid, Val(sim.limiter_mode))
        end
    end

    _recompute_all_moments!(sim)
    _refresh_ohm!(sim)
    _sync_amr_levels!(sim)
    _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    if sim.bcs !== nothing
        for lev in 0:(nlev - 1)
            apply_domain_boundaries_fields!(sim.fields, grid, sim.bcs, lev)
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end

# ------------------------------------------------------------------------------
# 3. Per-Node Decoupled IMEX-ARK2 Stepper (:imex_ark2, ARS(2,2,2))
# ------------------------------------------------------------------------------

"Implicit-Explicit Additive Runge–Kutta Butcher tableau."
struct ARKTableau{FT, S, S2}
    s::Int
    order::Int
    A_exp::SMatrix{S, S, FT, S2}
    b_exp::SVector{S, FT}
    c_exp::SVector{S, FT}
    A_imp::SMatrix{S, S, FT, S2}
    b_imp::SVector{S, FT}
    c_imp::SVector{S, FT}
    stiffly_accurate::Bool
end

function ARKTableau{FT}(
        s::Integer,
        order::Integer,
        A_exp::AbstractMatrix,
        b_exp::AbstractVector,
        c_exp::AbstractVector,
        A_imp::AbstractMatrix,
        b_imp::AbstractVector,
        c_imp::AbstractVector,
        stiffly_accurate::Bool,
    ) where {FT}
    S = Int(s)
    return ARKTableau{FT, S, S * S}(
        S, Int(order),
        SMatrix{S, S, FT, S * S}(A_exp), SVector{S, FT}(b_exp), SVector{S, FT}(c_exp),
        SMatrix{S, S, FT, S * S}(A_imp), SVector{S, FT}(b_imp), SVector{S, FT}(c_imp),
        stiffly_accurate,
    )
end

"""
    ars222(; FT=Float64)

Ascher–Ruuth–Spiteri 2nd-order 3-stage stiffly accurate L-stable IMEX-ARK scheme (`ARS(2,2,2)`).
"""
function ars222(; FT::Type = Float64)
    γ = FT(1.0 - 1.0 / sqrt(2.0))
    δ = FT(1.0 - 1.0 / (2.0 * γ))
    z = zero(FT)
    o = one(FT)
    A_exp = SMatrix{3, 3, FT, 9}(z, γ, δ, z, z, o - δ, z, z, z)
    b_exp = SVector{3, FT}(δ, o - δ, z)
    c_exp = SVector{3, FT}(z, γ, o)
    A_imp = SMatrix{3, 3, FT, 9}(z, z, z, z, γ, o - γ, z, z, γ)
    b_imp = SVector{3, FT}(z, o - γ, γ)
    c_imp = SVector{3, FT}(z, γ, o)
    return ARKTableau{FT, 3, 9}(3, 2, A_exp, b_exp, c_exp, A_imp, b_imp, c_imp, true)
end

"""
    ars443(; FT=Float64)

Ascher–Ruuth–Spiteri 3rd-order 4-stage stiffly accurate L-stable IMEX-ARK scheme (`ARS(3,4,3)`).
"""
function ars443(; FT::Type = Float64)
    γ = FT(0.435866521508458999416019)
    b1 = FT(-1.5 * γ^2 + 4.0 * γ - 0.25)
    b2 = FT(1.5 * γ^2 - 5.0 * γ + 1.25)
    b3 = γ
    z = zero(FT)
    half_mg = FT(0.5) * (one(FT) - γ)
    A_exp = SMatrix{4, 4, FT, 16}(z, γ, half_mg, z, z, z, half_mg, b1, z, z, z, b2, z, z, z, z)
    b_exp = SVector{4, FT}(z, b1, b2, z)
    A_imp = SMatrix{4, 4, FT, 16}(z, z, z, z, z, γ, one(FT) - FT(2) * γ, b1, z, z, γ, b2, z, z, z, b3)
    b_imp = SVector{4, FT}(z, b1, b2, b3)
    c_exp = SVector{4, FT}(ntuple(i -> sum(A_exp[i, j] for j in 1:4), 4))
    c_imp = SVector{4, FT}(ntuple(i -> sum(A_imp[i, j] for j in 1:4), 4))
    return ARKTableau{FT, 4, 16}(4, 3, A_exp, b_exp, c_exp, A_imp, b_imp, c_imp, true)
end

"""
    IMEXWorkspace{FT}

Reusable per-patch stage registers, per-cell `(Pv^3 × Pv^3)` LAPACK block-LU buffers,
and Krylov GMRES workspaces for `imex_ark2_hybrid_step!`.
"""
mutable struct IMEXWorkspace{FT <: AbstractFloat, Arr5 <: AbstractArray{FT, 5}}
    const stages::Dict{NTuple{3, Int}, NTuple{5, Arr5}}  # (s, lev, gid) => (f_n, f_star, f_stage, k1_exp, k2_exp)
    lu_mats::Array{FT, 3}
    lu_ipiv::Matrix{LinearAlgebra.BlasInt}
    const b_rhs::Vector{FT}
    const x_sol::Vector{FT}
    blk_local::Vector{Int}
    nbr_local::Matrix{Int}
    const cell_bufs::Dict{Int, NTuple{3, Array{FT, 4}}}  # n_blk => (x_cell, y_cell, rhs_cell)
    const gmres_ws::Dict{Int, Any}
    const gmres_rhs::Dict{Int, Vector{FT}}
    const krylov_memory::Int
end

function create_imex_workspace(sim; krylov_memory::Int = 20)
    first_patch = sim.phase[1].patches[first(keys(sim.phase[1].patches))]
    FT = eltype(first_patch.f)
    Arr5 = typeof(first_patch.f)
    Pv = sim.grid.Pv
    P3 = Pv * Pv * Pv
    Nv_max = sim.grid.Nv[1] * sim.grid.Nv[2] * sim.grid.Nv[3]
    stages = Dict{NTuple{3, Int}, NTuple{5, Arr5}}()
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    nlev = n_levels(sim.grid)
    max_act = 1
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        for lev in 0:(nlev - 1), (gid, patch) in pl[lev + 1].patches
            max_act = max(max_act, size(patch.f, 5))
            stages[(s, lev, gid)] = (
                similar(patch.f), similar(patch.f), similar(patch.f), similar(patch.f), similar(patch.f),
            )
        end
    end
    return IMEXWorkspace{FT, Arr5}(
        stages,
        zeros(FT, P3, P3, Nv_max),
        zeros(LinearAlgebra.BlasInt, P3, Nv_max),
        zeros(FT, P3),
        zeros(FT, P3),
        zeros(Int, max_act),
        zeros(Int, 6, Nv_max),
        Dict{Int, NTuple{3, Array{FT, 4}}}(),
        Dict{Int, Any}(),
        Dict{Int, Vector{FT}}(),
        krylov_memory,
    )
end

function _ensure_imex_stage_bufs!(ws::IMEXWorkspace{FT, Arr5}, s::Int, lev::Int, gid::Int, patch::PhasePatch{ND, FT}) where {ND, FT, Arr5}
    key = (s, lev, gid)
    bufs = get(ws.stages, key, nothing)
    if bufs === nothing || size(bufs[1]) != size(patch.f)
        bufs = (similar(patch.f), similar(patch.f), similar(patch.f), similar(patch.f), similar(patch.f))
        ws.stages[key] = bufs
    end
    if length(ws.blk_local) < size(patch.f, 5)
        ws.blk_local = zeros(Int, size(patch.f, 5))
    end
    return bufs
end

function _ensure_imex_cell_slots!(ws::IMEXWorkspace{FT}, Pv::Int, n_blk::Int) where {FT}
    P3 = Pv * Pv * Pv
    if size(ws.lu_mats, 3) < n_blk
        ws.lu_mats = zeros(FT, P3, P3, n_blk)
        ws.lu_ipiv = zeros(LinearAlgebra.BlasInt, P3, n_blk)
        ws.nbr_local = zeros(Int, 6, n_blk)
    end
    cb = get(ws.cell_bufs, n_blk, nothing)
    if cb === nothing
        cb = (
            zeros(FT, Pv, Pv, Pv, n_blk),
            zeros(FT, Pv, Pv, Pv, n_blk),
            zeros(FT, Pv, Pv, Pv, n_blk),
        )
        ws.cell_bufs[n_blk] = cb
    end
    return cb
end

@inline function _imex_acc(qm::FT, ex::FT, ey::FT, ez::FT, bx::FT, by::FT, bz::FT, vx::FT, vy::FT, vz::FT) where {FT}
    return (
        qm * (ex + vy * bz - vz * by),
        qm * (ey + vz * bx - vx * bz),
        qm * (ez + vx * by - vy * bx),
    )
end

@inline function _imex_local_matrix!(
        A::AbstractMatrix{FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid,
        ivx::Int32, ivy::Int32, ivz::Int32,
        qm::FT,
        ex::FT, ey::FT, ez::FT, bx::FT, by::FT, bz::FT,
        c_dt::FT,
    ) where {Pv, FT}
    Dw = basis_v.D_weak
    winv = basis_v.w_inv
    ξ = basis_v.ξ
    half = FT(0.5)
    Pv2 = Pv * Pv
    s2_vx = c_dt * FT(2) * FT(grid.dv_inv[1])
    s2_vy = c_dt * FT(2) * FT(grid.dv_inv[2])
    s2_vz = c_dt * FT(2) * FT(grid.dv_inv[3])
    vmin = (FT(grid.vmin[1]), FT(grid.vmin[2]), FT(grid.vmin[3]))
    dv = (FT(grid.dv[1]), FT(grid.dv[2]), FT(grid.dv[3]))

    fill!(A, zero(FT))
    @inbounds for i in 1:size(A, 1)
        A[i, i] = one(FT)
    end
    @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        row = β + Pv * (γ - 1) + Pv2 * (δ - 1)
        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
        ax, ay, az = _imex_acc(qm, ex, ey, ez, bx, by, bz, vx, vy, vz)

        c_ax = s2_vx * ax; c_ay = s2_vy * ay; c_az = s2_vz * az
        base_y = Pv * (γ - 1) + Pv2 * (δ - 1)
        for m in 1:Pv
            A[row, m + base_y] += c_ax * Dw[β, m]
        end
        base_z = β + Pv2 * (δ - 1)
        for m in 1:Pv
            A[row, base_z + Pv * (m - 1)] += c_ay * Dw[γ, m]
        end
        base_xy = β + Pv * (γ - 1)
        for m in 1:Pv
            A[row, base_xy + Pv2 * (m - 1)] += c_az * Dw[δ, m]
        end

        if β == Pv && ax > zero(FT)
            A[row, row] += c_ax * winv[Pv]
        elseif β == 1 && ax < zero(FT)
            A[row, row] -= c_ax * winv[1]
        end
        if γ == Pv && ay > zero(FT)
            A[row, row] += c_ay * winv[Pv]
        elseif γ == 1 && ay < zero(FT)
            A[row, row] -= c_ay * winv[1]
        end
        if δ == Pv && az > zero(FT)
            A[row, row] += c_az * winv[Pv]
        elseif δ == 1 && az < zero(FT)
            A[row, row] -= c_az * winv[1]
        end
    end
    return A
end

function _imex_bgs_sweep_cell!(
        y_cell::Array{FT, 4},
        x_cell::Array{FT, 4},
        rhs_cell::Union{Nothing, Array{FT, 4}},
        lu_mats::Array{FT, 3},
        lu_ipiv::Matrix{LinearAlgebra.BlasInt},
        b_rhs::Vector{FT},
        x_sol::Vector{FT},
        nbr_local::Matrix{Int},
        coords::Matrix{Int32},
        cblocks::Vector{Int},
        b_start::Int,
        n_blk::Int,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid,
        qm::FT,
        ex::FT, ey::FT, ez::FT, bx::FT, by::FT, bz::FT,
        c_dt::FT,
    )::FT where {Pv, FT <: LinearAlgebra.BlasReal}
    winv = basis_v.w_inv
    ξ = basis_v.ξ
    half = FT(0.5)
    Pv2 = Pv * Pv
    vmin = (FT(grid.vmin[1]), FT(grid.vmin[2]), FT(grid.vmin[3]))
    dv = (FT(grid.dv[1]), FT(grid.dv[2]), FT(grid.dv[3]))
    s2_vx = c_dt * FT(2) * FT(grid.dv_inv[1])
    s2_vy = c_dt * FT(2) * FT(grid.dv_inv[2])
    s2_vz = c_dt * FT(2) * FT(grid.dv_inv[3])
    change = zero(FT)

    @inbounds for k in 1:n_blk
        b = cblocks[b_start + k - 1]
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        nb_px = nbr_local[1, k]; nb_mx = nbr_local[2, k]
        nb_py = nbr_local[3, k]; nb_my = nbr_local[4, k]
        nb_pz = nbr_local[5, k]; nb_mz = nbr_local[6, k]

        for δ in 1:Pv
            vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
            for γ in 1:Pv
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                ax = _imex_acc(qm, ex, ey, ez, bx, by, bz, zero(FT), vy, vz)[1]
                for β in 1:Pv
                    row = β + Pv * (γ - 1) + Pv2 * (δ - 1)
                    val = rhs_cell === nothing ? zero(FT) : rhs_cell[β, γ, δ, k]
                    vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                    _, ay, az = _imex_acc(qm, ex, ey, ez, bx, by, bz, vx, vy, vz)

                    if β == Pv && ax < zero(FT) && nb_px > 0
                        val -= s2_vx * ax * x_cell[1, γ, δ, nb_px] * winv[Pv]
                    elseif β == 1 && ax > zero(FT) && nb_mx > 0
                        val += s2_vx * ax * x_cell[Pv, γ, δ, nb_mx] * winv[1]
                    end
                    if γ == Pv && ay < zero(FT) && nb_py > 0
                        val -= s2_vy * ay * x_cell[β, 1, δ, nb_py] * winv[Pv]
                    elseif γ == 1 && ay > zero(FT) && nb_my > 0
                        val += s2_vy * ay * x_cell[β, Pv, δ, nb_my] * winv[1]
                    end
                    if δ == Pv && az < zero(FT) && nb_pz > 0
                        val -= s2_vz * az * x_cell[β, γ, 1, nb_pz] * winv[Pv]
                    elseif δ == 1 && az > zero(FT) && nb_mz > 0
                        val += s2_vz * az * x_cell[β, γ, Pv, nb_mz] * winv[1]
                    end
                    b_rhs[row] = val
                end
            end
        end

        copyto!(x_sol, b_rhs)
        LAPACK.getrs!('N', @view(lu_mats[:, :, k]), @view(lu_ipiv[:, k]), x_sol)

        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            xv = x_sol[β + Pv * (γ - 1) + Pv2 * (δ - 1)]
            change = max(change, abs(xv - x_cell[β, γ, δ, k]))
            y_cell[β, γ, δ, k] = xv
        end
    end
    return change
end

struct _ImexCellBgsOp{FT <: LinearAlgebra.BlasReal, Pv}
    y_cell::Array{FT, 4}
    x_cell::Array{FT, 4}
    lu_mats::Array{FT, 3}
    lu_ipiv::Matrix{LinearAlgebra.BlasInt}
    b_rhs::Vector{FT}
    x_sol::Vector{FT}
    nbr_local::Matrix{Int}
    coords::Matrix{Int32}
    cblocks::Vector{Int}
    b_start::Int
    n_blk::Int
    basis_v::GLLBasis{Pv, FT}
    grid::DGGrid
    qm::FT
    ex::FT
    ey::FT
    ez::FT
    bx::FT
    by::FT
    bz::FT
    c_dt::FT
    n::Int
end
Base.size(op::_ImexCellBgsOp) = (op.n, op.n)
Base.size(op::_ImexCellBgsOp, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::_ImexCellBgsOp{FT}) where {FT} = FT

function LinearAlgebra.mul!(y::AbstractVector{FT}, op::_ImexCellBgsOp{FT}, x::AbstractVector{FT}) where {FT}
    copyto!(op.x_cell, x)
    _imex_bgs_sweep_cell!(
        op.y_cell, op.x_cell, nothing, op.lu_mats, op.lu_ipiv, op.b_rhs, op.x_sol,
        op.nbr_local, op.coords, op.cblocks, op.b_start, op.n_blk,
        op.basis_v, op.grid, op.qm, op.ex, op.ey, op.ez, op.bx, op.by, op.bz, op.c_dt,
    )
    copyto!(y, op.y_cell)
    @inbounds for i in 1:op.n
        y[i] = x[i] - y[i]
    end
    return y
end

function _run_imex_cell_gmres!(
        gws,
        op::_ImexCellBgsOp{FT},
        grhs::Vector{FT},
        atol_ft::FT,
        rtol_ft::FT,
        itmax::Int,
    ) where {FT}
    return _krylov_gmres_ws_solve!(gws, op, grhs, atol_ft, rtol_ft, itmax)
end

function _solve_imex_velocity_level!(
        f_stage_map::Dict{Int, Arr5},
        f_star_map::Dict{Int, Arr5},
        ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        c_dt::FT,
        qm::FT,
        ws::IMEXWorkspace{FT},
        solver::Symbol,
        rtol::Float64,
        itmax::Int,
        n_sweeps::Int,
        sweep_tol::Float64,
    ) where {ND, FT <: LinearAlgebra.BlasReal, Pv, Arr5 <: AbstractArray{FT, 5}}
    _is_gpu_ps(ps) && return _gpu_solve_imex_velocity_level!(
        f_stage_map, f_star_map, ps, fields, basis_v, grid,
        c_dt, qm, solver, rtol, itmax, n_sweeps, sweep_tol,
    )
    L = ps.lev + 1
    nn = fields.n_nodes
    Pv3 = Pv * Pv * Pv
    has_B0 = fields.has_B0
    v_off = 2 * ND
    rtol_ft = FT(rtol)
    atol_ft = zero(FT)

    AMReX.each_fab(fields.Ex[L]) do mfi, _, ex_arr
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        n_act = patch.n_active
        n_act == 0 && return

        ey_arr = AMReX.array4(fields.Ey[L], mfi)
        ez_arr = AMReX.array4(fields.Ez[L], mfi)
        bx_arr = AMReX.array4(fields.Bx[L], mfi)
        by_arr = AMReX.array4(fields.By[L], mfi)
        bz_arr = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx_arr
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by_arr
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz_arr

        f_st = f_stage_map[gid]
        f_sr = f_star_map[gid]
        coords = patch.block_coords
        nbrs = patch.neighbors
        offsets = patch.cell_offsets
        cblocks = patch.cell_blocks
        n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)

        @inbounds for ic in 1:n_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            b_start > b_end && continue
            n_blk = b_end - b_start + 1
            n_dof = Pv3 * n_blk

            x_cell, y_cell, rhs_cell = _ensure_imex_cell_slots!(ws, Pv, n_blk)
            b0 = cblocks[b_start]
            ci, cj, ck = Int(coords[1, b0]), Int(coords[2, b0]), Int(coords[3, b0])

            for k in 1:n_blk
                ws.blk_local[cblocks[b_start + k - 1]] = k
            end
            for k in 1:n_blk
                b = cblocks[b_start + k - 1]
                for d in 1:6
                    nb = Int(nbrs[v_off + d, b])
                    ws.nbr_local[d, k] = nb > 0 ? ws.blk_local[nb] : 0
                end
            end

            gws = nothing
            grhs = nothing
            if solver === :gmres
                gws = get(ws.gmres_ws, n_dof, nothing)
                if gws === nothing
                    gws = _krylov_gmres_workspace(n_dof, FT; memory = ws.krylov_memory)
                    ws.gmres_ws[n_dof] = gws
                end
                grhs = get(ws.gmres_rhs, n_dof, nothing)
                if grhs === nothing
                    grhs = zeros(FT, n_dof)
                    ws.gmres_rhs[n_dof] = grhs
                end
            end

            for sp in 1:nn
                ex = FT(ex_arr[ci, cj, ck, sp]); ey = FT(ey_arr[ci, cj, ck, sp]); ez = FT(ez_arr[ci, cj, ck, sp])
                bx = FT(bx_arr[ci, cj, ck, sp]) + (has_B0 ? FT(b0x[ci, cj, ck, sp]) : zero(FT))
                by = FT(by_arr[ci, cj, ck, sp]) + (has_B0 ? FT(b0y[ci, cj, ck, sp]) : zero(FT))
                bz = FT(bz_arr[ci, cj, ck, sp]) + (has_B0 ? FT(b0z[ci, cj, ck, sp]) : zero(FT))

                max_rhs = floatmin(FT)
                for k in 1:n_blk
                    b = cblocks[b_start + k - 1]
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        val = f_sr[β, γ, δ, sp, b]
                        rhs_cell[β, γ, δ, k] = val
                        max_rhs = max(max_rhs, abs(val))
                    end
                    A_v = @view ws.lu_mats[:, :, k]
                    _imex_local_matrix!(A_v, basis_v, grid, coords[4, b], coords[5, b], coords[6, b], qm, ex, ey, ez, bx, by, bz, c_dt)
                    LAPACK.getrf!(A_v, @view(ws.lu_ipiv[:, k]))
                end

                if solver === :gmres
                    fill!(x_cell, zero(FT))
                    _imex_bgs_sweep_cell!(
                        y_cell, x_cell, rhs_cell, ws.lu_mats, ws.lu_ipiv, ws.b_rhs, ws.x_sol,
                        ws.nbr_local, coords, cblocks, b_start, n_blk,
                        basis_v, grid, qm, ex, ey, ez, bx, by, bz, c_dt,
                    )
                    copyto!(grhs, y_cell)
                    op = _ImexCellBgsOp{FT, Pv}(
                        y_cell, x_cell, ws.lu_mats, ws.lu_ipiv, ws.b_rhs, ws.x_sol,
                        ws.nbr_local, coords, cblocks, b_start, n_blk,
                        basis_v, grid, qm, ex, ey, ez, bx, by, bz, c_dt, n_dof,
                    )
                    sol = _run_imex_cell_gmres!(gws, op, grhs, atol_ft, rtol_ft, itmax)
                    copyto!(x_cell, sol)
                else
                    copyto!(x_cell, rhs_cell)
                    tol = FT(sweep_tol) * max_rhs
                    for _ in 1:n_sweeps
                        chg = _imex_bgs_sweep_cell!(
                            x_cell, x_cell, rhs_cell, ws.lu_mats, ws.lu_ipiv, ws.b_rhs, ws.x_sol,
                            ws.nbr_local, coords, cblocks, b_start, n_blk,
                            basis_v, grid, qm, ex, ey, ez, bx, by, bz, c_dt,
                        )
                        chg <= tol && break
                    end
                end

                for k in 1:n_blk
                    b = cblocks[b_start + k - 1]
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        f_st[β, γ, δ, sp, b] = x_cell[β, γ, δ, k]
                    end
                end
            end

            for k in 1:n_blk
                ws.blk_local[cblocks[b_start + k - 1]] = 0
            end
        end
    end
    return nothing
end

function _imex_copy_patch_arrs!(dst_map::Dict{Int, Arr5}, src_sym::Symbol, ps::PhaseSpaceLevel{ND, FT}) where {ND, FT, Arr5 <: AbstractArray{FT, 5}}
    for (gid, patch) in ps.patches
        src = _patch_buf(patch, src_sym)
        dst = dst_map[gid]
        n_tot = (length(src) ÷ size(src, 5)) * patch.n_active
        n_tot > 0 && copyto!(dst, 1, src, 1, n_tot)
    end
    return nothing
end

function _imex_copy_to_patch!(ps::PhaseSpaceLevel{ND, FT}, dst_sym::Symbol, src_map::Dict{Int, Arr5}) where {ND, FT, Arr5 <: AbstractArray{FT, 5}}
    for (gid, patch) in ps.patches
        dst = _patch_buf(patch, dst_sym)
        src = src_map[gid]
        n_tot = (length(dst) ÷ size(dst, 5)) * patch.n_active
        n_tot > 0 && copyto!(dst, 1, src, 1, n_tot)
    end
    return nothing
end

function _imex_eval_lv_patch!(
        k_imp::Array{FT, 5},
        f_arr::Array{FT, 5},
        patch::PhasePatch{ND, FT},
        ex_arr, ey_arr, ez_arr, bx_arr, by_arr, bz_arr,
        b0x, b0y, b0z, has_B0::Bool,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        qm::FT,
    ) where {ND, FT, Pv}
    n_act = patch.n_active
    n_act == 0 && return nothing
    coords = patch.block_coords
    nbrs = patch.neighbors
    v_off = 2 * ND
    nn = size(f_arr, 4)
    Dw = basis_v.D_weak
    winv = basis_v.w_inv
    ξ = basis_v.ξ
    half = FT(0.5)
    vmin = (FT(grid.vmin[1]), FT(grid.vmin[2]), FT(grid.vmin[3]))
    dv = (FT(grid.dv[1]), FT(grid.dv[2]), FT(grid.dv[3]))
    c_vx = FT(2) * FT(grid.dv_inv[1])
    c_vy = FT(2) * FT(grid.dv_inv[2])
    c_vz = FT(2) * FT(grid.dv_inv[3])

    @inbounds for b in 1:n_act
        ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        nb_px = Int(nbrs[v_off + 1, b]); nb_mx = Int(nbrs[v_off + 2, b])
        nb_py = Int(nbrs[v_off + 3, b]); nb_my = Int(nbrs[v_off + 4, b])
        nb_pz = Int(nbrs[v_off + 5, b]); nb_mz = Int(nbrs[v_off + 6, b])

        for sp in 1:nn
            ex = FT(ex_arr[ci, cj, ck, sp]); ey = FT(ey_arr[ci, cj, ck, sp]); ez = FT(ez_arr[ci, cj, ck, sp])
            bx = FT(bx_arr[ci, cj, ck, sp]) + (has_B0 ? FT(b0x[ci, cj, ck, sp]) : zero(FT))
            by = FT(by_arr[ci, cj, ck, sp]) + (has_B0 ? FT(b0y[ci, cj, ck, sp]) : zero(FT))
            bz = FT(bz_arr[ci, cj, ck, sp]) + (has_B0 ? FT(b0z[ci, cj, ck, sp]) : zero(FT))

            for δ in 1:Pv
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                for γ in 1:Pv
                    vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                    for β in 1:Pv
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                        ax, ay, az = _imex_acc(qm, ex, ey, ez, bx, by, bz, vx, vy, vz)
                        own = f_arr[β, γ, δ, sp, b]

                        lvx = zero(FT); lvy = zero(FT); lvz = zero(FT)
                        @muladd for m in 1:Pv
                            lvx = lvx + Dw[β, m] * f_arr[m, γ, δ, sp, b]
                            lvy = lvy + Dw[γ, m] * f_arr[β, m, δ, sp, b]
                            lvz = lvz + Dw[δ, m] * f_arr[β, γ, m, sp, b]
                        end
                        lvx *= ax; lvy *= ay; lvz *= az

                        if β == Pv
                            nbr = nb_px == 0 ? zero(FT) : f_arr[1, γ, δ, sp, nb_px]
                            lvx += (ax > zero(FT) ? ax * own : ax * nbr) * winv[Pv]
                        elseif β == 1
                            nbr = nb_mx == 0 ? zero(FT) : f_arr[Pv, γ, δ, sp, nb_mx]
                            lvx -= (ax > zero(FT) ? ax * nbr : ax * own) * winv[1]
                        end
                        if γ == Pv
                            nbr = nb_py == 0 ? zero(FT) : f_arr[β, 1, δ, sp, nb_py]
                            lvy += (ay > zero(FT) ? ay * own : ay * nbr) * winv[Pv]
                        elseif γ == 1
                            nbr = nb_my == 0 ? zero(FT) : f_arr[β, Pv, δ, sp, nb_my]
                            lvy -= (ay > zero(FT) ? ay * nbr : ay * own) * winv[1]
                        end
                        if δ == Pv
                            nbr = nb_pz == 0 ? zero(FT) : f_arr[β, γ, 1, sp, nb_pz]
                            lvz += (az > zero(FT) ? az * own : az * nbr) * winv[Pv]
                        elseif δ == 1
                            nbr = nb_mz == 0 ? zero(FT) : f_arr[β, γ, Pv, sp, nb_mz]
                            lvz -= (az > zero(FT) ? az * nbr : az * own) * winv[1]
                        end

                        k_imp[β, γ, δ, sp, b] = -(c_vx * lvx + c_vy * lvy + c_vz * lvz)
                    end
                end
            end
        end
    end
    return nothing
end

function _imex_eval_lv_level!(
        k_imp_map::Dict{Int, Arr5},
        f_src_map::Dict{Int, Arr5},
        ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        qm::FT,
    ) where {ND, FT, Pv, Arr5 <: AbstractArray{FT, 5}}
    _is_gpu_ps(ps) && return _gpu_imex_eval_lv_level!(k_imp_map, f_src_map, ps, fields, basis_v, grid, qm)
    L = ps.lev + 1
    has_B0 = fields.has_B0
    AMReX.each_fab(fields.Ex[L]) do mfi, _, ex_arr
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        patch.n_active == 0 && return
        _imex_eval_lv_patch!(
            k_imp_map[gid], f_src_map[gid], patch,
            ex_arr, AMReX.array4(fields.Ey[L], mfi), AMReX.array4(fields.Ez[L], mfi),
            AMReX.array4(fields.Bx[L], mfi), AMReX.array4(fields.By[L], mfi), AMReX.array4(fields.Bz[L], mfi),
            has_B0 ? AMReX.array4(fields.B0x[L], mfi) : ex_arr,
            has_B0 ? AMReX.array4(fields.B0y[L], mfi) : ex_arr,
            has_B0 ? AMReX.array4(fields.B0z[L], mfi) : ex_arr,
            has_B0, basis_v, grid, qm,
        )
    end
    return nothing
end

"""
    imex_ark2_hybrid_step!(sim, dt; tableau=ars222(), solver=:gmres, rtol=1e-7, itmax=40, n_sweeps=20, sweep_tol=1e-10, ws=nothing)

Stiffly accurate 2nd-order L-stable `ARS(2,2,2)` IMEX-ARK hybrid stepper:
- Explicit spatial advection (`-v · ∇_x f`) evaluated with full patch/MPI face-trace exchange.
- Implicit velocity-space Lorentz acceleration (`-a · ∇_v f`) decoupled per spatial node `(ic, sp)`
  and solved via LAPACK `(Pv^3 × Pv^3)` block-LU preconditioned block-Gauss-Seidel GMRES (`:gmres`)
  or pure block-Gauss-Seidel sweeps (`:gauss_seidel`), including split background `fields.B0`.
- Predictor–corrector self-consistent electric field refresh at each implicit stage, Strang-coupled
  to Faraday subcycling.
"""
function imex_ark2_hybrid_step!(
        sim,
        dt::Real;
        tableau::ARKTableau = ars222(; FT = Float64),
        solver::Symbol = :gmres,
        rtol::Real = 1.0e-7,
        itmax::Int = 40,
        n_sweeps::Int = 20,
        sweep_tol::Real = 1.0e-10,
        ws::Union{Nothing, IMEXWorkspace} = nothing,
    )
    solver in (:gmres, :gauss_seidel) || throw(ArgumentError("solver must be :gmres or :gauss_seidel (got :$solver)"))
    return _with_gpu_stream(sim.grid; sync_on_exit = false) do
        _imex_ark2_hybrid_step_impl!(sim, Float64(dt), tableau, solver, rtol, itmax, n_sweeps, sweep_tol, ws)
    end
end

function _imex_ark2_hybrid_step_impl!(
        sim,
        dt_f::Float64,
        tableau::ARKTableau,
        solver::Symbol,
        rtol::Real,
        itmax::Int,
        n_sweeps::Int,
        sweep_tol::Real,
        ws::Union{Nothing, IMEXWorkspace},
    )
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)

    first_patch = sim.phase[1].patches[first(keys(sim.phase[1].patches))]
    FT = eltype(first_patch.f)
    Arr5 = typeof(first_patch.f)
    dt_ft = FT(dt_f)
    γ = FT(tableau.A_imp[2, 2])
    δ = FT(tableau.A_exp[3, 1])
    ws_eff = ws === nothing ? create_imex_workspace(sim) : ws

    _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    _sync_amr_levels!(sim)

    # Map stage arrays per (s, lev, gid)
    f_n_maps = [[Dict{Int, Arr5}() for _ in 1:nlev] for _ in 1:n_sp]
    f_star_maps = [[Dict{Int, Arr5}() for _ in 1:nlev] for _ in 1:n_sp]
    f_stage_maps = [[Dict{Int, Arr5}() for _ in 1:nlev] for _ in 1:n_sp]
    k1_exp_maps = [[Dict{Int, Arr5}() for _ in 1:nlev] for _ in 1:n_sp]
    k2_exp_maps = [[Dict{Int, Arr5}() for _ in 1:nlev] for _ in 1:n_sp]

    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        for lev in 0:(nlev - 1), (gid, patch) in pl[lev + 1].patches
            bufs = _ensure_imex_stage_bufs!(ws_eff, s, lev, gid, patch)
            f_n_maps[s][lev + 1][gid] = bufs[1]
            f_star_maps[s][lev + 1][gid] = bufs[2]
            f_stage_maps[s][lev + 1][gid] = bufs[3]
            k1_exp_maps[s][lev + 1][gid] = bufs[4]
            k2_exp_maps[s][lev + 1][gid] = bufs[5]
        end
    end

    # Stage 1: f_n = f^n, k1_exp = L_x(f^n)
    _exchange_all_vlasov_ghosts!(sim)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = FT(ms === nothing ? grid.qm : ms.species[s].qm)
        for lev in 0:(nlev - 1)
            L = lev + 1
            ps = pl[L]
            ct_imf = _obstacle_mask_for_level(sim, lev)
            _imex_copy_patch_arrs!(f_n_maps[s][L], :f, ps)
            vlasov_stage_update!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 0.0, 1.0; dest_field = :rhs, src_field = :f, base_field = :f,
                qm_override = 0.0, cell_type_imf = ct_imf,
            )
            _imex_copy_patch_arrs!(k1_exp_maps[s][L], :rhs, ps)

            # Stage 2 predictor: f* = f^n + γ dt k1_exp -> put into patch.f to refresh E
            c_gdt = γ * dt_ft
            if _is_gpu_ps(ps)
                for patch in ps.patch_list
                    gid = patch.gid
                    n_act = patch.n_active
                    n_act == 0 && continue
                    fs_star = f_star_maps[s][L][gid]
                    _gpu_patch_lincomb2!(fs_star, f_n_maps[s][L][gid], k1_exp_maps[s][L][gid], one(FT), c_gdt, n_act, patch.backend)
                    n_tot = (length(patch.f) ÷ size(patch.f, 5)) * n_act
                    copyto!(patch.f, 1, fs_star, 1, n_tot)
                end
            else
                for (gid, patch) in ps.patches
                    n_tot = (length(patch.f) ÷ size(patch.f, 5)) * patch.n_active
                    fn = f_n_maps[s][L][gid]; fs_star = f_star_maps[s][L][gid]; k1 = k1_exp_maps[s][L][gid]
                    @inbounds @muladd for i in 1:n_tot
                        val = fn[i] + c_gdt * k1[i]
                        fs_star[i] = val
                        patch.f[i] = val
                    end
                end
            end
        end
    end

    # Stage 2 implicit solve + predictor-corrector self-consistent E refresh
    for pass in 1:2
        _recompute_all_moments!(sim)
        _refresh_ohm!(sim)
        _sync_amr_levels!(sim)
        for s in 1:n_sp
            pl = ms === nothing ? sim.phase : ms.phases[s]
            qm_s = FT(ms === nothing ? grid.qm : ms.species[s].qm)
            for lev in 0:(nlev - 1)
                L = lev + 1
                ps = pl[L]
                _solve_imex_velocity_level!(
                    f_stage_maps[s][L], f_star_maps[s][L], ps, sim.fields, sim.basis_v, grid,
                    γ * dt_ft, qm_s, ws_eff, solver, Float64(rtol), itmax, n_sweeps, Float64(sweep_tol),
                )
                _imex_copy_to_patch!(ps, :f, f_stage_maps[s][L])
            end
        end
    end

    # Evaluate k2_exp = L_x(f^(2)) and k2_imp = L_v(f^(2)) at consistent E^(2), B
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim)
    _sync_amr_levels!(sim)
    _exchange_all_vlasov_ghosts!(sim)

    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = FT(ms === nothing ? grid.qm : ms.species[s].qm)
        for lev in 0:(nlev - 1)
            L = lev + 1
            ps = pl[L]
            ct_imf = _obstacle_mask_for_level(sim, lev)
            vlasov_stage_update!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 0.0, 1.0; dest_field = :rhs, src_field = :f, base_field = :f,
                qm_override = 0.0, cell_type_imf = ct_imf,
            )
            _imex_copy_patch_arrs!(k2_exp_maps[s][L], :rhs, ps)

            # Reuse f_star as temporary for k2_imp, then overwrite f_star with Stage 3 predictor!
            _imex_eval_lv_level!(f_star_maps[s][L], f_stage_maps[s][L], ps, sim.fields, sim.basis_v, grid, qm_s)

            w1 = dt_ft * δ
            w2 = dt_ft * (one(FT) - δ)
            w3 = dt_ft * (one(FT) - γ)
            if _is_gpu_ps(ps)
                for patch in ps.patch_list
                    gid = patch.gid
                    n_act = patch.n_active
                    n_act == 0 && continue
                    fs_star = f_star_maps[s][L][gid]
                    _gpu_patch_blend3!(fs_star, f_n_maps[s][L][gid], k1_exp_maps[s][L][gid], k2_exp_maps[s][L][gid], fs_star, w1, w2, w3, n_act, patch.backend)
                    n_tot = (length(patch.f) ÷ size(patch.f, 5)) * n_act
                    copyto!(patch.f, 1, fs_star, 1, n_tot)
                end
            else
                for (gid, patch) in ps.patches
                    n_tot = (length(patch.f) ÷ size(patch.f, 5)) * patch.n_active
                    fn = f_n_maps[s][L][gid]; fs_star = f_star_maps[s][L][gid]
                    k1 = k1_exp_maps[s][L][gid]; k2 = k2_exp_maps[s][L][gid]
                    @inbounds @muladd for i in 1:n_tot
                        val = fn[i] + w1 * k1[i] + w2 * k2[i] + w3 * fs_star[i]
                        fs_star[i] = val
                        patch.f[i] = val
                    end
                end
            end
        end
    end

    # Stage 3 implicit solve + predictor-corrector self-consistent E refresh
    for pass in 1:2
        _recompute_all_moments!(sim)
        _refresh_ohm!(sim)
        _sync_amr_levels!(sim)
        for s in 1:n_sp
            pl = ms === nothing ? sim.phase : ms.phases[s]
            qm_s = FT(ms === nothing ? grid.qm : ms.species[s].qm)
            for lev in 0:(nlev - 1)
                L = lev + 1
                ps = pl[L]
                _solve_imex_velocity_level!(
                    f_stage_maps[s][L], f_star_maps[s][L], ps, sim.fields, sim.basis_v, grid,
                    γ * dt_ft, qm_s, ws_eff, solver, Float64(rtol), itmax, n_sweeps, Float64(sweep_tol),
                )
                _imex_copy_to_patch!(ps, :f, f_stage_maps[s][L])
            end
        end
    end

    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        for lev in 0:(nlev - 1)
            sim.use_limiter && _apply_limiter!(pl[lev + 1], sim.basis_x, sim.basis_v, grid, Val(sim.limiter_mode))
        end
    end
    _recompute_all_moments!(sim)
    _refresh_ohm!(sim)
    _sync_amr_levels!(sim)
    _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    if sim.bcs !== nothing
        for lev in 0:(nlev - 1)
            apply_domain_boundaries_fields!(sim.fields, grid, sim.bcs, lev)
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end
