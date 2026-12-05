# ==============================================================================
# Portable GPU Kernels for Collisions, Obstacles, Ionosphere, CFL Steppers,
# AMR Transfers / Mortars / Reflux / Tagging, and Diagnostics / Plotfiles
# ==============================================================================

const _PHYS_WG = 64

# ------------------------------------------------------------------------------
# Shared Vector / Buffer Helpers for GPU Patches
# ------------------------------------------------------------------------------

@kernel function _gpu_lincomb2_blocks_kernel!(
        dst, @Const(a), @Const(b), c1::FT, c2::FT, stride::Int,
    ) where {FT}
    k, blk = @index(Global, NTuple)
    @inbounds begin
        idx = (blk - 1) * stride + k
        dst[idx] = c1 * a[idx] + c2 * b[idx]
    end
end

@kernel function _gpu_axpy_blocks_kernel!(
        dst, @Const(a), c::FT, stride::Int,
    ) where {FT}
    k, blk = @index(Global, NTuple)
    @inbounds begin
        idx = (blk - 1) * stride + k
        dst[idx] += c * a[idx]
    end
end

@kernel function _gpu_blend3_blocks_kernel!(
        dst, @Const(a), @Const(b), @Const(c), @Const(d),
        w1::FT, w2::FT, w3::FT, stride::Int,
    ) where {FT}
    k, blk = @index(Global, NTuple)
    @inbounds begin
        idx = (blk - 1) * stride + k
        dst[idx] = a[idx] + w1 * b[idx] + w2 * c[idx] + w3 * d[idx]
    end
end

@inline function _gpu_patch_lincomb2!(dst, a, b, c1::FT, c2::FT, n_act::Int, backend) where {FT}
    n_act == 0 && return nothing
    stride = length(dst) ÷ size(dst, 5)
    wg = (_choose_wg_1d(stride), 1)
    _gpu_lincomb2_blocks_kernel!(backend, wg)(dst, a, b, c1, c2, stride; ndrange = (stride, n_act))
    return nothing
end

@inline function _gpu_patch_blend3!(dst, a, b, c, d, w1::FT, w2::FT, w3::FT, n_act::Int, backend) where {FT}
    n_act == 0 && return nothing
    stride = length(dst) ÷ size(dst, 5)
    wg = (_choose_wg_1d(stride), 1)
    _gpu_blend3_blocks_kernel!(backend, wg)(dst, a, b, c, d, w1, w2, w3, stride; ndrange = (stride, n_act))
    return nothing
end

# ------------------------------------------------------------------------------
# 1. Collisions (BGK, BGK-ETD2RK, Dougherty, Coulomb, Ion-Neutral Source)
# ------------------------------------------------------------------------------

@kernel function _gpu_bgk_step_kernel!(
        f_arr, @Const(gx), @Const(gy), @Const(gz), @Const(coords),
        @Const(offsets), @Const(cblocks), wv::SVector{Pv, FT},
        vol_v::FT, decay::FT, one_m_decay::FT, nn::Int, n_sp_cells::Int,
    ) where {Pv, FT}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))
    smem = @localmem FT (64,)
    smem_Z = @localmem FT (64,)

    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        if ic <= n_sp_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            if b_start <= b_end
                Pv2 = Pv * Pv
                Pv3 = Pv2 * Pv
                stride = b_end - b_start + 1

                # Compute norm_M and sum_f across all active blocks in cell `ic`
                acc_Z = zero(FT)
                acc_f = zero(FT)
                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
                        w3 = wv[β] * wv[γ] * wv[δ] * vol_v
                        g = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
                        acc_Z += g * w3
                        acc_f += f_arr[β, γ, δ, sp, b] * w3
                    end
                end
                smem_Z[tid] = acc_Z
                smem[tid] = acc_f
                @synchronize

                s = wg ÷ 2
                while s > 0
                    if tid <= s
                        smem_Z[tid] += smem_Z[tid + s]
                        smem[tid] += smem[tid + s]
                    end
                    @synchronize
                    s ÷= 2
                end

                Z_val = smem_Z[1]
                inv_Z = Z_val > FT(1.0e-30) ? inv(Z_val) : zero(FT)
                m_eq = one_m_decay * smem[1] * inv_Z

                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
                        g = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
                        f_arr[β, γ, δ, sp, b] = decay * f_arr[β, γ, δ, sp, b] + m_eq * g
                    end
                end
            end
        end
    end
end

@kernel function _gpu_etd2rk_z0_stage1_kernel!(
        f_out, f_base, @Const(f_euler1), half::FT, stride::Int,
    ) where {FT}
    k, blk = @index(Global, NTuple)
    @inbounds begin
        idx = (blk - 1) * stride + k
        fe = f_euler1[idx]
        f_out[idx] = fe
        f_base[idx] = half * (f_base[idx] + fe)
    end
end

@kernel function _gpu_etd2rk_z0_stage2_kernel!(
        f1, @Const(f_base), @Const(f_euler2), half::FT, stride::Int,
    ) where {FT}
    k, blk = @index(Global, NTuple)
    @inbounds begin
        idx = (blk - 1) * stride + k
        f1[idx] = f_base[idx] + half * (f_euler2[idx] - f1[idx])
    end
end

@kernel function _gpu_bgk_etd2rk_stage1_kernel!(
        f_out, f_base, @Const(f_euler1), @Const(gx), @Const(gy), @Const(gz), @Const(coords),
        @Const(offsets), @Const(cblocks), wv::SVector{Pv, FT},
        vol_v::FT, c1::FT, c2::FT, c3::FT, c4::FT, c5::FT, c6::FT, nn::Int, n_sp_cells::Int,
    ) where {Pv, FT}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))
    smem_s = @localmem FT (64,)
    smem_n = @localmem FT (64,)
    smem_Z = @localmem FT (64,)

    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        if ic <= n_sp_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            if b_start <= b_end
                Pv2 = Pv * Pv
                Pv3 = Pv2 * Pv
                stride = b_end - b_start + 1

                acc_Z = zero(FT); acc_s0 = zero(FT); acc_sd1 = zero(FT)
                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
                        w3 = wv[β] * wv[γ] * wv[δ] * vol_v
                        g = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
                        fn_val = f_base[β, γ, δ, sp, b]
                        d1_val = f_euler1[β, γ, δ, sp, b] - fn_val
                        acc_Z += g * w3
                        acc_s0 += fn_val * w3
                        acc_sd1 += d1_val * w3
                    end
                end
                smem_Z[tid] = acc_Z
                smem_s[tid] = acc_s0
                smem_n[tid] = acc_sd1
                @synchronize

                s = wg ÷ 2
                while s > 0
                    if tid <= s
                        smem_Z[tid] += smem_Z[tid + s]
                        smem_s[tid] += smem_s[tid + s]
                        smem_n[tid] += smem_n[tid + s]
                    end
                    @synchronize
                    s ÷= 2
                end

                Z_val = smem_Z[1]
                inv_Z = Z_val > FT(1.0e-30) ? inv(Z_val) : zero(FT)
                m1 = (c4 * smem_s[1] + c5 * smem_n[1]) * inv_Z
                m2_delta = c6 * smem_n[1] * inv_Z

                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
                        g = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
                        fn_val = f_base[β, γ, δ, sp, b]
                        d1_val = f_euler1[β, γ, δ, sp, b] - fn_val
                        f1_val = c1 * fn_val + c2 * d1_val + m1 * g
                        f_out[β, γ, δ, sp, b] = f1_val
                        f_base[β, γ, δ, sp, b] = f1_val - c3 * d1_val - m2_delta * g
                    end
                end
            end
        end
    end
end

@kernel function _gpu_bgk_etd2rk_stage2_kernel!(
        f1, @Const(f_base), @Const(f_euler2), @Const(gx), @Const(gy), @Const(gz), @Const(coords),
        @Const(offsets), @Const(cblocks), wv::SVector{Pv, FT},
        vol_v::FT, phi2::FT, half_m_phi2::FT, nn::Int, n_sp_cells::Int,
    ) where {Pv, FT}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))
    smem_d2 = @localmem FT (64,)
    smem_Z = @localmem FT (64,)

    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        if ic <= n_sp_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            if b_start <= b_end
                Pv2 = Pv * Pv
                Pv3 = Pv2 * Pv
                stride = b_end - b_start + 1

                acc_Z = zero(FT); acc_d2 = zero(FT)
                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
                        w3 = wv[β] * wv[γ] * wv[δ] * vol_v
                        g = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
                        acc_Z += g * w3
                        acc_d2 += (f_euler2[β, γ, δ, sp, b] - f1[β, γ, δ, sp, b]) * w3
                    end
                end
                smem_Z[tid] = acc_Z
                smem_d2[tid] = acc_d2
                @synchronize

                s = wg ÷ 2
                while s > 0
                    if tid <= s
                        smem_Z[tid] += smem_Z[tid + s]
                        smem_d2[tid] += smem_d2[tid + s]
                    end
                    @synchronize
                    s ÷= 2
                end

                Z_val = smem_Z[1]
                inv_Z = Z_val > FT(1.0e-30) ? inv(Z_val) : zero(FT)
                m_d2 = half_m_phi2 * (smem_d2[1] * inv_Z)

                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
                        g = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
                        d2v = f_euler2[β, γ, δ, sp, b] - f1[β, γ, δ, sp, b]
                        f1[β, γ, δ, sp, b] = f_base[β, γ, δ, sp, b] + phi2 * d2v + m_d2 * g
                    end
                end
            end
        end
    end
end

function _gpu_bgk_collision_step!(ps::PhaseSpaceLevel{ND, FT}, op, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND}, dt::Real) where {ND, FT, Pv}
    z = op.nu * Float64(dt)
    z == 0.0 && return nothing
    decay = FT(exp(-z))
    one_m_decay = FT(-expm1(-z))
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nn = grid.P^ND
    gx_h, gy_h, gz_h = _bgk_gaussian_factors(op.Tn, op.un, basis_v, grid)
    wv = SVector{Pv, FT}(basis_v.w)

    _with_gpu_stream(grid; sync_on_exit = false) do
        for patch in ps.patch_list
            patch.n_active == 0 && continue
            backend = patch.backend
            gx = Adapt.adapt(backend, gx_h)
            gy = Adapt.adapt(backend, gy_h)
            gz = Adapt.adapt(backend, gz_h)
            n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
            _gpu_bgk_step_kernel!(backend, _PHYS_WG)(
                patch.f, gx, gy, gz, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
                wv, vol_v, decay, one_m_decay, nn, n_sp_cells;
                ndrange = _PHYS_WG * nn * n_sp_cells,
            )
            _sync_backend(backend)
        end
    end
    return nothing
end

function _gpu_bgk_etd2rk_stage1!(
        f_out, f_base, f_euler1, patch::PhasePatch{ND, FT},
        gx_h::Matrix{FT}, gy_h::Matrix{FT}, gz_h::Matrix{FT},
        wv::SVector{Pv, FT}, vol_v::FT, nn::Int, z::Float64,
    ) where {ND, FT, Pv}
    patch.n_active == 0 && return nothing
    backend = patch.backend
    if z <= 0.0
        stride = length(f_out) ÷ size(f_out, 5)
        wg = (_choose_wg_1d(stride), 1)
        _gpu_etd2rk_z0_stage1_kernel!(backend, wg)(
            f_out, f_base, f_euler1, FT(0.5), stride; ndrange = (stride, patch.n_active),
        )
        _sync_backend(backend)
        return nothing
    end
    c1, c2, c3, c4, c5, c6 = _etd2rk_coefs(FT, z)
    gx = Adapt.adapt(backend, gx_h)
    gy = Adapt.adapt(backend, gy_h)
    gz = Adapt.adapt(backend, gz_h)
    n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
    _gpu_bgk_etd2rk_stage1_kernel!(backend, _PHYS_WG)(
        f_out, f_base, f_euler1, gx, gy, gz, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
        wv, vol_v, c1, c2, c3, c4, c5, c6, nn, n_sp_cells;
        ndrange = _PHYS_WG * nn * n_sp_cells,
    )
    _sync_backend(backend)
    return nothing
end

function _gpu_bgk_etd2rk_stage2!(
        f1, f_base, f_euler2, patch::PhasePatch{ND, FT},
        gx_h::Matrix{FT}, gy_h::Matrix{FT}, gz_h::Matrix{FT},
        wv::SVector{Pv, FT}, vol_v::FT, nn::Int, z::Float64,
    ) where {ND, FT, Pv}
    patch.n_active == 0 && return nothing
    backend = patch.backend
    if z <= 0.0
        stride = length(f1) ÷ size(f1, 5)
        wg = (_choose_wg_1d(stride), 1)
        _gpu_etd2rk_z0_stage2_kernel!(backend, wg)(
            f1, f_base, f_euler2, FT(0.5), stride; ndrange = (stride, patch.n_active),
        )
        _sync_backend(backend)
        return nothing
    end
    _, _, phi2, _, _, half_m_phi2 = _etd2rk_coefs(FT, z)
    gx = Adapt.adapt(backend, gx_h)
    gy = Adapt.adapt(backend, gy_h)
    gz = Adapt.adapt(backend, gz_h)
    n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
    _gpu_bgk_etd2rk_stage2_kernel!(backend, _PHYS_WG)(
        f1, f_base, f_euler2, gx, gy, gz, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
        wv, vol_v, phi2, half_m_phi2, nn, n_sp_cells;
        ndrange = _PHYS_WG * nn * n_sp_cells,
    )
    _sync_backend(backend)
    return nothing
end

# ------------------------------------------------------------------------------
# Dougherty Fokker-Planck Collision Operator (GPU)
# ------------------------------------------------------------------------------

@kernel function _gpu_dougherty_moments_kernel!(
        mom_buf, @Const(f_arr), @Const(coords), @Const(offsets), @Const(cblocks),
        ξ::SVector{Pv, FT}, w::SVector{Pv, FT}, vmin::SVector{3, FT}, dv::SVector{3, FT},
        vol_factor::FT, vth_floor::FT, nn::Int, n_sp_cells::Int,
    ) where {Pv, FT}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))
    sm_n = @localmem FT (64,)
    sm_mx = @localmem FT (64,)
    sm_my = @localmem FT (64,)
    sm_mz = @localmem FT (64,)
    sm_en = @localmem FT (64,)

    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        if ic <= n_sp_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            an = zero(FT); amx = zero(FT); amy = zero(FT); amz = zero(FT); aen = zero(FT)
            if b_start <= b_end
                Pv2 = Pv * Pv
                Pv3 = Pv2 * Pv
                stride = b_end - b_start + 1
                half = FT(0.5)
                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        vx = vmin[1] + dv[1] * (FT(Int(coords[4, b]) - 1) + (ξ[β] + one(FT)) * half)
                        vy = vmin[2] + dv[2] * (FT(Int(coords[5, b]) - 1) + (ξ[γ] + one(FT)) * half)
                        vz = vmin[3] + dv[3] * (FT(Int(coords[6, b]) - 1) + (ξ[δ] + one(FT)) * half)
                        wt = (w[β] * w[γ] * w[δ] * vol_factor) * f_arr[β, γ, δ, sp, b]
                        an += wt
                        amx += wt * vx
                        amy += wt * vy
                        amz += wt * vz
                        aen += wt * (vx * vx + vy * vy + vz * vz)
                    end
                end
            end
            sm_n[tid] = an
            sm_mx[tid] = amx; sm_my[tid] = amy; sm_mz[tid] = amz
            sm_en[tid] = aen
            @synchronize

            s = wg ÷ 2
            while s > 0
                if tid <= s
                    sm_n[tid] += sm_n[tid + s]
                    sm_mx[tid] += sm_mx[tid + s]
                    sm_my[tid] += sm_my[tid + s]
                    sm_mz[tid] += sm_mz[tid + s]
                    sm_en[tid] += sm_en[tid + s]
                end
                @synchronize
                s ÷= 2
            end

            if tid == 1
                n_val = sm_n[1]
                if n_val > FT(1.0e-30)
                    inv_n = inv(n_val)
                    ux = sm_mx[1] * inv_n
                    uy = sm_my[1] * inv_n
                    uz = sm_mz[1] * inv_n
                    vth2 = (sm_en[1] * inv_n - (ux * ux + uy * uy + uz * uz)) / FT(3)
                    vth2 = max(vth2, vth_floor * vth_floor)
                else
                    n_val = zero(FT); ux = zero(FT); uy = zero(FT); uz = zero(FT)
                    vth2 = vth_floor * vth_floor
                end
                mom_buf[1, sp, ic] = n_val
                mom_buf[2, sp, ic] = ux
                mom_buf[3, sp, ic] = uy
                mom_buf[4, sp, ic] = uz
                mom_buf[5, sp, ic] = vth2
            end
        end
    end
end

@kernel function _gpu_dougherty_raw_rhs_kernel!(
        R_raw, @Const(f_arr), @Const(mom_buf), @Const(coords), @Const(nbrs),
        D::SMatrix{Pv, Pv, FT}, Dw::SMatrix{Pv, Pv, FT}, ξ::SVector{Pv, FT},
        winv::SVector{Pv, FT}, vmin::SVector{3, FT}, dv::SVector{3, FT},
        dv_inv::SVector{3, FT}, dscale::SVector{3, FT},
        nu::FT, sigma::FT, accumulate::Bool,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        v_off::Int, nn::Int, n_act::Int,
    ) where {Pv, FT}
    β, γ, δ, sp, b = @index(Global, NTuple)
    @inbounds begin
        nx = length(rx); ny = length(ry)
        ci = Int(coords[1, b]) - first(rx) + 1
        cj = Int(coords[2, b]) - first(ry) + 1
        ck = Int(coords[3, b]) - first(rz) + 1
        ic = (ci - 1) + nx * ((cj - 1) + ny * (ck - 1)) + 1

        n_val = mom_buf[1, sp, ic]
        if n_val <= FT(1.0e-30)
            if !accumulate
                R_raw[β, γ, δ, sp, b] = zero(FT)
            end
        else
            ux = mom_buf[2, sp, ic]
            uy = mom_buf[3, sp, ic]
            uz = mom_buf[4, sp, ic]
            vth2 = mom_buf[5, sp, ic]

            half = FT(0.5)
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
            vx_s = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
            vy_s = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
            vz_s = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)

            nb_px = Int(nbrs[v_off + 1, b]); nb_mx = Int(nbrs[v_off + 2, b])
            nb_py = Int(nbrs[v_off + 3, b]); nb_my = Int(nbrs[v_off + 4, b])
            nb_pz = Int(nbrs[v_off + 5, b]); nb_mz = Int(nbrs[v_off + 6, b])

            fx = ntuple(k -> f_arr[k, γ, δ, sp, b], Val(Pv))
            fy = ntuple(k -> f_arr[β, k, δ, sp, b], Val(Pv))
            fz = ntuple(k -> f_arr[β, γ, k, sp, b], Val(Pv))
            val = fx[β]

            sx = zero(FT); sy = zero(FT); sz = zero(FT)
            FxR = zero(FT); FxL = zero(FT)
            FyR = zero(FT); FyL = zero(FT)
            FzR = zero(FT); FzL = zero(FT)

            @muladd for m in 1:Pv
                dfx = D[m, 1] * fx[1]
                dfy = D[m, 1] * fy[1]
                dfz = D[m, 1] * fz[1]
                for k in 2:Pv
                    dfx = dfx + D[m, k] * fx[k]
                    dfy = dfy + D[m, k] * fy[k]
                    dfz = dfz + D[m, k] * fz[k]
                end

                vxm = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[m] + one(FT)) * half)
                Fxm = (vxm - ux) * fx[m] + vth2 * (dscale[1] * dfx)
                sx = sx + Dw[β, m] * Fxm
                if m == Pv
                    FxR = Fxm
                elseif m == 1
                    FxL = Fxm
                end

                vym = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[m] + one(FT)) * half)
                Fym = (vym - uy) * fy[m] + vth2 * (dscale[2] * dfy)
                sy = sy + Dw[γ, m] * Fym
                if m == Pv
                    FyR = Fym
                elseif m == 1
                    FyL = Fym
                end

                vzm = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[m] + one(FT)) * half)
                Fzm = (vzm - uz) * fz[m] + vth2 * (dscale[3] * dfz)
                sz = sz + Dw[δ, m] * Fzm
                if m == Pv
                    FzR = Fzm
                elseif m == 1
                    FzL = Fzm
                end
            end

            acc = dscale[1] * sx + dscale[2] * sy + dscale[3] * sz

            if β == Pv && nb_px > 0
                fnb = f_arr[1, γ, δ, sp, nb_px]
                dfnb = D[1, 1] * fnb
                @muladd for k in 2:Pv
                    dfnb = dfnb + D[1, k] * f_arr[k, γ, δ, sp, nb_px]
                end
                Fnb = (vx_s - ux) * fnb + vth2 * (dscale[1] * dfnb)
                Fhat = half * (FxR + Fnb) + sigma * vth2 * dv_inv[1] * (fnb - val)
                acc += dscale[1] * Fhat * winv[Pv]
            elseif β == 1 && nb_mx > 0
                fnb = f_arr[Pv, γ, δ, sp, nb_mx]
                dfnb = D[Pv, 1] * f_arr[1, γ, δ, sp, nb_mx]
                @muladd for k in 2:Pv
                    dfnb = dfnb + D[Pv, k] * f_arr[k, γ, δ, sp, nb_mx]
                end
                Fnb = (vx_s - ux) * fnb + vth2 * (dscale[1] * dfnb)
                Fhat = half * (FxL + Fnb) - sigma * vth2 * dv_inv[1] * (fnb - val)
                acc -= dscale[1] * Fhat * winv[1]
            end

            if γ == Pv && nb_py > 0
                fnb = f_arr[β, 1, δ, sp, nb_py]
                dfnb = D[1, 1] * fnb
                @muladd for k in 2:Pv
                    dfnb = dfnb + D[1, k] * f_arr[β, k, δ, sp, nb_py]
                end
                Fnb = (vy_s - uy) * fnb + vth2 * (dscale[2] * dfnb)
                Fhat = half * (FyR + Fnb) + sigma * vth2 * dv_inv[2] * (fnb - val)
                acc += dscale[2] * Fhat * winv[Pv]
            elseif γ == 1 && nb_my > 0
                fnb = f_arr[β, Pv, δ, sp, nb_my]
                dfnb = D[Pv, 1] * f_arr[β, 1, δ, sp, nb_my]
                @muladd for k in 2:Pv
                    dfnb = dfnb + D[Pv, k] * f_arr[β, k, δ, sp, nb_my]
                end
                Fnb = (vy_s - uy) * fnb + vth2 * (dscale[2] * dfnb)
                Fhat = half * (FyL + Fnb) - sigma * vth2 * dv_inv[2] * (fnb - val)
                acc -= dscale[2] * Fhat * winv[1]
            end

            if δ == Pv && nb_pz > 0
                fnb = f_arr[β, γ, 1, sp, nb_pz]
                dfnb = D[1, 1] * fnb
                @muladd for k in 2:Pv
                    dfnb = dfnb + D[1, k] * f_arr[β, γ, k, sp, nb_pz]
                end
                Fnb = (vz_s - uz) * fnb + vth2 * (dscale[3] * dfnb)
                Fhat = half * (FzR + Fnb) + sigma * vth2 * dv_inv[3] * (fnb - val)
                acc += dscale[3] * Fhat * winv[Pv]
            elseif δ == 1 && nb_mz > 0
                fnb = f_arr[β, γ, Pv, sp, nb_mz]
                dfnb = D[Pv, 1] * f_arr[β, γ, 1, sp, nb_mz]
                @muladd for k in 2:Pv
                    dfnb = dfnb + D[Pv, k] * f_arr[β, γ, k, sp, nb_mz]
                end
                Fnb = (vz_s - uz) * fnb + vth2 * (dscale[3] * dfnb)
                Fhat = half * (FzL + Fnb) - sigma * vth2 * dv_inv[3] * (fnb - val)
                acc -= dscale[3] * Fhat * winv[1]
            end

            r_val = nu * acc
            if accumulate
                R_raw[β, γ, δ, sp, b] += r_val
            else
                R_raw[β, γ, δ, sp, b] = r_val
            end
        end
    end
end

# 5-moment conservative projection for Dougherty operator: 1 workgroup per (ic, sp).
# Note: when `accumulate == true`, projects ONLY the Dougherty increment stored in `R_tmp`
# OR updates `R_raw` in-place (we pass `R_tmp` matching CPU exactness on R_raw!).
@kernel function _gpu_dougherty_conserve_kernel!(
        R_dest, @Const(R_raw), @Const(mom_buf), @Const(coords), @Const(offsets), @Const(cblocks),
        ξ::SVector{Pv, FT}, w::SVector{Pv, FT}, vmin::SVector{3, FT}, dv::SVector{3, FT},
        vol_factor::FT, accumulate::Bool, nn::Int, n_sp_cells::Int,
    ) where {Pv, FT}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))

    # Reduce 5 RHS components + 15 symmetric entries of 5x5 matrix A -> 20 Float64 slots per thread
    smem = @localmem Float64 (64, 20)

    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        if ic <= n_sp_cells
            n_val = Float64(mom_buf[1, sp, ic])
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            if n_val > 1.0e-30 && b_start <= b_end
                ux = Float64(mom_buf[2, sp, ic])
                uy = Float64(mom_buf[3, sp, ic])
                uz = Float64(mom_buf[4, sp, ic])
                vth2 = Float64(mom_buf[5, sp, ic])
                norm_M = n_val / ((2.0 * pi * vth2)^1.5)
                inv_2vth2 = 1.0 / (2.0 * vth2)

                Pv2 = Pv * Pv
                Pv3 = Pv2 * Pv
                stride = b_end - b_start + 1

                for c in 1:20
                    smem[tid, c] = 0.0
                end

                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        vx = Float64(vmin[1]) + Float64(dv[1]) * (Float64(Int(coords[4, b]) - 1) + 0.5 * (Float64(ξ[β]) + 1.0))
                        vy = Float64(vmin[2]) + Float64(dv[2]) * (Float64(Int(coords[5, b]) - 1) + 0.5 * (Float64(ξ[γ]) + 1.0))
                        vz = Float64(vmin[3]) + Float64(dv[3]) * (Float64(Int(coords[6, b]) - 1) + 0.5 * (Float64(ξ[δ]) + 1.0))
                        v2 = vx * vx + vy * vy + vz * vz
                        wt = Float64(w[β]) * Float64(w[γ]) * Float64(w[δ]) * Float64(vol_factor)
                        wr = wt * Float64(R_raw[β, γ, δ, sp, b])

                        smem[tid, 1] += wr
                        smem[tid, 2] += wr * vx
                        smem[tid, 3] += wr * vy
                        smem[tid, 4] += wr * vz
                        smem[tid, 5] += wr * v2

                        dv2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                        gm = wt * norm_M * exp(-dv2 * inv_2vth2)
                        smem[tid, 6] += gm
                        smem[tid, 7] += gm * vx
                        smem[tid, 8] += gm * vy
                        smem[tid, 9] += gm * vz
                        smem[tid, 10] += gm * v2
                        smem[tid, 11] += gm * vx * vx
                        smem[tid, 12] += gm * vx * vy
                        smem[tid, 13] += gm * vx * vz
                        smem[tid, 14] += gm * vx * v2
                        smem[tid, 15] += gm * vy * vy
                        smem[tid, 16] += gm * vy * vz
                        smem[tid, 17] += gm * vy * v2
                        smem[tid, 18] += gm * vz * vz
                        smem[tid, 19] += gm * vz * v2
                        smem[tid, 20] += gm * v2 * v2
                    end
                end
                @synchronize

                s = wg ÷ 2
                while s > 0
                    if tid <= s
                        for c in 1:20
                            smem[tid, c] += smem[tid + s, c]
                        end
                    end
                    @synchronize
                    s ÷= 2
                end

                if smem[1, 6] > 1.0e-30
                    b_vec = SVector{5, Float64}(smem[1, 1], smem[1, 2], smem[1, 3], smem[1, 4], smem[1, 5])
                    A5 = SMatrix{5, 5, Float64}(
                        smem[1, 6], smem[1, 7], smem[1, 8], smem[1, 9], smem[1, 10],
                        smem[1, 7], smem[1, 11], smem[1, 12], smem[1, 13], smem[1, 14],
                        smem[1, 8], smem[1, 12], smem[1, 15], smem[1, 16], smem[1, 17],
                        smem[1, 9], smem[1, 13], smem[1, 16], smem[1, 18], smem[1, 19],
                        smem[1, 10], smem[1, 14], smem[1, 17], smem[1, 19], smem[1, 20],
                    )
                    ok, lam = _gpu_chol_solve(A5, b_vec)
                    if ok
                        for off in 0:wg:(stride * Pv3 - 1)
                            lidx = off + tid - 1
                            if lidx < stride * Pv3
                                p_off = lidx ÷ Pv3
                                v_lin = lidx - p_off * Pv3
                                δ = v_lin ÷ Pv2 + 1
                                rem_xy = v_lin - (δ - 1) * Pv2
                                γ = rem_xy ÷ Pv + 1
                                β = rem_xy - (γ - 1) * Pv + 1
                                b = cblocks[b_start + p_off]
                                vx = Float64(vmin[1]) + Float64(dv[1]) * (Float64(Int(coords[4, b]) - 1) + 0.5 * (Float64(ξ[β]) + 1.0))
                                vy = Float64(vmin[2]) + Float64(dv[2]) * (Float64(Int(coords[5, b]) - 1) + 0.5 * (Float64(ξ[γ]) + 1.0))
                                vz = Float64(vmin[3]) + Float64(dv[3]) * (Float64(Int(coords[6, b]) - 1) + 0.5 * (Float64(ξ[δ]) + 1.0))
                                v2 = vx * vx + vy * vy + vz * vz
                                dv2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                                gm = norm_M * exp(-dv2 * inv_2vth2)
                                corr = (lam[1] + lam[2] * vx + lam[3] * vy + lam[4] * vz + lam[5] * v2) * gm
                                r_corr = FT(Float64(R_raw[β, γ, δ, sp, b]) - corr)
                                if accumulate
                                    R_dest[β, γ, δ, sp, b] += r_corr
                                else
                                    R_dest[β, γ, δ, sp, b] = r_corr
                                end
                            end
                        end
                    elseif accumulate
                        for off in 0:wg:(stride * Pv3 - 1)
                            lidx = off + tid - 1
                            if lidx < stride * Pv3
                                p_off = lidx ÷ Pv3
                                v_lin = lidx - p_off * Pv3
                                δ = v_lin ÷ Pv2 + 1
                                rem_xy = v_lin - (δ - 1) * Pv2
                                γ = rem_xy ÷ Pv + 1
                                β = rem_xy - (γ - 1) * Pv + 1
                                b = cblocks[b_start + p_off]
                                R_dest[β, γ, δ, sp, b] += R_raw[β, γ, δ, sp, b]
                            end
                        end
                    end
                elseif accumulate
                    for off in 0:wg:(stride * Pv3 - 1)
                        lidx = off + tid - 1
                        if lidx < stride * Pv3
                            p_off = lidx ÷ Pv3
                            v_lin = lidx - p_off * Pv3
                            δ = v_lin ÷ Pv2 + 1
                            rem_xy = v_lin - (δ - 1) * Pv2
                            γ = rem_xy ÷ Pv + 1
                            β = rem_xy - (γ - 1) * Pv + 1
                            b = cblocks[b_start + p_off]
                            R_dest[β, γ, δ, sp, b] += R_raw[β, γ, δ, sp, b]
                        end
                    end
                end
            elseif accumulate && b_start <= b_end
                Pv2 = Pv * Pv
                Pv3 = Pv2 * Pv
                stride = b_end - b_start + 1
                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        R_dest[β, γ, δ, sp, b] += R_raw[β, γ, δ, sp, b]
                    end
                end
            end
        end
    end
end

function _gpu_compute_dougherty_collisions!(
        ps::PhaseSpaceLevel{ND, FT}, op, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND};
        src_field::Symbol = :f, dest_field::Symbol = :rhs, accumulate::Bool = false,
    ) where {ND, FT, Pv}
    op.nu == 0.0 && return nothing
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nn = grid.P^ND
    v_off = 2 * ND
    ξ = SVector{Pv, FT}(basis_v.ξ)
    w = SVector{Pv, FT}(basis_v.w)
    winv = SVector{Pv, FT}(basis_v.w_inv)
    D = SMatrix{Pv, Pv, FT}(basis_v.D)
    Dw = SMatrix{Pv, Pv, FT}(basis_v.D_weak)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    dv_inv = SVector{3, FT}(grid.dv_inv)
    dscale = FT(2) * dv_inv
    nu = FT(op.nu); sigma = FT(op.sigma); vth_floor = FT(op.vth_floor)

    _with_gpu_stream(grid; sync_on_exit = false) do
        for patch in ps.patch_list
            patch.n_active == 0 && continue
            backend = patch.backend
            f_arr = _patch_buf(patch, src_field)
            R_dest = _patch_buf(patch, dest_field)
            n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)

            mom_buf = KernelAbstractions.zeros(backend, FT, 5, nn, n_sp_cells)
            _gpu_dougherty_moments_kernel!(backend, _PHYS_WG)(
                mom_buf, f_arr, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
                ξ, w, vmin, dv, vol_v, vth_floor, nn, n_sp_cells;
                ndrange = _PHYS_WG * nn * n_sp_cells,
            )

            # When accumulating conservatively, store unprojected increment in temporary array
            # matching CPU semantics where projection acts only on the Dougherty increment.
            R_raw = (op.conservative && accumulate) ? similar(R_dest) : R_dest
            acc_raw = (op.conservative && accumulate) ? false : accumulate
            wg_blk = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
            _gpu_dougherty_raw_rhs_kernel!(backend, wg_blk)(
                R_raw, f_arr, mom_buf, patch.block_coords, patch.neighbors,
                D, Dw, ξ, winv, vmin, dv, dv_inv, dscale,
                nu, sigma, acc_raw, patch.rx, patch.ry, patch.rz,
                v_off, nn, patch.n_active;
                ndrange = (Pv, Pv, Pv, nn, patch.n_active),
            )

            if op.conservative
                _gpu_dougherty_conserve_kernel!(backend, _PHYS_WG)(
                    R_dest, R_raw, mom_buf, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
                    ξ, w, vmin, dv, vol_v, accumulate, nn, n_sp_cells;
                    ndrange = _PHYS_WG * nn * n_sp_cells,
                )
            end
            _sync_backend(backend)
        end
    end
    return nothing
end

function _gpu_dougherty_cfl_substeps(
        ps::PhaseSpaceLevel{ND, FT}, op, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND}, dt::Real;
        n_sub::Int = 0,
    )::Int where {ND, FT, Pv}
    n_sub > 0 && return n_sub
    op.nu <= 0.0 && return 1
    p_v = max(1, Pv - 1)
    inv_dv2 = Float64(grid.dv_inv[1])^2 + Float64(grid.dv_inv[2])^2 + Float64(grid.dv_inv[3])^2
    inv_dv1 = Float64(grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])
    v_abs = max(
        abs(grid.vmin[1]), abs(grid.vmax[1]),
        abs(grid.vmin[2]), abs(grid.vmax[2]),
        abs(grid.vmin[3]), abs(grid.vmax[3]),
    )
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nn = grid.P^ND
    ξ = SVector{Pv, FT}(basis_v.ξ)
    w = SVector{Pv, FT}(basis_v.w)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    vth_floor = FT(op.vth_floor)

    vth2_max = 0.0
    for patch in ps.patch_list
        patch.n_active == 0 && continue
        backend = patch.backend
        n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
        mom_buf = KernelAbstractions.zeros(backend, FT, 5, nn, n_sp_cells)
        _gpu_dougherty_moments_kernel!(backend, _PHYS_WG)(
            mom_buf, patch.f, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
            ξ, w, vmin, dv, vol_v, vth_floor, nn, n_sp_cells;
            ndrange = _PHYS_WG * nn * n_sp_cells,
        )
        _sync_backend(backend)
        max_cell = Float64(maximum(@view(mom_buf[5, :, :])))
        vth2_max = max(vth2_max, max_cell)
    end
    glob_vth2 = Float64(AMReX.parallel_reduce_max_real(vth2_max))
    glob_vth2 <= 0.0 && return 1
    dt_col_max = 0.25 / max(op.nu * (v_abs * (2 * p_v + 1) * inv_dv1 + glob_vth2 * ((p_v + 1)^2) * inv_dv2), 1.0e-15)
    return max(1, ceil(Int, Float64(dt) / dt_col_max))
end

function _gpu_dougherty_collision_step!(
        ps::PhaseSpaceLevel{ND, FT}, op, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND}, dt::Real;
        n_sub::Int = 0,
    ) where {ND, FT, Pv}
    op.nu == 0.0 && return nothing
    n_steps = _gpu_dougherty_cfl_substeps(ps, op, basis_v, grid, dt; n_sub = n_sub)
    sub_dt = FT(Float64(dt) / n_steps)
    half = FT(0.5)

    _with_gpu_stream(grid; sync_on_exit = false) do
        for _ in 1:n_steps
            for p in ps.patch_list
                p.n_active == 0 && continue
                _gpu_compute_dougherty_collisions!(ps, op, basis_v, grid; src_field = :f, dest_field = :rhs, accumulate = false)
                break
            end
            for patch in ps.patch_list
                n_act = patch.n_active
                n_act == 0 && continue
                n_tot = (length(patch.f) ÷ size(patch.f, 5)) * n_act
                copyto!(@view(patch.f0[1:n_tot]), @view(patch.f[1:n_tot]))
                _gpu_patch_lincomb2!(patch.f, patch.f0, patch.rhs, one(FT), sub_dt, n_act, patch.backend)
            end
            _gpu_compute_dougherty_collisions!(ps, op, basis_v, grid; src_field = :f, dest_field = :rhs, accumulate = false)
            for patch in ps.patch_list
                n_act = patch.n_active
                n_act == 0 && continue
                _gpu_patch_lincomb2!(patch.f, patch.f, patch.rhs, one(FT), sub_dt, n_act, patch.backend)
                _gpu_patch_lincomb2!(patch.f, patch.f0, patch.f, half, half, n_act, patch.backend)
                _sync_backend(patch.backend)
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Multi-Species Coulomb Collision Operator (GPU)
# ------------------------------------------------------------------------------

@kernel function _gpu_coulomb_raw_rhs_kernel!(
        R_alpha, @Const(f_alpha), @Const(mom_all),
        @Const(coords), @Const(nbrs),
        D::SMatrix{Pv, Pv, FT}, Dw::SMatrix{Pv, Pv, FT}, ξ::SVector{Pv, FT},
        winv::SVector{Pv, FT}, vmin::SVector{3, FT}, dv::SVector{3, FT},
        dv_inv::SVector{3, FT}, dscale::SVector{3, FT},
        active_tuple::NTuple{S, Bool}, mass_tuple::NTuple{S, FT}, Z_tuple::NTuple{S, FT},
        alpha::Int, S_tot::Int,
        nu_scale::FT, lu::FT, vcut2::FT, dens_floor::FT, sigma::FT,
        accumulate::Bool, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        v_off::Int, nn::Int,
    ) where {Pv, FT, S}
    β, γ, δ, sp, b = @index(Global, NTuple)
    @inbounds begin
        nx = length(rx); ny = length(ry)
        ci = Int(coords[1, b]) - first(rx) + 1
        cj = Int(coords[2, b]) - first(ry) + 1
        ck = Int(coords[3, b]) - first(rz) + 1
        ic = (ci - 1) + nx * ((cj - 1) + ny * (ck - 1)) + 1

        n_alpha = mom_all[1, alpha, sp, ic]
        if !(active_tuple[alpha] && n_alpha >= dens_floor)
            if !accumulate
                R_alpha[β, γ, δ, sp, b] = zero(FT)
            end
        else
            mα = mass_tuple[alpha]
            Zα = Z_tuple[alpha]
            half = FT(0.5)
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
            vxs = ntuple(m -> vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[m] + one(FT)) * half), Val(Pv))
            vys = ntuple(m -> vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[m] + one(FT)) * half), Val(Pv))
            vzs = ntuple(m -> vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[m] + one(FT)) * half), Val(Pv))

            fx = ntuple(k -> f_alpha[k, γ, δ, sp, b], Val(Pv))
            fy = ntuple(k -> f_alpha[β, k, δ, sp, b], Val(Pv))
            fz = ntuple(k -> f_alpha[β, γ, k, sp, b], Val(Pv))
            val = fx[β]

            nbp = Int(nbrs[v_off + 1, b]); nbm = Int(nbrs[v_off + 2, b])
            nbp_y = Int(nbrs[v_off + 3, b]); nbm_y = Int(nbrs[v_off + 4, b])
            nbp_z = Int(nbrs[v_off + 5, b]); nbm_z = Int(nbrs[v_off + 6, b])

            acc = zero(FT)
            for βs in 1:S_tot
                if βs != alpha && active_tuple[βs]
                    n_β = mom_all[1, βs, sp, ic]
                    if n_β >= dens_floor
                        uβx = mom_all[2, βs, sp, ic]
                        uβy = mom_all[3, βs, sp, ic]
                        uβz = mom_all[4, βs, sp, ic]
                        θβ = mom_all[5, βs, sp, ic]
                        diff = θβ * (mass_tuple[βs] / mα)
                        nu0 = nu_scale * n_β * Zα * Zα * Z_tuple[βs] * Z_tuple[βs] * lu / (mα * mα)

                        cx = vxs[β] - uβx
                        cy = vys[γ] - uβy
                        cz = vzs[δ] - uβz

                        sx = zero(FT); sy = zero(FT); sz = zero(FT)
                        FxR = zero(FT); FxL = zero(FT); νxR = zero(FT); νxL = zero(FT)
                        FyR = zero(FT); FyL = zero(FT); νyR = zero(FT); νyL = zero(FT)
                        FzR = zero(FT); FzL = zero(FT); νzR = zero(FT); νzL = zero(FT)

                        for m in 1:Pv
                            dfx_raw = D[m, 1] * fx[1]
                            dfy_raw = D[m, 1] * fy[1]
                            dfz_raw = D[m, 1] * fz[1]
                            @muladd for k in 2:Pv
                                dfx_raw = dfx_raw + D[m, k] * fx[k]
                                dfy_raw = dfy_raw + D[m, k] * fy[k]
                                dfz_raw = dfz_raw + D[m, k] * fz[k]
                            end

                            cxm = vxs[m] - uβx
                            s2 = max(cxm * cxm + cy * cy + cz * cz, vcut2) + θβ
                            νm = nu0 / (s2 * sqrt(s2))
                            Fm = νm * (cxm * fx[m] + diff * (dscale[1] * dfx_raw))
                            @muladd sx = sx + Dw[β, m] * Fm
                            if m == Pv
                                FxR = Fm; νxR = νm
                            elseif m == 1
                                FxL = Fm; νxL = νm
                            end

                            cym = vys[m] - uβy
                            s2 = max(cx * cx + cym * cym + cz * cz, vcut2) + θβ
                            νm = nu0 / (s2 * sqrt(s2))
                            Fm = νm * (cym * fy[m] + diff * (dscale[2] * dfy_raw))
                            @muladd sy = sy + Dw[γ, m] * Fm
                            if m == Pv
                                FyR = Fm; νyR = νm
                            elseif m == 1
                                FyL = Fm; νyL = νm
                            end

                            czm = vzs[m] - uβz
                            s2 = max(cx * cx + cy * cy + czm * czm, vcut2) + θβ
                            νm = nu0 / (s2 * sqrt(s2))
                            Fm = νm * (czm * fz[m] + diff * (dscale[3] * dfz_raw))
                            @muladd sz = sz + Dw[δ, m] * Fm
                            if m == Pv
                                FzR = Fm; νzR = νm
                            elseif m == 1
                                FzL = Fm; νzL = νm
                            end
                        end

                        acc += dscale[1] * sx + dscale[2] * sy + dscale[3] * sz

                        if β == Pv && nbp > 0
                            fnb = f_alpha[1, γ, δ, sp, nbp]
                            dfnb_raw = D[1, 1] * fnb
                            @muladd for k in 2:Pv
                                dfnb_raw = dfnb_raw + D[1, k] * f_alpha[k, γ, δ, sp, nbp]
                            end
                            Fhat = half * (FxR + νxR * (cx * fnb + diff * (dscale[1] * dfnb_raw))) +
                                sigma * νxR * diff * dv_inv[1] * (fnb - val)
                            acc += dscale[1] * Fhat * winv[Pv]
                        elseif β == 1 && nbm > 0
                            fnb = f_alpha[Pv, γ, δ, sp, nbm]
                            dfnb_raw = D[Pv, 1] * f_alpha[1, γ, δ, sp, nbm]
                            @muladd for k in 2:Pv
                                dfnb_raw = dfnb_raw + D[Pv, k] * f_alpha[k, γ, δ, sp, nbm]
                            end
                            Fhat = half * (FxL + νxL * (cx * fnb + diff * (dscale[1] * dfnb_raw))) -
                                sigma * νxL * diff * dv_inv[1] * (fnb - val)
                            acc -= dscale[1] * Fhat * winv[1]
                        end

                        if γ == Pv && nbp_y > 0
                            fnb = f_alpha[β, 1, δ, sp, nbp_y]
                            dfnb_raw = D[1, 1] * fnb
                            @muladd for k in 2:Pv
                                dfnb_raw = dfnb_raw + D[1, k] * f_alpha[β, k, δ, sp, nbp_y]
                            end
                            Fhat = half * (FyR + νyR * (cy * fnb + diff * (dscale[2] * dfnb_raw))) +
                                sigma * νyR * diff * dv_inv[2] * (fnb - val)
                            acc += dscale[2] * Fhat * winv[Pv]
                        elseif γ == 1 && nbm_y > 0
                            fnb = f_alpha[β, Pv, δ, sp, nbm_y]
                            dfnb_raw = D[Pv, 1] * f_alpha[β, 1, δ, sp, nbm_y]
                            @muladd for k in 2:Pv
                                dfnb_raw = dfnb_raw + D[Pv, k] * f_alpha[β, k, δ, sp, nbm_y]
                            end
                            Fhat = half * (FyL + νyL * (cy * fnb + diff * (dscale[2] * dfnb_raw))) -
                                sigma * νyL * diff * dv_inv[2] * (fnb - val)
                            acc -= dscale[2] * Fhat * winv[1]
                        end

                        if δ == Pv && nbp_z > 0
                            fnb = f_alpha[β, γ, 1, sp, nbp_z]
                            dfnb_raw = D[1, 1] * fnb
                            @muladd for k in 2:Pv
                                dfnb_raw = dfnb_raw + D[1, k] * f_alpha[β, γ, k, sp, nbp_z]
                            end
                            Fhat = half * (FzR + νzR * (cz * fnb + diff * (dscale[3] * dfnb_raw))) +
                                sigma * νzR * diff * dv_inv[3] * (fnb - val)
                            acc += dscale[3] * Fhat * winv[Pv]
                        elseif δ == 1 && nbm_z > 0
                            fnb = f_alpha[β, γ, Pv, sp, nbm_z]
                            dfnb_raw = D[Pv, 1] * f_alpha[β, γ, 1, sp, nbm_z]
                            @muladd for k in 2:Pv
                                dfnb_raw = dfnb_raw + D[Pv, k] * f_alpha[β, γ, k, sp, nbm_z]
                            end
                            Fhat = half * (FzL + νzL * (cz * fnb + diff * (dscale[3] * dfnb_raw))) -
                                sigma * νzL * diff * dv_inv[3] * (fnb - val)
                            acc -= dscale[3] * Fhat * winv[1]
                        end
                    end
                end
            end

            if accumulate
                R_alpha[β, γ, δ, sp, b] += acc
            else
                R_alpha[β, γ, δ, sp, b] = acc
            end
        end
    end
end

# Dead duplicate `_gpu_coulomb_proj_reduce_kernel!` removed (using `_gpu_coulomb_proj_reduce2_kernel!`)

@kernel function _gpu_coulomb_proj_solve_kernel!(
        lam_all, @Const(B0_sp), @Const(Btot_sp), @Const(K_sp), @Const(M_sp),
        mass_tuple::NTuple{S, Float64}, active_tuple::NTuple{S, Bool}, S_tot::Int, nn::Int,
    ) where {S}
    sp, ic = @index(Global, NTuple)
    @inbounds begin
        K11 = K_sp[1, sp, ic]; K44 = K_sp[10, sp, ic]
        if K11 > 0.0 && K44 > 0.0
            K12 = K_sp[2, sp, ic]; K13 = K_sp[3, sp, ic]
            K22 = K_sp[4, sp, ic]; K23 = K_sp[5, sp, ic]; K33 = K_sp[6, sp, ic]
            K14 = K_sp[7, sp, ic]; K24 = K_sp[8, sp, ic]; K34 = K_sp[9, sp, ic]

            rmom1 = -Btot_sp[1, sp, ic]
            rmom2 = -Btot_sp[2, sp, ic]
            rmom3 = -Btot_sp[3, sp, ic]
            ren = -2.0 * Btot_sp[4, sp, ic]
            for α in 1:S_tot
                M0α = M_sp[1, α, sp, ic]
                if M0α > 0.0
                    b0 = B0_sp[α, sp, ic] * mass_tuple[α] / M0α
                    rmom1 += b0 * M_sp[2, α, sp, ic]
                    rmom2 += b0 * M_sp[3, α, sp, ic]
                    rmom3 += b0 * M_sp[4, α, sp, ic]
                    ren += b0 * M_sp[5, α, sp, ic]
                end
            end
            A4 = SMatrix{4, 4, Float64}(
                K11, K12, K13, K14,
                K12, K22, K23, K24,
                K13, K23, K33, K34,
                K14, K24, K34, K44,
            )
            ok, lam = _gpu_chol_solve(A4, SVector{4, Float64}(rmom1, rmom2, rmom3, ren))
            if !ok
                trA = K11 + K22 + K33 + K44
                I4 = SMatrix{4, 4, Float64}(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
                ok, lam = _gpu_chol_solve(A4 + (1.0e-12 * trA) * I4, SVector{4, Float64}(rmom1, rmom2, rmom3, ren))
            end
            if ok
                lam_all[1, sp, ic] = lam[1]
                lam_all[2, sp, ic] = lam[2]
                lam_all[3, sp, ic] = lam[3]
                lam_all[4, sp, ic] = lam[4]
                for α in 1:S_tot
                    M0α = M_sp[1, α, sp, ic]
                    if active_tuple[α] && M0α > 0.0
                        lam_all[4 + α, sp, ic] = -(
                            lam[1] * M_sp[2, α, sp, ic] +
                                lam[2] * M_sp[3, α, sp, ic] +
                                lam[3] * M_sp[4, α, sp, ic] +
                                lam[4] * M_sp[5, α, sp, ic] +
                                B0_sp[α, sp, ic]
                        ) / M0α
                    end
                end
            end
        end
    end
end

@kernel function _gpu_coulomb_proj_apply_kernel!(
        R_dest, @Const(R_raw), @Const(lam_all), @Const(mom_all), @Const(coords),
        ξ::SVector{Pv, FT}, vmin::SVector{3, FT}, dv::SVector{3, FT},
        alpha::Int, active_a::Bool, dens_floor::FT, accumulate::Bool,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
    ) where {Pv, FT}
    β, γ, δ, sp, b = @index(Global, NTuple)
    @inbounds begin
        nx = length(rx); ny = length(ry)
        ci = Int(coords[1, b]) - first(rx) + 1
        cj = Int(coords[2, b]) - first(ry) + 1
        ck = Int(coords[3, b]) - first(rz) + 1
        ic = (ci - 1) + nx * ((cj - 1) + ny * (ck - 1)) + 1

        n_val = Float64(mom_all[1, alpha, sp, ic])
        if active_a && mom_all[1, alpha, sp, ic] >= dens_floor
            λ0 = lam_all[4 + alpha, sp, ic]
            μx = lam_all[1, sp, ic]; μy = lam_all[2, sp, ic]; μz = lam_all[3, sp, ic]; μ2 = lam_all[4, sp, ic]
            if λ0 != 0.0 || μx != 0.0 || μy != 0.0 || μz != 0.0 || μ2 != 0.0
                uαx = Float64(mom_all[2, alpha, sp, ic])
                uαy = Float64(mom_all[3, alpha, sp, ic])
                uαz = Float64(mom_all[4, alpha, sp, ic])
                θα = Float64(mom_all[5, alpha, sp, ic])
                norm_M = n_val / ((2.0 * pi * θα)^1.5)
                inv_2θ = 1.0 / (2.0 * θα)
                vx = Float64(vmin[1]) + Float64(dv[1]) * (Float64(Int(coords[4, b]) - 1) + 0.5 * (Float64(ξ[β]) + 1.0))
                vy = Float64(vmin[2]) + Float64(dv[2]) * (Float64(Int(coords[5, b]) - 1) + 0.5 * (Float64(ξ[γ]) + 1.0))
                vz = Float64(vmin[3]) + Float64(dv[3]) * (Float64(Int(coords[6, b]) - 1) + 0.5 * (Float64(ξ[δ]) + 1.0))
                d2 = (vx - uαx)^2 + (vy - uαy)^2 + (vz - uαz)^2
                fM = norm_M * exp(-d2 * inv_2θ)
                corr = (λ0 + μx * vx + μy * vy + μz * vz + μ2 * (vx * vx + vy * vy + vz * vz)) * fM
                val_c = FT(Float64(R_raw[β, γ, δ, sp, b]) + corr)
                if accumulate
                    R_dest[β, γ, δ, sp, b] += val_c
                else
                    R_dest[β, γ, δ, sp, b] = val_c
                end
            elseif accumulate
                R_dest[β, γ, δ, sp, b] += R_raw[β, γ, δ, sp, b]
            end
        elseif accumulate
            R_dest[β, γ, δ, sp, b] += R_raw[β, γ, δ, sp, b]
        end
    end
end

# Slight tweak: split B_sp into B0_sp(S, nn, n_sp_cells) and Btot_sp(4, nn, n_sp_cells)
# Wait: above `_gpu_coulomb_proj_reduce_kernel!` wrote B_sp[1..5, ...]. Let's make sure the arguments match cleanly!
@kernel function _gpu_coulomb_proj_reduce2_kernel!(
        B0_sp, Btot_sp, K_sp, M_sp,
        @Const(R_alpha), @Const(mom_all), @Const(coords), @Const(offsets), @Const(cblocks),
        ξ::SVector{Pv, FT}, w::SVector{Pv, FT}, vmin::SVector{3, FT}, dv::SVector{3, FT},
        vol_v::FT, mα::Float64, alpha::Int, active_a::Bool, dens_floor::FT, nn::Int, n_sp_cells::Int,
    ) where {Pv, FT}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))
    smem = @localmem Float64 (64, 20)

    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        if ic <= n_sp_cells
            n_val = Float64(mom_all[1, alpha, sp, ic])
            b_s = offsets[ic]
            b_e = offsets[ic + 1] - 1
            for c in 1:20
                smem[tid, c] = 0.0
            end
            if active_a && mom_all[1, alpha, sp, ic] >= dens_floor && b_s <= b_e
                uαx = Float64(mom_all[2, alpha, sp, ic])
                uαy = Float64(mom_all[3, alpha, sp, ic])
                uαz = Float64(mom_all[4, alpha, sp, ic])
                θα = Float64(mom_all[5, alpha, sp, ic])
                norm_M = n_val / ((2.0 * pi * θα)^1.5)
                inv_2θ = 1.0 / (2.0 * θα)

                Pv2 = Pv * Pv
                Pv3 = Pv2 * Pv
                stride = b_e - b_s + 1

                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_s + p_off]
                        vx = Float64(vmin[1]) + Float64(dv[1]) * (Float64(Int(coords[4, b]) - 1) + 0.5 * (Float64(ξ[β]) + 1.0))
                        vy = Float64(vmin[2]) + Float64(dv[2]) * (Float64(Int(coords[5, b]) - 1) + 0.5 * (Float64(ξ[γ]) + 1.0))
                        vz = Float64(vmin[3]) + Float64(dv[3]) * (Float64(Int(coords[6, b]) - 1) + 0.5 * (Float64(ξ[δ]) + 1.0))
                        v2 = vx * vx + vy * vy + vz * vz
                        wt = Float64(w[β]) * Float64(w[γ]) * Float64(w[δ]) * Float64(vol_v)
                        rv = Float64(R_alpha[β, γ, δ, sp, b])
                        wtmr = wt * mα * rv

                        smem[tid, 1] += wt * rv
                        smem[tid, 2] += wtmr * vx
                        smem[tid, 3] += wtmr * vy
                        smem[tid, 4] += wtmr * vz
                        smem[tid, 5] += 0.5 * wtmr * v2

                        d2 = (vx - uαx)^2 + (vy - uαy)^2 + (vz - uαz)^2
                        g = wt * norm_M * exp(-d2 * inv_2θ)
                        smem[tid, 6] += g
                        smem[tid, 7] += g * vx
                        smem[tid, 8] += g * vy
                        smem[tid, 9] += g * vz
                        smem[tid, 10] += g * v2
                        smem[tid, 11] += g * vx * vx
                        smem[tid, 12] += g * vx * vy
                        smem[tid, 13] += g * vx * vz
                        smem[tid, 14] += g * vy * vy
                        smem[tid, 15] += g * vy * vz
                        smem[tid, 16] += g * vz * vz
                        smem[tid, 17] += g * vx * v2
                        smem[tid, 18] += g * vy * v2
                        smem[tid, 19] += g * vz * v2
                        smem[tid, 20] += g * v2 * v2
                    end
                end
            end
            @synchronize

            s = wg ÷ 2
            while s > 0
                if tid <= s
                    for c in 1:20
                        smem[tid, c] += smem[tid + s, c]
                    end
                end
                @synchronize
                s ÷= 2
            end

            if tid == 1
                B0_sp[alpha, sp, ic] = smem[1, 1]
                Btot_sp[1, sp, ic] += smem[1, 2]
                Btot_sp[2, sp, ic] += smem[1, 3]
                Btot_sp[3, sp, ic] += smem[1, 4]
                Btot_sp[4, sp, ic] += smem[1, 5]
                M0 = smem[1, 6]
                M_sp[1, alpha, sp, ic] = M0
                M1x = smem[1, 7]; M1y = smem[1, 8]; M1z = smem[1, 9]; M2 = smem[1, 10]
                M_sp[2, alpha, sp, ic] = M1x
                M_sp[3, alpha, sp, ic] = M1y
                M_sp[4, alpha, sp, ic] = M1z
                M_sp[5, alpha, sp, ic] = M2
                if M0 > 0.0
                    K_sp[1, sp, ic] += mα * (smem[1, 11] - M1x * M1x / M0)
                    K_sp[2, sp, ic] += mα * (smem[1, 12] - M1x * M1y / M0)
                    K_sp[3, sp, ic] += mα * (smem[1, 13] - M1x * M1z / M0)
                    K_sp[4, sp, ic] += mα * (smem[1, 14] - M1y * M1y / M0)
                    K_sp[5, sp, ic] += mα * (smem[1, 15] - M1y * M1z / M0)
                    K_sp[6, sp, ic] += mα * (smem[1, 16] - M1z * M1z / M0)
                    K_sp[7, sp, ic] += mα * (smem[1, 17] - M1x * M2 / M0)
                    K_sp[8, sp, ic] += mα * (smem[1, 18] - M1y * M2 / M0)
                    K_sp[9, sp, ic] += mα * (smem[1, 19] - M1z * M2 / M0)
                    K_sp[10, sp, ic] += mα * (smem[1, 20] - M2 * M2 / M0)
                end
            end
        end
    end
end

function _gpu_coulomb_patch_gid!(
        f_all::AbstractVector,
        rhs_all::AbstractVector,
        patches::AbstractVector,
        species,
        active_vec::Vector{Bool},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        op,
        accumulate::Bool,
    )::Float64 where {ND, FT, Pv}
    S = length(patches)
    p0 = patches[1]
    backend = p0.backend
    n_sp_cells = length(p0.rx) * length(p0.ry) * length(p0.rz)
    nn = grid.P^ND
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    vth_floor = FT(op.vth_floor)
    dens_floor = FT(op.floor)
    v_off = 2 * ND

    ξ = SVector{Pv, FT}(basis_v.ξ)
    w = SVector{Pv, FT}(basis_v.w)
    winv = SVector{Pv, FT}(basis_v.w_inv)
    D = SMatrix{Pv, Pv, FT}(basis_v.D)
    Dw = SMatrix{Pv, Pv, FT}(basis_v.D_weak)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    dv_inv = SVector{3, FT}(grid.dv_inv)
    dscale = FT(2) * dv_inv

    mom_all = KernelAbstractions.zeros(backend, FT, 5, S, nn, n_sp_cells)
    mom_tmp = KernelAbstractions.zeros(backend, FT, 5, nn, n_sp_cells)
    for α in 1:S
        p = patches[α]
        p.n_active == 0 && continue
        _gpu_dougherty_moments_kernel!(backend, _PHYS_WG)(
            mom_tmp, f_all[α], p.block_coords, p.cell_offsets, p.cell_blocks,
            ξ, w, vmin, dv, vol_v, vth_floor, nn, n_sp_cells;
            ndrange = _PHYS_WG * nn * n_sp_cells,
        )
        copyto!(@view(mom_all[:, α, :, :]), mom_tmp)
    end

    # Exact host-side CFL bound over tiny downloaded (5, S, nn, n_sp_cells) array
    _sync_backend(backend)
    mom_h = Array(mom_all)
    max_diff_coef = 0.0
    vcut2_f = Float64(op.v_cutoff)^2
    @inbounds for ic in 1:n_sp_cells, sp in 1:nn, α in 1:S
        (active_vec[α] && mom_h[1, α, sp, ic] >= op.floor) || continue
        mα = Float64(species[α].mass)
        Zα = Float64(species[α].charge)
        for βs in 1:S
            (βs != α && active_vec[βs] && mom_h[1, βs, sp, ic] >= op.floor) || continue
            θβ = Float64(mom_h[5, βs, sp, ic])
            s2_min = vcut2_f + θβ
            nu_peak = (op.nu_scale * Float64(mom_h[1, βs, sp, ic]) * Zα^2 * Float64(species[βs].charge)^2 * op.lnΛ / (mα * mα)) /
                (s2_min * sqrt(s2_min))
            diff_peak = nu_peak * (θβ * Float64(species[βs].mass) / mα)
            diff_peak > max_diff_coef && (max_diff_coef = diff_peak)
            nu_peak > max_diff_coef && (max_diff_coef = nu_peak)
        end
    end

    active_tuple = ntuple(i -> active_vec[i], Val(S))
    mass_ft = ntuple(i -> FT(species[i].mass), Val(S))
    Z_ft = ntuple(i -> FT(species[i].charge), Val(S))

    R_raw_all = [
        (op.conservative && accumulate) ? similar(rhs_all[α]) : rhs_all[α]
            for α in 1:S
    ]
    acc_raw = (op.conservative && accumulate) ? false : accumulate

    for α in 1:S
        p = patches[α]
        p.n_active == 0 && continue
        wg_blk = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
        _gpu_coulomb_raw_rhs_kernel!(backend, wg_blk)(
            R_raw_all[α], f_all[α], mom_all,
            p.block_coords, p.neighbors,
            D, Dw, ξ, winv, vmin, dv, dv_inv, dscale,
            active_tuple, mass_ft, Z_ft, α, S,
            FT(op.nu_scale), FT(op.lnΛ), FT(vcut2_f), dens_floor, FT(op.sigma),
            acc_raw, p.rx, p.ry, p.rz, v_off, nn;
            ndrange = (Pv, Pv, Pv, nn, p.n_active),
        )
    end

    if op.conservative
        B0_sp = KernelAbstractions.zeros(backend, Float64, S, nn, n_sp_cells)
        Btot_sp = KernelAbstractions.zeros(backend, Float64, 4, nn, n_sp_cells)
        K_sp = KernelAbstractions.zeros(backend, Float64, 10, nn, n_sp_cells)
        M_sp = KernelAbstractions.zeros(backend, Float64, 5, S, nn, n_sp_cells)
        lam_all = KernelAbstractions.zeros(backend, Float64, 4 + S, nn, n_sp_cells)

        for α in 1:S
            p = patches[α]
            p.n_active == 0 && continue
            _gpu_coulomb_proj_reduce2_kernel!(backend, _PHYS_WG)(
                B0_sp, Btot_sp, K_sp, M_sp,
                R_raw_all[α], mom_all, p.block_coords, p.cell_offsets, p.cell_blocks,
                ξ, w, vmin, dv, vol_v, Float64(species[α].mass), α, active_vec[α], dens_floor, nn, n_sp_cells;
                ndrange = _PHYS_WG * nn * n_sp_cells,
            )
        end

        mass_f64 = ntuple(i -> Float64(species[i].mass), Val(S))
        wg_2d = _choose_wg(nn, n_sp_cells, 1)
        _gpu_coulomb_proj_solve_kernel!(backend, (wg_2d[1], wg_2d[2]))(
            lam_all, B0_sp, Btot_sp, K_sp, M_sp, mass_f64, active_tuple, S, nn;
            ndrange = (nn, n_sp_cells),
        )

        for α in 1:S
            p = patches[α]
            p.n_active == 0 && continue
            wg_blk = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
            _gpu_coulomb_proj_apply_kernel!(backend, wg_blk)(
                rhs_all[α], R_raw_all[α], lam_all, mom_all, p.block_coords,
                ξ, vmin, dv, α, active_vec[α], dens_floor, accumulate,
                p.rx, p.ry, p.rz;
                ndrange = (Pv, Pv, Pv, nn, p.n_active),
            )
        end
    end

    _sync_backend(backend)
    return max_diff_coef
end

function _gpu_compute_coulomb_collisions!(
        ms_state, op, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND}, lev::Int = 0;
        src_field::Symbol = :f, dest_field::Symbol = :rhs, accumulate::Bool = false,
    ) where {ND, FT, Pv}
    L = lev + 1
    ns = length(ms_state.species)
    ns < 2 && return nothing
    active_vec = Bool[
        op.species === nothing ? true : (sp.name in op.species)
            for sp in ms_state.species
    ]
    count(active_vec) < 2 && return nothing
    (op.nu_scale == 0.0 || op.lnΛ == 0.0) && return nothing

    gids = collect(keys(ms_state.phases[1][L].patches))
    sort!(gids)
    _with_gpu_stream(grid; sync_on_exit = false) do
        for gid in gids
            patches_gid = [ms_state.phases[s][L].patches[gid] for s in 1:ns]
            f_all = [_patch_buf(patches_gid[s], src_field) for s in 1:ns]
            rhs_all = [_patch_buf(patches_gid[s], dest_field) for s in 1:ns]
            _gpu_coulomb_patch_gid!(f_all, rhs_all, patches_gid, ms_state.species, active_vec, basis_v, grid, op, accumulate)
        end
    end
    return nothing
end

function _gpu_coulomb_collision_step!(
        ms_state, op, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND}, dt::Real, lev::Int = 0,
    ) where {ND, FT, Pv}
    L = lev + 1
    ns = length(ms_state.species)
    ns < 2 && return nothing
    active_vec = Bool[
        op.species === nothing ? true : (sp.name in op.species)
            for sp in ms_state.species
    ]
    count(active_vec) < 2 && return nothing
    (op.nu_scale == 0.0 || op.lnΛ == 0.0) && return nothing

    p_v = max(1, Pv - 1)
    inv_dv2 = Float64(grid.dv_inv[1])^2 + Float64(grid.dv_inv[2])^2 + Float64(grid.dv_inv[3])^2
    inv_dv1 = Float64(grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])
    half = FT(0.5)

    gids = collect(keys(ms_state.phases[1][L].patches))
    sort!(gids)
    _with_gpu_stream(grid; sync_on_exit = false) do
        for gid in gids
            patches_gid = [ms_state.phases[s][L].patches[gid] for s in 1:ns]
            f_all = [patches_gid[s].f for s in 1:ns]
            f0_all = [patches_gid[s].f0 for s in 1:ns]
            rhs_all = [patches_gid[s].rhs for s in 1:ns]
            max_coef = _gpu_coulomb_patch_gid!(f_all, rhs_all, patches_gid, ms_state.species, active_vec, basis_v, grid, op, false)
            max_glob = Float64(AMReX.parallel_reduce_max_real(max_coef))

            n_steps = if op.n_sub > 0
                op.n_sub
            elseif max_glob <= 0.0
                1
            else
                dt_col_max = 0.25 / max(max_glob * ((p_v + 1)^2 * inv_dv2 + (2 * p_v + 1) * inv_dv1), 1.0e-15)
                max(1, ceil(Int, Float64(dt) / dt_col_max))
            end
            sub_dt = FT(Float64(dt) / n_steps)

            for step_idx in 1:n_steps
                if step_idx > 1
                    _gpu_coulomb_patch_gid!(f_all, rhs_all, patches_gid, ms_state.species, active_vec, basis_v, grid, op, false)
                end
                for s in 1:ns
                    n_act = patches_gid[s].n_active
                    n_act == 0 && continue
                    n_tot = (length(f_all[s]) ÷ size(f_all[s], 5)) * n_act
                    copyto!(@view(f0_all[s][1:n_tot]), @view(f_all[s][1:n_tot]))
                    _gpu_patch_lincomb2!(f_all[s], f0_all[s], rhs_all[s], one(FT), sub_dt, n_act, patches_gid[s].backend)
                end
                _gpu_coulomb_patch_gid!(f_all, rhs_all, patches_gid, ms_state.species, active_vec, basis_v, grid, op, false)
                for s in 1:ns
                    n_act = patches_gid[s].n_active
                    n_act == 0 && continue
                    _gpu_patch_lincomb2!(f_all[s], f_all[s], rhs_all[s], one(FT), sub_dt, n_act, patches_gid[s].backend)
                    _gpu_patch_lincomb2!(f_all[s], f0_all[s], f_all[s], half, half, n_act, patches_gid[s].backend)
                    _sync_backend(patches_gid[s].backend)
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Ion-Neutral Source Step (GPU)
# ------------------------------------------------------------------------------

@kernel function _gpu_ion_source_dens_kernel!(
        n_cell_sp, @Const(f_arr), @Const(coords), @Const(offsets), @Const(cblocks),
        wv::SVector{Pv, FT}, vol_v::FT, nn::Int, n_sp_cells::Int,
    ) where {Pv, FT}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))
    smem = @localmem FT (64,)

    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        if ic <= n_sp_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            acc = zero(FT)
            if b_start <= b_end
                Pv2 = Pv * Pv
                Pv3 = Pv2 * Pv
                stride = b_end - b_start + 1
                for off in 0:wg:(stride * Pv3 - 1)
                    lidx = off + tid - 1
                    if lidx < stride * Pv3
                        p_off = lidx ÷ Pv3
                        v_lin = lidx - p_off * Pv3
                        δ = v_lin ÷ Pv2 + 1
                        rem_xy = v_lin - (δ - 1) * Pv2
                        γ = rem_xy ÷ Pv + 1
                        β = rem_xy - (γ - 1) * Pv + 1
                        b = cblocks[b_start + p_off]
                        acc += (wv[β] * wv[γ] * wv[δ] * vol_v) * f_arr[β, γ, δ, sp, b]
                    end
                end
            end
            smem[tid] = acc
            @synchronize

            s = wg ÷ 2
            while s > 0
                if tid <= s
                    smem[tid] += smem[tid + s]
                end
                @synchronize
                s ÷= 2
            end
            if tid == 1
                n_cell_sp[sp, ic] = smem[1]
            end
        end
    end
end

@kernel function _gpu_ion_source_apply_kernel!(
        f_arr, @Const(n_cell_sp), @Const(q_node), @Const(nucx_node),
        @Const(gx), @Const(gy), @Const(gz), @Const(coords),
        inv_Z::FT, dt_f::FT, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
    ) where {FT}
    β, γ, δ, sp, b = @index(Global, NTuple)
    @inbounds begin
        nx = length(rx); ny = length(ry)
        ci = Int(coords[1, b]) - first(rx) + 1
        cj = Int(coords[2, b]) - first(ry) + 1
        ck = Int(coords[3, b]) - first(rz) + 1
        ic = (ci - 1) + nx * ((cj - 1) + ny * (ck - 1)) + 1

        q = q_node[sp, ic]
        nu_cx = nucx_node[sp, ic]
        if q != zero(FT) || nu_cx != zero(FT)
            decay = nu_cx > zero(FT) ? exp(-nu_cx * dt_f) : one(FT)
            one_m_decay = nu_cx > zero(FT) ? (-expm1(-nu_cx * dt_f)) : zero(FT)
            n_val = n_cell_sp[sp, ic]
            amp = (q * dt_f + one_m_decay * n_val) * inv_Z
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
            mn = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
            f_arr[β, γ, δ, sp, b] = decay * f_arr[β, γ, δ, sp, b] + amp * mn
        end
    end
end

function _gpu_ion_source_step!(
        ps::PhaseSpaceLevel{ND, FT},
        src,
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
    ) where {ND, FT, P, Pv}
    dt_f = FT(dt)
    dt_f == zero(FT) && return nothing

    gx_h, gy_h, gz_h = _bgk_gaussian_factors(src.Tn, src.un, basis_v, grid)
    wv = SVector{Pv, FT}(basis_v.w)
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nn = P^ND
    Z_norm = zero(Float64)
    nvx, nvy, nvz = grid.Nv
    @inbounds for ivz in 1:nvz, δ in 1:Pv, ivy in 1:nvy, γ in 1:Pv, ivx in 1:nvx, β in 1:Pv
        Z_norm += Float64(gx_h[β, ivx]) * Float64(gy_h[γ, ivy]) * Float64(gz_h[δ, ivz]) *
            Float64(wv[β] * wv[γ] * wv[δ]) * Float64(vol_v)
    end
    inv_Z = Z_norm > 1.0e-30 ? FT(inv(Z_norm)) : zero(FT)

    geom = AMReX.geometry(grid, ps.lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = SVector{P, Float64}(basis_x.ξ)

    _with_gpu_stream(grid; sync_on_exit = false) do
        for patch in ps.patch_list
            patch.n_active == 0 && continue
            backend = patch.backend
            rx, ry, rz = patch.rx, patch.ry, patch.rz
            nx, ny, nz = length(rx), length(ry), length(rz)
            n_sp_cells = nx * ny * nz

            q_h = Matrix{FT}(undef, nn, n_sp_cells)
            nucx_h = Matrix{FT}(undef, nn, n_sp_cells)
            @inbounds for k in rz, j in ry, i in rx
                ic = (i - first(rx)) + nx * ((j - first(ry)) + ny * (k - first(rz))) + 1
                for sp in 1:nn
                    x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                    q_h[sp, ic] = max(zero(FT), FT(_eval_rate(src.photoionization_rate, x, y, z, Val(ND))))
                    nucx_h[sp, ic] = max(zero(FT), FT(_eval_rate(src.charge_exchange_rate, x, y, z, Val(ND))))
                end
            end

            n_cell_sp = KernelAbstractions.zeros(backend, FT, nn, n_sp_cells)
            _gpu_ion_source_dens_kernel!(backend, _PHYS_WG)(
                n_cell_sp, patch.f, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
                wv, vol_v, nn, n_sp_cells;
                ndrange = _PHYS_WG * nn * n_sp_cells,
            )

            gx = Adapt.adapt(backend, gx_h)
            gy = Adapt.adapt(backend, gy_h)
            gz = Adapt.adapt(backend, gz_h)
            q_d = Adapt.adapt(backend, q_h)
            nucx_d = Adapt.adapt(backend, nucx_h)
            wg_blk = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
            _gpu_ion_source_apply_kernel!(backend, wg_blk)(
                patch.f, n_cell_sp, q_d, nucx_d, gx, gy, gz, patch.block_coords,
                inv_Z, dt_f, rx, ry, rz;
                ndrange = (Pv, Pv, Pv, nn, patch.n_active),
            )
            _sync_backend(backend)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 2. Immersed Obstacles (Mask Building, Brinkman/Insulating Fields, Particles)
# ------------------------------------------------------------------------------

@kernel function _gpu_build_obstacle_mask_kernel!(
        @Const(mask_d), shape, ξx::SVector{P, Float64},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, ::Val{ND},
    ) where {P, ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = mask_d.n_fabs
        if n_fabs > 0
            mnz = mask_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = mask_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    nn = P^ND
                    n_in = 0
                    for sp in 1:nn
                        x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                        if contains_point(shape, x, y, z)
                            n_in += 1
                        end
                    end
                    ct = n_in == 0 ? Int32(0) : (n_in == nn ? Int32(2) : Int32(1))
                    e.arr[i, j, k, 1] = ct
                end
            end
        end
    end
end

function _gpu_build_obstacle_masks(obstacle, basis::GLLBasis{P, Float64}, grid::DGGrid{ND}) where {P, ND}
    nlev = n_levels(grid)
    masks = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    ξx = basis.ξ
    shape = geo_shape(obstacle)
    _with_gpu_stream(grid; sync_on_exit = false) do
        for lev in 0:(nlev - 1)
            geom = AMReX.geometry(grid, lev)
            plo = AMReX.prob_lo_tuple(geom)
            dx = AMReX.cell_sizes(geom)
            imf = AMReX.iMultiFab(AMReX.box_array(grid, lev), AMReX.dist_map(grid, lev), 1, 1)
            AMReX.set_val!(imf, Int32(0))
            desc = _mf_desc(imf)
            if desc.n_fabs > 0
                mx, my, mz = _mf_max_fab_dims(imf)
                backend = _gpu_backend_from_grid(grid)
                _gpu_build_obstacle_mask_kernel!(backend, _choose_wg(mx, my, mz))(
                    desc, shape, ξx, plo, dx, Val(ND);
                    ndrange = (mx, my, mz * desc.n_fabs),
                )
            end
            AMReX.sync_julia_stream!()
            AMReX.fill_boundary!(imf, geom)
            masks[lev + 1] = imf
        end
    end
    return masks
end

@kernel function _gpu_brinkman_fields_kernel!(
        @Const(ex_d), @Const(ey_d), @Const(ez_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d), @Const(psi_d),
        @Const(mask_d), shape, ξx::SVector{P, Float64},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        delta::Float64, is_conducting::Bool, decay_rate::Float64, line_tied::Bool, ::Val{ND},
    ) where {P, ND}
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
                    ct_arr = mask_d.entries[fab].arr
                    if ct_arr[i, j, k, 1] != Int32(0)
                        ex_a = e.arr; ey_a = ey_d.entries[fab].arr; ez_a = ez_d.entries[fab].arr
                        bx_a = bx_d.entries[fab].arr; by_a = by_d.entries[fab].arr; bz_a = bz_d.entries[fab].arr
                        psi_a = psi_d.entries[fab].arr
                        inv_delta = delta > 0.0 ? inv(delta) : 0.0
                        nn = P^ND
                        for sp in 1:nn
                            x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                            d = Float64(signed_distance(shape, x, y, z))
                            if d < 0.0
                                depth = -d
                                chi = (depth >= delta || delta <= 0.0) ? 1.0 :
                                    0.5 * (1.0 + cos(pi * ((delta - depth) * inv_delta)))
                                w = 1.0 - chi
                                ex_a[i, j, k, sp] *= w
                                ey_a[i, j, k, sp] *= w
                                ez_a[i, j, k, sp] *= w
                                psi_a[i, j, k, sp] *= w
                                if is_conducting
                                    b_decay = line_tied ? w : exp(-decay_rate * chi)
                                    bx_a[i, j, k, sp] *= b_decay
                                    by_a[i, j, k, sp] *= b_decay
                                    bz_a[i, j, k, sp] *= b_decay
                                end
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_apply_brinkman_fields!(
        fields::DGHybridFields{ND}, obstacle, mask_imf::AMReX.JliMultiFabAllocated,
        basis::GLLBasis{P, Float64}, grid::DGGrid{ND}, lev::Int,
    ) where {ND, P}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    max_dx = ND == 1 ? dx[1] : ND == 2 ? max(dx[1], dx[2]) : max(dx[1], dx[2], dx[3])
    delta = min(_characteristic_length(obstacle), 1.5 * max_dx)
    is_conducting = (obstacle.field_bc === :conducting || obstacle.field_bc === :superconducting)
    decay_rate = obstacle.penalization_rate
    line_tied = hasproperty(obstacle, :line_tied_B1) ? obstacle.line_tied_B1 : false
    ex_mf = fields.Ex[L]
    desc = _mf_desc(ex_mf)
    desc.n_fabs == 0 && return nothing
    backend = _gpu_backend_from_grid(grid)
    mx, my, mz = _mf_max_fab_dims(ex_mf)
    shape = geo_shape(obstacle)
    _with_gpu_stream(grid; sync_on_exit = false) do
        _gpu_brinkman_fields_kernel!(backend, _choose_wg(mx, my, mz))(
            desc, _mf_desc(fields.Ey[L]), _mf_desc(fields.Ez[L]),
            _mf_desc(fields.Bx[L]), _mf_desc(fields.By[L]), _mf_desc(fields.Bz[L]),
            _mf_desc(fields.psi[L]), _mf_desc(mask_imf),
            shape, basis.ξ, plo, dx, Float64(delta), is_conducting, Float64(decay_rate), line_tied, Val(ND);
            ndrange = (mx, my, mz * desc.n_fabs),
        )
    end
    return nothing
end

# GPU <-> CPU gather/scatter for bounding-box InsulatingObstacleCache CG solver
@kernel function _gpu_gather_insulating_bbox_kernel!(
        u_flat, @Const(mf_d), bmin::NTuple{3, Int}, bmax::NTuple{3, Int}, ::Val{ND}, ::Val{P},
    ) where {ND, P}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = mf_d.n_fabs
        if n_fabs > 0
            mnz = mf_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = mf_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    if i >= bmin[1] && i <= bmax[1] && j >= bmin[2] && j <= bmax[2] && k >= bmin[3] && k <= bmax[3]
                        bx_nx = bmax[1] - bmin[1] + 1
                        bx_ny = bmax[2] - bmin[2] + 1
                        c_lin = (i - bmin[1]) + bx_nx * ((j - bmin[2]) + bx_ny * (k - bmin[3]))
                        nn = P^ND
                        arr = e.arr
                        for sp in 1:nn
                            u_flat[sp, c_lin + 1] = arr[i, j, k, sp]
                        end
                    end
                end
            end
        end
    end
end

@kernel function _gpu_scatter_insulating_bbox_kernel!(
        @Const(mf_d), @Const(u_flat), bmin::NTuple{3, Int}, bmax::NTuple{3, Int}, ::Val{ND}, ::Val{P},
    ) where {ND, P}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = mf_d.n_fabs
        if n_fabs > 0
            mnz = mf_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = mf_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    if i >= bmin[1] && i <= bmax[1] && j >= bmin[2] && j <= bmax[2] && k >= bmin[3] && k <= bmax[3]
                        bx_nx = bmax[1] - bmin[1] + 1
                        bx_ny = bmax[2] - bmin[2] + 1
                        c_lin = (i - bmin[1]) + bx_nx * ((j - bmin[2]) + bx_ny * (k - bmin[3]))
                        nn = P^ND
                        arr = e.arr
                        for sp in 1:nn
                            arr[i, j, k, sp] = u_flat[sp, c_lin + 1]
                        end
                    end
                end
            end
        end
    end
end

function _gpu_insulating_build_and_solve!(
        fields::DGHybridFields{ND}, obstacle, mask_imf::AMReX.JliMultiFabAllocated,
        basis::GLLBasis{P, Float64}, grid::DGGrid{ND}, lev::Int, rtol, maxiter::Int,
    ) where {ND, P}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    rtol_val = rtol === nothing ? 1.0e-11 : Float64(rtol)
    lap_dict = fields.closure_ws.obstacle_laplace
    raw = get(lap_dict, lev, nothing)
    CacheT = InsulatingObstacleCache{ND, P, P * P, typeof(obstacle)}
    cache = if raw isa CacheT && raw.obs == obstacle && raw.plo == plo && raw.dx == dx
        raw::CacheT
    else
        AMReX.sync_julia_stream!()
        c_new = _build_insulating_cache_gpu_safe(obstacle, mask_imf, basis, grid, plo, dx, Val(ND))
        lap_dict[lev] = c_new
        c_new
    end
    cache.n_inside == 0 && return nothing

    # Transfer bounding box values of Ex, Ey, Ez to tiny temporary MultiFab matching CPU layout, run exact CPU solver, scatter back
    bmin = cache.box_min
    bmax = cache.box_max
    nx_b = bmax[1] - bmin[1] + 1
    ny_b = bmax[2] - bmin[2] + 1
    nz_b = bmax[3] - bmin[3] + 1
    n_cells_b = nx_b * ny_b * nz_b
    nn = P^ND
    backend = _gpu_backend_from_grid(grid)
    u_dev = KernelAbstractions.zeros(backend, Float64, nn, n_cells_b)

    for (mf, u_prev_c) in ((fields.Ex[L], cache.u_prev[1]), (fields.Ey[L], cache.u_prev[2]), (fields.Ez[L], cache.u_prev[3]))
        desc = _mf_desc(mf)
        desc.n_fabs == 0 && continue
        mx, my, mz = _mf_max_fab_dims(mf)
        wg = _choose_wg(mx, my, mz)
        _with_gpu_stream(grid; sync_on_exit = false) do
            _gpu_gather_insulating_bbox_kernel!(backend, wg)(u_dev, desc, bmin, bmax, Val(ND), Val(P); ndrange = (mx, my, mz * desc.n_fabs))
        end
        AMReX.sync_julia_stream!()
        u_host = Array(u_dev)
        # Apply CG solver on host flat bounding box matching _gather_insulating_mf! / _scatter_insulating_mf!
        _solve_insulating_flat_host!(u_host, u_prev_c, cache, bmin, bmax, rtol_val, maxiter, Val(ND), Val(P))
        copyto!(u_dev, u_host)
        _with_gpu_stream(grid; sync_on_exit = false) do
            _gpu_scatter_insulating_bbox_kernel!(backend, wg)(desc, u_dev, bmin, bmax, Val(ND), Val(P); ndrange = (mx, my, mz * desc.n_fabs))
        end
    end
    AMReX.sync_julia_stream!()
    AMReX.fill_boundary!(fields.Ex[L], geom)
    AMReX.fill_boundary!(fields.Ey[L], geom)
    AMReX.fill_boundary!(fields.Ez[L], geom)
    return nothing
end

@kernel function _gpu_imf_bbox_kernel!(fab_bbox, @Const(imf_d), n_fabs::Int)
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    fab = Int(@index(Group, Linear))
    sm_x0 = @localmem Int64 (64,)
    sm_x1 = @localmem Int64 (64,)
    sm_y0 = @localmem Int64 (64,)
    sm_y1 = @localmem Int64 (64,)
    sm_z0 = @localmem Int64 (64,)
    sm_z1 = @localmem Int64 (64,)
    @inbounds if fab <= n_fabs
        e = imf_d.entries[fab]
        nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
        ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
        arr = e.arr
        tot = nx * ny * nz
        x0 = typemax(Int64); x1 = typemin(Int64)
        y0 = typemax(Int64); y1 = typemin(Int64)
        z0 = typemax(Int64); z1 = typemin(Int64)
        for off in 0:wg:(tot - 1)
            lidx = off + tid - 1
            if lidx < tot
                i = ilo + lidx % nx; rem = lidx ÷ nx
                j = jlo + rem % ny; k = klo + rem ÷ ny
                if arr[i, j, k, 1] != Int32(0)
                    ii = Int64(i); jj = Int64(j); kk = Int64(k)
                    ii < x0 && (x0 = ii); ii > x1 && (x1 = ii)
                    jj < y0 && (y0 = jj); jj > y1 && (y1 = jj)
                    kk < z0 && (z0 = kk); kk > z1 && (z1 = kk)
                end
            end
        end
        sm_x0[tid] = x0; sm_x1[tid] = x1
        sm_y0[tid] = y0; sm_y1[tid] = y1
        sm_z0[tid] = z0; sm_z1[tid] = z1
        @synchronize
        stride = wg ÷ 2
        while stride > 0
            if tid <= stride
                sm_x0[tid] = min(sm_x0[tid], sm_x0[tid + stride])
                sm_x1[tid] = max(sm_x1[tid], sm_x1[tid + stride])
                sm_y0[tid] = min(sm_y0[tid], sm_y0[tid + stride])
                sm_y1[tid] = max(sm_y1[tid], sm_y1[tid + stride])
                sm_z0[tid] = min(sm_z0[tid], sm_z0[tid + stride])
                sm_z1[tid] = max(sm_z1[tid], sm_z1[tid + stride])
            end
            @synchronize
            stride ÷= 2
        end
        if tid == 1
            fab_bbox[1, fab] = sm_x0[1]
            fab_bbox[2, fab] = sm_x1[1]
            fab_bbox[3, fab] = sm_y0[1]
            fab_bbox[4, fab] = sm_y1[1]
            fab_bbox[5, fab] = sm_z0[1]
            fab_bbox[6, fab] = sm_z1[1]
        end
    end
end

function _build_insulating_cache_gpu_safe(
        obstacle, mask_imf::AMReX.JliMultiFabAllocated, basis::GLLBasis{P, Float64},
        grid::DGGrid{ND}, plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, ::Val{ND},
    ) where {ND, P}
    big = typemax(Int); small = typemin(Int)
    ix0, ix1, iy0, iy1, iz0, iz1 = big, small, big, small, big, small
    imf_d = _mf_desc(mask_imf)
    if imf_d.n_fabs > 0
        b = _gpu_backend_from_grid(grid)
        bbox_d = KernelAbstractions.zeros(b, Int64, 6, imf_d.n_fabs)
        _with_gpu_stream(grid; sync_on_exit = true) do
            _gpu_imf_bbox_kernel!(b, 64)(bbox_d, imf_d, imf_d.n_fabs; ndrange = 64 * imf_d.n_fabs)
        end
        bbox_h = Array(bbox_d)
        @inbounds for fab in 1:imf_d.n_fabs
            ix0 = min(ix0, Int(bbox_h[1, fab]))
            ix1 = max(ix1, Int(bbox_h[2, fab]))
            iy0 = min(iy0, Int(bbox_h[3, fab]))
            iy1 = max(iy1, Int(bbox_h[4, fab]))
            iz0 = min(iz0, Int(bbox_h[5, fab]))
            iz1 = max(iz1, Int(bbox_h[6, fab]))
        end
    end
    q = P - 1
    bmin = (ix0, iy0, iz0); bmax = (ix1, iy1, iz1)
    D1 = SMatrix{P, P, Float64}(basis.D)
    K1D = SMatrix{P, P, Float64}(D1' * LinearAlgebra.Diagonal(basis.w) * D1)
    if ix0 > ix1
        return InsulatingObstacleCache{ND, P, P * P, typeof(obstacle)}(
            obstacle, plo, dx, bmin, bmax, 0, K1D,
            (0.0, 0.0, 0.0), Float64[], Float64[], Float64[],
            Array{Bool, ND}(undef, ntuple(_ -> 0, ND)),
            Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
            Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
            Float64[],
            Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
            Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
            Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
            Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
            Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
            (
                Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
                Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
                Array{Float64, ND}(undef, ntuple(_ -> 0, ND)),
            ),
        )
    end
    nx_b = ix1 - ix0 + 1; ny_b = ND >= 2 ? (iy1 - iy0 + 1) : 1; nz_b = ND >= 3 ? (iz1 - iz0 + 1) : 1
    dims_cg = ND == 1 ? (q * nx_b + 1,) : (ND == 2 ? (q * nx_b + 1, q * ny_b + 1) : (q * nx_b + 1, q * ny_b + 1, q * nz_b + 1))
    Mx, Kx = _build_1d_mass_and_kdiag(nx_b, dx[1], basis, K1D)
    My, Ky = ND >= 2 ? _build_1d_mass_and_kdiag(ny_b, dx[2], basis, K1D) : (ones(Float64, 1), zeros(Float64, 1))
    Mz, Kz = ND >= 3 ? _build_1d_mass_and_kdiag(nz_b, dx[3], basis, K1D) : (ones(Float64, 1), zeros(Float64, 1))
    inv_half_h = (2.0 / dx[1], ND >= 2 ? 2.0 / dx[2] : 1.0, ND >= 3 ? 2.0 / dx[3] : 1.0)
    inside = falses(dims_cg...)
    cnt = zeros(Int, dims_cg...)
    n_inside = 0
    if ND == 1
        @inbounds for ix in 1:nx_b, ax in 1:P
            gx = q * (ix - 1) + ax; cnt[gx] += 1
        end
        @inbounds for gx in 1:dims_cg[1]
            x = _cg_coord(gx, ix0, plo[1], dx[1], basis.ξ, q)
            if is_inside_obstacle(obstacle, x, 0.0, 0.0)
                inside[gx] = true; n_inside += 1
            end
        end
    elseif ND == 2
        @inbounds for iy in 1:ny_b, ix in 1:nx_b, ay in 1:P, ax in 1:P
            cnt[q * (ix - 1) + ax, q * (iy - 1) + ay] += 1
        end
        @inbounds for gy in 1:dims_cg[2]
            y = _cg_coord(gy, iy0, plo[2], dx[2], basis.ξ, q)
            for gx in 1:dims_cg[1]
                x = _cg_coord(gx, ix0, plo[1], dx[1], basis.ξ, q)
                if is_inside_obstacle(obstacle, x, y, 0.0)
                    inside[gx, gy] = true; n_inside += 1
                end
            end
        end
    else
        @inbounds for iz in 1:nz_b, iy in 1:ny_b, ix in 1:nx_b, az in 1:P, ay in 1:P, ax in 1:P
            cnt[q * (ix - 1) + ax, q * (iy - 1) + ay, q * (iz - 1) + az] += 1
        end
        @inbounds for gz in 1:dims_cg[3]
            z = _cg_coord(gz, iz0, plo[3], dx[3], basis.ξ, q)
            for gy in 1:dims_cg[2]
                y = _cg_coord(gy, iy0, plo[2], dx[2], basis.ξ, q)
                for gx in 1:dims_cg[1]
                    x = _cg_coord(gx, ix0, plo[1], dx[1], basis.ξ, q)
                    if is_inside_obstacle(obstacle, x, y, z)
                        inside[gx, gy, gz] = true; n_inside += 1
                    end
                end
            end
        end
    end
    inv_cnt = map(c -> c > 0 ? 1.0 / Float64(c) : 0.0, cnt)
    diag_buf = zeros(Float64, dims_cg...)
    if ND == 1
        @inbounds for gx in 1:dims_cg[1]
            diag_buf[gx] = Kx[gx] > 0.0 ? inv(Kx[gx]) : 0.0
        end
    elseif ND == 2
        @inbounds for gy in 1:dims_cg[2], gx in 1:dims_cg[1]
            dval = Kx[gx] * My[gy] + Mx[gx] * Ky[gy]; diag_buf[gx, gy] = dval > 0.0 ? inv(dval) : 0.0
        end
    else
        @inbounds for gz in 1:dims_cg[3], gy in 1:dims_cg[2], gx in 1:dims_cg[1]
            dval = Kx[gx] * My[gy] * Mz[gz] + Mx[gx] * Ky[gy] * Mz[gz] + Mx[gx] * My[gy] * Kz[gz]
            diag_buf[gx, gy, gz] = dval > 0.0 ? inv(dval) : 0.0
        end
    end
    return InsulatingObstacleCache{ND, P, P * P, typeof(obstacle)}(
        obstacle, plo, dx, bmin, bmax, n_inside, K1D, inv_half_h, Mx, My, Mz,
        inside, inv_cnt, diag_buf,
        zeros(Float64, dims_cg[1]),
        zeros(Float64, dims_cg...), zeros(Float64, dims_cg...), zeros(Float64, dims_cg...),
        zeros(Float64, dims_cg...), zeros(Float64, dims_cg...),
        (zeros(Float64, dims_cg...), zeros(Float64, dims_cg...), zeros(Float64, dims_cg...)),
    )
end

function _solve_insulating_flat_host!(
        u_flat::Matrix{Float64}, u_prev_c::Array{Float64, ND},
        c::InsulatingObstacleCache{ND, P}, bmin::NTuple{3, Int}, bmax::NTuple{3, Int},
        rtol::Float64, maxiter::Int, ::Val{ND}, ::Val{P},
    ) where {ND, P}
    q = P - 1
    nx_b = bmax[1] - bmin[1] + 1
    ny_b = bmax[2] - bmin[2] + 1
    bx_nz = bmax[3] - bmin[3] + 1
    u, u_vec, r, z, p, Ap = c.u, c.u_vec, c.r, c.z, c.p, c.Ap
    inside, diag_buf, inv_cnt = c.inside, c.diag_buf, c.inv_cnt
    fill!(u, 0.0)
    fill!(u_vec, 0.0)
    @inbounds for k in bmin[3]:bmax[3], j in bmin[2]:bmax[2], i in bmin[1]:bmax[1]
        c_lin = (i - bmin[1]) + nx_b * ((j - bmin[2]) + ny_b * (k - bmin[3])) + 1
        if ND == 1
            gx0 = q * (i - bmin[1])
            for ax in 1:P
                u[gx0 + ax] += u_flat[ax, c_lin]
            end
        elseif ND == 2
            gx0 = q * (i - bmin[1]); gy0 = q * (j - bmin[2])
            for ay in 1:P, ax in 1:P
                u[gx0 + ax, gy0 + ay] += u_flat[node_index_2d(ax, ay, P), c_lin]
            end
        else
            gx0 = q * (i - bmin[1]); gy0 = q * (j - bmin[2]); gz0 = q * (k - bmin[3])
            for az in 1:P, ay in 1:P, ax in 1:P
                u[gx0 + ax, gy0 + ay, gz0 + az] += u_flat[node_index_3d(ax, ay, az, P), c_lin]
            end
        end
    end
    @inbounds for idx in eachindex(u)
        if inside[idx]
            u[idx] = u_prev_c[idx]
        else
            u[idx] *= inv_cnt[idx]
        end
    end
    n_tot = length(u)
    u_in_max = 0.0; u_bnd_max = 0.0
    @inbounds for i in 1:n_tot
        ui = u[i]; aui = abs(ui)
        if inside[i]
            z[i] = 0.0
            (aui > u_in_max || !isfinite(aui)) && (u_in_max = aui)
        else
            z[i] = diag_buf[i] * ui
            (aui > u_bnd_max || !isfinite(aui)) && (u_bnd_max = aui)
        end
    end
    b_scale = norm(z)
    if b_scale == 0.0
        @inbounds for i in 1:n_tot
            inside[i] && (u[i] = 0.0)
        end
    else
        _apply_stiffness_cg!(r, u, c, -1.0)
        r_norm = norm(r); tol_abs = rtol * b_scale
        if r_norm > tol_abs || !isfinite(r_norm) || !isfinite(u_in_max)
            if r_norm > 2.0 * b_scale || u_in_max > 2.0 * u_bnd_max ||
                    tol_abs <= 16.0 * eps(Float64) * r_norm || !isfinite(r_norm) || !isfinite(u_in_max)
                @inbounds for i in 1:n_tot
                    inside[i] && (u[i] = 0.0)
                end
                _apply_stiffness_cg!(r, u, c, -1.0)
                r_norm = norm(r)
            end
            if r_norm > tol_abs
                s = max(r_norm, floatmin(Float64)); inv_s = inv(s); tol_rel = tol_abs * inv_s
                @inbounds for i in 1:n_tot
                    if inside[i]
                        ri = inv_s * r[i]; r[i] = ri; zi = diag_buf[i] * ri; z[i] = zi; p[i] = zi
                    else
                        z[i] = 0.0; p[i] = 0.0
                    end
                end
                rz = dot(r, z)
                if rz > floatmin(Float64) && isfinite(rz)
                    for _ in 1:maxiter
                        _apply_stiffness_cg!(Ap, p, c, 1.0)
                        pAp = dot(p, Ap)
                        (!(pAp > floatmin(Float64)) || !isfinite(pAp)) && break
                        alpha = rz / pAp; u_step = alpha * s
                        @inbounds for i in 1:n_tot
                            if inside[i]
                                u[i] += u_step * p[i]; ri = r[i] - alpha * Ap[i]; r[i] = ri; z[i] = diag_buf[i] * ri
                            end
                        end
                        norm(r) <= tol_rel && break
                        rz_new = dot(r, z)
                        (!(rz_new > floatmin(Float64)) || !isfinite(rz_new)) && break
                        beta = rz_new / rz
                        @inbounds for i in 1:n_tot
                            inside[i] && (p[i] = z[i] + beta * p[i])
                        end
                        rz = rz_new
                    end
                end
            end
        end
    end
    @inbounds for idx in eachindex(u)
        inside[idx] && (u_prev_c[idx] = u[idx])
    end
    @inbounds for k in bmin[3]:bmax[3], j in bmin[2]:bmax[2], i in bmin[1]:bmax[1]
        c_lin = (i - bmin[1]) + nx_b * ((j - bmin[2]) + ny_b * (k - bmin[3])) + 1
        if ND == 1
            gx0 = q * (i - bmin[1])
            for ax in 1:P
                inside[gx0 + ax] && (u_flat[ax, c_lin] = u[gx0 + ax])
            end
        elseif ND == 2
            gx0 = q * (i - bmin[1]); gy0 = q * (j - bmin[2])
            for ay in 1:P, ax in 1:P
                inside[gx0 + ax, gy0 + ay] && (u_flat[node_index_2d(ax, ay, P), c_lin] = u[gx0 + ax, gy0 + ay])
            end
        else
            gx0 = q * (i - bmin[1]); gy0 = q * (j - bmin[2]); gz0 = q * (k - bmin[3])
            for az in 1:P, ay in 1:P, ax in 1:P
                inside[gx0 + ax, gy0 + ay, gz0 + az] && (u_flat[node_index_3d(ax, ay, az, P), c_lin] = u[gx0 + ax, gy0 + ay, gz0 + az])
            end
        end
    end
    return nothing
end

# Obstacle particles: absorbing / thermal / specular on GPU
@kernel function _gpu_obstacle_absorbing_kernel!(
        f_arr, @Const(coords), @Const(ct_arr), shape,
        ξx::SVector{P, Float64}, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        ::Val{ND}, ::Val{Pv},
    ) where {P, ND, Pv}
    β, γ, δ, sp, b = @index(Global, NTuple)
    @inbounds begin
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ct = ct_arr[ci, cj, ck, 1]
        if ct == Int32(2)
            f_arr[β, γ, δ, sp, b] = zero(eltype(f_arr))
        elseif ct == Int32(1)
            x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(ND))
            if Float64(signed_distance(shape, x, y, z)) <= 0.0
                f_arr[β, γ, δ, sp, b] = zero(eltype(f_arr))
            end
        end
    end
end

@kernel function _gpu_obstacle_thermal_kernel!(
        f_arr, @Const(coords), @Const(offsets), @Const(cblocks), @Const(ct_arr),
        shape, ξx::SVector{P, Float64}, ξv::SVector{Pv, Float64}, wv::SVector{Pv, Float64},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        vmin::NTuple{3, Float64}, dv::NTuple{3, Float64}, Jv::Float64,
        delta_p::Float64, inv_2T::Float64, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ::Val{ND},
    ) where {P, Pv, ND}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    gid_global = Int(@index(Group, Linear))
    sm_in = @localmem Float64 (64,)
    sm_ng = @localmem Float64 (64,)

    FT = eltype(f_arr)
    nn = P^ND
    @inbounds begin
        ic = (gid_global - 1) ÷ nn + 1
        sp = (gid_global - 1) % nn + 1
        n_sp_cells = length(rx) * length(ry) * length(rz)
        if ic <= n_sp_cells
            ci, cj, ck = _gpu_decode_cell_ijk(ic, rx, ry, rz)
            ct = ct_arr[ci, cj, ck, 1]
            r0 = offsets[ic]; r1 = offsets[ic + 1] - 1
            if ct != Int32(0) && r0 <= r1
                x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(ND))
                d = Float64(signed_distance(shape, x, y, z))
                if d <= 0.0
                    Pv2 = Pv * Pv
                    Pv3 = Pv2 * Pv
                    stride = r1 - r0 + 1
                    if d < -delta_p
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
                                f_arr[β, γ, δ, sp, b] = zero(FT)
                            end
                        end
                    else
                        n_hat = surface_normal(shape, x, y, z)
                        nx_h = Float64(n_hat[1]); ny_h = Float64(n_hat[2]); nz_h = Float64(n_hat[3])
                        acc_in = 0.0; acc_ng = 0.0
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
                                vn = vx * nx_h + vy * ny_h + vz * nz_h
                                wt = wv[β] * wv[γ] * wv[δ]
                                if vn < 0.0
                                    val = Float64(f_arr[β, γ, δ, sp, b])
                                    val > 0.0 && (acc_in += wt * val)
                                elseif vn > 0.0
                                    g_v = vn * exp(-(vx * vx + vy * vy + vz * vz) * inv_2T)
                                    acc_ng += wt * g_v
                                end
                            end
                        end
                        sm_in[tid] = acc_in * Jv
                        sm_ng[tid] = acc_ng * Jv
                        @synchronize

                        s = wg ÷ 2
                        while s > 0
                            if tid <= s
                                sm_in[tid] += sm_in[tid + s]
                                sm_ng[tid] += sm_ng[tid + s]
                            end
                            @synchronize
                            s ÷= 2
                        end

                        n_in = sm_in[1]
                        N_g = sm_ng[1]
                        alpha = (n_in > 1.0e-30 && N_g > 1.0e-30) ? (n_in / N_g) : 0.0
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
                                vn = vx * nx_h + vy * ny_h + vz * nz_h
                                if n_in > 1.0e-30 && vn > 0.0
                                    g_v = vn * exp(-(vx * vx + vy * vy + vz * vz) * inv_2T)
                                    f_arr[β, γ, δ, sp, b] += FT(alpha * g_v)
                                else
                                    f_arr[β, γ, δ, sp, b] = zero(FT)
                                end
                            end
                        end
                    end
                end
            end
        end
    end
end

@kernel function _gpu_obstacle_reservoir_kernel!(
        f_arr, @Const(coords), @Const(coffsets), @Const(cblocks),
        shape, ξx::SVector{P, Float64}, ξv::SVector{Pv, Float64}, wv::SVector{Pv, Float64},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        vmin::NTuple{3, Float64}, dv::NTuple{3, Float64}, Jv::Float64,
        n_res::Float64, norm_q::Float64, inv_2T::Float64, collar_w::Float64,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int}, ::Val{ND},
    ) where {P, Pv, ND}
    tid = @index(Local)
    gidx = @index(Group)
    wg = @uniform @groupsize()[1]
    sm_n = @localmem Float64 _PHYS_WG

    @inbounds begin
        nn = P^ND
        c_idx = (gidx - 1) ÷ nn + 1
        sp = (gidx - 1) % nn + 1
        nx_p = length(rx); ny_p = length(ry)
        c_rem = c_idx - 1
        dk = c_rem ÷ (nx_p * ny_p)
        c_rem2 = c_rem - dk * nx_p * ny_p
        dj = c_rem2 ÷ nx_p
        di = c_rem2 - dj * nx_p
        i = first(rx) + di; j = first(ry) + dj; k = first(rz) + dk

        r0 = coffsets[c_idx]; r1 = coffsets[c_idx + 1] - 1
        stride = r1 - r0 + 1
        if stride > 0
            x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
            d = Float64(signed_distance(shape, x, y, z))
            if d <= 0.0 || (collar_w > 0.0 && d < collar_w)
                Pv2 = Pv * Pv
                Pv3 = Pv * Pv2
                FT = eltype(f_arr)
                if d <= 0.0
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
                            f_arr[β, γ, δ, sp, b] = FT(n_res * norm_q * exp(-(vx * vx + vy * vy + vz * vz) * inv_2T))
                        end
                    end
                else
                    acc = 0.0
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
                            acc += wv[β] * wv[γ] * wv[δ] * Float64(f_arr[β, γ, δ, sp, b])
                        end
                    end
                    sm_n[tid] = acc * Jv
                    @synchronize
                    s = wg ÷ 2
                    while s > 0
                        if tid <= s
                            sm_n[tid] += sm_n[tid + s]
                        end
                        @synchronize
                        s ÷= 2
                    end
                    n_loc = sm_n[1]
                    n_target = n_res * 0.5 * (1.0 + cos(pi * (d / collar_w)))
                    if n_loc < n_target
                        dn = (n_target - n_loc) * norm_q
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
                                f_arr[β, γ, δ, sp, b] += FT(dn * exp(-(vx * vx + vy * vy + vz * vz) * inv_2T))
                            end
                        end
                    end
                end
            end
        end
    end
end

# For :specular reflection, process boundary cells (`ct != 0`) using device-safe patch block copy of surface cells only
function _gpu_apply_obstacle_particles!(
        ps::PhaseSpaceLevel{ND, FT}, obstacle, mask_imf::AMReX.JliMultiFabAllocated,
        basis_x::GLLBasis{P}, basis_v::GLLBasis{Pv, FT_v}, grid::DGGrid{ND}, lev::Int = 0,
    ) where {ND, FT, P, Pv, FT_v}
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    nn = P^ND
    ξx = SVector{P, Float64}(basis_x.ξ)

    shape = geo_shape(obstacle)
    if obstacle.particle_bc === :absorbing
        ct_views = _mf_patch_views(mask_imf)
        _with_gpu_stream(grid; sync_on_exit = false) do
            for patch in ps.patch_list
                patch.n_active == 0 && continue
                ct_arr = ct_views[patch.gid]
                wg_blk = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
                _gpu_obstacle_absorbing_kernel!(patch.backend, wg_blk)(
                    patch.f, patch.block_coords, ct_arr, shape, ξx, plo, dx, Val(ND), Val(Pv);
                    ndrange = (Pv, Pv, Pv, nn, patch.n_active),
                )
            end
        end
        return nothing
    elseif obstacle.particle_bc === :reservoir
        dv = (Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3]))
        vmin = (Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3]))
        Jv = (0.5 * dv[1]) * (0.5 * dv[2]) * (0.5 * dv[3])
        Nv = grid.Nv
        ξv = SVector{Pv, Float64}(basis_v.ξ)
        wv = SVector{Pv, Float64}(basis_v.w)
        n_res = max(0.0, obstacle.reservoir_n)
        T_res = max(1.0e-8, obstacle.reservoir_T)
        inv_2T = 0.5 / T_res
        r_max = obstacle.reservoir_r_max > _characteristic_length(obstacle) ? obstacle.reservoir_r_max : _characteristic_length(obstacle)
        collar_w = max(0.0, r_max - _characteristic_length(obstacle))
        s1 = 0.0; s2 = 0.0; s3 = 0.0
        for ivx in 1:Nv[1], β in 1:Pv
            v = vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5)
            s1 += wv[β] * (0.5 * dv[1]) * exp(-(v * v) * inv_2T)
        end
        for ivy in 1:Nv[2], γ in 1:Pv
            v = vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
            s2 += wv[γ] * (0.5 * dv[2]) * exp(-(v * v) * inv_2T)
        end
        for ivz in 1:Nv[3], δ in 1:Pv
            v = vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
            s3 += wv[δ] * (0.5 * dv[3]) * exp(-(v * v) * inv_2T)
        end
        norm_q = 1.0 / max(1.0e-30, s1 * s2 * s3)
        _with_gpu_stream(grid; sync_on_exit = false) do
            for patch in ps.patch_list
                patch.n_active == 0 && continue
                n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
                _gpu_obstacle_reservoir_kernel!(patch.backend, _PHYS_WG)(
                    patch.f, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
                    shape, ξx, ξv, wv, plo, dx, vmin, dv, Jv,
                    n_res, norm_q, inv_2T, collar_w,
                    patch.rx, patch.ry, patch.rz, Val(ND);
                    ndrange = _PHYS_WG * nn * n_sp_cells,
                )
            end
        end
        return nothing
    elseif obstacle.particle_bc === :thermal
        h_min = min(dx[1], ND >= 2 ? dx[2] : dx[1], ND >= 3 ? dx[3] : dx[1])
        delta_p = min(1.5 * h_min, _characteristic_length(obstacle))
        dv = (Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3]))
        vmin = (Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3]))
        Jv = (0.5 * dv[1]) * (0.5 * dv[2]) * (0.5 * dv[3])
        T_eff = max(obstacle.surface_temp, 0.15 * (min(dv[1], dv[2], dv[3]) / Pv)^2)
        inv_2T = 0.5 / T_eff
        ξv = SVector{Pv, Float64}(basis_v.ξ)
        wv = SVector{Pv, Float64}(basis_v.w)
        ct_views = _mf_patch_views(mask_imf)
        _with_gpu_stream(grid; sync_on_exit = false) do
            for patch in ps.patch_list
                patch.n_active == 0 && continue
                n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
                ct_arr = ct_views[patch.gid]
                _gpu_obstacle_thermal_kernel!(patch.backend, _PHYS_WG)(
                    patch.f, patch.block_coords, patch.cell_offsets, patch.cell_blocks, ct_arr,
                    shape, ξx, ξv, wv, plo, dx, vmin, dv, Jv, delta_p, inv_2T,
                    patch.rx, patch.ry, patch.rz, Val(ND);
                    ndrange = _PHYS_WG * nn * n_sp_cells,
                )
            end
        end
        return nothing
    end

    # :specular — surface-layer conservative Lagrange reflection on boundary cells
    AMReX.sync_julia_stream!()
    max_dx = ND == 1 ? dx[1] : ND == 2 ? max(dx[1], dx[2]) : max(dx[1], dx[2], dx[3])
    delta_p = min(_characteristic_length(obstacle), 1.5 * max_dx)
    dv = (Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3]))
    vmin = (Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3]))
    Nv = grid.Nv
    Jv = (0.5 * dv[1]) * (0.5 * dv[2]) * (0.5 * dv[3])
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    wv = SVector{Pv, Float64}(basis_v.w)
    vx_tbl = Matrix{Float64}(undef, Pv, Nv[1])
    vy_tbl = Matrix{Float64}(undef, Pv, Nv[2])
    vz_tbl = Matrix{Float64}(undef, Pv, Nv[3])
    @inbounds for ivx in 1:Nv[1], β in 1:Pv
        vx_tbl[β, ivx] = vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5)
    end
    @inbounds for ivy in 1:Nv[2], γ in 1:Pv
        vy_tbl[γ, ivy] = vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
    end
    @inbounds for ivz in 1:Nv[3], δ in 1:Pv
        vz_tbl[δ, ivz] = vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
    end
    v_to_b = zeros(Int, Nv[1], Nv[2], Nv[3])
    n_init = Pv * Pv * Pv * max(1, Nv[1] * Nv[2] * Nv[3] ÷ 4)
    f_snap_buf = Vector{Float64}(undef, n_init)
    f_delta_buf = Vector{Float64}(undef, n_init)
    host_mask = AMReX.pinned_imultifab(mask_imf)
    AMReX.copy_mf_to_host!(host_mask, mask_imf; nghost = -1, sync = true)
    ct_host_views = Dict{Int, AMReX.Array4View{Int32}}()
    AMReX.each_fab(host_mask) do mfi, _, arr_h
        ct_host_views[Int(AMReX.index(mfi))] = arr_h
    end

    GC.@preserve host_mask for patch in ps.patch_list
        n_act = patch.n_active
        n_act == 0 && continue
        ct_view_h = ct_host_views[patch.gid]
        has_obs = false
        @inbounds for k in patch.rz, j in patch.ry, i in patch.rx
            if ct_view_h[i, j, k, 1] != Int32(0)
                has_obs = true
                break
            end
        end
        has_obs || continue
        f_h = Array(@view(patch.f[:, :, :, :, 1:n_act]))
        coords_h = Array(@view(patch.block_coords[:, 1:n_act]))
        offs_h = Array(patch.cell_offsets)
        blks_h = Array(patch.cell_blocks)
        _apply_obstacle_particles_reflect_patch!(
            f_h, coords_h, offs_h, blks_h,
            patch.rx, patch.ry, patch.rz, ct_view_h, obstacle, plo, dx, delta_p,
            ξx, Val(ND), Val(P), Val(Pv), vmin, dv, Nv,
            vx_tbl, vy_tbl, vz_tbl, ξv, wv, Jv,
            v_to_b, f_snap_buf, f_delta_buf,
        )
        copyto!(@view(patch.f[:, :, :, :, 1:n_act]), f_h)
    end
    return nothing
end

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


# ------------------------------------------------------------------------------
# 4. CFL Alleviation Steppers (:boris_strang, :lts, :imex_ark2) on GPU
# ------------------------------------------------------------------------------

@inline function _gpu_rodrigues(vx::FT, vy::FT, vz::FT, bx::FT, by::FT, bz::FT, qmdt::FT) where {FT}
    bmag2 = bx * bx + by * by + bz * bz
    bmag2 < FT(1.0e-30) && return (vx, vy, vz)
    half_q = FT(0.5) * qmdt
    tx = half_q * bx; ty = half_q * by; tz = half_q * bz
    s_fac = FT(2) / (one(FT) + tx * tx + ty * ty + tz * tz)
    sx = s_fac * tx; sy = s_fac * ty; sz = s_fac * tz
    vpx = vx + (vy * tz - vz * ty)
    vpy = vy + (vz * tx - vx * tz)
    vpz = vz + (vx * ty - vy * tx)
    return (
        vx + (vpy * sz - vpz * sy),
        vy + (vpz * sx - vpx * sz),
        vz + (vpx * sy - vpy * sx),
    )
end

@inline function _gpu_barycentric_lagrange(ξ::SVector{Pv, FT}, x::FT, ::Val{Pv}) where {Pv, FT}
    return SVector{Pv, FT}(
        ntuple(Val(Pv)) do m
            wm = one(FT)
            xm = ξ[m]
            @inbounds for j in 1:Pv
                j == m && continue
                wm *= (x - ξ[j]) / (xm - ξ[j])
            end
            wm
        end
    )
end

# Lookup velocity block inside spatial cell `ic` using sorted `(iv_keys, b_vals)` slice `r0:r1`
@inline function _gpu_find_vblock(
        iv_keys, b_vals, r0::Int, r1::Int, iv_target::Int,
    )::Int
    lo = r0; hi = r1
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        km = Int(iv_keys[mid])
        if km == iv_target
            return Int(b_vals[mid])
        elseif km < iv_target
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return 0
end

@kernel function _gpu_boris_rotation_kernel!(
        f_arr, @Const(f0_arr), @Const(coords),
        @Const(offsets), @Const(iv_keys), @Const(b_vals),
        @Const(bx_a), @Const(by_a), @Const(bz_a),
        @Const(b0x_a), @Const(b0y_a), @Const(b0z_a), has_B0::Bool,
        ξ::SVector{Pv, FT}, vmin::SVector{3, FT}, dv::SVector{3, FT}, dv_inv::SVector{3, FT},
        Nv::NTuple{3, Int}, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        qmdt::FT, periodic_v::Bool, ::Val{Pv},
    ) where {Pv, FT}
    β, γ, δ, sp, b = @index(Global, NTuple)
    @inbounds begin
        nx = length(rx); ny = length(ry)
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ic = (ci - first(rx)) + nx * ((cj - first(ry)) + ny * (ck - first(rz))) + 1

        bx = FT(bx_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0x_a[ci, cj, ck, sp]) : zero(FT))
        by = FT(by_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0y_a[ci, cj, ck, sp]) : zero(FT))
        bz = FT(bz_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0z_a[ci, cj, ck, sp]) : zero(FT))

        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        half = FT(0.5)
        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)

        vx_s, vy_s, vz_s = _gpu_rodrigues(vx, vy, vz, bx, by, bz, -qmdt)

        sx = (vx_s - vmin[1]) * dv_inv[1]
        sy = (vy_s - vmin[2]) * dv_inv[2]
        sz = (vz_s - vmin[3]) * dv_inv[3]
        nvx, nvy, nvz = Nv[1], Nv[2], Nv[3]
        ivx_o = floor(Int, sx) + 1
        ivy_o = floor(Int, sy) + 1
        ivz_o = floor(Int, sz) + 1

        if periodic_v
            ivx_o = mod(ivx_o - 1, nvx) + 1
            ivy_o = mod(ivy_o - 1, nvy) + 1
            ivz_o = mod(ivz_o - 1, nvz) + 1
        end

        if ivx_o < 1 || ivx_o > nvx || ivy_o < 1 || ivy_o > nvy || ivz_o < 1 || ivz_o > nvz
            f_arr[β, γ, δ, sp, b] = zero(FT)
        else
            iv_t = ivx_o + nvx * ((ivy_o - 1) + nvy * (ivz_o - 1))
            b_src = _gpu_find_vblock(iv_keys, b_vals, offsets[ic], offsets[ic + 1] - 1, iv_t)
            if b_src == 0
                f_arr[β, γ, δ, sp, b] = zero(FT)
            else
                rx_loc = FT(2) * (sx - floor(sx)) - one(FT)
                ry_loc = FT(2) * (sy - floor(sy)) - one(FT)
                rz_loc = FT(2) * (sz - floor(sz)) - one(FT)
                wx = _gpu_barycentric_lagrange(ξ, rx_loc, Val(Pv))
                wy = _gpu_barycentric_lagrange(ξ, ry_loc, Val(Pv))
                wz = _gpu_barycentric_lagrange(ξ, rz_loc, Val(Pv))
                acc = zero(FT)
                for n in 1:Pv
                    wzn = wz[n]
                    for m in 1:Pv
                        wyz = wy[m] * wzn
                        for l in 1:Pv
                            acc += wx[l] * wyz * f0_arr[l, m, n, sp, b_src]
                        end
                    end
                end
                f_arr[β, γ, δ, sp, b] = acc
            end
        end
    end
end

function _build_sorted_iv_lookup(patch::PhasePatch, Nv::NTuple{3, Int})
    coords_h = Array(@view(patch.block_coords[:, 1:patch.n_active]))
    offs_h = Array(patch.cell_offsets)
    blks_h = Array(patch.cell_blocks)
    nvx, nvy = Nv[1], Nv[2]
    n_blks = length(blks_h)
    iv_keys_h = Vector{Int32}(undef, n_blks)
    b_vals_h = Vector{Int32}(undef, n_blks)
    n_cells = length(offs_h) - 1
    tmp = Tuple{Int32, Int32}[]
    @inbounds for ic in 1:n_cells
        r0 = offs_h[ic]; r1 = offs_h[ic + 1] - 1
        r0 > r1 && continue
        empty!(tmp)
        for p in r0:r1
            b = blks_h[p]
            iv = Int32(coords_h[4, b] + nvx * ((coords_h[5, b] - 1) + nvy * (coords_h[6, b] - 1)))
            push!(tmp, (iv, Int32(b)))
        end
        sort!(tmp; by = first)
        for (idx, (iv, b)) in enumerate(tmp)
            pos = r0 + idx - 1
            iv_keys_h[pos] = iv
            b_vals_h[pos] = b
        end
    end
    return Adapt.adapt(patch.backend, iv_keys_h), Adapt.adapt(patch.backend, b_vals_h)
end

function _gpu_boris_rotation_step!(
        ps::PhaseSpaceLevel{ND, FT}, fields::DGHybridFields{ND}, basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND}, dt::Real; qm_override::Union{Nothing, Real} = nothing,
    ) where {ND, FT, Pv}
    L = ps.lev + 1
    qmdt = FT((qm_override === nothing ? grid.qm : Float64(qm_override)) * Float64(dt))
    qmdt == zero(FT) && return nothing
    has_B0 = fields.has_B0
    nn = fields.n_nodes
    ξ = SVector{Pv, FT}(basis_v.ξ)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    dv_inv = SVector{3, FT}(grid.dv_inv)

    bx_v = _mf_patch_views(fields.Bx[L])
    by_v = _mf_patch_views(fields.By[L])
    bz_v = _mf_patch_views(fields.Bz[L])
    b0x_v = has_B0 ? _mf_patch_views(fields.B0x[L]) : bx_v
    b0y_v = has_B0 ? _mf_patch_views(fields.B0y[L]) : by_v
    b0z_v = has_B0 ? _mf_patch_views(fields.B0z[L]) : bz_v

    _with_gpu_stream(grid; sync_on_exit = false) do
        for patch in ps.patch_list
            n_act = patch.n_active
            n_act == 0 && continue
            gid = patch.gid
            n_tot = (length(patch.f) ÷ size(patch.f, 5)) * n_act
            copyto!(@view(patch.f0[1:n_tot]), @view(patch.f[1:n_tot]))
            iv_keys, b_vals = _build_sorted_iv_lookup(patch, grid.Nv)
            wg_blk = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
            _gpu_boris_rotation_kernel!(patch.backend, wg_blk)(
                patch.f, patch.f0, patch.block_coords,
                patch.cell_offsets, iv_keys, b_vals,
                bx_v[gid], by_v[gid], bz_v[gid],
                b0x_v[gid], b0y_v[gid], b0z_v[gid], has_B0,
                ξ, vmin, dv, dv_inv, grid.Nv, patch.rx, patch.ry, patch.rz,
                qmdt, grid.periodic_v, Val(Pv);
                ndrange = (Pv, Pv, Pv, nn, n_act),
            )
            _sync_backend(patch.backend)
        end
    end
    return nothing
end

function _gpu_classify_velocity_shells(ps::PhaseSpaceLevel{ND}, grid::DGGrid{ND}; r_core::Real = 1.5)::VelocityShells where {ND}
    r2 = Float64(r_core)^2
    core = Dict{Int, Vector{Int}}()
    tail = Dict{Int, Vector{Int}}()
    for patch in ps.patch_list
        cb = Int[]; tb = Int[]
        if patch.n_active > 0
            coords = Array(@view(patch.block_coords[:, 1:patch.n_active]))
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
        end
        core[patch.gid] = cb; tail[patch.gid] = tb
    end
    return VelocityShells(Float64(r_core), core, tail)
end

@kernel function _gpu_copy_blocks_subset_kernel!(dst, @Const(src), @Const(blist), stride::Int)
    k, j = @index(Global, NTuple)
    @inbounds begin
        b = blist[j]
        idx = (b - 1) * stride + k
        dst[idx] = src[idx]
    end
end

@kernel function _gpu_mid_blocks_subset_kernel!(dst, @Const(a), @Const(b_arr), @Const(blist), half::FT, stride::Int) where {FT}
    k, j = @index(Global, NTuple)
    @inbounds begin
        b = blist[j]
        idx = (b - 1) * stride + k
        dst[idx] = half * (a[idx] + b_arr[idx])
    end
end

function _gpu_copy_patch_blocks!(ps::PhaseSpaceLevel, block_lists::Dict{Int, Vector{Int}}, dst_sym::Symbol, src_sym::Symbol)
    for patch in ps.patch_list
        blist = block_lists[patch.gid]
        isempty(blist) && continue
        dst = _patch_buf(patch, dst_sym)
        src = _patch_buf(patch, src_sym)
        stride = length(dst) ÷ size(dst, 5)
        d_bl = Adapt.adapt(patch.backend, Int32.(blist))
        wg = (_choose_wg_1d(stride), 1)
        _gpu_copy_blocks_subset_kernel!(patch.backend, wg)(dst, src, d_bl, stride; ndrange = (stride, length(blist)))
        _sync_backend(patch.backend)
    end
    return nothing
end

function _gpu_mid_patch_blocks!(ps::PhaseSpaceLevel{ND, FT}, block_lists::Dict{Int, Vector{Int}}, dst_sym::Symbol, a_sym::Symbol, b_sym::Symbol) where {ND, FT}
    half = FT(0.5)
    for patch in ps.patch_list
        blist = block_lists[patch.gid]
        isempty(blist) && continue
        dst = _patch_buf(patch, dst_sym)
        a = _patch_buf(patch, a_sym)
        b_arr = _patch_buf(patch, b_sym)
        stride = length(dst) ÷ size(dst, 5)
        d_bl = Adapt.adapt(patch.backend, Int32.(blist))
        wg = (_choose_wg_1d(stride), 1)
        _gpu_mid_blocks_subset_kernel!(patch.backend, wg)(dst, a, b_arr, d_bl, half, stride; ndrange = (stride, length(blist)))
        _sync_backend(patch.backend)
    end
    return nothing
end

# IMEX-ARK2 GPU velocity operator, ADI preconditioner & GMRES solver
@kernel function _gpu_imex_lv_kernel!(
        y_arr, @Const(x_arr), @Const(f_rhs),
        @Const(ex_a), @Const(ey_a), @Const(ez_a),
        @Const(bx_a), @Const(by_a), @Const(bz_a),
        @Const(b0x_a), @Const(b0y_a), @Const(b0z_a), has_B0::Bool,
        @Const(coords), @Const(nbrs),
        Dw::SMatrix{Pv, Pv, FT}, ξ::SVector{Pv, FT}, winv::SVector{Pv, FT},
        vmin::SVector{3, FT}, dv::SVector{3, FT}, dv_inv::SVector{3, FT},
        qm::FT, c_dt::FT, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        v_off::Int, op_mode::Int,
    ) where {Pv, FT}
    # op_mode == 0 => write k_imp = -(c_vx lvx + c_vy lvy + c_vz lvz) (used by _imex_eval_lv_level!)
    # op_mode == 1 => write y = x + c_dt * (c_vx lvx + c_vy lvy + c_vz lvz) (operator (I - c_dt L_v) x!)
    β, γ, δ, sp, b = @index(Global, NTuple)
    @inbounds begin
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ex = FT(ex_a[ci, cj, ck, sp]); ey = FT(ey_a[ci, cj, ck, sp]); ez = FT(ez_a[ci, cj, ck, sp])
        bx = FT(bx_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0x_a[ci, cj, ck, sp]) : zero(FT))
        by = FT(by_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0y_a[ci, cj, ck, sp]) : zero(FT))
        bz = FT(bz_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0z_a[ci, cj, ck, sp]) : zero(FT))

        half = FT(0.5)
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
        ax = qm * (ex + vy * bz - vz * by)
        ay = qm * (ey + vz * bx - vx * bz)
        az = qm * (ez + vx * by - vy * bx)

        own = x_arr[β, γ, δ, sp, b]
        lvx = zero(FT); lvy = zero(FT); lvz = zero(FT)
        @muladd for m in 1:Pv
            lvx = lvx + Dw[β, m] * x_arr[m, γ, δ, sp, b]
            lvy = lvy + Dw[γ, m] * x_arr[β, m, δ, sp, b]
            lvz = lvz + Dw[δ, m] * x_arr[β, γ, m, sp, b]
        end
        lvx *= ax; lvy *= ay; lvz *= az

        nb_px = Int(nbrs[v_off + 1, b]); nb_mx = Int(nbrs[v_off + 2, b])
        nb_py = Int(nbrs[v_off + 3, b]); nb_my = Int(nbrs[v_off + 4, b])
        nb_pz = Int(nbrs[v_off + 5, b]); nb_mz = Int(nbrs[v_off + 6, b])

        if β == Pv
            nbr = nb_px == 0 ? zero(FT) : x_arr[1, γ, δ, sp, nb_px]
            lvx += (ax > zero(FT) ? ax * own : ax * nbr) * winv[Pv]
        elseif β == 1
            nbr = nb_mx == 0 ? zero(FT) : x_arr[Pv, γ, δ, sp, nb_mx]
            lvx -= (ax > zero(FT) ? ax * nbr : ax * own) * winv[1]
        end
        if γ == Pv
            nbr = nb_py == 0 ? zero(FT) : x_arr[β, 1, δ, sp, nb_py]
            lvy += (ay > zero(FT) ? ay * own : ay * nbr) * winv[Pv]
        elseif γ == 1
            nbr = nb_my == 0 ? zero(FT) : x_arr[β, Pv, δ, sp, nb_my]
            lvy -= (ay > zero(FT) ? ay * nbr : ay * own) * winv[1]
        end
        if δ == Pv
            nbr = nb_pz == 0 ? zero(FT) : x_arr[β, γ, 1, sp, nb_pz]
            lvz += (az > zero(FT) ? az * own : az * nbr) * winv[Pv]
        elseif δ == 1
            nbr = nb_mz == 0 ? zero(FT) : x_arr[β, γ, Pv, sp, nb_mz]
            lvz -= (az > zero(FT) ? az * nbr : az * own) * winv[1]
        end

        if op_mode == 0
            y_arr[β, γ, δ, sp, b] = -FT(2) * (dv_inv[1] * lvx + dv_inv[2] * lvy + dv_inv[3] * lvz)
        else
            y_arr[β, γ, δ, sp, b] = own + c_dt * FT(2) * (dv_inv[1] * lvx + dv_inv[2] * lvy + dv_inv[3] * lvz)
        end
    end
end

# Solve small (Pv x Pv) dense linear system per thread via Gaussian elimination for 1D ADI preconditioner
@inline function _gpu_solve_small!(A::MMatrix{Pv, Pv, FT}, b::MVector{Pv, FT}, ::Val{Pv}) where {Pv, FT}
    @inbounds for k in 1:(Pv - 1)
        piv = A[k, k]
        inv_p = abs(piv) > FT(1.0e-30) ? inv(piv) : one(FT)
        for i in (k + 1):Pv
            fac = A[i, k] * inv_p
            b[i] -= fac * b[k]
            for j in (k + 1):Pv
                A[i, j] -= fac * A[k, j]
            end
        end
    end
    @inbounds for i in Pv:-1:1
        s = b[i]
        for j in (i + 1):Pv
            s -= A[i, j] * b[j]
        end
        d = A[i, i]
        b[i] = abs(d) > FT(1.0e-30) ? s / d : b[i]
    end
    return b
end

# 3-pass line-ADI block preconditioner M^{-1} x = L_z^{-1} L_y^{-1} L_x^{-1} x
@kernel function _gpu_imex_adi_1d_kernel!(
        out_arr, @Const(in_arr),
        @Const(ex_a), @Const(ey_a), @Const(ez_a),
        @Const(bx_a), @Const(by_a), @Const(bz_a),
        @Const(b0x_a), @Const(b0y_a), @Const(b0z_a), has_B0::Bool,
        @Const(coords), Dw::SMatrix{Pv, Pv, FT}, ξ::SVector{Pv, FT}, winv::SVector{Pv, FT},
        vmin::SVector{3, FT}, dv::SVector{3, FT}, dv_inv::SVector{3, FT},
        qm::FT, c_dt::FT, ::Val{AX}, ::Val{Pv},
    ) where {AX, Pv, FT}
    p1, p2, sp, b = @index(Global, NTuple)
    @inbounds begin
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ex = FT(ex_a[ci, cj, ck, sp]); ey = FT(ey_a[ci, cj, ck, sp]); ez = FT(ez_a[ci, cj, ck, sp])
        bx = FT(bx_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0x_a[ci, cj, ck, sp]) : zero(FT))
        by = FT(by_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0y_a[ci, cj, ck, sp]) : zero(FT))
        bz = FT(bz_a[ci, cj, ck, sp]) + (has_B0 ? FT(b0z_a[ci, cj, ck, sp]) : zero(FT))
        half = FT(0.5)
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])

        A = zero(MMatrix{Pv, Pv, FT})
        rhs = zero(MVector{Pv, FT})
        for i in 1:Pv
            A[i, i] = one(FT)
        end

        if AX == 1
            vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[p1] + one(FT)) * half)
            vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[p2] + one(FT)) * half)
            c_s = c_dt * FT(2) * dv_inv[1]
            for β in 1:Pv
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                ax = qm * (ex + vy * bz - vz * by)
                ca = c_s * ax
                for m in 1:Pv
                    A[β, m] += ca * Dw[β, m]
                end
                if β == Pv && ax > zero(FT)
                    A[Pv, Pv] += ca * winv[Pv]
                elseif β == 1 && ax < zero(FT)
                    A[1, 1] -= ca * winv[1]
                end
                rhs[β] = in_arr[β, p1, p2, sp, b]
            end
            _gpu_solve_small!(A, rhs, Val(Pv))
            for β in 1:Pv
                out_arr[β, p1, p2, sp, b] = rhs[β]
            end
        elseif AX == 2
            vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[p1] + one(FT)) * half)
            vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[p2] + one(FT)) * half)
            c_s = c_dt * FT(2) * dv_inv[2]
            for γ in 1:Pv
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                ay = qm * (ey + vz * bx - vx * bz)
                ca = c_s * ay
                for m in 1:Pv
                    A[γ, m] += ca * Dw[γ, m]
                end
                if γ == Pv && ay > zero(FT)
                    A[Pv, Pv] += ca * winv[Pv]
                elseif γ == 1 && ay < zero(FT)
                    A[1, 1] -= ca * winv[1]
                end
                rhs[γ] = in_arr[p1, γ, p2, sp, b]
            end
            _gpu_solve_small!(A, rhs, Val(Pv))
            for γ in 1:Pv
                out_arr[p1, γ, p2, sp, b] = rhs[γ]
            end
        else
            vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[p1] + one(FT)) * half)
            vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[p2] + one(FT)) * half)
            c_s = c_dt * FT(2) * dv_inv[3]
            for δ in 1:Pv
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                az = qm * (ez + vx * by - vy * bx)
                ca = c_s * az
                for m in 1:Pv
                    A[δ, m] += ca * Dw[δ, m]
                end
                if δ == Pv && az > zero(FT)
                    A[Pv, Pv] += ca * winv[Pv]
                elseif δ == 1 && az < zero(FT)
                    A[1, 1] -= ca * winv[1]
                end
                rhs[δ] = in_arr[p1, p2, δ, sp, b]
            end
            _gpu_solve_small!(A, rhs, Val(Pv))
            for δ in 1:Pv
                out_arr[p1, p2, δ, sp, b] = rhs[δ]
            end
        end
    end
end

struct _GpuImexLvOp{FT, Arr5, TView, Pv, Backend}
    x_buf::Arr5
    y_buf::Arr5
    ex_v::TView; ey_v::TView; ez_v::TView
    bx_v::TView; by_v::TView; bz_v::TView
    b0x_v::TView; b0y_v::TView; b0z_v::TView
    has_B0::Bool
    coords::Any; nbrs::Any
    Dw::SMatrix{Pv, Pv, FT}
    ξ::SVector{Pv, FT}
    winv::SVector{Pv, FT}
    vmin::SVector{3, FT}; dv::SVector{3, FT}; dv_inv::SVector{3, FT}
    qm::FT; c_dt::FT
    rx::UnitRange{Int}; ry::UnitRange{Int}; rz::UnitRange{Int}
    v_off::Int; nn::Int; n_act::Int; n_dof::Int
    backend::Backend
end

Base.size(op::_GpuImexLvOp) = (op.n_dof, op.n_dof)
Base.size(op::_GpuImexLvOp, d::Int) = op.n_dof
Base.eltype(::_GpuImexLvOp{FT}) where {FT} = FT

struct _GpuImexAdiPrecond{FT, Arr5, TView, Pv, Backend}
    tmp_buf::Arr5
    ex_v::TView; ey_v::TView; ez_v::TView
    bx_v::TView; by_v::TView; bz_v::TView
    b0x_v::TView; b0y_v::TView; b0z_v::TView
    has_B0::Bool
    coords::Any
    Dw::SMatrix{Pv, Pv, FT}
    ξ::SVector{Pv, FT}
    winv::SVector{Pv, FT}
    vmin::SVector{3, FT}; dv::SVector{3, FT}; dv_inv::SVector{3, FT}
    qm::FT; c_dt::FT
    nn::Int; n_act::Int; n_dof::Int
    backend::Backend
end

Base.size(M::_GpuImexAdiPrecond) = (M.n_dof, M.n_dof)
Base.size(M::_GpuImexAdiPrecond, d::Int) = M.n_dof
Base.eltype(::_GpuImexAdiPrecond{FT}) where {FT} = FT

function LinearAlgebra.mul!(y::AbstractVector{FT}, op::_GpuImexLvOp{FT, Arr5, TView, Pv}, x::AbstractVector{FT}) where {FT, Arr5, TView, Pv}
    copyto!(@view(op.x_buf[1:op.n_dof]), x)
    wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
    _gpu_imex_lv_kernel!(op.backend, wg)(
        op.y_buf, op.x_buf, op.x_buf,
        op.ex_v, op.ey_v, op.ez_v, op.bx_v, op.by_v, op.bz_v,
        op.b0x_v, op.b0y_v, op.b0z_v, op.has_B0,
        op.coords, op.nbrs, op.Dw, op.ξ, op.winv,
        op.vmin, op.dv, op.dv_inv, op.qm, op.c_dt, op.rx, op.ry, op.rz, op.v_off, 1;
        ndrange = (Pv, Pv, Pv, op.nn, op.n_act),
    )
    copyto!(y, @view(op.y_buf[1:op.n_dof]))
    return y
end

function LinearAlgebra.mul!(y::AbstractVector{FT}, M::_GpuImexAdiPrecond{FT, Arr5, TView, Pv}, x::AbstractVector{FT}) where {FT, Arr5, TView, Pv}
    copyto!(@view(M.tmp_buf[1:M.n_dof]), x)
    wg = (_choose_wg_1d(Pv * Pv), 1, 1, 1)
    _gpu_imex_adi_1d_kernel!(M.backend, wg)(
        M.tmp_buf, M.tmp_buf, M.ex_v, M.ey_v, M.ez_v, M.bx_v, M.by_v, M.bz_v,
        M.b0x_v, M.b0y_v, M.b0z_v, M.has_B0, M.coords,
        M.Dw, M.ξ, M.winv, M.vmin, M.dv, M.dv_inv, M.qm, M.c_dt, Val(1), Val(Pv);
        ndrange = (Pv, Pv, M.nn, M.n_act),
    )
    _gpu_imex_adi_1d_kernel!(M.backend, wg)(
        M.tmp_buf, M.tmp_buf, M.ex_v, M.ey_v, M.ez_v, M.bx_v, M.by_v, M.bz_v,
        M.b0x_v, M.b0y_v, M.b0z_v, M.has_B0, M.coords,
        M.Dw, M.ξ, M.winv, M.vmin, M.dv, M.dv_inv, M.qm, M.c_dt, Val(2), Val(Pv);
        ndrange = (Pv, Pv, M.nn, M.n_act),
    )
    _gpu_imex_adi_1d_kernel!(M.backend, wg)(
        M.tmp_buf, M.tmp_buf, M.ex_v, M.ey_v, M.ez_v, M.bx_v, M.by_v, M.bz_v,
        M.b0x_v, M.b0y_v, M.b0z_v, M.has_B0, M.coords,
        M.Dw, M.ξ, M.winv, M.vmin, M.dv, M.dv_inv, M.qm, M.c_dt, Val(3), Val(Pv);
        ndrange = (Pv, Pv, M.nn, M.n_act),
    )
    copyto!(y, @view(M.tmp_buf[1:M.n_dof]))
    return y
end

function _gpu_imex_eval_lv_level!(
        k_imp_map::Dict, f_src_map::Dict, ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND}, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND}, qm::FT,
    ) where {ND, FT, Pv}
    L = ps.lev + 1
    has_B0 = fields.has_B0
    nn = fields.n_nodes
    v_off = 2 * ND
    Dw = SMatrix{Pv, Pv, FT}(basis_v.D_weak)
    ξ = SVector{Pv, FT}(basis_v.ξ)
    winv = SVector{Pv, FT}(basis_v.w_inv)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    dv_inv = SVector{3, FT}(grid.dv_inv)

    ex_vs = _mf_patch_views(fields.Ex[L]); ey_vs = _mf_patch_views(fields.Ey[L]); ez_vs = _mf_patch_views(fields.Ez[L])
    bx_vs = _mf_patch_views(fields.Bx[L]); by_vs = _mf_patch_views(fields.By[L]); bz_vs = _mf_patch_views(fields.Bz[L])
    b0x_vs = has_B0 ? _mf_patch_views(fields.B0x[L]) : bx_vs
    b0y_vs = has_B0 ? _mf_patch_views(fields.B0y[L]) : by_vs
    b0z_vs = has_B0 ? _mf_patch_views(fields.B0z[L]) : bz_vs

    for patch in ps.patch_list
        patch.n_active == 0 && continue
        gid = patch.gid
        wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
        _gpu_imex_lv_kernel!(patch.backend, wg)(
            k_imp_map[gid], f_src_map[gid], f_src_map[gid],
            ex_vs[gid], ey_vs[gid], ez_vs[gid], bx_vs[gid], by_vs[gid], bz_vs[gid],
            b0x_vs[gid], b0y_vs[gid], b0z_vs[gid], has_B0,
            patch.block_coords, patch.neighbors, Dw, ξ, winv, vmin, dv, dv_inv,
            qm, zero(FT), patch.rx, patch.ry, patch.rz, v_off, 0;
            ndrange = (Pv, Pv, Pv, nn, patch.n_active),
        )
        _sync_backend(patch.backend)
    end
    return nothing
end

function _gpu_solve_imex_velocity_level!(
        f_stage_map::Dict, f_star_map::Dict, ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND}, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND},
        c_dt::FT, qm::FT, solver::Symbol, rtol::Float64, itmax::Int, n_sweeps::Int, sweep_tol::Float64,
    ) where {ND, FT, Pv}
    L = ps.lev + 1
    has_B0 = fields.has_B0
    nn = fields.n_nodes
    v_off = 2 * ND
    Dw = SMatrix{Pv, Pv, FT}(basis_v.D_weak)
    ξ = SVector{Pv, FT}(basis_v.ξ)
    winv = SVector{Pv, FT}(basis_v.w_inv)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    dv_inv = SVector{3, FT}(grid.dv_inv)

    ex_vs = _mf_patch_views(fields.Ex[L]); ey_vs = _mf_patch_views(fields.Ey[L]); ez_vs = _mf_patch_views(fields.Ez[L])
    bx_vs = _mf_patch_views(fields.Bx[L]); by_vs = _mf_patch_views(fields.By[L]); bz_vs = _mf_patch_views(fields.Bz[L])
    b0x_vs = has_B0 ? _mf_patch_views(fields.B0x[L]) : bx_vs
    b0y_vs = has_B0 ? _mf_patch_views(fields.B0y[L]) : by_vs
    b0z_vs = has_B0 ? _mf_patch_views(fields.B0z[L]) : bz_vs

    for patch in ps.patch_list
        n_act = patch.n_active
        n_act == 0 && continue
        gid = patch.gid
        f_st = f_stage_map[gid]
        f_sr = f_star_map[gid]
        n_dof = (length(f_st) ÷ size(f_st, 5)) * n_act
        x_buf = similar(f_st)
        y_buf = similar(f_st)
        tmp_buf = similar(f_st)

        exv = ex_vs[gid]; eyv = ey_vs[gid]; ezv = ez_vs[gid]
        bxv = bx_vs[gid]; byv = by_vs[gid]; bzv = bz_vs[gid]
        b0xv = b0x_vs[gid]; b0yv = b0y_vs[gid]; b0zv = b0z_vs[gid]

        op = _GpuImexLvOp(
            x_buf, y_buf, exv, eyv, ezv, bxv, byv, bzv, b0xv, b0yv, b0zv, has_B0,
            patch.block_coords, patch.neighbors, Dw, ξ, winv, vmin, dv, dv_inv,
            qm, c_dt, patch.rx, patch.ry, patch.rz, v_off, nn, n_act, n_dof, patch.backend,
        )
        M = _GpuImexAdiPrecond(
            tmp_buf, exv, eyv, ezv, bxv, byv, bzv, b0xv, b0yv, b0zv, has_B0,
            patch.block_coords, Dw, ξ, winv, vmin, dv, dv_inv, qm, c_dt,
            nn, n_act, n_dof, patch.backend,
        )
        rhs_dense = similar(f_st, n_dof)
        x0_vec = similar(f_st, n_dof)
        copyto!(rhs_dense, @view(f_sr[1:n_dof]))
        copyto!(x0_vec, rhs_dense)
        if solver === :gmres
            # Left-preconditioned GMRES on GPU vector space (zero scalar indexing!)
            gws = Krylov.GmresWorkspace(n_dof, n_dof, typeof(rhs_dense); memory = min(20, max(1, itmax)))
            Krylov.gmres!(gws, op, rhs_dense; M = M, atol = zero(FT), rtol = FT(rtol), itmax = itmax)
            copyto!(@view(f_st[1:n_dof]), Krylov.solution(gws))
        else
            # Fixed-point ADI preconditioned Richardson sweeps matching Gauss-Seidel mode
            res = similar(rhs_dense)
            dx_vec = similar(rhs_dense)
            tol_abs = FT(sweep_tol) * norm(rhs_dense)
            for _ in 1:n_sweeps
                LinearAlgebra.mul!(res, op, x0_vec)
                @. res = rhs_dense - res
                nrm = norm(res)
                nrm <= tol_abs && break
                LinearAlgebra.mul!(dx_vec, M, res)
                @. x0_vec += dx_vec
            end
            copyto!(@view(f_st[1:n_dof]), x0_vec)
        end
        _sync_backend(patch.backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 5. AMR Transfers, Coarse-Fine Mortars, Conservative Refluxing & Taggers (GPU)
# ------------------------------------------------------------------------------

@kernel function _gpu_average_down_dg_fields_kernel!(
        @Const(c_d), @Const(s_d), mx::GLLMortar{P}, ::Val{ND},
    ) where {P, ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = c_d.n_fabs
        if n_fabs > 0
            mnz = c_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = c_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    ic = Int(e.valid_lo[1]) + i0 - 1
                    jc = Int(e.valid_lo[2]) + j0 - 1
                    kc = Int(e.valid_lo[3]) + k_loc
                    c_arr = e.arr; s_arr = s_d.entries[fab].arr
                    RL = mx.R_left; RR = mx.R_right
                    nn = P^ND
                    if ND == 1
                        for a in 1:P
                            s = 0.0
                            for m in 1:P
                                s += RL[a, m] * Float64(s_arr[2ic, jc, kc, m]) +
                                    RR[a, m] * Float64(s_arr[2ic + 1, jc, kc, m])
                            end
                            c_arr[ic, jc, kc, a] = s
                        end
                    elseif ND == 2
                        tmpB = zero(MMatrix{P, P, Float64})
                        tmpT = zero(MMatrix{P, P, Float64})
                        for my in 1:P, ax in 1:P
                            sb = 0.0; st = 0.0
                            for mx_i in 1:P
                                idx = node_index_2d(mx_i, my, P)
                                rl = RL[ax, mx_i]; rr = RR[ax, mx_i]
                                sb += rl * Float64(s_arr[2ic, 2jc, kc, idx]) + rr * Float64(s_arr[2ic + 1, 2jc, kc, idx])
                                st += rl * Float64(s_arr[2ic, 2jc + 1, kc, idx]) + rr * Float64(s_arr[2ic + 1, 2jc + 1, kc, idx])
                            end
                            tmpB[ax, my] = sb; tmpT[ax, my] = st
                        end
                        for ay in 1:P, ax in 1:P
                            s = 0.0
                            for my in 1:P
                                s += RL[ay, my] * tmpB[ax, my] + RR[ay, my] * tmpT[ax, my]
                            end
                            c_arr[ic, jc, kc, node_index_2d(ax, ay, P)] = s
                        end
                    else
                        for c_idx in 1:nn
                            c_arr[ic, jc, kc, c_idx] = 0.0
                        end
                        for cz in 0:1, cy in 0:1, cx in 0:1
                            Rx = cx == 0 ? RL : RR
                            Ry = cy == 0 ? RL : RR
                            Rz = cz == 0 ? RL : RR
                            fi = 2ic + cx; fj = 2jc + cy; fk = 2kc + cz
                            for az in 1:P, ay in 1:P, ax in 1:P
                                s = 0.0
                                for mz in 1:P
                                    rz_m = Rz[az, mz]
                                    for my in 1:P
                                        ryz = Ry[ay, my] * rz_m
                                        for mx_i in 1:P
                                            s += Rx[ax, mx_i] * ryz * Float64(s_arr[fi, fj, fk, node_index_3d(mx_i, my, mz, P)])
                                        end
                                    end
                                end
                                c_arr[ic, jc, kc, node_index_3d(ax, ay, az, P)] += s
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_average_down_dg_fields!(
        mf_coarse::AMReX.JlMultiFabAllocated, mf_fine::AMReX.JlMultiFabAllocated,
        basis::GLLBasis{P, Float64}, grid::DGGrid{ND}, lev_coarse::Int,
    ) where {ND, P}
    nn = P^ND
    lev_fine = lev_coarse + 1
    mf_stage = AMReX.coarsened_multifab(grid.amr, lev_fine, nn, 0)
    c_d = _mf_desc(mf_stage); f_d = _mf_desc(mf_fine)
    backend = _gpu_backend_from_grid(grid)
    mx_mortar = gll_mortar(basis)
    GC.@preserve mf_stage begin
        if c_d.n_fabs > 0
            mx, my, mz = _mf_max_fab_dims(mf_stage)
            _with_gpu_stream(grid; sync_on_exit = false) do
                _gpu_average_down_dg_fields_kernel!(backend, _choose_wg(mx, my, mz))(
                    c_d, f_d, mx_mortar, Val(ND); ndrange = (mx, my, mz * c_d.n_fabs),
                )
            end
        end
        AMReX.sync_julia_stream!()
        AMReX.parallel_copy!(mf_coarse, mf_stage, AMReX.geometry(grid, lev_coarse); snghost = (0, 0, 0), dnghost = (0, 0, 0))
    end
    return nothing
end

@kernel function _gpu_prolongate_dg_fields_kernel!(
        @Const(f_d), @Const(s_d), mx::GLLMortar{P}, ::Val{ND},
    ) where {P, ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = f_d.n_fabs
        if n_fabs > 0
            mnz = f_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = f_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    ic = fld(i, 2); jc = ND >= 2 ? fld(j, 2) : j; kc = ND >= 3 ? fld(k, 2) : k
                    cx = mod(i, 2); cy = ND >= 2 ? mod(j, 2) : 0; cz = ND >= 3 ? mod(k, 2) : 0
                    f_arr = e.arr; c_arr = s_d.entries[fab].arr
                    Px = cx == 0 ? mx.P_left : mx.P_right
                    Py = cy == 0 ? mx.P_left : mx.P_right
                    Pz = cz == 0 ? mx.P_left : mx.P_right
                    if ND == 1
                        for a in 1:P
                            s = 0.0
                            for m in 1:P
                                s += Px[a, m] * Float64(c_arr[ic, jc, kc, m])
                            end
                            f_arr[i, j, k, a] = s
                        end
                    elseif ND == 2
                        tmp = zero(MMatrix{P, P, Float64})
                        for my in 1:P, ax in 1:P
                            s = 0.0
                            for mx_i in 1:P
                                s += Px[ax, mx_i] * Float64(c_arr[ic, jc, kc, node_index_2d(mx_i, my, P)])
                            end
                            tmp[ax, my] = s
                        end
                        for ay in 1:P, ax in 1:P
                            s = 0.0
                            for my in 1:P
                                s += Py[ay, my] * tmp[ax, my]
                            end
                            f_arr[i, j, k, node_index_2d(ax, ay, P)] = s
                        end
                    else
                        for az in 1:P, ay in 1:P, ax in 1:P
                            s = 0.0
                            for mz in 1:P
                                pz_m = Pz[az, mz]
                                for my in 1:P
                                    pyz = Py[ay, my] * pz_m
                                    for mx_i in 1:P
                                        s += Px[ax, mx_i] * pyz * Float64(c_arr[ic, jc, kc, node_index_3d(mx_i, my, mz, P)])
                                    end
                                end
                            end
                            f_arr[i, j, k, node_index_3d(ax, ay, az, P)] = s
                        end
                    end
                end
            end
        end
    end
end

function _gpu_prolongate_dg_fields!(
        mf_fine::AMReX.JlMultiFabAllocated, mf_coarse::AMReX.JlMultiFabAllocated,
        basis::GLLBasis{P, Float64}, grid::DGGrid{ND}, lev_fine::Int,
    ) where {ND, P}
    nn = P^ND
    mf_stage = AMReX.coarsened_multifab(grid.amr, lev_fine, nn, 0)
    backend = _gpu_backend_from_grid(grid)
    f_d = _mf_desc(mf_fine)
    mx_mortar = gll_mortar(basis)
    GC.@preserve mf_stage begin
        AMReX.parallel_copy!(mf_stage, mf_coarse, AMReX.geometry(grid, lev_fine - 1); snghost = (0, 0, 0), dnghost = (0, 0, 0))
        if f_d.n_fabs > 0
            mx, my, mz = _mf_max_fab_dims(mf_fine)
            _with_gpu_stream(grid; sync_on_exit = false) do
                _gpu_prolongate_dg_fields_kernel!(backend, _choose_wg(mx, my, mz))(
                    f_d, _mf_desc(mf_stage), mx_mortar, Val(ND); ndrange = (mx, my, mz * f_d.n_fabs),
                )
            end
        end
        AMReX.sync_julia_stream!()
    end
    return nothing
end

# Cached coarse-fine ghost cell list for `fill_coarse_fine_mortar_fields!` on GPU
const _CF_FIELD_MORTAR_CELLS_CACHE = Dict{Tuple{UInt, Int, Int}, Any}()

@kernel function _gpu_cf_mortar_fields_kernel!(
        @Const(f_d), @Const(s_d), @Const(cells_meta), mx::GLLMortar{P}, n_cells::Int, ::Val{ND},
    ) where {P, ND}
    idx = @index(Global, Linear)
    @inbounds if idx <= n_cells
        fab = Int(cells_meta[1, idx])
        i = Int(cells_meta[2, idx]); j = Int(cells_meta[3, idx]); k = Int(cells_meta[4, idx])
        ic = Int(cells_meta[5, idx]); jc = Int(cells_meta[6, idx]); kc = Int(cells_meta[7, idx])
        cx = Int(cells_meta[8, idx]); cy = Int(cells_meta[9, idx]); cz = Int(cells_meta[10, idx])
        f_arr = f_d.entries[fab].arr; c_arr = s_d.entries[fab].arr
        Px = cx == 0 ? mx.P_left : mx.P_right
        Py = cy == 0 ? mx.P_left : mx.P_right
        Pz = cz == 0 ? mx.P_left : mx.P_right
        if ND == 1
            for a in 1:P
                s = 0.0
                for m in 1:P
                    s += Px[a, m] * Float64(c_arr[ic, jc, kc, m])
                end
                f_arr[i, j, k, a] = s
            end
        elseif ND == 2
            tmp = zero(MMatrix{P, P, Float64})
            for my in 1:P, ax in 1:P
                s = 0.0
                for mx_i in 1:P
                    s += Px[ax, mx_i] * Float64(c_arr[ic, jc, kc, node_index_2d(mx_i, my, P)])
                end
                tmp[ax, my] = s
            end
            for ay in 1:P, ax in 1:P
                s = 0.0
                for my in 1:P
                    s += Py[ay, my] * tmp[ax, my]
                end
                f_arr[i, j, k, node_index_2d(ax, ay, P)] = s
            end
        else
            for az in 1:P, ay in 1:P, ax in 1:P
                s = 0.0
                for mz in 1:P
                    pz_m = Pz[az, mz]
                    for my in 1:P
                        pyz = Py[ay, my] * pz_m
                        for mx_i in 1:P
                            s += Px[ax, mx_i] * pyz * Float64(c_arr[ic, jc, kc, node_index_3d(mx_i, my, mz, P)])
                        end
                    end
                end
                f_arr[i, j, k, node_index_3d(ax, ay, az, P)] = s
            end
        end
    end
end

function _gpu_fill_coarse_fine_mortar_fields!(
        mf_fine::AMReX.JlMultiFabAllocated, mf_coarse::AMReX.JlMultiFabAllocated,
        basis::GLLBasis{P, Float64}, grid::DGGrid{ND}, lev_fine::Int,
    ) where {ND, P}
    nn = P^ND
    geom_f = AMReX.geometry(grid, lev_fine)
    geom_c = AMReX.geometry(grid, lev_fine - 1)
    fill_field_ghosts!(mf_coarse, geom_c, P, Val(ND); is_periodic = grid.is_periodic)
    fill_field_ghosts!(mf_fine, geom_f, P, Val(ND); is_periodic = grid.is_periodic)

    ng_c = (1, ND >= 2 ? 1 : 0, ND >= 3 ? 1 : 0)
    mf_stage = AMReX.coarsened_multifab(grid.amr, lev_fine, nn, ng_c)
    backend = _gpu_backend_from_grid(grid)
    mx_mortar = gll_mortar(basis)

    fba = AMReX.box_array(grid, lev_fine)
    dom_f = AMReX.domain(geom_f)
    drx, dry, drz = AMReX.bounds(dom_f)
    nx_f = length(drx); ny_f = length(dry); nz_f = length(drz)
    xlo_f = first(drx); ylo_f = first(dry); zlo_f = first(drz)
    xhi_f = last(drx);  yhi_f = last(dry);  zhi_f = last(drz)
    per1 = grid.is_periodic[1]
    per2 = ND >= 2 && grid.is_periodic[2]
    per3 = ND >= 3 && grid.is_periodic[3]

    f_d_host = _mf_desc(mf_fine)
    s_d_host = _mf_desc(mf_stage)
    cols = Vector{Int32}[]
    fab_idx = 0
    AMReX.each_fab(mf_fine) do mfi, vbx, _
        fab_idx += 1
        rx, ry, rz = AMReX.bounds(vbx)
        da = AMReX.device_array4(mf_fine, mfi)
        sa = AMReX.device_array4(mf_stage, mfi)
        frx = Int(da.lo[1]):(Int(da.lo[1]) + size(da.data, 1) - 1)
        fry = Int(da.lo[2]):(Int(da.lo[2]) + size(da.data, 2) - 1)
        frz = Int(da.lo[3]):(Int(da.lo[3]) + size(da.data, 3) - 1)
        crx = Int(sa.lo[1]):(Int(sa.lo[1]) + size(sa.data, 1) - 1)
        cry = Int(sa.lo[2]):(Int(sa.lo[2]) + size(sa.data, 2) - 1)
        crz = Int(sa.lo[3]):(Int(sa.lo[3]) + size(sa.data, 3) - 1)
        for k in frz, j in fry, i in frx
            (i in rx && j in ry && k in rz) && continue
            (!per1 && (i < xlo_f || i > xhi_f)) && continue
            (ND >= 2 && !per2 && (j < ylo_f || j > yhi_f)) && continue
            (ND >= 3 && !per3 && (k < zlo_f || k > zhi_f)) && continue
            iw = per1 ? mod(i - xlo_f, nx_f) + xlo_f : i
            jw = per2 ? mod(j - ylo_f, ny_f) + ylo_f : j
            kw = per3 ? mod(k - zlo_f, nz_f) + zlo_f : k
            AMReX.contains_cell(fba, Int32(iw), Int32(jw), Int32(kw)) && continue
            ic = fld(i, 2); jc = ND >= 2 ? fld(j, 2) : j; kc = ND >= 3 ? fld(k, 2) : k
            (ic in crx && jc in cry && kc in crz) || continue
            push!(cols, Int32[fab_idx, i, j, k, ic, jc, kc, mod(i, 2), ND >= 2 ? mod(j, 2) : 0, ND >= 3 ? mod(k, 2) : 0])
        end
    end

    GC.@preserve mf_stage begin
        AMReX.parallel_copy!(mf_stage, mf_coarse, geom_c; snghost = ng_c, dnghost = ng_c)
        if !isempty(cols)
            meta_h = Matrix{Int32}(undef, 10, length(cols))
            @inbounds for (n, col) in enumerate(cols), r in 1:10
                meta_h[r, n] = col[r]
            end
            meta_d = Adapt.adapt(backend, meta_h)
            n_cells = length(cols)
            _with_gpu_stream(grid; sync_on_exit = false) do
                _gpu_cf_mortar_fields_kernel!(backend, _choose_wg_1d(n_cells))(
                    f_d_host, s_d_host, meta_d, mx_mortar, n_cells, Val(ND); ndrange = n_cells,
                )
            end
        end
        AMReX.sync_julia_stream!()
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Vlasov AMR GPU Kernels: Restrict (Average Down), Prolongate, Overlap Copy
# ------------------------------------------------------------------------------

@kernel function _gpu_vlasov_restrict_pairs_kernel!(
        dst_f, @Const(src_f), @Const(pairs), mx::GLLMortar{P}, ::Val{ND}, n_pairs::Int,
    ) where {P, ND}
    FT = eltype(dst_f)
    β, γ, δ, idx = @index(Global, NTuple)
    @inbounds if idx <= n_pairs
        bc = Int(pairs[1, idx])
        RL = mx.R_left; RR = mx.R_right
        if ND == 1
            bf0 = Int(pairs[2, idx]); bf1 = Int(pairs[3, idx])
            for ax in 1:P
                s = zero(FT)
                for m in 1:P
                    f0v = bf0 > 0 ? src_f[β, γ, δ, m, bf0] : zero(FT)
                    f1v = bf1 > 0 ? src_f[β, γ, δ, m, bf1] : zero(FT)
                    s += FT(RL[ax, m]) * f0v + FT(RR[ax, m]) * f1v
                end
                dst_f[β, γ, δ, ax, bc] = s
            end
        elseif ND == 2
            bf00 = Int(pairs[2, idx]); bf10 = Int(pairs[3, idx])
            bf01 = Int(pairs[4, idx]); bf11 = Int(pairs[5, idx])
            tmpB = zero(MMatrix{P, P, FT})
            tmpT = zero(MMatrix{P, P, FT})
            for my in 1:P, ax in 1:P
                sb = zero(FT); st = zero(FT)
                for mx_i in 1:P
                    sp_m = node_index_2d(mx_i, my, P)
                    rl = FT(RL[ax, mx_i]); rr = FT(RR[ax, mx_i])
                    if bf00 > 0
                        sb += rl * src_f[β, γ, δ, sp_m, bf00]
                    end
                    if bf10 > 0
                        sb += rr * src_f[β, γ, δ, sp_m, bf10]
                    end
                    if bf01 > 0
                        st += rl * src_f[β, γ, δ, sp_m, bf01]
                    end
                    if bf11 > 0
                        st += rr * src_f[β, γ, δ, sp_m, bf11]
                    end
                end
                tmpB[ax, my] = sb; tmpT[ax, my] = st
            end
            for ay in 1:P, ax in 1:P
                s = zero(FT)
                for my in 1:P
                    s += FT(RL[ay, my]) * tmpB[ax, my] + FT(RR[ay, my]) * tmpT[ax, my]
                end
                dst_f[β, γ, δ, node_index_2d(ax, ay, P), bc] = s
            end
        else
            nn = P * P * P
            for sp in 1:nn
                dst_f[β, γ, δ, sp, bc] = zero(FT)
            end
            for ch in 1:8
                bf = Int(pairs[1 + ch, idx])
                if bf > 0
                    cx = (ch - 1) & 1; cy = ((ch - 1) >> 1) & 1; cz = (ch - 1) >> 2
                    Rx = cx == 0 ? RL : RR
                    Ry = cy == 0 ? RL : RR
                    Rz = cz == 0 ? RL : RR
                    for az in 1:P, ay in 1:P, ax in 1:P
                        s = zero(FT)
                        for mz in 1:P
                            rz_m = FT(Rz[az, mz])
                            for my in 1:P
                                ryz = FT(Ry[ay, my]) * rz_m
                                for mx_i in 1:P
                                    s += FT(Rx[ax, mx_i]) * ryz * src_f[β, γ, δ, node_index_3d(mx_i, my, mz, P), bf]
                                end
                            end
                        end
                        dst_f[β, γ, δ, node_index_3d(ax, ay, az, P), bc] += s
                    end
                end
            end
        end
    end
end

@kernel function _gpu_vlasov_prolong_pairs_kernel!(
        dst_f, dst_f0, @Const(src_f), @Const(pairs), mx::GLLMortar{P}, ::Val{ND}, n_pairs::Int,
    ) where {P, ND}
    FT = eltype(dst_f)
    β, γ, δ, idx = @index(Global, NTuple)
    @inbounds if idx <= n_pairs
        bf = Int(pairs[1, idx]); bc = Int(pairs[2, idx])
        cx = Int(pairs[3, idx]); cy = Int(pairs[4, idx]); cz = Int(pairs[5, idx])
        Px = cx == 0 ? mx.P_left : mx.P_right
        Py = cy == 0 ? mx.P_left : mx.P_right
        Pz = cz == 0 ? mx.P_left : mx.P_right
        if ND == 1
            for ax in 1:P
                s = zero(FT)
                for m in 1:P
                    s += FT(Px[ax, m]) * src_f[β, γ, δ, m, bc]
                end
                dst_f[β, γ, δ, ax, bf] = s
                dst_f0[β, γ, δ, ax, bf] = s
            end
        elseif ND == 2
            tmp = zero(MMatrix{P, P, FT})
            for my in 1:P, ax in 1:P
                s = zero(FT)
                for mx_i in 1:P
                    s += FT(Px[ax, mx_i]) * src_f[β, γ, δ, node_index_2d(mx_i, my, P), bc]
                end
                tmp[ax, my] = s
            end
            for ay in 1:P, ax in 1:P
                s = zero(FT)
                for my in 1:P
                    s += FT(Py[ay, my]) * tmp[ax, my]
                end
                sp = node_index_2d(ax, ay, P)
                dst_f[β, γ, δ, sp, bf] = s
                dst_f0[β, γ, δ, sp, bf] = s
            end
        else
            for az in 1:P, ay in 1:P, ax in 1:P
                s = zero(FT)
                for mz in 1:P
                    pz_m = FT(Pz[az, mz])
                    for my in 1:P
                        pyz = FT(Py[ay, my]) * pz_m
                        for mx_i in 1:P
                            s += FT(Px[ax, mx_i]) * pyz * src_f[β, γ, δ, node_index_3d(mx_i, my, mz, P), bc]
                        end
                    end
                end
                sp = node_index_3d(ax, ay, az, P)
                dst_f[β, γ, δ, sp, bf] = s
                dst_f0[β, γ, δ, sp, bf] = s
            end
        end
    end
end

@kernel function _gpu_vlasov_copy_pairs_kernel!(
        dst_f, dst_f0, @Const(src_f), @Const(pairs), nn::Int, n_pairs::Int, copy_f0::Bool,
    )
    β, γ, δ, idx = @index(Global, NTuple)
    @inbounds if idx <= n_pairs
        bn = Int(pairs[1, idx]); bo = Int(pairs[2, idx])
        for sp in 1:nn
            v = src_f[β, γ, δ, sp, bo]
            dst_f[β, γ, δ, sp, bn] = v
            if copy_f0
                dst_f0[β, γ, δ, sp, bn] = v
            end
        end
    end
end

function _host_sparse_coord_map(patch::PhasePatch)
    patch.sparse || return nothing
    d = Dict{NTuple{4, Int32}, Int}()
    n_act = patch.n_active
    n_act == 0 && return d
    coords_h = Array(@view(patch.block_coords[:, 1:n_act]))
    sizehint!(d, n_act)
    @inbounds for b in 1:n_act
        iv = Int32(coords_h[4, b] + patch.Nv[1] * ((coords_h[5, b] - 1) + patch.Nv[2] * (coords_h[6, b] - 1)))
        d[(coords_h[1, b], coords_h[2, b], coords_h[3, b], iv)] = b
    end
    return d
end

function _host_lookup_block(patch::PhasePatch, cmap, i::Int, j::Int, k::Int, iv::Int)::Int
    cmap === nothing && return _dense_block_idx(patch, i, j, k, iv)
    return get(cmap, (Int32(i), Int32(j), Int32(k), Int32(iv)), 0)
end

function _host_alloc_sparse_blocks!(
        patch::PhasePatch{ND, FT}, fmap, new_coords_list::Vector{NTuple{4, Int}}, periodic_v::Bool,
    )::Vector{Int} where {ND, FT}
    n_new = length(new_coords_list)
    ids = Vector{Int}(undef, n_new)
    if fmap === nothing
        @inbounds for (n, (i, j, k, iv)) in enumerate(new_coords_list)
            ids[n] = _dense_block_idx(patch, i, j, k, iv)
        end
        return ids
    end
    to_add = Tuple{Int, Int, Int, Int}[]
    @inbounds for (n, key) in enumerate(new_coords_list)
        k4 = (Int32(key[1]), Int32(key[2]), Int32(key[3]), Int32(key[4]))
        b = get(fmap, k4, 0)
        if b > 0
            ids[n] = b
        else
            push!(to_add, key)
            fmap[k4] = -(length(to_add))
            ids[n] = -(length(to_add))
        end
    end
    if !isempty(to_add)
        n_old = patch.n_active
        n_add = length(to_add)
        ensure_patch_capacity!(patch, n_old + n_add)
        nvx, nvy = patch.Nv[1], patch.Nv[2]
        Pv = size(patch.f, 1)
        nn = size(patch.f, 4)
        new_coords_h = Matrix{Int32}(undef, 6, n_add)
        @inbounds for (m, (i, j, k, iv)) in enumerate(to_add)
            rem0 = iv - 1
            ivx = rem0 % nvx + 1; rem1 = rem0 ÷ nvx
            ivy = rem1 % nvy + 1; ivz = rem1 ÷ nvy + 1
            new_coords_h[1, m] = Int32(i); new_coords_h[2, m] = Int32(j); new_coords_h[3, m] = Int32(k)
            new_coords_h[4, m] = Int32(ivx); new_coords_h[5, m] = Int32(ivy); new_coords_h[6, m] = Int32(ivz)
            k4 = (Int32(i), Int32(j), Int32(k), Int32(iv))
            fmap[k4] = n_old + m
        end
        copyto!(@view(patch.block_coords[:, (n_old + 1):(n_old + n_add)]), Adapt.adapt(patch.backend, new_coords_h))
        _gpu_zero_block_range_kernel!(patch.backend)(patch.f, patch.f0, n_old, Pv; ndrange = (Pv * Pv * Pv * nn, n_add))
        _sync_backend(patch.backend)
        patch.n_active = n_old + n_add
        _build_patch_neighbors!(patch, periodic_v)
        @inbounds for n in 1:n_new
            ids[n] < 0 && (ids[n] = n_old + (-ids[n]))
        end
    end
    return ids
end

function _gpu_average_down_dg_vlasov!(
        ps_coarse::PhaseSpaceLevel{ND, FT}, ps_fine::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT}, grid::DGGrid{ND},
    ) where {ND, FT, P}
    Pv = grid.Pv
    nn = P^ND
    nv_tot = prod(grid.Nv)
    myproc = Int(AMReX.parallel_myproc())
    ba_c = AMReX.box_array(grid, ps_coarse.lev); dm_c = AMReX.dist_map(grid, ps_coarse.lev)
    ba_f = AMReX.box_array(grid, ps_fine.lev);   dm_f = AMReX.dist_map(grid, ps_fine.lev)
    rr = AMReX.ref_ratio_tuple(grid.amr, ps_coarse.lev)
    nc_boxes = Int(AMReX.size(ba_c)); nf_boxes = Int(AMReX.size(ba_f))

    cmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pc) for (g, pc) in ps_coarse.patches)
    fmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pf) for (g, pf) in ps_fine.patches)
    n_ch = 2^ND

    for cg in 0:(nc_boxes - 1)
        cr = Int(AMReX.get_rank(dm_c, Int64(cg)))
        cbx = AMReX.get_box(ba_c, Int64(cg))
        for fg in 0:(nf_boxes - 1)
            fr = Int(AMReX.get_rank(dm_f, Int64(fg)))
            (cr != myproc && fr != myproc) && continue
            fbx = AMReX.get_box(ba_f, Int64(fg))
            cbx_f = AMReX.coarsen(fbx, rr)
            AMReX.intersects(cbx, cbx_f) || continue
            ov = AMReX.intersect(cbx, cbx_f)
            orx, ory, orz = AMReX.bounds(ov)
            n_ov = length(orx) * length(ory) * length(orz)
            n_ov == 0 && continue
            if cr == myproc && fr == myproc
                pc = ps_coarse.patches[cg]; pf = ps_fine.patches[fg]
                cmap = cmaps[cg]; fmap = fmaps[fg]
                pair_cols = Vector{Int32}[]
                @inbounds for iv in 1:nv_tot, kc in orz, jc in ory, ic in orx
                    bc = _host_lookup_block(pc, cmap, ic, jc, kc, iv)
                    bc == 0 && continue
                    col = zeros(Int32, 1 + n_ch)
                    col[1] = Int32(bc)
                    ch = 0
                    for cz in 0:(ND >= 3 ? 1 : 0), cy in 0:(ND >= 2 ? 1 : 0), cx in 0:1
                        ch += 1
                        fi = 2ic + cx; fj = ND >= 2 ? (2jc + cy) : jc; fk = ND >= 3 ? (2kc + cz) : kc
                        col[1 + ch] = Int32(_host_lookup_block(pf, fmap, fi, fj, fk, iv))
                    end
                    push!(pair_cols, col)
                end
                isempty(pair_cols) && continue
                pairs_h = Matrix{Int32}(undef, 1 + n_ch, length(pair_cols))
                @inbounds for (p, col) in enumerate(pair_cols), r in 1:(1 + n_ch)
                    pairs_h[r, p] = col[r]
                end
                pairs_d = Adapt.adapt(pc.backend, pairs_h)
                n_pairs = length(pair_cols)
                wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1)
                _gpu_vlasov_restrict_pairs_kernel!(pc.backend, wg)(
                    pc.f, pf.f, pairs_d, gll_mortar(basis_x), Val(ND), n_pairs;
                    ndrange = (Pv, Pv, Pv, n_pairs),
                )
                _sync_backend(pc.backend)
            end
        end
    end
    return nothing
end

function _gpu_prolongate_vlasov_from_coarse!(
        ps_fine::PhaseSpaceLevel{ND, FT}, ps_coarse::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT}, grid::DGGrid{ND},
    ) where {ND, FT, P}
    Pv = grid.Pv
    nv_tot = prod(grid.Nv)
    myproc = Int(AMReX.parallel_myproc())
    ba_c = AMReX.box_array(grid, ps_coarse.lev); dm_c = AMReX.dist_map(grid, ps_coarse.lev)
    ba_f = AMReX.box_array(grid, ps_fine.lev);   dm_f = AMReX.dist_map(grid, ps_fine.lev)
    rr = AMReX.ref_ratio_tuple(grid.amr, ps_coarse.lev)
    nc_boxes = Int(AMReX.size(ba_c)); nf_boxes = Int(AMReX.size(ba_f))

    fmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pf) for (g, pf) in ps_fine.patches)
    cmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pc) for (g, pc) in ps_coarse.patches)

    for fg in 0:(nf_boxes - 1)
        fr = Int(AMReX.get_rank(dm_f, Int64(fg)))
        fbx = AMReX.get_box(ba_f, Int64(fg))
        cbx_f = AMReX.coarsen(fbx, rr)
        for cg in 0:(nc_boxes - 1)
            cr = Int(AMReX.get_rank(dm_c, Int64(cg)))
            (fr != myproc && cr != myproc) && continue
            cbx = AMReX.get_box(ba_c, Int64(cg))
            AMReX.intersects(cbx_f, cbx) || continue
            ov = AMReX.intersect(cbx_f, cbx)
            orx, ory, orz = AMReX.bounds(ov)
            n_ov = length(orx) * length(ory) * length(orz)
            n_ov == 0 && continue
            if fr == myproc && cr == myproc
                pf = ps_fine.patches[fg]; pc = ps_coarse.patches[cg]
                fmap = fmaps[fg]; cmap = cmaps[cg]
                req_coords = NTuple{4, Int}[]
                src_b = Int[]; ch_x = Int[]; ch_y = Int[]; ch_z = Int[]
                @inbounds for iv in 1:nv_tot, kc in orz, jc in ory, ic in orx
                    bc = _host_lookup_block(pc, cmap, ic, jc, kc, iv)
                    bc == 0 && continue
                    for cz in 0:(ND >= 3 ? 1 : 0), cy in 0:(ND >= 2 ? 1 : 0), cx in 0:1
                        fi = 2ic + cx; fj = ND >= 2 ? (2jc + cy) : jc; fk = ND >= 3 ? (2kc + cz) : kc
                        push!(req_coords, (fi, fj, fk, iv))
                        push!(src_b, bc); push!(ch_x, cx); push!(ch_y, cy); push!(ch_z, cz)
                    end
                end
                isempty(req_coords) && continue
                dst_ids = _host_alloc_sparse_blocks!(pf, fmap, req_coords, grid.periodic_v)
                n_pairs = length(dst_ids)
                pairs_h = Matrix{Int32}(undef, 5, n_pairs)
                @inbounds for p in 1:n_pairs
                    pairs_h[1, p] = Int32(dst_ids[p])
                    pairs_h[2, p] = Int32(src_b[p])
                    pairs_h[3, p] = Int32(ch_x[p]); pairs_h[4, p] = Int32(ch_y[p]); pairs_h[5, p] = Int32(ch_z[p])
                end
                pairs_d = Adapt.adapt(pf.backend, pairs_h)
                wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1)
                _gpu_vlasov_prolong_pairs_kernel!(pf.backend, wg)(
                    pf.f, pf.f0, pc.f, pairs_d, gll_mortar(basis_x), Val(ND), n_pairs;
                    ndrange = (Pv, Pv, Pv, n_pairs),
                )
                _sync_backend(pf.backend)
            end
        end
    end
    return nothing
end

function _gpu_copy_vlasov_overlap!(
        ps_new::PhaseSpaceLevel{ND, FT}, ps_old::PhaseSpaceLevel{ND, FT},
        ba_new::AMReX.JlBoxArray, dm_new::AMReX.JlDistributionMapping,
        ba_old::AMReX.JlBoxArray, dm_old::AMReX.JlDistributionMapping, grid::DGGrid{ND},
    ) where {ND, FT}
    Pv = grid.Pv
    nn = grid.P^ND
    nv_tot = prod(grid.Nv)
    myproc = Int(AMReX.parallel_myproc())
    n_old = Int(AMReX.size(ba_old)); n_new = Int(AMReX.size(ba_new))

    omaps = Dict{Int, Any}(g => _host_sparse_coord_map(po) for (g, po) in ps_old.patches)
    nmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pn) for (g, pn) in ps_new.patches)

    for og in 0:(n_old - 1)
        orank = Int(AMReX.get_rank(dm_old, Int64(og)))
        obx = AMReX.get_box(ba_old, Int64(og))
        for ng in 0:(n_new - 1)
            nrank = Int(AMReX.get_rank(dm_new, Int64(ng)))
            (orank != myproc && nrank != myproc) && continue
            nbx = AMReX.get_box(ba_new, Int64(ng))
            AMReX.intersects(obx, nbx) || continue
            ov = AMReX.intersect(obx, nbx)
            orx, ory, orz = AMReX.bounds(ov)
            n_ov = length(orx) * length(ory) * length(orz)
            n_ov == 0 && continue
            if orank == myproc && nrank == myproc
                po = ps_old.patches[og]; pn = ps_new.patches[ng]
                omap = omaps[og]; nmap = nmaps[ng]
                req_coords = NTuple{4, Int}[]
                src_b = Int[]
                @inbounds for iv in 1:nv_tot, k in orz, j in ory, i in orx
                    bo = _host_lookup_block(po, omap, i, j, k, iv)
                    bo == 0 && continue
                    push!(req_coords, (i, j, k, iv))
                    push!(src_b, bo)
                end
                isempty(req_coords) && continue
                dst_ids = _host_alloc_sparse_blocks!(pn, nmap, req_coords, grid.periodic_v)
                n_pairs = length(dst_ids)
                pairs_h = Matrix{Int32}(undef, 2, n_pairs)
                @inbounds for p in 1:n_pairs
                    pairs_h[1, p] = Int32(dst_ids[p]); pairs_h[2, p] = Int32(src_b[p])
                end
                pairs_d = Adapt.adapt(pn.backend, pairs_h)
                wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1)
                _gpu_vlasov_copy_pairs_kernel!(pn.backend, wg)(
                    pn.f, pn.f0, po.f, pairs_d, nn, n_pairs, true;
                    ndrange = (Pv, Pv, Pv, n_pairs),
                )
                _sync_backend(pn.backend)
            end
        end
    end
    return nothing
end

# Vlasov Coarse-Fine Mortar Trace Prolongation & Refluxing on GPU
@kernel function _gpu_extract_coarse_face_kernel!(
        tmp_face, @Const(pc_f), @Const(c_blocks_slot), face_c_node::Int,
        P::Int, nf::Int, nv_tot::Int, n_slots::Int, ::Val{ND}, ::Val{AX},
    ) where {ND, AX}
    β, γ, δ, iv, slot = @index(Global, NTuple)
    @inbounds if iv <= nv_tot && slot <= n_slots
        bc = Int(c_blocks_slot[iv, slot])
        if bc > 0
            for s in 1:nf
                sp = _vol_node_from_face(Val(ND), Val(AX), face_c_node, s, P)
                tmp_face[β, γ, δ, s, slot, iv] = pc_f[β, γ, δ, sp, bc]
            end
        end
    end
end

@kernel function _gpu_prolong_face_trace_kernel!(
        bc_buf, @Const(src_face), @Const(fine_cells_meta), mx::GLLMortar{P},
        nv_tot::Int, n_fc::Int, ::Val{ND},
    ) where {P, ND}
    FT = eltype(bc_buf)
    β, γ, δ, iv, idx = @index(Global, NTuple)
    @inbounds if iv <= nv_tot && idx <= n_fc
        fc = Int(fine_cells_meta[1, idx])
        c1 = Int(fine_cells_meta[2, idx])
        c2 = Int(fine_cells_meta[3, idx])
        slot = Int(fine_cells_meta[4, idx])
        if ND == 1
            bc_buf[β, γ, δ, 1, fc, iv] = src_face[β, γ, δ, 1, slot, iv]
        elseif ND == 2
            Pmat = c1 == 0 ? mx.P_left : mx.P_right
            for a in 1:P
                s = zero(FT)
                for m in 1:P
                    s += FT(Pmat[a, m]) * src_face[β, γ, δ, m, slot, iv]
                end
                bc_buf[β, γ, δ, a, fc, iv] = s
            end
        else
            P1 = c1 == 0 ? mx.P_left : mx.P_right
            P2 = c2 == 0 ? mx.P_left : mx.P_right
            tmp = zero(MMatrix{P, P, FT})
            for m2 in 1:P, a1 in 1:P
                s = zero(FT)
                for m1 in 1:P
                    s += FT(P1[a1, m1]) * src_face[β, γ, δ, m1 + P * (m2 - 1), slot, iv]
                end
                tmp[a1, m2] = s
            end
            for a2 in 1:P, a1 in 1:P
                s = zero(FT)
                for m2 in 1:P
                    s += FT(P2[a2, m2]) * tmp[a1, m2]
                end
                bc_buf[β, γ, δ, a1 + P * (a2 - 1), fc, iv] = s
            end
        end
    end
end

function _gpu_fill_coarse_fine_mortar_vlasov!(
        ps_fine::PhaseSpaceLevel{ND, FT}, ps_coarse::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT}, grid::DGGrid{ND}; plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P}
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, ps_fine.lev) : plan
    Pv = grid.Pv
    nf = ND == 1 ? 1 : P^(ND - 1)
    nv_tot = prod(grid.Nv)
    cmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pc) for (g, pc) in ps_coarse.patches)

    for ent in mortar_plan.c2f_local
        pc = ps_coarse.patches[ent.cg]; pf = ps_fine.patches[ent.fg]
        cmap = cmaps[ent.cg]
        backend = pc.backend
        vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
        face_c_node = ent.side == 1 ? P : 1
        n_slots = length(ent.unique_c)
        c_blocks_h = zeros(Int32, nv_tot, n_slots)
        @inbounds for (slot, (ic, jc, kc)) in enumerate(ent.unique_c), iv in 1:nv_tot
            c_blocks_h[iv, slot] = Int32(_host_lookup_block(pc, cmap, ic, jc, kc, iv))
        end
        tmp_face = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, nf, n_slots, nv_tot)
        wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)
        _gpu_extract_coarse_face_kernel!(backend, wg)(
            tmp_face, pc.f, Adapt.adapt(backend, c_blocks_h), face_c_node,
            P, nf, nv_tot, n_slots, Val(ND), vax;
            ndrange = (Pv, Pv, Pv, nv_tot, n_slots),
        )
        fc_meta_h = Matrix{Int32}(undef, 4, length(ent.fine_cells))
        @inbounds for (idx, (fc, c1, c2, slot)) in enumerate(ent.fine_cells)
            fc_meta_h[1, idx] = Int32(fc); fc_meta_h[2, idx] = Int32(c1)
            fc_meta_h[3, idx] = Int32(c2); fc_meta_h[4, idx] = Int32(slot)
        end
        bc_buf = pf.f_bc[ent.bc_idx]
        _gpu_prolong_face_trace_kernel!(backend, wg)(
            bc_buf, tmp_face, Adapt.adapt(backend, fc_meta_h), gll_mortar(basis_x),
            nv_tot, length(ent.fine_cells), Val(ND);
            ndrange = (Pv, Pv, Pv, nv_tot, length(ent.fine_cells)),
        )
        _sync_backend(backend)
    end
    return nothing
end

@kernel function _gpu_f2c_pack_child_flux_kernel!(
        mbuf, @Const(fsrc_f), @Const(bc_f), @Const(child_b_meta),
        mx::GLLMortar{P}, ξv::SVector{Pv, FT},
        vmin::SVector{3, FT}, dv::SVector{3, FT}, Nv::NTuple{3, Int},
        fine_face_a::Int, side::Int, nf::Int, nv_tot::Int, n_ch::Int,
        wt_scale::FT, ::Val{ND}, ::Val{AX},
    ) where {P, Pv, FT, ND, AX}
    β, γ, δ, iv, sub_slot = @index(Global, NTuple)
    @inbounds if iv <= nv_tot && sub_slot <= size(mbuf, 5)
        nvx, nvy = Nv[1], Nv[2]
        rem0 = iv - 1
        ivx = rem0 % nvx + 1; rem1 = rem0 ÷ nvx
        ivy = rem1 % nvy + 1; ivz = rem1 ÷ nvy + 1
        v_ax = _vel_coord_axis(Val(AX), β, γ, δ, ivx, ivy, ivz, vmin, dv, ξv)
        RL = mx.R_left; RR = mx.R_right

        for cidx in 1:n_ch
            if Int(child_b_meta[4, cidx]) == sub_slot
                bf = Int(child_b_meta[iv + 4, cidx])
                if bf > 0
                    fc = Int(child_b_meta[1, cidx])
                    ch_id = Int(child_b_meta[2, cidx])
                    if ND == 1
                        sp_f = _vol_node_from_face(Val(1), Val(AX), fine_face_a, 1, P)
                        f_in = fsrc_f[β, γ, δ, sp_f, bf]
                        f_ex = bc_f[β, γ, δ, 1, fc, iv]
                        flx = side == 1 ? _upwind_scalar(v_ax, f_ex, f_in) : _upwind_scalar(v_ax, f_in, f_ex)
                        mbuf[β, γ, δ, 1, sub_slot, iv] += wt_scale * flx
                    elseif ND == 2
                        Rmat = ch_id == 1 ? RL : RR
                        for m in 1:P
                            sp_f = _vol_node_from_face(Val(2), Val(AX), fine_face_a, m, P)
                            f_in = fsrc_f[β, γ, δ, sp_f, bf]
                            f_ex = bc_f[β, γ, δ, m, fc, iv]
                            flx = side == 1 ? _upwind_scalar(v_ax, f_ex, f_in) : _upwind_scalar(v_ax, f_in, f_ex)
                            for a in 1:P
                                mbuf[β, γ, δ, a, sub_slot, iv] += wt_scale * FT(Rmat[a, m]) * flx
                            end
                        end
                    else
                        c1 = (ch_id - 1) & 1; c2 = (ch_id - 1) >> 1
                        R1 = c1 == 0 ? RL : RR; R2 = c2 == 0 ? RL : RR
                        f_loc = zero(MVector{P * P, FT})
                        for s in 1:nf
                            sp_f = _vol_node_from_face(Val(3), Val(AX), fine_face_a, s, P)
                            f_in = fsrc_f[β, γ, δ, sp_f, bf]
                            f_ex = bc_f[β, γ, δ, s, fc, iv]
                            f_loc[s] = wt_scale * (side == 1 ? _upwind_scalar(v_ax, f_ex, f_in) : _upwind_scalar(v_ax, f_in, f_ex))
                        end
                        tmp = zero(MMatrix{P, P, FT})
                        for m2 in 1:P, a1 in 1:P
                            sa = zero(FT)
                            for m1 in 1:P
                                sa += FT(R1[a1, m1]) * f_loc[m1 + P * (m2 - 1)]
                            end
                            tmp[a1, m2] = sa
                        end
                        for a2 in 1:P, a1 in 1:P
                            sa = zero(FT)
                            for m2 in 1:P
                                sa += FT(R2[a2, m2]) * tmp[a1, m2]
                            end
                            mbuf[β, γ, δ, a1 + P * (a2 - 1), sub_slot, iv] += sa
                        end
                    end
                end
            end
        end
    end
end

@kernel function _gpu_scatter_slot_flux_kernel!(
        dst, @Const(src), @Const(coarse_slots), nv_tot::Int, nf::Int, n_sub::Int,
    )
    β, γ, δ, iv, sub_slot = @index(Global, NTuple)
    @inbounds if iv <= nv_tot && sub_slot <= n_sub
        cslot = Int(coarse_slots[sub_slot])
        for s in 1:nf
            dst[β, γ, δ, s, cslot, iv] += src[β, γ, δ, s, sub_slot, iv]
        end
    end
end

@kernel function _gpu_apply_coarse_reflux_kernel!(
        dest_f, @Const(fsrc_c), @Const(bc_c), @Const(nbrs), @Const(mortar_flux),
        @Const(coarse_blocks), @Const(fc_c_vec), basis_v::GLLBasis{Pv, FT},
        vmin::SVector{3, FT}, dv::SVector{3, FT}, Nv::NTuple{3, Int},
        coarse_face_a::Int, nbr_face_a::Int, nbr_idx::Int, side::Int,
        P::Int, nf::Int, nv_tot::Int, n_slots::Int, scale::FT,
        ::Val{ND}, ::Val{AX},
    ) where {Pv, FT, ND, AX}
    β, γ, δ, iv, slot = @index(Global, NTuple)
    @inbounds if iv <= nv_tot && slot <= n_slots
        bc = Int(coarse_blocks[iv, slot])
        if bc > 0
            fc_c = Int(fc_c_vec[slot])
            n_c = Int(nbrs[nbr_idx, bc])
            nvx, nvy = Nv[1], Nv[2]
            rem0 = iv - 1
            ivx = rem0 % nvx + 1; rem1 = rem0 ÷ nvx
            ivy = rem1 % nvy + 1; ivz = rem1 ÷ nvy + 1
            v_ax = _vel_coord_axis(Val(AX), β, γ, δ, ivx, ivy, ivz, vmin, dv, basis_v.ξ)
            for s in 1:nf
                sp_own = _vol_node_from_face(Val(ND), Val(AX), coarse_face_a, s, P)
                sp_nbr = _vol_node_from_face(Val(ND), Val(AX), nbr_face_a, s, P)
                f_own = fsrc_c[β, γ, δ, sp_own, bc]
                f_nbr = n_c > 0 ? fsrc_c[β, γ, δ, sp_nbr, n_c] :
                    (n_c == -1 ? bc_c[β, γ, δ, s, fc_c, iv] : zero(FT))
                f_orig = side == 1 ? _upwind_scalar(v_ax, f_own, f_nbr) : _upwind_scalar(v_ax, f_nbr, f_own)
                f_mort = mortar_flux[β, γ, δ, s, slot, iv]
                dest_f[β, γ, δ, sp_own, bc] += scale * (f_mort - f_orig)
            end
        end
    end
end

function _pack_f2c_child_meta(pf::PhasePatch, fmap, ent::F2CRefluxEntry, nv_tot::Int)
    n_ch = length(ent.child_entries)
    m = zeros(Int32, 4 + nv_tot, n_ch)
    @inbounds for (idx, (fi, fj, fk, fc, ch_id, sub_slot)) in enumerate(ent.child_entries)
        m[1, idx] = Int32(fc); m[2, idx] = Int32(ch_id); m[4, idx] = Int32(sub_slot)
        for iv in 1:nv_tot
            m[4 + iv, idx] = Int32(_host_lookup_block(pf, fmap, fi, fj, fk, iv))
        end
    end
    return Adapt.adapt(pf.backend, m)
end

function _gpu_reflux_coarse_fine_vlasov!(
        ps_coarse::PhaseSpaceLevel{ND, FT}, ps_fine::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND},
        c_dt::Real; dest_field::Symbol = :rhs, src_field::Symbol = :f,
        plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P, Pv}
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, ps_fine.lev) : plan
    isempty(mortar_plan.coarse_faces) && isempty(mortar_plan.f2c_sends) && return nothing
    nf = ND == 1 ? 1 : P^(ND - 1)
    Nv = grid.Nv; nv_tot = prod(Nv)
    vmin = SVector{3, FT}(grid.vmin); dv = SVector{3, FT}(grid.dv)
    inv_dx_c = AMReX.inv_cell_sizes(AMReX.geometry(grid, ps_coarse.lev))
    cdt = FT(c_dt)

    fmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pf) for (g, pf) in ps_fine.patches)
    cmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pc) for (g, pc) in ps_coarse.patches)
    backend = _gpu_backend_from_grid(grid)
    unified_bufs = [
        KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, nf, length(cf.unique_c), nv_tot)
            for cf in mortar_plan.coarse_faces
    ]
    wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)

    for ent in mortar_plan.f2c_local
        pf = ps_fine.patches[ent.fg]
        fsrc_f = _patch_buf(pf, src_field)
        bc_f = pf.f_bc[ent.bc_idx]
        vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
        fine_face_a = ent.side == 1 ? 1 : P
        n_sub = length(ent.unique_c_sub)
        mbuf = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, nf, n_sub, nv_tot)
        cmeta = _pack_f2c_child_meta(pf, fmaps[ent.fg], ent, nv_tot)
        _gpu_f2c_pack_child_flux_kernel!(backend, wg)(
            mbuf, fsrc_f, bc_f, cmeta, gll_mortar(basis_x), basis_v.ξ, vmin, dv, Nv,
            fine_face_a, ent.side, nf, nv_tot, length(ent.child_entries), one(FT), Val(ND), vax;
            ndrange = (Pv, Pv, Pv, nv_tot, n_sub),
        )
        cslots_d = Adapt.adapt(backend, Int32.(ent.coarse_slots))
        _gpu_scatter_slot_flux_kernel!(backend, wg)(
            unified_bufs[ent.face_idx], mbuf, cslots_d, nv_tot, nf, n_sub;
            ndrange = (Pv, Pv, Pv, nv_tot, n_sub),
        )
    end

    for (face_idx, cf) in enumerate(mortar_plan.coarse_faces)
        pc = ps_coarse.patches[cf.cg]
        cmap = cmaps[cf.cg]
        vax = cf.ax == 1 ? Val(1) : (cf.ax == 2 ? Val(2) : Val(3))
        coarse_face_a = cf.side == 1 ? P : 1
        nbr_face_a = cf.side == 1 ? 1 : P
        nbr_idx = cf.side == 1 ? (2 * cf.ax - 1) : (2 * cf.ax)
        bc_c_idx = cf.side == 1 ? (2 * cf.ax) : (2 * cf.ax - 1)
        scale = (cf.side == 1 ? -one(FT) : one(FT)) * cdt * FT(2.0 * inv_dx_c[cf.ax]) * basis_x.w_inv[coarse_face_a]
        n_slots = length(cf.unique_c)
        c_blocks_h = zeros(Int32, nv_tot, n_slots)
        fc_c_h = Vector{Int32}(undef, n_slots)
        @inbounds for (slot, (ic, jc, kc)) in enumerate(cf.unique_c)
            fc_c_h[slot] = Int32(_face_cell_for_axis(vax, ic, jc, kc, pc.rx, pc.ry, pc.rz))
            for iv in 1:nv_tot
                c_blocks_h[iv, slot] = Int32(_host_lookup_block(pc, cmap, ic, jc, kc, iv))
            end
        end
        _gpu_apply_coarse_reflux_kernel!(backend, wg)(
            _patch_buf(pc, dest_field), _patch_buf(pc, src_field), pc.f_bc[bc_c_idx], pc.neighbors,
            unified_bufs[face_idx], Adapt.adapt(backend, c_blocks_h), Adapt.adapt(backend, fc_c_h),
            basis_v, vmin, dv, Nv, coarse_face_a, nbr_face_a, nbr_idx, cf.side,
            P, nf, nv_tot, n_slots, scale, Val(ND), vax;
            ndrange = (Pv, Pv, Pv, nv_tot, n_slots),
        )
    end
    _sync_backend(backend)
    return nothing
end

# GPU Subcycle Vlasov Time-Interp + Flux Register + Reflux
function _gpu_snapshot_vlasov_level(ps::PhaseSpaceLevel{ND, FT}) where {ND, FT}
    Arr5 = typeof(ps.patch_list[1].f)
    snap = Dict{Int, Arr5}()
    for p in ps.patch_list
        snap[p.gid] = copy(p.f)
    end
    return snap
end

function _gpu_fill_mortar_vlasov_time_interp!(
        ps_fine::PhaseSpaceLevel{ND, FT}, ps_coarse::PhaseSpaceLevel{ND, FT},
        old_crse_f::Dict, theta::Float64, basis_x::GLLBasis{P, FT}, grid::DGGrid{ND};
        plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P}
    Arr5 = typeof(ps_coarse.patch_list[1].f)
    saved = Dict{Int, Arr5}()
    w_old = FT(1.0 - theta); w_new = FT(theta)
    for pc in ps_coarse.patch_list
        saved[pc.gid] = copy(pc.f)
        _gpu_patch_lincomb2!(pc.f, old_crse_f[pc.gid], pc.f, w_old, w_new, pc.n_active, pc.backend)
    end
    _gpu_fill_coarse_fine_mortar_vlasov!(ps_fine, ps_coarse, basis_x, grid; plan = plan)
    for pc in ps_coarse.patch_list
        copyto!(pc.f, saved[pc.gid])
    end
    return nothing
end

@kernel function _gpu_subcycle_coarse_accum_kernel!(
        accum, @Const(fsrc_c), @Const(bc_c), @Const(nbrs), @Const(coarse_blocks), @Const(fc_c_vec),
        basis_v::GLLBasis{Pv, FT}, vmin::SVector{3, FT}, dv::SVector{3, FT}, Nv::NTuple{3, Int},
        coarse_face_a::Int, nbr_face_a::Int, nbr_idx::Int, side::Int,
        P::Int, nf::Int, nv_tot::Int, n_slots::Int, wt::FT, ::Val{ND}, ::Val{AX},
    ) where {Pv, FT, ND, AX}
    β, γ, δ, iv, slot = @index(Global, NTuple)
    @inbounds if iv <= nv_tot && slot <= n_slots
        bc = Int(coarse_blocks[iv, slot])
        if bc > 0
            fc_c = Int(fc_c_vec[slot])
            n_c = Int(nbrs[nbr_idx, bc])
            nvx, nvy = Nv[1], Nv[2]
            rem0 = iv - 1
            ivx = rem0 % nvx + 1; rem1 = rem0 ÷ nvx
            ivy = rem1 % nvy + 1; ivz = rem1 ÷ nvy + 1
            v_ax = _vel_coord_axis(Val(AX), β, γ, δ, ivx, ivy, ivz, vmin, dv, basis_v.ξ)
            for s in 1:nf
                sp_own = _vol_node_from_face(Val(ND), Val(AX), coarse_face_a, s, P)
                sp_nbr = _vol_node_from_face(Val(ND), Val(AX), nbr_face_a, s, P)
                f_own = fsrc_c[β, γ, δ, sp_own, bc]
                f_nbr = n_c > 0 ? fsrc_c[β, γ, δ, sp_nbr, n_c] :
                    (n_c == -1 ? bc_c[β, γ, δ, s, fc_c, iv] : zero(FT))
                f_orig = side == 1 ? _upwind_scalar(v_ax, f_own, f_nbr) : _upwind_scalar(v_ax, f_nbr, f_own)
                accum[β, γ, δ, s, slot, iv] -= wt * f_orig
            end
        end
    end
end

@kernel function _gpu_subcycle_reflux_apply_kernel!(
        pc_f, @Const(accum_diff), @Const(coarse_blocks), coarse_face_a::Int,
        P::Int, nf::Int, nv_tot::Int, n_slots::Int, scale::FT, ::Val{ND}, ::Val{AX},
    ) where {FT, ND, AX}
    β, γ, δ, iv, slot = @index(Global, NTuple)
    @inbounds if iv <= nv_tot && slot <= n_slots
        bc = Int(coarse_blocks[iv, slot])
        if bc > 0
            for s in 1:nf
                sp_own = _vol_node_from_face(Val(ND), Val(AX), coarse_face_a, s, P)
                pc_f[β, γ, δ, sp_own, bc] += scale * accum_diff[β, γ, δ, s, slot, iv]
            end
        end
    end
end

function _gpu_accumulate_subcycle_vlasov_flux!(
        reg, ps_coarse::PhaseSpaceLevel{ND, FT}, ps_fine::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND},
        weight::Real; is_fine::Bool, src_field::Symbol = :f, plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P, Pv}
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, ps_fine.lev) : plan
    wt = FT(weight); nf = ND == 1 ? 1 : P^(ND - 1)
    Nv = grid.Nv; nv_tot = prod(Nv)
    vmin = SVector{3, FT}(grid.vmin); dv = SVector{3, FT}(grid.dv)
    backend = _gpu_backend_from_grid(grid)
    wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)

    if !is_fine
        cmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pc) for (g, pc) in ps_coarse.patches)
        for cf in mortar_plan.coarse_faces
            cg, ax, side, unique_c = cf.cg, cf.ax, cf.side, cf.unique_c
            pc = ps_coarse.patches[cg]; cmap = cmaps[cg]
            fsrc_c = _patch_buf(pc, src_field)
            vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
            coarse_face_a = side == 1 ? P : 1; nbr_face_a = side == 1 ? 1 : P
            nbr_idx = side == 1 ? (2 * ax - 1) : (2 * ax); bc_c_idx = side == 1 ? (2 * ax) : (2 * ax - 1)
            key = (cg, ax, side)
            if !haskey(reg.entries, key)
                reg.entries[key] = (unique_c, KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, nf, length(unique_c), nv_tot))
            end
            _, accum = reg.entries[key]
            n_slots = length(unique_c)
            c_blocks_h = zeros(Int32, nv_tot, n_slots); fc_c_h = Vector{Int32}(undef, n_slots)
            @inbounds for (slot, (ic, jc, kc)) in enumerate(unique_c)
                fc_c_h[slot] = Int32(_face_cell_for_axis(vax, ic, jc, kc, pc.rx, pc.ry, pc.rz))
                for iv in 1:nv_tot
                    c_blocks_h[iv, slot] = Int32(_host_lookup_block(pc, cmap, ic, jc, kc, iv))
                end
            end
            _gpu_subcycle_coarse_accum_kernel!(backend, wg)(
                accum, fsrc_c, pc.f_bc[bc_c_idx], pc.neighbors,
                Adapt.adapt(backend, c_blocks_h), Adapt.adapt(backend, fc_c_h),
                basis_v, vmin, dv, Nv, coarse_face_a, nbr_face_a, nbr_idx, side,
                P, nf, nv_tot, n_slots, wt, Val(ND), vax;
                ndrange = (Pv, Pv, Pv, nv_tot, n_slots),
            )
        end
        _sync_backend(backend)
        return nothing
    end

    fmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pf) for (g, pf) in ps_fine.patches)
    for ent in mortar_plan.f2c_local
        pf = ps_fine.patches[ent.fg]
        fsrc_f = _patch_buf(pf, src_field); bc_f = pf.f_bc[ent.bc_idx]
        vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
        fine_face_a = ent.side == 1 ? 1 : P
        n_sub = length(ent.unique_c_sub)
        mbuf = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, nf, n_sub, nv_tot)
        cmeta = _pack_f2c_child_meta(pf, fmaps[ent.fg], ent, nv_tot)
        _gpu_f2c_pack_child_flux_kernel!(backend, wg)(
            mbuf, fsrc_f, bc_f, cmeta, gll_mortar(basis_x), basis_v.ξ, vmin, dv, Nv,
            fine_face_a, ent.side, nf, nv_tot, length(ent.child_entries), wt, Val(ND), vax;
            ndrange = (Pv, Pv, Pv, nv_tot, n_sub),
        )
        cf = mortar_plan.coarse_faces[ent.face_idx]
        key = (ent.cg, ent.ax, ent.side)
        if !haskey(reg.entries, key)
            reg.entries[key] = (cf.unique_c, KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, nf, length(cf.unique_c), nv_tot))
        end
        _, accum = reg.entries[key]
        _gpu_scatter_slot_flux_kernel!(backend, wg)(
            accum, mbuf, Adapt.adapt(backend, Int32.(ent.coarse_slots)), nv_tot, nf, n_sub;
            ndrange = (Pv, Pv, Pv, nv_tot, n_sub),
        )
    end
    _sync_backend(backend)
    return nothing
end

function _gpu_apply_subcycle_vlasov_reflux!(
        reg, ps_coarse::PhaseSpaceLevel{ND, FT}, basis_x::GLLBasis{P, FT}, grid::DGGrid{ND},
    ) where {ND, FT, P}
    Pv = grid.Pv; nf = ND == 1 ? 1 : P^(ND - 1); nv_tot = prod(grid.Nv)
    inv_dx_c = AMReX.inv_cell_sizes(AMReX.geometry(grid, ps_coarse.lev))
    cmaps = Dict{Int, Any}(g => _host_sparse_coord_map(pc) for (g, pc) in ps_coarse.patches)
    backend = _gpu_backend_from_grid(grid)
    wg = (_choose_wg_1d(Pv * Pv * Pv), 1, 1, 1, 1)

    for ((cg, ax, side), (unique_c, accum_diff)) in reg.entries
        pc = ps_coarse.patches[cg]; cmap = cmaps[cg]
        vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
        coarse_face_a = side == 1 ? P : 1
        scale = (side == 1 ? -one(FT) : one(FT)) * FT(2.0 * inv_dx_c[ax]) * basis_x.w_inv[coarse_face_a]
        n_slots = length(unique_c)
        c_blocks_h = zeros(Int32, nv_tot, n_slots)
        @inbounds for (slot, (ic, jc, kc)) in enumerate(unique_c), iv in 1:nv_tot
            c_blocks_h[iv, slot] = Int32(_host_lookup_block(pc, cmap, ic, jc, kc, iv))
        end
        _gpu_subcycle_reflux_apply_kernel!(backend, wg)(
            pc.f, accum_diff, Adapt.adapt(backend, c_blocks_h), coarse_face_a,
            P, nf, nv_tot, n_slots, scale, Val(ND), vax;
            ndrange = (Pv, Pv, Pv, nv_tot, n_slots),
        )
    end
    _sync_backend(backend)
    return nothing
end

# GPU Subcycle Electromagnetic Field Flux Accumulate & Reflux
@kernel function _gpu_gather_field_face_pair_kernel!(
        out_pairs, @Const(bx_a), @Const(by_a), @Const(bz_a), @Const(psi_a),
        @Const(ex_a), @Const(ey_a), @Const(ez_a),
        @Const(cells_ijk), di::Int, dj::Int, dk::Int,
        own_face_a::Int, nbr_face_a::Int, P::Int, nf::Int, n_items::Int,
        ::Val{ND}, ::Val{AX},
    ) where {ND, AX}
    s, idx = @index(Global, NTuple)
    @inbounds if s <= nf && idx <= n_items
        i = Int(cells_ijk[1, idx]); j = Int(cells_ijk[2, idx]); k = Int(cells_ijk[3, idx])
        ni = i + di; nj = j + dj; nk = k + dk
        sp_own = _vol_node_from_face(Val(ND), Val(AX), own_face_a, s, P)
        sp_nbr = _vol_node_from_face(Val(ND), Val(AX), nbr_face_a, s, P)
        out_pairs[1, s, idx] = bx_a[i, j, k, sp_own]
        out_pairs[2, s, idx] = by_a[i, j, k, sp_own]
        out_pairs[3, s, idx] = bz_a[i, j, k, sp_own]
        out_pairs[4, s, idx] = psi_a[i, j, k, sp_own]
        out_pairs[5, s, idx] = ex_a[i, j, k, sp_own]
        out_pairs[6, s, idx] = ey_a[i, j, k, sp_own]
        out_pairs[7, s, idx] = ez_a[i, j, k, sp_own]
        out_pairs[8, s, idx] = bx_a[ni, nj, nk, sp_nbr]
        out_pairs[9, s, idx] = by_a[ni, nj, nk, sp_nbr]
        out_pairs[10, s, idx] = bz_a[ni, nj, nk, sp_nbr]
        out_pairs[11, s, idx] = psi_a[ni, nj, nk, sp_nbr]
        out_pairs[12, s, idx] = ex_a[ni, nj, nk, sp_nbr]
        out_pairs[13, s, idx] = ey_a[ni, nj, nk, sp_nbr]
        out_pairs[14, s, idx] = ez_a[ni, nj, nk, sp_nbr]
    end
end

@kernel function _gpu_apply_field_reflux_kernel!(
        bx_a, by_a, bz_a, psi_a, @Const(accum), @Const(cells_ijk),
        coarse_face_a::Int, P::Int, nf::Int, n_slots::Int, scale::Float64,
        ::Val{ND}, ::Val{AX},
    ) where {ND, AX}
    s, slot = @index(Global, NTuple)
    @inbounds if s <= nf && slot <= n_slots
        ic = Int(cells_ijk[1, slot]); jc = Int(cells_ijk[2, slot]); kc = Int(cells_ijk[3, slot])
        sp_own = _vol_node_from_face(Val(ND), Val(AX), coarse_face_a, s, P)
        if ND >= 2
            bx_a[ic, jc, kc, sp_own] += scale * accum[1, s, slot]
            psi_a[ic, jc, kc, sp_own] += scale * accum[4, s, slot]
        end
        by_a[ic, jc, kc, sp_own] += scale * accum[2, s, slot]
        bz_a[ic, jc, kc, sp_own] += scale * accum[3, s, slot]
    end
end

function _gpu_accumulate_subcycle_field_flux!(
        reg, fields::DGHybridFields{ND}, basis_f64::GLLBasis{P, Float64},
        grid::DGGrid{ND}, fine_lev::Int, weight::Real;
        is_fine::Bool, plan::Union{Nothing, AMRMortarPlan} = nothing,
        ch::Float64 = grid.ch, upwind_fields::Bool = false, upwind_alpha::Real = 0.5,
    ) where {ND, P}
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, fine_lev) : plan
    wt = Float64(weight); nf = ND == 1 ? 1 : P^(ND - 1)
    ch2 = ch * ch; alpha = upwind_fields ? Float64(upwind_alpha) : 0.0
    f4 = MVector{4, Float64}(undef)
    backend = _gpu_backend_from_grid(grid)

    if !is_fine
        isempty(mortar_plan.coarse_faces) && return nothing
        Lc = fine_lev
        bx_v = _mf_patch_views(fields.Bx[Lc]); by_v = _mf_patch_views(fields.By[Lc])
        bz_v = _mf_patch_views(fields.Bz[Lc]); psi_v = _mf_patch_views(fields.psi[Lc])
        ex_v = _mf_patch_views(fields.Ex[Lc]); ey_v = _mf_patch_views(fields.Ey[Lc]); ez_v = _mf_patch_views(fields.Ez[Lc])
        for cf in mortar_plan.coarse_faces
            cg, ax, side, unique_c = cf.cg, cf.ax, cf.side, cf.unique_c
            vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
            coarse_face_a = side == 1 ? P : 1; nbr_face_a = side == 1 ? 1 : P
            di = ax == 1 ? (side == 1 ? 1 : -1) : 0
            dj = ax == 2 ? (side == 1 ? 1 : -1) : 0
            dk = ax == 3 ? (side == 1 ? 1 : -1) : 0
            n_slots = length(unique_c)
            cells_h = Matrix{Int32}(undef, 3, n_slots)
            @inbounds for (slot, (ic, jc, kc)) in enumerate(unique_c)
                cells_h[1, slot] = Int32(ic); cells_h[2, slot] = Int32(jc); cells_h[3, slot] = Int32(kc)
            end
            pairs_d = KernelAbstractions.zeros(backend, Float64, 14, nf, n_slots)
            wg = _choose_wg(nf, n_slots, 1)
            _with_gpu_stream(grid; sync_on_exit = false) do
                _gpu_gather_field_face_pair_kernel!(backend, (wg[1], wg[2]))(
                    pairs_d, bx_v[cg], by_v[cg], bz_v[cg], psi_v[cg], ex_v[cg], ey_v[cg], ez_v[cg],
                    Adapt.adapt(backend, cells_h), di, dj, dk, coarse_face_a, nbr_face_a, P, nf, n_slots, Val(ND), vax;
                    ndrange = (nf, n_slots),
                )
            end
            AMReX.sync_julia_stream!()
            pairs_h = Array(pairs_d)
            accum = get!(reg.entries, (cg, ax, side)) do
                zeros(Float64, 4, nf, n_slots)
            end
            @inbounds for slot in 1:n_slots, s in 1:nf
                if side == 1
                    _eval_faraday_face_flux!(
                        f4,
                        pairs_h[1, s, slot], pairs_h[2, s, slot], pairs_h[3, s, slot], pairs_h[4, s, slot],
                        pairs_h[5, s, slot], pairs_h[6, s, slot], pairs_h[7, s, slot],
                        pairs_h[8, s, slot], pairs_h[9, s, slot], pairs_h[10, s, slot], pairs_h[11, s, slot],
                        pairs_h[12, s, slot], pairs_h[13, s, slot], pairs_h[14, s, slot],
                        vax, Val(ND), ch2, alpha
                    )
                else
                    _eval_faraday_face_flux!(
                        f4,
                        pairs_h[8, s, slot], pairs_h[9, s, slot], pairs_h[10, s, slot], pairs_h[11, s, slot],
                        pairs_h[12, s, slot], pairs_h[13, s, slot], pairs_h[14, s, slot],
                        pairs_h[1, s, slot], pairs_h[2, s, slot], pairs_h[3, s, slot], pairs_h[4, s, slot],
                        pairs_h[5, s, slot], pairs_h[6, s, slot], pairs_h[7, s, slot],
                        vax, Val(ND), ch2, alpha
                    )
                end
                for comp in 1:4
                    accum[comp, s, slot] -= wt * f4[comp]
                end
            end
        end
        return nothing
    end

    Lf = fine_lev + 1
    bx_v = _mf_patch_views(fields.Bx[Lf]); by_v = _mf_patch_views(fields.By[Lf])
    bz_v = _mf_patch_views(fields.Bz[Lf]); psi_v = _mf_patch_views(fields.psi[Lf])
    ex_v = _mf_patch_views(fields.Ex[Lf]); ey_v = _mf_patch_views(fields.Ey[Lf]); ez_v = _mf_patch_views(fields.Ez[Lf])
    f_ch_f = zeros(Float64, 4, nf)

    for ent in mortar_plan.f2c_local
        fg = ent.fg
        vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
        fine_face_a = ent.side == 1 ? 1 : P; adj_face_a = ent.side == 1 ? P : 1
        di = ent.ax == 1 ? (ent.side == 1 ? -1 : 1) : 0
        dj = ent.ax == 2 ? (ent.side == 1 ? -1 : 1) : 0
        dk = ent.ax == 3 ? (ent.side == 1 ? -1 : 1) : 0
        n_ch = length(ent.child_entries)
        cells_h = Matrix{Int32}(undef, 3, n_ch)
        @inbounds for (idx, (fi, fj, fk, _, _, _)) in enumerate(ent.child_entries)
            cells_h[1, idx] = Int32(fi); cells_h[2, idx] = Int32(fj); cells_h[3, idx] = Int32(fk)
        end
        pairs_d = KernelAbstractions.zeros(backend, Float64, 14, nf, n_ch)
        wg = _choose_wg(nf, n_ch, 1)
        _with_gpu_stream(grid; sync_on_exit = false) do
            _gpu_gather_field_face_pair_kernel!(backend, (wg[1], wg[2]))(
                pairs_d, bx_v[fg], by_v[fg], bz_v[fg], psi_v[fg], ex_v[fg], ey_v[fg], ez_v[fg],
                Adapt.adapt(backend, cells_h), di, dj, dk, fine_face_a, adj_face_a, P, nf, n_ch, Val(ND), vax;
                ndrange = (nf, n_ch),
            )
        end
        AMReX.sync_julia_stream!()
        pairs_h = Array(pairs_d)
        mbuf = zeros(Float64, 4, nf, length(ent.unique_c_sub))
        @inbounds for (idx, (_, _, _, _, ch_id, sub_slot)) in enumerate(ent.child_entries)
            for s in 1:nf
                if ent.side == 1
                    _eval_faraday_face_flux!(
                        f4,
                        pairs_h[8, s, idx], pairs_h[9, s, idx], pairs_h[10, s, idx], pairs_h[11, s, idx],
                        pairs_h[12, s, idx], pairs_h[13, s, idx], pairs_h[14, s, idx],
                        pairs_h[1, s, idx], pairs_h[2, s, idx], pairs_h[3, s, idx], pairs_h[4, s, idx],
                        pairs_h[5, s, idx], pairs_h[6, s, idx], pairs_h[7, s, idx],
                        vax, Val(ND), ch2, alpha
                    )
                else
                    _eval_faraday_face_flux!(
                        f4,
                        pairs_h[1, s, idx], pairs_h[2, s, idx], pairs_h[3, s, idx], pairs_h[4, s, idx],
                        pairs_h[5, s, idx], pairs_h[6, s, idx], pairs_h[7, s, idx],
                        pairs_h[8, s, idx], pairs_h[9, s, idx], pairs_h[10, s, idx], pairs_h[11, s, idx],
                        pairs_h[12, s, idx], pairs_h[13, s, idx], pairs_h[14, s, idx],
                        vax, Val(ND), ch2, alpha
                    )
                end
                for comp in 1:4
                    f_ch_f[comp, s] = f4[comp]
                end
            end
            _field_flux_add_child!(mbuf, sub_slot, ch_id, f_ch_f, basis_f64, Val(ND))
        end
        mbuf .*= wt
        cf = mortar_plan.coarse_faces[ent.face_idx]
        accum = get!(reg.entries, (ent.cg, ent.ax, ent.side)) do
            zeros(Float64, 4, nf, length(cf.unique_c))
        end
        @inbounds for (sub_slot, cslot) in enumerate(ent.coarse_slots), s in 1:nf, comp in 1:4
            accum[comp, s, cslot] += mbuf[comp, s, sub_slot]
        end
    end
    return nothing
end

function _gpu_reflux_coarse_fine_fields!(
        reg, fields::DGHybridFields{ND}, basis_f64::GLLBasis{P, Float64},
        grid::DGGrid{ND}, fine_lev::Int; plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, P}
    isempty(reg.entries) && return nothing
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, fine_lev) : plan
    coarse_lev = mortar_plan.coarse_lev; Lc = coarse_lev + 1
    nf = ND == 1 ? 1 : P^(ND - 1)
    inv_dx_c = AMReX.inv_cell_sizes(AMReX.geometry(grid, coarse_lev))
    backend = _gpu_backend_from_grid(grid)
    bx_v = _mf_patch_views(fields.Bx[Lc]); by_v = _mf_patch_views(fields.By[Lc])
    bz_v = _mf_patch_views(fields.Bz[Lc]); psi_v = _mf_patch_views(fields.psi[Lc])

    _with_gpu_stream(grid; sync_on_exit = false) do
        for cf in mortar_plan.coarse_faces
            haskey(reg.entries, (cf.cg, cf.ax, cf.side)) || continue
            accum = reg.entries[(cf.cg, cf.ax, cf.side)]
            vax = cf.ax == 1 ? Val(1) : (cf.ax == 2 ? Val(2) : Val(3))
            coarse_face_a = cf.side == 1 ? P : 1
            scale = (cf.side == 1 ? -1.0 : 1.0) * (2.0 * inv_dx_c[cf.ax]) * basis_f64.w_inv[coarse_face_a]
            n_slots = length(cf.unique_c)
            cells_h = Matrix{Int32}(undef, 3, n_slots)
            @inbounds for (slot, (ic, jc, kc)) in enumerate(cf.unique_c)
                cells_h[1, slot] = Int32(ic); cells_h[2, slot] = Int32(jc); cells_h[3, slot] = Int32(kc)
            end
            cg = cf.cg; wg = _choose_wg(nf, n_slots, 1)
            _gpu_apply_field_reflux_kernel!(backend, (wg[1], wg[2]))(
                bx_v[cg], by_v[cg], bz_v[cg], psi_v[cg],
                Adapt.adapt(backend, accum), Adapt.adapt(backend, cells_h),
                coarse_face_a, P, nf, n_slots, scale, Val(ND), vax;
                ndrange = (nf, n_slots),
            )
        end
    end
    return nothing
end

# GPU level max(|B1 + B0|) reduction & AMR tagging metrics
@kernel function _gpu_level_max_btot_kernel!(
        fab_max, @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d), nn::Int, n_fabs::Int,
    )
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    fab = Int(@index(Group, Linear))
    sm = @localmem Float64 (64,)
    @inbounds if fab <= n_fabs
        e = bx_d.entries[fab]
        nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
        ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
        bx_a = e.arr; by_a = by_d.entries[fab].arr; bz_a = bz_d.entries[fab].arr
        b0x_a = b0x_d.entries[fab].arr; b0y_a = b0y_d.entries[fab].arr; b0z_a = b0z_d.entries[fab].arr
        tot = nx * ny * nz
        bmax = 0.0
        for off in 0:wg:(tot - 1)
            lidx = off + tid - 1
            if lidx < tot
                i = ilo + lidx % nx; rem = lidx ÷ nx
                j = jlo + rem % ny; k = klo + rem ÷ ny
                for c in 1:nn
                    bt = sqrt(
                        (bx_a[i, j, k, c] + b0x_a[i, j, k, c])^2 +
                            (by_a[i, j, k, c] + b0y_a[i, j, k, c])^2 +
                            (bz_a[i, j, k, c] + b0z_a[i, j, k, c])^2
                    )
                    bt > bmax && (bmax = bt)
                end
            end
        end
        sm[tid] = bmax
        @synchronize
        s = wg ÷ 2
        while s > 0
            if tid <= s
                sm[tid] = max(sm[tid], sm[tid + s])
            end
            @synchronize
            s ÷= 2
        end
        if tid == 1
            fab_max[fab] = sm[1]
        end
    end
end

function _gpu_level_max_B_tot(sim, lev::Int)::Float64
    L = lev + 1
    bx_mf = sim.fields.Bx[L]
    d = _mf_desc(bx_mf)
    d.n_fabs == 0 && return 0.0
    backend = _gpu_backend_from_grid(sim.grid)
    fab_max_d = KernelAbstractions.zeros(backend, Float64, d.n_fabs)
    _gpu_level_max_btot_kernel!(backend, _PHYS_WG)(
        fab_max_d, d, _mf_desc(sim.fields.By[L]), _mf_desc(sim.fields.Bz[L]),
        _mf_desc(sim.fields.B0x[L]), _mf_desc(sim.fields.B0y[L]), _mf_desc(sim.fields.B0z[L]),
        sim.fields.n_nodes, d.n_fabs; ndrange = _PHYS_WG * d.n_fabs,
    )
    _sync_backend(backend)
    return maximum(Array(fab_max_d))
end

@kernel function _gpu_cell_norm_3vec_kernel!(
        cell_max, @Const(offsets), @Const(ux_d), @Const(uy_d), @Const(uz_d), nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ux_d.n_fabs
        if n_fabs > 0
            mnz = ux_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ux_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ux_a = e.arr; uy_a = uy_d.entries[fab].arr; uz_a = uz_d.entries[fab].arr
                    m = 0.0
                    for c in 1:nn
                        v = sqrt(ux_a[i, j, k, c]^2 + uy_a[i, j, k, c]^2 + uz_a[i, j, k, c]^2)
                        v > m && (m = v)
                    end
                    cell_max[offsets[fab] + (i0 - 1) + nx * ((j0 - 1) + ny * k_loc) + 1] = m
                end
            end
        end
    end
end

@kernel function _gpu_cell_gradn_kernel!(
        cell_max, @Const(offsets), @Const(n_d), @Const(gx_d), @Const(gy_d), @Const(gz_d),
        nf::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = n_d.n_fabs
        if n_fabs > 0
            mnz = n_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = n_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    na = e.arr; gxa = gx_d.entries[fab].arr; gya = gy_d.entries[fab].arr; gza = gz_d.entries[fab].arr
                    m = 0.0
                    for c in 1:nn
                        v = sqrt(gxa[i, j, k, c]^2 + gya[i, j, k, c]^2 + gza[i, j, k, c]^2) / max(Float64(na[i, j, k, c]), nf)
                        v > m && (m = v)
                    end
                    cell_max[offsets[fab] + (i0 - 1) + nx * ((j0 - 1) + ny * k_loc) + 1] = m
                end
            end
        end
    end
end

@kernel function _gpu_cell_modal_sensor_kernel!(
        cell_eta, @Const(offsets), @Const(mf_d),
        w::SVector{P, Float64}, phi_hi::SVector{P, Float64}, inv_norm_hi::Float64, ::Val{ND},
    ) where {P, ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = mf_d.n_fabs
        if n_fabs > 0
            mnz = mf_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = mf_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    arr = e.arr
                    e_tot = 0.0; e_hi = 0.0
                    if ND == 1
                        c_hi = 0.0
                        for ax in 1:P
                            u = Float64(arr[i, j, k, ax]); e_tot += w[ax] * u * u; c_hi += w[ax] * u * phi_hi[ax]
                        end
                        e_hi = (c_hi * c_hi) * inv_norm_hi
                    elseif ND == 2
                        for ay in 1:P
                            cx = 0.0
                            for ax in 1:P
                                u = Float64(arr[i, j, k, node_index_2d(ax, ay, P)])
                                e_tot += w[ax] * w[ay] * u * u; cx += w[ax] * u * phi_hi[ax]
                            end
                            e_hi += w[ay] * (cx * cx) * inv_norm_hi
                        end
                        for ax in 1:P
                            cy = 0.0
                            for ay in 1:P
                                u = Float64(arr[i, j, k, node_index_2d(ax, ay, P)])
                                cy += w[ay] * u * phi_hi[ay]
                            end
                            e_hi += w[ax] * (cy * cy) * inv_norm_hi
                        end
                        e_hi *= 0.5
                    else
                        for az in 1:P, ay in 1:P
                            cx = 0.0
                            for ax in 1:P
                                u = Float64(arr[i, j, k, node_index_3d(ax, ay, az, P)])
                                e_tot += w[ax] * w[ay] * w[az] * u * u; cx += w[ax] * u * phi_hi[ax]
                            end
                            e_hi += w[ay] * w[az] * (cx * cx) * inv_norm_hi
                        end
                        for az in 1:P, ax in 1:P
                            cy = 0.0
                            for ay in 1:P
                                u = Float64(arr[i, j, k, node_index_3d(ax, ay, az, P)])
                                cy += w[ay] * u * phi_hi[ay]
                            end
                            e_hi += w[ax] * w[az] * (cy * cy) * inv_norm_hi
                        end
                        for ay in 1:P, ax in 1:P
                            cz = 0.0
                            for az in 1:P
                                u = Float64(arr[i, j, k, node_index_3d(ax, ay, az, P)])
                                cz += w[az] * u * phi_hi[az]
                            end
                            e_hi += w[ax] * w[ay] * (cz * cz) * inv_norm_hi
                        end
                        e_hi /= 3.0
                    end
                    cell_eta[offsets[fab] + (i0 - 1) + nx * ((j0 - 1) + ny * k_loc) + 1] = e_hi / (e_tot + 1.0e-30)
                end
            end
        end
    end
end

@kernel function _gpu_scores_to_imf_mask_kernel!(
        @Const(mask_d), @Const(offsets), @Const(scores_d), thresh::Float64,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = mask_d.n_fabs
        if n_fabs > 0
            mnz = mask_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = mask_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    idx = offsets[fab] + (i0 - 1) + nx * ((j0 - 1) + ny * k_loc) + 1
                    e.arr[i, j, k, 1] = (scores_d[idx] >= thresh && thresh > 0.0) ? Int32(1) : Int32(0)
                end
            end
        end
    end
end

function _apply_cell_scores_to_tags!(
        sim, lev::Int, tags, scores_d, dev_offs, scores_h::Vector{Float64}, thresh::Float64, backend,
    )
    if AMReX.is_host_accessible(tags)
        offset = 0
        AMReX.each_fab(tags) do _, vbx, tarr
            rx, ry, rz = AMReX.bounds(vbx)
            nx = length(rx); ny = length(ry)
            @inbounds for k in rz, j in ry, i in rx
                idx = offset + (i - first(rx)) + nx * ((j - first(ry)) + ny * (k - first(rz))) + 1
                if scores_h[idx] >= thresh && thresh > 0.0
                    tarr[i, j, k, 1] = Int8(AMReX.TagSet)
                end
            end
            offset += nx * ny * length(rz)
        end
    else
        n_mf = sim.fields.n[lev + 1]
        mask = AMReX.iMultiFab(AMReX.box_array(n_mf), AMReX.dmap(n_mf), 1, 0)
        GC.@preserve mask begin
            m_d = _mf_desc(mask)
            if m_d.n_fabs > 0
                mx, my, mz = _mf_max_fab_dims(mask)
                _with_gpu_stream(sim.grid; sync_on_exit = true) do
                    _gpu_scores_to_imf_mask_kernel!(backend, _choose_wg(mx, my, mz))(
                        m_d, dev_offs, scores_d, thresh;
                        ndrange = (mx, my, mz * m_d.n_fabs),
                    )
                end
            end
            AMReX.set_tag_mask!(sim.grid.amr, Int32(lev), mask)
        end
    end
    return nothing
end

function _gpu_tag_by_current!(sim, lev::Int, tags; threshold::Real, relative::Bool = false)
    grid = sim.grid; L = lev + 1; nn = sim.fields.n_nodes
    compute_current_density!(sim.fields, sim.basis_f64, grid, lev)
    Jx, Jy, Jz = sim.fields.Jx[L], sim.fields.Jy[L], sim.fields.Jz[L]
    d = _mf_desc(Jx)
    d.n_fabs == 0 && return nothing
    backend = _gpu_backend_from_grid(grid)
    dev_offs, tot = _gpu_mf_flat_offsets(Jx, backend)
    scores_d = KernelAbstractions.zeros(backend, Float64, tot)
    mx, my, mz = _mf_max_fab_dims(Jx)
    _with_gpu_stream(grid; sync_on_exit = false) do
        _gpu_cell_norm_3vec_kernel!(backend, _choose_wg(mx, my, mz))(
            scores_d, dev_offs, d, _mf_desc(Jy), _mf_desc(Jz), nn;
            ndrange = (mx, my, mz * d.n_fabs),
        )
    end
    thresh = Float64(threshold)
    need_host = relative || AMReX.is_host_accessible(tags)
    scores_h = if need_host
        AMReX.sync_julia_stream!()
        Array(scores_d)
    else
        Float64[]
    end
    if relative
        loc_max = isempty(scores_h) ? 0.0 : maximum(scores_h)
        thresh *= Float64(AMReX.parallel_reduce_max_real(loc_max))
    end
    _apply_cell_scores_to_tags!(sim, lev, tags, scores_d, dev_offs, scores_h, thresh, backend)
    return nothing
end

function _gpu_tag_by_density_gradient!(sim, lev::Int, tags; threshold::Real, relative::Bool = false)
    grid = sim.grid; ND = ndim_spatial(grid); L = lev + 1; nn = sim.fields.n_nodes
    geom = AMReX.geometry(grid, lev); per = grid.is_periodic
    n_mf = sim.fields.n[L]; d1, d2, d3 = sim.fields.d1[L], sim.fields.d2[L], sim.fields.d3[L]
    fill_field_ghosts!(n_mf, geom, grid.P, Val(ND); is_periodic = per)
    spatial_derivative_mf!(d1, n_mf, sim.basis_f64, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
    if ND >= 2
        spatial_derivative_mf!(d2, n_mf, sim.basis_f64, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
    else
        AMReX.set_val!(d2, 0.0)
    end
    if ND >= 3
        spatial_derivative_mf!(d3, n_mf, sim.basis_f64, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
    else
        AMReX.set_val!(d3, 0.0)
    end
    d = _mf_desc(n_mf); d.n_fabs == 0 && return nothing
    backend = _gpu_backend_from_grid(grid)
    dev_offs, tot = _gpu_mf_flat_offsets(n_mf, backend)
    scores_d = KernelAbstractions.zeros(backend, Float64, tot)
    mx, my, mz = _mf_max_fab_dims(n_mf)
    _with_gpu_stream(grid; sync_on_exit = false) do
        _gpu_cell_gradn_kernel!(backend, _choose_wg(mx, my, mz))(
            scores_d, dev_offs, d, _mf_desc(d1), _mf_desc(d2), _mf_desc(d3), Float64(sim.n_floor), nn;
            ndrange = (mx, my, mz * d.n_fabs),
        )
    end
    thresh = Float64(threshold)
    need_host = relative || AMReX.is_host_accessible(tags)
    scores_h = if need_host
        AMReX.sync_julia_stream!()
        Array(scores_d)
    else
        Float64[]
    end
    if relative
        loc_max = isempty(scores_h) ? 0.0 : maximum(scores_h)
        thresh *= Float64(AMReX.parallel_reduce_max_real(loc_max))
    end
    _apply_cell_scores_to_tags!(sim, lev, tags, scores_d, dev_offs, scores_h, thresh, backend)
    return nothing
end

function _gpu_tag_by_modal_sensor!(sim, lev::Int, tags; field::Symbol = :n, threshold::Real = 1.0e-2)
    grid = sim.grid; ND = ndim_spatial(grid); P = grid.P; L = lev + 1
    mf = getfield(sim.fields, field)[L]
    basis = sim.basis_f64; w = basis.w
    phi_hi_v = _highest_legendre_mode(basis.ξ)
    norm_hi = sum(w[a] * phi_hi_v[a]^2 for a in 1:P)
    inv_norm_hi = 1.0 / max(norm_hi, 1.0e-30)
    d = _mf_desc(mf); d.n_fabs == 0 && return nothing
    backend = _gpu_backend_from_grid(grid)
    dev_offs, tot = _gpu_mf_flat_offsets(mf, backend)
    scores_d = KernelAbstractions.zeros(backend, Float64, tot)
    mx, my, mz = _mf_max_fab_dims(mf)
    _with_gpu_stream(grid; sync_on_exit = false) do
        _gpu_cell_modal_sensor_kernel!(backend, _choose_wg(mx, my, mz))(
            scores_d, dev_offs, d, w, SVector{P, Float64}(phi_hi_v), inv_norm_hi, Val(ND);
            ndrange = (mx, my, mz * d.n_fabs),
        )
    end
    scores_h = if AMReX.is_host_accessible(tags)
        AMReX.sync_julia_stream!()
        Array(scores_d)
    else
        Float64[]
    end
    _apply_cell_scores_to_tags!(sim, lev, tags, scores_d, dev_offs, scores_h, Float64(threshold), backend)
    return nothing
end

# ------------------------------------------------------------------------------
# 6. Diagnostics & DG Plotfile Projection (GPU)
# ------------------------------------------------------------------------------

@kernel function _gpu_diag_phase_patch_kernel!(
        out_stats, @Const(f_arr), @Const(coords),
        w_sp::SVector{NN, Float64}, wv::SVector{Pv, Float64}, ξv::SVector{Pv, Float64},
        vmin::SVector{3, Float64}, dv::SVector{3, Float64},
        vol_x::Float64, vol_v::Float64, n_act::Int,
    ) where {NN, Pv}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    blk = Int(@index(Group, Linear))
    sm = @localmem Float64 (64, 7)

    @inbounds if blk <= n_act
        ivx = Int(coords[4, blk]); ivy = Int(coords[5, blk]); ivz = Int(coords[6, blk])
        Pv2 = Pv * Pv; Pv3 = Pv2 * Pv; tot = Pv3 * NN
        m = 0.0; px = 0.0; py = 0.0; pz = 0.0; ke = 0.0
        fmin = Inf; fmax = -Inf
        for off in 0:wg:(tot - 1)
            lidx = off + tid - 1
            if lidx < tot
                sp = lidx ÷ Pv3 + 1
                v_lin = lidx - (sp - 1) * Pv3
                δ = v_lin ÷ Pv2 + 1
                rem_xy = v_lin - (δ - 1) * Pv2
                γ = rem_xy ÷ Pv + 1
                β = rem_xy - (γ - 1) * Pv + 1
                vx = vmin[1] + dv[1] * (Float64(ivx - 1) + 0.5 * (ξv[β] + 1.0))
                vy = vmin[2] + dv[2] * (Float64(ivy - 1) + 0.5 * (ξv[γ] + 1.0))
                vz = vmin[3] + dv[3] * (Float64(ivz - 1) + 0.5 * (ξv[δ] + 1.0))
                fval = Float64(f_arr[β, γ, δ, sp, blk])
                wt = w_sp[sp] * vol_x * wv[β] * wv[γ] * wv[δ] * vol_v
                wf = wt * fval
                m += wf; px += wf * vx; py += wf * vy; pz += wf * vz
                ke += 0.5 * wf * (vx * vx + vy * vy + vz * vz)
                fval < fmin && (fmin = fval)
                fval > fmax && (fmax = fval)
            end
        end
        sm[tid, 1] = m; sm[tid, 2] = px; sm[tid, 3] = py; sm[tid, 4] = pz
        sm[tid, 5] = ke; sm[tid, 6] = fmin; sm[tid, 7] = fmax
        @synchronize
        s = wg ÷ 2
        while s > 0
            if tid <= s
                sm[tid, 1] += sm[tid + s, 1]; sm[tid, 2] += sm[tid + s, 2]
                sm[tid, 3] += sm[tid + s, 3]; sm[tid, 4] += sm[tid + s, 4]
                sm[tid, 5] += sm[tid + s, 5]
                sm[tid, 6] = min(sm[tid, 6], sm[tid + s, 6])
                sm[tid, 7] = max(sm[tid, 7], sm[tid + s, 7])
            end
            @synchronize
            s ÷= 2
        end
        if tid == 1
            for c in 1:7
                out_stats[c, blk] = sm[1, c]
            end
        end
    end
end

@kernel function _gpu_diag_fields_kernel!(
        fab_energy, @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(ex_d), @Const(ey_d), @Const(ez_d), w_sp::SVector{NN, Float64}, vol_x::Float64, n_fabs::Int,
    ) where {NN}
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    fab = Int(@index(Group, Linear))
    sm_me = @localmem Float64 (64,)
    sm_ee = @localmem Float64 (64,)
    @inbounds if fab <= n_fabs
        e = bx_d.entries[fab]
        nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
        ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
        bx_a = e.arr; by_a = by_d.entries[fab].arr; bz_a = bz_d.entries[fab].arr
        ex_a = ex_d.entries[fab].arr; ey_a = ey_d.entries[fab].arr; ez_a = ez_d.entries[fab].arr
        tot = nx * ny * nz
        me = 0.0; ee = 0.0
        for off in 0:wg:(tot - 1)
            lidx = off + tid - 1
            if lidx < tot
                i = ilo + lidx % nx; rem = lidx ÷ nx
                j = jlo + rem % ny; k = klo + rem ÷ ny
                for sp in 1:NN
                    wt = 0.5 * w_sp[sp] * vol_x
                    me += wt * (Float64(bx_a[i, j, k, sp])^2 + Float64(by_a[i, j, k, sp])^2 + Float64(bz_a[i, j, k, sp])^2)
                    ee += wt * (Float64(ex_a[i, j, k, sp])^2 + Float64(ey_a[i, j, k, sp])^2 + Float64(ez_a[i, j, k, sp])^2)
                end
            end
        end
        sm_me[tid] = me; sm_ee[tid] = ee
        @synchronize
        s = wg ÷ 2
        while s > 0
            if tid <= s
                sm_me[tid] += sm_me[tid + s]; sm_ee[tid] += sm_ee[tid + s]
            end
            @synchronize
            s ÷= 2
        end
        if tid == 1
            fab_energy[1, fab] = sm_me[1]; fab_energy[2, fab] = sm_ee[1]
        end
    end
end

function _gpu_compute_diagnostics_typed(
        sim, grid::DGGrid{ND}, basis_f64::GLLBasis{P, Float64}, basis_v::GLLBasis{Pv, FT}, lev::Int,
    )::SimulationDiagnostics where {ND, P, Pv, FT}
    L = lev + 1
    dx = AMReX.cell_sizes(grid, lev)
    vol_x = prod(d -> dx[d] * 0.5, 1:ND)
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    wx = basis_f64.w
    wv = SVector{Pv, Float64}(basis_v.w)
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    NN = P^ND
    w_sp = if ND == 1
        SVector{NN, Float64}(wx)
    elseif ND == 2
        SVector{NN, Float64}(ntuple(s -> wx[(s - 1) % P + 1] * wx[(s - 1) ÷ P + 1], Val(NN)))
    else
        SVector{NN, Float64}(
            ntuple(
                s -> begin
                    ax = (s - 1) % P + 1; rem = (s - 1) ÷ P; ay = rem % P + 1; az = rem ÷ P + 1
                    wx[ax] * wx[ay] * wx[az]
                end, Val(NN)
            )
        )
    end
    vmin = SVector{3, Float64}(grid.vmin); dv = SVector{3, Float64}(grid.dv)

    loc_mass = 0.0; loc_px = 0.0; loc_py = 0.0; loc_pz = 0.0; loc_ke = 0.0
    loc_fmin = Inf; loc_fmax = -Inf
    for patch in sim.phase[L].patch_list
        n_act = patch.n_active
        n_act == 0 && continue
        out_d = KernelAbstractions.zeros(patch.backend, Float64, 7, n_act)
        _gpu_diag_phase_patch_kernel!(patch.backend, _PHYS_WG)(
            out_d, patch.f, patch.block_coords, w_sp, wv, ξv, vmin, dv, vol_x, vol_v, n_act;
            ndrange = _PHYS_WG * n_act,
        )
        _sync_backend(patch.backend)
        out_h = Array(out_d)
        @inbounds for b in 1:n_act
            loc_mass += out_h[1, b]
            loc_px += out_h[2, b]; loc_py += out_h[3, b]; loc_pz += out_h[4, b]
            loc_ke += out_h[5, b]
            loc_fmin = min(loc_fmin, out_h[6, b])
            loc_fmax = max(loc_fmax, out_h[7, b])
        end
    end

    bx_d = _mf_desc(sim.fields.Bx[L])
    loc_me = 0.0; loc_ee = 0.0
    if bx_d.n_fabs > 0
        backend = _gpu_backend_from_grid(grid)
        en_d = KernelAbstractions.zeros(backend, Float64, 2, bx_d.n_fabs)
        _gpu_diag_fields_kernel!(backend, _PHYS_WG)(
            en_d, bx_d, _mf_desc(sim.fields.By[L]), _mf_desc(sim.fields.Bz[L]),
            _mf_desc(sim.fields.Ex[L]), _mf_desc(sim.fields.Ey[L]), _mf_desc(sim.fields.Ez[L]),
            w_sp, vol_x, bx_d.n_fabs; ndrange = _PHYS_WG * bx_d.n_fabs,
        )
        AMReX.sync_julia_stream!()
        en_h = Array(en_d)
        loc_me = sum(@view(en_h[1, :]))
        loc_ee = sum(@view(en_h[2, :]))
    end

    return SimulationDiagnostics(
        sim.t, sim.step,
        Float64(AMReX.parallel_reduce_sum_real(loc_mass)),
        (
            Float64(AMReX.parallel_reduce_sum_real(loc_px)),
            Float64(AMReX.parallel_reduce_sum_real(loc_py)),
            Float64(AMReX.parallel_reduce_sum_real(loc_pz)),
        ),
        Float64(AMReX.parallel_reduce_sum_real(loc_ke)),
        Float64(AMReX.parallel_reduce_sum_real(loc_me)),
        Float64(AMReX.parallel_reduce_sum_real(loc_ee)),
        Float64(AMReX.parallel_reduce_min_real(loc_fmin)),
        Float64(AMReX.parallel_reduce_max_real(loc_fmax)),
    )
end

@kernel function _gpu_dg_plotfile_avg_kernel!(
        @Const(dst_d), @Const(src_d), w_avg::SVector{NN, Float64}, comp::Int,
    ) where {NN}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = dst_d.n_fabs
        if n_fabs > 0
            mnz = dst_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = dst_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    src = src_d.entries[fab].arr
                    s = 0.0
                    for sp in 1:NN
                        s += w_avg[sp] * Float64(src[i, j, k, sp])
                    end
                    e.arr[i, j, k, comp] = s
                end
            end
        end
    end
end

function _gpu_write_dg_plotfile!(filename::AbstractString, sim; hdf5::Bool = false)
    grid = sim.grid; ND = ndim_spatial(grid); P = grid.P; nn = P^ND; nlev = n_levels(grid)
    wx = sim.basis_f64.w; inv_vol_ref = 1.0 / (2.0^ND)
    w_avg = if ND == 1
        SVector{nn, Float64}(ntuple(ax -> wx[ax] * inv_vol_ref, Val(nn)))
    elseif ND == 2
        SVector{nn, Float64}(ntuple(s -> wx[(s - 1) % P + 1] * wx[(s - 1) ÷ P + 1] * inv_vol_ref, Val(nn)))
    else
        SVector{nn, Float64}(
            ntuple(
                s -> begin
                    ax = (s - 1) % P + 1; rem = (s - 1) ÷ P; ay = rem % P + 1; az = rem ÷ P + 1
                    wx[ax] * wx[ay] * wx[az] * inv_vol_ref
                end, Val(nn)
            )
        )
    end
    varnames = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "n", "ux", "uy", "uz"]
    mfs = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    geoms = Vector{AMReX.JlGeometryAllocated}(undef, nlev)
    backend = _gpu_backend_from_grid(grid)
    for lev in 0:(nlev - 1)
        L = lev + 1
        geoms[L] = AMReX.geometry(grid, lev)
        mf = AMReX.MultiFab(AMReX.box_array(grid, lev), AMReX.dist_map(grid, lev), 10, 0)
        AMReX.set_val!(mf, 0.0)
        dst_d = _mf_desc(mf)
        if dst_d.n_fabs > 0
            mx, my, mz = _mf_max_fab_dims(mf)
            wg = _choose_wg(mx, my, mz)
            src_mfs = (
                sim.fields.Bx[L], sim.fields.By[L], sim.fields.Bz[L],
                sim.fields.Ex[L], sim.fields.Ey[L], sim.fields.Ez[L],
                sim.fields.n[L], sim.fields.ux[L], sim.fields.uy[L], sim.fields.uz[L],
            )
            _with_gpu_stream(grid; sync_on_exit = false) do
                for (comp, smf) in enumerate(src_mfs)
                    _gpu_dg_plotfile_avg_kernel!(backend, wg)(dst_d, _mf_desc(smf), w_avg, comp; ndrange = (mx, my, mz * dst_d.n_fabs))
                end
            end
            AMReX.sync_julia_stream!()
        end
        mfs[L] = mf
    end
    rrs = fill(2, max(0, nlev - 1))
    if hdf5
        LingXiaoIO.write_amrex_plotfile_hdf5(String(filename), mfs, geoms; varnames = varnames, time = sim.t, step = sim.step, ref_ratios = rrs)
    else
        LingXiaoIO.write_amrex_plotfile(String(filename), mfs, geoms; varnames = varnames, time = sim.t, step = sim.step, ref_ratios = rrs)
    end
    return String(filename)
end
