# ==============================================================================
# Portable GPU Vlasov DG Stage Kernels, Ghost Exchange, Moments, Limiters & Sparse Ops
# ==============================================================================

const _GPU_BLOCK_THREAD_LIMIT = 1024

@inline function _gpu_decode_cell_ijk(ic::Int, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int})
    nx = length(rx)
    ny = length(ry)
    rem0 = ic - 1
    di = rem0 % nx
    rem1 = rem0 ÷ nx
    dj = rem1 % ny
    dk = rem1 ÷ ny
    return (first(rx) + di, first(ry) + dj, first(rz) + dk)
end

# ------------------------------------------------------------------------------
# Legacy / Public 1D3V Benchmark Kernel (preserved from gpu_kernels.jl)
# ------------------------------------------------------------------------------

@kernel function _ka_vlasov_1d_kernel!(
        dest, @Const(f), @Const(f_base),
        c_base::FT, c_src::FT, c_dt::FT,
        @Const(Ex), @Const(Ey), @Const(Ez), @Const(Bx), @Const(By), @Const(Bz),
        @Const(coords), @Const(nbrs), @Const(bc_xm), @Const(bc_xp),
        basis_x::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        cx::FT, cvx::FT, cvy::FT, cvz::FT,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, qm::FT,
        ilo::Int, Nv::NTuple{3, Int},
    ) where {FT, P, Pv}
    β, γ, δ, ax, b = @index(Global, NTuple)
    @inbounds begin
        ci = Int(coords[1, b]) - ilo + 1
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = ivx + Nv[1] * ((ivy - 1) + Nv[2] * (ivz - 1))

        n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
        n_vxp = Int(nbrs[3, b]); n_vxm = Int(nbrs[4, b])
        n_vyp = Int(nbrs[5, b]); n_vym = Int(nbrs[6, b])
        n_vzp = Int(nbrs[7, b]); n_vzm = Int(nbrs[8, b])

        ξv = basis_v.ξ; Dwv = basis_v.D_weak; winvv = basis_v.w_inv
        Dwx = basis_x.D_weak; winvx = basis_x.w_inv
        half = FT(0.5)

        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξv[β] + one(FT)) * half)
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξv[γ] + one(FT)) * half)
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξv[δ] + one(FT)) * half)

        ex = FT(Ex[ci, ax]); ey = FT(Ey[ci, ax]); ez = FT(Ez[ci, ax])
        bx = FT(Bx[ci, ax]); by = FT(By[ci, ax]); bz = FT(Bz[ci, ax])

        ax_acc = qm * (ex + vy * bz - vz * by)
        ay_acc = qm * (ey + vz * bx - vx * bz)
        az_acc = qm * (ez + vx * by - vy * bx)

        own = f[β, γ, δ, ax, b]

        lvx = zero(FT); lvy = zero(FT); lvz = zero(FT)
        for m in 1:Pv
            lvx += Dwv[β, m] * f[m, γ, δ, ax, b]
            lvy += Dwv[γ, m] * f[β, m, δ, ax, b]
            lvz += Dwv[δ, m] * f[β, γ, m, ax, b]
        end
        lvx *= ax_acc; lvy *= ay_acc; lvz *= az_acc

        if β == Pv
            nbr = n_vxp == 0 ? zero(FT) : f[1, γ, δ, ax, n_vxp]
            lvx += (ax_acc > 0 ? ax_acc * own : ax_acc * nbr) * winvv[Pv]
        elseif β == 1
            nbr = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, ax, n_vxm]
            lvx -= (ax_acc > 0 ? ax_acc * nbr : ax_acc * own) * winvv[1]
        end
        if γ == Pv
            nbr = n_vyp == 0 ? zero(FT) : f[β, 1, δ, ax, n_vyp]
            lvy += (ay_acc > 0 ? ay_acc * own : ay_acc * nbr) * winvv[Pv]
        elseif γ == 1
            nbr = n_vym == 0 ? zero(FT) : f[β, Pv, δ, ax, n_vym]
            lvy -= (ay_acc > 0 ? ay_acc * nbr : ay_acc * own) * winvv[1]
        end
        if δ == Pv
            nbr = n_vzp == 0 ? zero(FT) : f[β, γ, 1, ax, n_vzp]
            lvz += (az_acc > 0 ? az_acc * own : az_acc * nbr) * winvv[Pv]
        elseif δ == 1
            nbr = n_vzm == 0 ? zero(FT) : f[β, γ, Pv, ax, n_vzm]
            lvz -= (az_acc > 0 ? az_acc * nbr : az_acc * own) * winvv[1]
        end

        lx = zero(FT)
        for m in 1:P
            lx += Dwx[ax, m] * f[β, γ, δ, m, b]
        end
        lx *= vx
        if ax == P
            nbr = n_xp > 0 ? f[β, γ, δ, 1, n_xp] : (n_xp < 0 ? bc_xp[β, γ, δ, 1, 1, iv] : zero(FT))
            lx += (vx > 0 ? vx * own : vx * nbr) * winvx[P]
        elseif ax == 1
            nbr = n_xm > 0 ? f[β, γ, δ, P, n_xm] : (n_xm < 0 ? bc_xm[β, γ, δ, 1, 1, iv] : zero(FT))
            lx -= (vx > 0 ? vx * nbr : vx * own) * winvx[1]
        end

        rhs_v = -(cx * lx + cvx * lvx + cvy * lvy + cvz * lvz)
        dest[β, γ, δ, ax, b] = c_base * f_base[β, γ, δ, ax, b] + c_src * own + c_dt * rhs_v
    end
end

"""
    ka_vlasov_stage_update_1d!(dest, f, f_base, c_base, c_src, c_dt, Ex, Ey, Ez, Bx, By, Bz,
                               patch, basis_x, basis_v, inv_dx, grid; backend=CPU())

Portable `KernelAbstractions.jl` 1D3V Vlasov DG stage update usable on both `CPU()`
and GPU backends.
"""
function ka_vlasov_stage_update_1d!(
        dest, f, f_base, c_base::Real, c_src::Real, c_dt::Real,
        Ex, Ey, Ez, Bx, By, Bz,
        patch::PhasePatch{1, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        inv_dx::Real,
        grid::DGGrid{1};
        backend = KernelAbstractions.CPU(),
    ) where {FT, P, Pv}
    n_act = patch.n_active
    n_act == 0 && return nothing
    cx = FT(2.0 * inv_dx)
    cvx = FT(2.0 * grid.dv_inv[1]); cvy = FT(2.0 * grid.dv_inv[2]); cvz = FT(2.0 * grid.dv_inv[3])
    vmin = SVector{3, FT}(grid.vmin); dv = SVector{3, FT}(grid.dv)
    k! = _ka_vlasov_1d_kernel!(backend)
    k!(
        dest, f, f_base, FT(c_base), FT(c_src), FT(c_dt),
        Ex, Ey, Ez, Bx, By, Bz,
        patch.block_coords, patch.neighbors, patch.f_bc[1], patch.f_bc[2],
        basis_x, basis_v, cx, cvx, cvy, cvz, vmin, dv, FT(grid.qm),
        first(patch.rx), patch.Nv;
        ndrange = (Pv, Pv, Pv, P, n_act),
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

# ------------------------------------------------------------------------------
# Tiled Shared-Memory 1D3V / 2D3V / 3D3V Vlasov DG Stage Kernels
# ------------------------------------------------------------------------------

@muladd @inline function _gpu_vel_flux_terms(
        f_tile, β::Int, γ::Int, δ::Int, sp::Int, b::Int,
        f, n_vxp::Int, n_vxm::Int, n_vyp::Int, n_vym::Int, n_vzp::Int, n_vzm::Int,
        ax_acc::FT, ay_acc::FT, az_acc::FT,
        Dwv::SMatrix{Pv, Pv, FT}, winvv::SVector{Pv, FT},
        ::Val{Pv},
    ) where {FT, Pv}
    @inbounds begin
        own = f_tile[β, γ, δ]
        lvx = zero(FT); lvy = zero(FT); lvz = zero(FT)
        for m in 1:Pv
            lvx = lvx + Dwv[β, m] * f_tile[m, γ, δ]
            lvy = lvy + Dwv[γ, m] * f_tile[β, m, δ]
            lvz = lvz + Dwv[δ, m] * f_tile[β, γ, m]
        end
        lvx *= ax_acc; lvy *= ay_acc; lvz *= az_acc

        if β == Pv
            nbr = n_vxp == 0 ? zero(FT) : f[1, γ, δ, sp, n_vxp]
            lvx = lvx + (ax_acc > zero(FT) ? ax_acc * own : ax_acc * nbr) * winvv[Pv]
        elseif β == 1
            nbr = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, sp, n_vxm]
            lvx = lvx - (ax_acc > zero(FT) ? ax_acc * nbr : ax_acc * own) * winvv[1]
        end
        if γ == Pv
            nbr = n_vyp == 0 ? zero(FT) : f[β, 1, δ, sp, n_vyp]
            lvy = lvy + (ay_acc > zero(FT) ? ay_acc * own : ay_acc * nbr) * winvv[Pv]
        elseif γ == 1
            nbr = n_vym == 0 ? zero(FT) : f[β, Pv, δ, sp, n_vym]
            lvy = lvy - (ay_acc > zero(FT) ? ay_acc * nbr : ay_acc * own) * winvv[1]
        end
        if δ == Pv
            nbr = n_vzp == 0 ? zero(FT) : f[β, γ, 1, sp, n_vzp]
            lvz = lvz + (az_acc > zero(FT) ? az_acc * own : az_acc * nbr) * winvv[Pv]
        elseif δ == 1
            nbr = n_vzm == 0 ? zero(FT) : f[β, γ, Pv, sp, n_vzm]
            lvz = lvz - (az_acc > zero(FT) ? az_acc * nbr : az_acc * own) * winvv[1]
        end
        return (own, lvx, lvy, lvz)
    end
end

@kernel function _gpu_vlasov_1d_tiled_kernel!(
        dest, @Const(f), @Const(f_base), @Const(blist),
        c_base::FT, c_src::FT, c_dt::FT,
        @Const(Ex), @Const(Ey), @Const(Ez), @Const(Bx), @Const(By), @Const(Bz),
        @Const(B0x), @Const(B0y), @Const(B0z), has_B0::Bool,
        @Const(coords), @Const(nbrs), @Const(bc_xm), @Const(bc_xp),
        Dwx::SMatrix{P, P, FT}, winvx::SVector{P, FT},
        ξv::SVector{Pv, FT}, Dwv::SMatrix{Pv, Pv, FT}, winvv::SVector{Pv, FT},
        cx::FT, cvx::FT, cvy::FT, cvz::FT,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, qm::FT,
        Nv::NTuple{3, Int},
    ) where {FT, P, Pv}
    β, γ, δ = @index(Local, NTuple)
    _, _, igz = @index(Group, NTuple)
    f_tile = @localmem FT (Pv, Pv, Pv)

    @inbounds begin
        ax = (igz - 1) % P + 1
        idx = (igz - 1) ÷ P + 1
        b = blist === nothing ? idx : Int(blist[idx])

        f_tile[β, γ, δ] = f[β, γ, δ, ax, b]
        @synchronize()

        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = ivx + Nv[1] * ((ivy - 1) + Nv[2] * (ivz - 1))

        half = FT(0.5)
        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξv[β] + one(FT)) * half)
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξv[γ] + one(FT)) * half)
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξv[δ] + one(FT)) * half)

        ex = FT(Ex[ci, cj, ck, ax]); ey = FT(Ey[ci, cj, ck, ax]); ez = FT(Ez[ci, cj, ck, ax])
        bx = has_B0 ? FT(Bx[ci, cj, ck, ax] + B0x[ci, cj, ck, ax]) : FT(Bx[ci, cj, ck, ax])
        by = has_B0 ? FT(By[ci, cj, ck, ax] + B0y[ci, cj, ck, ax]) : FT(By[ci, cj, ck, ax])
        bz = has_B0 ? FT(Bz[ci, cj, ck, ax] + B0z[ci, cj, ck, ax]) : FT(Bz[ci, cj, ck, ax])

        ax_acc = qm * (ex + vy * bz - vz * by)
        ay_acc = qm * (ey + vz * bx - vx * bz)
        az_acc = qm * (ez + vx * by - vy * bx)

        n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
        n_vxp = Int(nbrs[3, b]); n_vxm = Int(nbrs[4, b])
        n_vyp = Int(nbrs[5, b]); n_vym = Int(nbrs[6, b])
        n_vzp = Int(nbrs[7, b]); n_vzm = Int(nbrs[8, b])

        own, lvx, lvy, lvz = _gpu_vel_flux_terms(
            f_tile, β, γ, δ, ax, b,
            f, n_vxp, n_vxm, n_vyp, n_vym, n_vzp, n_vzm,
            ax_acc, ay_acc, az_acc, Dwv, winvv, Val(Pv),
        )

        lx = zero(FT)
        for m in 1:P
            lx = lx + Dwx[ax, m] * f[β, γ, δ, m, b]
        end
        lx *= vx
        if ax == P
            nbr = n_xp > 0 ? f[β, γ, δ, 1, n_xp] : (n_xp < 0 ? bc_xp[β, γ, δ, 1, 1, iv] : zero(FT))
            lx = lx + (vx > zero(FT) ? vx * own : vx * nbr) * winvx[P]
        elseif ax == 1
            nbr = n_xm > 0 ? f[β, γ, δ, P, n_xm] : (n_xm < 0 ? bc_xm[β, γ, δ, 1, 1, iv] : zero(FT))
            lx = lx - (vx > zero(FT) ? vx * nbr : vx * own) * winvx[1]
        end

        rhs_v = -(cx * lx + cvx * lvx + cvy * lvy + cvz * lvz)
        dest[β, γ, δ, ax, b] = c_base * f_base[β, γ, δ, ax, b] + c_src * own + c_dt * rhs_v
    end
end

@kernel function _gpu_vlasov_2d_tiled_kernel!(
        dest, @Const(f), @Const(f_base), @Const(blist),
        c_base::FT, c_src::FT, c_dt::FT,
        @Const(Ex), @Const(Ey), @Const(Ez), @Const(Bx), @Const(By), @Const(Bz),
        @Const(B0x), @Const(B0y), @Const(B0z), has_B0::Bool,
        @Const(ct_arr),
        @Const(coords), @Const(nbrs),
        @Const(bc_xm), @Const(bc_xp), @Const(bc_ym), @Const(bc_yp),
        Dwx::SMatrix{P, P, FT}, winvx::SVector{P, FT},
        ξv::SVector{Pv, FT}, Dwv::SMatrix{Pv, Pv, FT}, winvv::SVector{Pv, FT},
        cx::FT, cy::FT, cvx::FT, cvy::FT, cvz::FT,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, qm::FT,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        Nv::NTuple{3, Int},
    ) where {FT, P, Pv}
    β, γ, δ = @index(Local, NTuple)
    _, _, igz = @index(Group, NTuple)
    f_tile = @localmem FT (Pv, Pv, Pv)
    nsp = P * P

    @inbounds begin
        sp = (igz - 1) % nsp + 1
        idx = (igz - 1) ÷ nsp + 1
        b = blist === nothing ? idx : Int(blist[idx])

        f_tile[β, γ, δ] = f[β, γ, δ, sp, b]
        @synchronize()

        ax = (sp - 1) % P + 1
        ay = (sp - 1) ÷ P + 1

        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = ivx + Nv[1] * ((ivy - 1) + Nv[2] * (ivz - 1))
        fc_x = _face_cell_index_x(cj, ck, ry, rz)
        fc_y = _face_cell_index_y(ci, ck, rx, rz)

        half = FT(0.5)
        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξv[β] + one(FT)) * half)
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξv[γ] + one(FT)) * half)
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξv[δ] + one(FT)) * half)

        ex = FT(Ex[ci, cj, ck, sp]); ey = FT(Ey[ci, cj, ck, sp]); ez = FT(Ez[ci, cj, ck, sp])
        bx = has_B0 ? FT(Bx[ci, cj, ck, sp] + B0x[ci, cj, ck, sp]) : FT(Bx[ci, cj, ck, sp])
        by = has_B0 ? FT(By[ci, cj, ck, sp] + B0y[ci, cj, ck, sp]) : FT(By[ci, cj, ck, sp])
        bz = has_B0 ? FT(Bz[ci, cj, ck, sp] + B0z[ci, cj, ck, sp]) : FT(Bz[ci, cj, ck, sp])

        ax_acc = qm * (ex + vy * bz - vz * by)
        ay_acc = qm * (ey + vz * bx - vx * bz)
        az_acc = qm * (ez + vx * by - vy * bx)

        n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
        n_yp = Int(nbrs[3, b]); n_ym = Int(nbrs[4, b])
        n_vxp = Int(nbrs[5, b]); n_vxm = Int(nbrs[6, b])
        n_vyp = Int(nbrs[7, b]); n_vym = Int(nbrs[8, b])
        n_vzp = Int(nbrs[9, b]); n_vzm = Int(nbrs[10, b])

        own, lvx, lvy, lvz = _gpu_vel_flux_terms(
            f_tile, β, γ, δ, sp, b,
            f, n_vxp, n_vxm, n_vyp, n_vym, n_vzp, n_vzm,
            ax_acc, ay_acc, az_acc, Dwv, winvv, Val(Pv),
        )

        is_cut = ct_arr !== nothing && ct_arr[ci, cj, ck, 1] == Int32(1)
        lx = zero(FT); ly = zero(FT)
        if is_cut
            fl_x = ax == 1 ? (n_xm > 0 ? f[β, γ, δ, node_index_2d(P, ay, P), n_xm] : (n_xm < 0 ? bc_xm[β, γ, δ, ay, fc_x, iv] : zero(FT))) : f[β, γ, δ, node_index_2d(ax - 1, ay, P), b]
            fr_x = ax == P ? (n_xp > 0 ? f[β, γ, δ, node_index_2d(1, ay, P), n_xp] : (n_xp < 0 ? bc_xp[β, γ, δ, ay, fc_x, iv] : zero(FT))) : f[β, γ, δ, node_index_2d(ax + 1, ay, P), b]
            lx = ((vx > zero(FT) ? vx * own : vx * fr_x) - (vx > zero(FT) ? vx * fl_x : vx * own)) * winvx[ax]

            fl_y = ay == 1 ? (n_ym > 0 ? f[β, γ, δ, node_index_2d(ax, P, P), n_ym] : (n_ym < 0 ? bc_ym[β, γ, δ, ax, fc_y, iv] : zero(FT))) : f[β, γ, δ, node_index_2d(ax, ay - 1, P), b]
            fr_y = ay == P ? (n_yp > 0 ? f[β, γ, δ, node_index_2d(ax, 1, P), n_yp] : (n_yp < 0 ? bc_yp[β, γ, δ, ax, fc_y, iv] : zero(FT))) : f[β, γ, δ, node_index_2d(ax, ay + 1, P), b]
            ly = ((vy > zero(FT) ? vy * own : vy * fr_y) - (vy > zero(FT) ? vy * fl_y : vy * own)) * winvx[ay]
        else
            for m in 1:P
                lx = lx + Dwx[ax, m] * f[β, γ, δ, node_index_2d(m, ay, P), b]
                ly = ly + Dwx[ay, m] * f[β, γ, δ, node_index_2d(ax, m, P), b]
            end
            lx *= vx; ly *= vy
            if ax == P
                nbr = n_xp > 0 ? f[β, γ, δ, node_index_2d(1, ay, P), n_xp] : (n_xp < 0 ? bc_xp[β, γ, δ, ay, fc_x, iv] : zero(FT))
                lx = lx + (vx > zero(FT) ? vx * own : vx * nbr) * winvx[P]
            elseif ax == 1
                nbr = n_xm > 0 ? f[β, γ, δ, node_index_2d(P, ay, P), n_xm] : (n_xm < 0 ? bc_xm[β, γ, δ, ay, fc_x, iv] : zero(FT))
                lx = lx - (vx > zero(FT) ? vx * nbr : vx * own) * winvx[1]
            end
            if ay == P
                nbr = n_yp > 0 ? f[β, γ, δ, node_index_2d(ax, 1, P), n_yp] : (n_yp < 0 ? bc_yp[β, γ, δ, ax, fc_y, iv] : zero(FT))
                ly = ly + (vy > zero(FT) ? vy * own : vy * nbr) * winvx[P]
            elseif ay == 1
                nbr = n_ym > 0 ? f[β, γ, δ, node_index_2d(ax, P, P), n_ym] : (n_ym < 0 ? bc_ym[β, γ, δ, ax, fc_y, iv] : zero(FT))
                ly = ly - (vy > zero(FT) ? vy * nbr : vy * own) * winvx[1]
            end
        end

        rhs_v = -(cx * lx + cy * ly + cvx * lvx + cvy * lvy + cvz * lvz)
        dest[β, γ, δ, sp, b] = c_base * f_base[β, γ, δ, sp, b] + c_src * own + c_dt * rhs_v
    end
end

@kernel function _gpu_vlasov_3d_tiled_kernel!(
        dest, @Const(f), @Const(f_base), @Const(blist),
        c_base::FT, c_src::FT, c_dt::FT,
        @Const(Ex), @Const(Ey), @Const(Ez), @Const(Bx), @Const(By), @Const(Bz),
        @Const(B0x), @Const(B0y), @Const(B0z), has_B0::Bool,
        @Const(ct_arr),
        @Const(coords), @Const(nbrs),
        @Const(bc_xm), @Const(bc_xp), @Const(bc_ym), @Const(bc_yp), @Const(bc_zm), @Const(bc_zp),
        Dwx::SMatrix{P, P, FT}, winvx::SVector{P, FT},
        ξv::SVector{Pv, FT}, Dwv::SMatrix{Pv, Pv, FT}, winvv::SVector{Pv, FT},
        cx::FT, cy::FT, cz::FT, cvx::FT, cvy::FT, cvz::FT,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, qm::FT,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        Nv::NTuple{3, Int},
    ) where {FT, P, Pv}
    β, γ, δ = @index(Local, NTuple)
    _, _, igz = @index(Group, NTuple)
    f_tile = @localmem FT (Pv, Pv, Pv)
    nsp = P * P * P

    @inbounds begin
        sp = (igz - 1) % nsp + 1
        idx = (igz - 1) ÷ nsp + 1
        b = blist === nothing ? idx : Int(blist[idx])

        f_tile[β, γ, δ] = f[β, γ, δ, sp, b]
        @synchronize()

        ax = (sp - 1) % P + 1
        t_sp = (sp - 1) ÷ P
        ay = t_sp % P + 1
        az = t_sp ÷ P + 1

        sx = ay + P * (az - 1)
        sy = ax + P * (az - 1)
        sz = ax + P * (ay - 1)

        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = ivx + Nv[1] * ((ivy - 1) + Nv[2] * (ivz - 1))
        fc_x = _face_cell_index_x(cj, ck, ry, rz)
        fc_y = _face_cell_index_y(ci, ck, rx, rz)
        fc_z = _face_cell_index_z(ci, cj, rx, ry)

        half = FT(0.5)
        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξv[β] + one(FT)) * half)
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξv[γ] + one(FT)) * half)
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξv[δ] + one(FT)) * half)

        ex = FT(Ex[ci, cj, ck, sp]); ey = FT(Ey[ci, cj, ck, sp]); ez = FT(Ez[ci, cj, ck, sp])
        bx = has_B0 ? FT(Bx[ci, cj, ck, sp] + B0x[ci, cj, ck, sp]) : FT(Bx[ci, cj, ck, sp])
        by = has_B0 ? FT(By[ci, cj, ck, sp] + B0y[ci, cj, ck, sp]) : FT(By[ci, cj, ck, sp])
        bz = has_B0 ? FT(Bz[ci, cj, ck, sp] + B0z[ci, cj, ck, sp]) : FT(Bz[ci, cj, ck, sp])

        ax_acc = qm * (ex + vy * bz - vz * by)
        ay_acc = qm * (ey + vz * bx - vx * bz)
        az_acc = qm * (ez + vx * by - vy * bx)

        n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
        n_yp = Int(nbrs[3, b]); n_ym = Int(nbrs[4, b])
        n_zp = Int(nbrs[5, b]); n_zm = Int(nbrs[6, b])
        n_vxp = Int(nbrs[7, b]); n_vxm = Int(nbrs[8, b])
        n_vyp = Int(nbrs[9, b]); n_vym = Int(nbrs[10, b])
        n_vzp = Int(nbrs[11, b]); n_vzm = Int(nbrs[12, b])

        own, lvx, lvy, lvz = _gpu_vel_flux_terms(
            f_tile, β, γ, δ, sp, b,
            f, n_vxp, n_vxm, n_vyp, n_vym, n_vzp, n_vzm,
            ax_acc, ay_acc, az_acc, Dwv, winvv, Val(Pv),
        )

        is_cut = ct_arr !== nothing && ct_arr[ci, cj, ck, 1] == Int32(1)
        lx = zero(FT); ly = zero(FT); lz = zero(FT)
        if is_cut
            fl_x = ax == 1 ? (n_xm > 0 ? f[β, γ, δ, node_index_3d(P, ay, az, P), n_xm] : (n_xm < 0 ? bc_xm[β, γ, δ, sx, fc_x, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax - 1, ay, az, P), b]
            fr_x = ax == P ? (n_xp > 0 ? f[β, γ, δ, node_index_3d(1, ay, az, P), n_xp] : (n_xp < 0 ? bc_xp[β, γ, δ, sx, fc_x, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax + 1, ay, az, P), b]
            lx = ((vx > zero(FT) ? vx * own : vx * fr_x) - (vx > zero(FT) ? vx * fl_x : vx * own)) * winvx[ax]

            fl_y = ay == 1 ? (n_ym > 0 ? f[β, γ, δ, node_index_3d(ax, P, az, P), n_ym] : (n_ym < 0 ? bc_ym[β, γ, δ, sy, fc_y, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax, ay - 1, az, P), b]
            fr_y = ay == P ? (n_yp > 0 ? f[β, γ, δ, node_index_3d(ax, 1, az, P), n_yp] : (n_yp < 0 ? bc_yp[β, γ, δ, sy, fc_y, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax, ay + 1, az, P), b]
            ly = ((vy > zero(FT) ? vy * own : vy * fr_y) - (vy > zero(FT) ? vy * fl_y : vy * own)) * winvx[ay]

            fl_z = az == 1 ? (n_zm > 0 ? f[β, γ, δ, node_index_3d(ax, ay, P, P), n_zm] : (n_zm < 0 ? bc_zm[β, γ, δ, sz, fc_z, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax, ay, az - 1, P), b]
            fr_z = az == P ? (n_zp > 0 ? f[β, γ, δ, node_index_3d(ax, ay, 1, P), n_zp] : (n_zp < 0 ? bc_zp[β, γ, δ, sz, fc_z, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax, ay, az + 1, P), b]
            lz = ((vz > zero(FT) ? vz * own : vz * fr_z) - (vz > zero(FT) ? vz * fl_z : vz * own)) * winvx[az]
        else
            for m in 1:P
                lx = lx + Dwx[ax, m] * f[β, γ, δ, node_index_3d(m, ay, az, P), b]
                ly = ly + Dwx[ay, m] * f[β, γ, δ, node_index_3d(ax, m, az, P), b]
                lz = lz + Dwx[az, m] * f[β, γ, δ, node_index_3d(ax, ay, m, P), b]
            end
            lx *= vx; ly *= vy; lz *= vz
            if ax == P
                nbr = n_xp > 0 ? f[β, γ, δ, node_index_3d(1, ay, az, P), n_xp] : (n_xp < 0 ? bc_xp[β, γ, δ, sx, fc_x, iv] : zero(FT))
                lx = lx + (vx > zero(FT) ? vx * own : vx * nbr) * winvx[P]
            elseif ax == 1
                nbr = n_xm > 0 ? f[β, γ, δ, node_index_3d(P, ay, az, P), n_xm] : (n_xm < 0 ? bc_xm[β, γ, δ, sx, fc_x, iv] : zero(FT))
                lx = lx - (vx > zero(FT) ? vx * nbr : vx * own) * winvx[1]
            end
            if ay == P
                nbr = n_yp > 0 ? f[β, γ, δ, node_index_3d(ax, 1, az, P), n_yp] : (n_yp < 0 ? bc_yp[β, γ, δ, sy, fc_y, iv] : zero(FT))
                ly = ly + (vy > zero(FT) ? vy * own : vy * nbr) * winvx[P]
            elseif ay == 1
                nbr = n_ym > 0 ? f[β, γ, δ, node_index_3d(ax, P, az, P), n_ym] : (n_ym < 0 ? bc_ym[β, γ, δ, sy, fc_y, iv] : zero(FT))
                ly = ly - (vy > zero(FT) ? vy * nbr : vy * own) * winvx[1]
            end
            if az == P
                nbr = n_zp > 0 ? f[β, γ, δ, node_index_3d(ax, ay, 1, P), n_zp] : (n_zp < 0 ? bc_zp[β, γ, δ, sz, fc_z, iv] : zero(FT))
                lz = lz + (vz > zero(FT) ? vz * own : vz * nbr) * winvx[P]
            elseif az == 1
                nbr = n_zm > 0 ? f[β, γ, δ, node_index_3d(ax, ay, P, P), n_zm] : (n_zm < 0 ? bc_zm[β, γ, δ, sz, fc_z, iv] : zero(FT))
                lz = lz - (vz > zero(FT) ? vz * nbr : vz * own) * winvx[1]
            end
        end

        rhs_v = -(cx * lx + cy * ly + cz * lz + cvx * lvx + cvy * lvy + cvz * lvz)
        dest[β, γ, δ, sp, b] = c_base * f_base[β, γ, δ, sp, b] + c_src * own + c_dt * rhs_v
    end
end

# Untiled fallback kernel when Pv^3 > _GPU_BLOCK_THREAD_LIMIT
@kernel function _gpu_vlasov_fallback_kernel!(
        dest, @Const(f), @Const(f_base), @Const(blist),
        c_base::FT, c_src::FT, c_dt::FT,
        @Const(Ex), @Const(Ey), @Const(Ez), @Const(Bx), @Const(By), @Const(Bz),
        @Const(B0x), @Const(B0y), @Const(B0z), has_B0::Bool,
        @Const(ct_arr),
        @Const(coords), @Const(nbrs), bcs,
        Dwx::SMatrix{P, P, FT}, winvx::SVector{P, FT},
        ξv::SVector{Pv, FT}, Dwv::SMatrix{Pv, Pv, FT}, winvv::SVector{Pv, FT},
        cx::FT, cy::FT, cz::FT, cvx::FT, cvy::FT, cvz::FT,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, qm::FT,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        Nv::NTuple{3, Int}, ::Val{ND},
    ) where {ND, FT, P, Pv}
    β, γ, δ, sp, idx = @index(Global, NTuple)
    @inbounds begin
        b = blist === nothing ? idx : Int(blist[idx])
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = ivx + Nv[1] * ((ivy - 1) + Nv[2] * (ivz - 1))

        half = FT(0.5)
        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξv[β] + one(FT)) * half)
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξv[γ] + one(FT)) * half)
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξv[δ] + one(FT)) * half)

        ex = FT(Ex[ci, cj, ck, sp]); ey = FT(Ey[ci, cj, ck, sp]); ez = FT(Ez[ci, cj, ck, sp])
        bx = has_B0 ? FT(Bx[ci, cj, ck, sp] + B0x[ci, cj, ck, sp]) : FT(Bx[ci, cj, ck, sp])
        by = has_B0 ? FT(By[ci, cj, ck, sp] + B0y[ci, cj, ck, sp]) : FT(By[ci, cj, ck, sp])
        bz = has_B0 ? FT(Bz[ci, cj, ck, sp] + B0z[ci, cj, ck, sp]) : FT(Bz[ci, cj, ck, sp])

        ax_acc = qm * (ex + vy * bz - vz * by)
        ay_acc = qm * (ey + vz * bx - vx * bz)
        az_acc = qm * (ez + vx * by - vy * bx)

        voff = 2 * ND
        n_vxp = Int(nbrs[voff + 1, b]); n_vxm = Int(nbrs[voff + 2, b])
        n_vyp = Int(nbrs[voff + 3, b]); n_vym = Int(nbrs[voff + 4, b])
        n_vzp = Int(nbrs[voff + 5, b]); n_vzm = Int(nbrs[voff + 6, b])

        own = f[β, γ, δ, sp, b]
        lvx = zero(FT); lvy = zero(FT); lvz = zero(FT)
        for m in 1:Pv
            lvx = lvx + Dwv[β, m] * f[m, γ, δ, sp, b]
            lvy = lvy + Dwv[γ, m] * f[β, m, δ, sp, b]
            lvz = lvz + Dwv[δ, m] * f[β, γ, m, sp, b]
        end
        lvx *= ax_acc; lvy *= ay_acc; lvz *= az_acc

        if β == Pv
            nbr = n_vxp == 0 ? zero(FT) : f[1, γ, δ, sp, n_vxp]
            lvx = lvx + (ax_acc > zero(FT) ? ax_acc * own : ax_acc * nbr) * winvv[Pv]
        elseif β == 1
            nbr = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, sp, n_vxm]
            lvx = lvx - (ax_acc > zero(FT) ? ax_acc * nbr : ax_acc * own) * winvv[1]
        end
        if γ == Pv
            nbr = n_vyp == 0 ? zero(FT) : f[β, 1, δ, sp, n_vyp]
            lvy = lvy + (ay_acc > zero(FT) ? ay_acc * own : ay_acc * nbr) * winvv[Pv]
        elseif γ == 1
            nbr = n_vym == 0 ? zero(FT) : f[β, Pv, δ, sp, n_vym]
            lvy = lvy - (ay_acc > zero(FT) ? ay_acc * nbr : ay_acc * own) * winvv[1]
        end
        if δ == Pv
            nbr = n_vzp == 0 ? zero(FT) : f[β, γ, 1, sp, n_vzp]
            lvz = lvz + (az_acc > zero(FT) ? az_acc * own : az_acc * nbr) * winvv[Pv]
        elseif δ == 1
            nbr = n_vzm == 0 ? zero(FT) : f[β, γ, Pv, sp, n_vzm]
            lvz = lvz - (az_acc > zero(FT) ? az_acc * nbr : az_acc * own) * winvv[1]
        end

        lx = zero(FT); ly = zero(FT); lz = zero(FT)
        if ND == 1
            n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
            for m in 1:P
                lx = lx + Dwx[sp, m] * f[β, γ, δ, m, b]
            end
            lx *= vx
            if sp == P
                nbr = n_xp > 0 ? f[β, γ, δ, 1, n_xp] : (n_xp < 0 ? bcs[2][β, γ, δ, 1, 1, iv] : zero(FT))
                lx = lx + (vx > zero(FT) ? vx * own : vx * nbr) * winvx[P]
            elseif sp == 1
                nbr = n_xm > 0 ? f[β, γ, δ, P, n_xm] : (n_xm < 0 ? bcs[1][β, γ, δ, 1, 1, iv] : zero(FT))
                lx = lx - (vx > zero(FT) ? vx * nbr : vx * own) * winvx[1]
            end
        elseif ND == 2
            ax = (sp - 1) % P + 1; ay = (sp - 1) ÷ P + 1
            n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
            n_yp = Int(nbrs[3, b]); n_ym = Int(nbrs[4, b])
            fc_x = _face_cell_index_x(cj, ck, ry, rz)
            fc_y = _face_cell_index_y(ci, ck, rx, rz)
            is_cut = ct_arr !== nothing && ct_arr[ci, cj, ck, 1] == Int32(1)
            if is_cut
                fl_x = ax == 1 ? (n_xm > 0 ? f[β, γ, δ, node_index_2d(P, ay, P), n_xm] : (n_xm < 0 ? bcs[1][β, γ, δ, ay, fc_x, iv] : zero(FT))) : f[β, γ, δ, node_index_2d(ax - 1, ay, P), b]
                fr_x = ax == P ? (n_xp > 0 ? f[β, γ, δ, node_index_2d(1, ay, P), n_xp] : (n_xp < 0 ? bcs[2][β, γ, δ, ay, fc_x, iv] : zero(FT))) : f[β, γ, δ, node_index_2d(ax + 1, ay, P), b]
                lx = ((vx > zero(FT) ? vx * own : vx * fr_x) - (vx > zero(FT) ? vx * fl_x : vx * own)) * winvx[ax]
                fl_y = ay == 1 ? (n_ym > 0 ? f[β, γ, δ, node_index_2d(ax, P, P), n_ym] : (n_ym < 0 ? bcs[3][β, γ, δ, ax, fc_y, iv] : zero(FT))) : f[β, γ, δ, node_index_2d(ax, ay - 1, P), b]
                fr_y = ay == P ? (n_yp > 0 ? f[β, γ, δ, node_index_2d(ax, 1, P), n_yp] : (n_yp < 0 ? bcs[4][β, γ, δ, ax, fc_y, iv] : zero(FT))) : f[β, γ, δ, node_index_2d(ax, ay + 1, P), b]
                ly = ((vy > zero(FT) ? vy * own : vy * fr_y) - (vy > zero(FT) ? vy * fl_y : vy * own)) * winvx[ay]
            else
                for m in 1:P
                    lx = lx + Dwx[ax, m] * f[β, γ, δ, node_index_2d(m, ay, P), b]
                    ly = ly + Dwx[ay, m] * f[β, γ, δ, node_index_2d(ax, m, P), b]
                end
                lx *= vx; ly *= vy
                if ax == P
                    nbr = n_xp > 0 ? f[β, γ, δ, node_index_2d(1, ay, P), n_xp] : (n_xp < 0 ? bcs[2][β, γ, δ, ay, fc_x, iv] : zero(FT))
                    lx = lx + (vx > zero(FT) ? vx * own : vx * nbr) * winvx[P]
                elseif ax == 1
                    nbr = n_xm > 0 ? f[β, γ, δ, node_index_2d(P, ay, P), n_xm] : (n_xm < 0 ? bcs[1][β, γ, δ, ay, fc_x, iv] : zero(FT))
                    lx = lx - (vx > zero(FT) ? vx * nbr : vx * own) * winvx[1]
                end
                if ay == P
                    nbr = n_yp > 0 ? f[β, γ, δ, node_index_2d(ax, 1, P), n_yp] : (n_yp < 0 ? bcs[4][β, γ, δ, ax, fc_y, iv] : zero(FT))
                    ly = ly + (vy > zero(FT) ? vy * own : vy * nbr) * winvx[P]
                elseif ay == 1
                    nbr = n_ym > 0 ? f[β, γ, δ, node_index_2d(ax, P, P), n_ym] : (n_ym < 0 ? bcs[3][β, γ, δ, ax, fc_y, iv] : zero(FT))
                    ly = ly - (vy > zero(FT) ? vy * nbr : vy * own) * winvx[1]
                end
            end
        else
            ax = (sp - 1) % P + 1; t_sp = (sp - 1) ÷ P; ay = t_sp % P + 1; az = t_sp ÷ P + 1
            sx = ay + P * (az - 1); sy = ax + P * (az - 1); sz = ax + P * (ay - 1)
            n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
            n_yp = Int(nbrs[3, b]); n_ym = Int(nbrs[4, b])
            n_zp = Int(nbrs[5, b]); n_zm = Int(nbrs[6, b])
            fc_x = _face_cell_index_x(cj, ck, ry, rz)
            fc_y = _face_cell_index_y(ci, ck, rx, rz)
            fc_z = _face_cell_index_z(ci, cj, rx, ry)
            is_cut = ct_arr !== nothing && ct_arr[ci, cj, ck, 1] == Int32(1)
            if is_cut
                fl_x = ax == 1 ? (n_xm > 0 ? f[β, γ, δ, node_index_3d(P, ay, az, P), n_xm] : (n_xm < 0 ? bcs[1][β, γ, δ, sx, fc_x, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax - 1, ay, az, P), b]
                fr_x = ax == P ? (n_xp > 0 ? f[β, γ, δ, node_index_3d(1, ay, az, P), n_xp] : (n_xp < 0 ? bcs[2][β, γ, δ, sx, fc_x, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax + 1, ay, az, P), b]
                lx = ((vx > zero(FT) ? vx * own : vx * fr_x) - (vx > zero(FT) ? vx * fl_x : vx * own)) * winvx[ax]
                fl_y = ay == 1 ? (n_ym > 0 ? f[β, γ, δ, node_index_3d(ax, P, az, P), n_ym] : (n_ym < 0 ? bcs[3][β, γ, δ, sy, fc_y, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax, ay - 1, az, P), b]
                fr_y = ay == P ? (n_yp > 0 ? f[β, γ, δ, node_index_3d(ax, 1, az, P), n_yp] : (n_yp < 0 ? bcs[4][β, γ, δ, sy, fc_y, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax, ay + 1, az, P), b]
                ly = ((vy > zero(FT) ? vy * own : vy * fr_y) - (vy > zero(FT) ? vy * fl_y : vy * own)) * winvx[ay]
                fl_z = az == 1 ? (n_zm > 0 ? f[β, γ, δ, node_index_3d(ax, ay, P, P), n_zm] : (n_zm < 0 ? bcs[5][β, γ, δ, sz, fc_z, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax, ay, az - 1, P), b]
                fr_z = az == P ? (n_zp > 0 ? f[β, γ, δ, node_index_3d(ax, ay, 1, P), n_zp] : (n_zp < 0 ? bcs[6][β, γ, δ, sz, fc_z, iv] : zero(FT))) : f[β, γ, δ, node_index_3d(ax, ay, az + 1, P), b]
                lz = ((vz > zero(FT) ? vz * own : vz * fr_z) - (vz > zero(FT) ? vz * fl_z : vz * own)) * winvx[az]
            else
                for m in 1:P
                    lx = lx + Dwx[ax, m] * f[β, γ, δ, node_index_3d(m, ay, az, P), b]
                    ly = ly + Dwx[ay, m] * f[β, γ, δ, node_index_3d(ax, m, az, P), b]
                    lz = lz + Dwx[az, m] * f[β, γ, δ, node_index_3d(ax, ay, m, P), b]
                end
                lx *= vx; ly *= vy; lz *= vz
                if ax == P
                    nbr = n_xp > 0 ? f[β, γ, δ, node_index_3d(1, ay, az, P), n_xp] : (n_xp < 0 ? bcs[2][β, γ, δ, sx, fc_x, iv] : zero(FT))
                    lx = lx + (vx > zero(FT) ? vx * own : vx * nbr) * winvx[P]
                elseif ax == 1
                    nbr = n_xm > 0 ? f[β, γ, δ, node_index_3d(P, ay, az, P), n_xm] : (n_xm < 0 ? bcs[1][β, γ, δ, sx, fc_x, iv] : zero(FT))
                    lx = lx - (vx > zero(FT) ? vx * nbr : vx * own) * winvx[1]
                end
                if ay == P
                    nbr = n_yp > 0 ? f[β, γ, δ, node_index_3d(ax, 1, az, P), n_yp] : (n_yp < 0 ? bcs[4][β, γ, δ, sy, fc_y, iv] : zero(FT))
                    ly = ly + (vy > zero(FT) ? vy * own : vy * nbr) * winvx[P]
                elseif ay == 1
                    nbr = n_ym > 0 ? f[β, γ, δ, node_index_3d(ax, P, az, P), n_ym] : (n_ym < 0 ? bcs[3][β, γ, δ, sy, fc_y, iv] : zero(FT))
                    ly = ly - (vy > zero(FT) ? vy * nbr : vy * own) * winvx[1]
                end
                if az == P
                    nbr = n_zp > 0 ? f[β, γ, δ, node_index_3d(ax, ay, 1, P), n_zp] : (n_zp < 0 ? bcs[6][β, γ, δ, sz, fc_z, iv] : zero(FT))
                    lz = lz + (vz > zero(FT) ? vz * own : vz * nbr) * winvx[P]
                elseif az == 1
                    nbr = n_zm > 0 ? f[β, γ, δ, node_index_3d(ax, ay, P, P), n_zm] : (n_zm < 0 ? bcs[5][β, γ, δ, sz, fc_z, iv] : zero(FT))
                    lz = lz - (vz > zero(FT) ? vz * nbr : vz * own) * winvx[1]
                end
            end
        end

        rhs_v = -(cx * lx + cy * ly + cz * lz + cvx * lvx + cvy * lvy + cvz * lvz)
        dest[β, γ, δ, sp, b] = c_base * f_base[β, γ, δ, sp, b] + c_src * own + c_dt * rhs_v
    end
end

function _gpu_vlasov_stage_impl!(
        ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        c_base::Real,
        c_src::Real,
        c_dt::Real,
        block_lists::Union{Nothing, AbstractDict{Int, Vector{Int}}},
        dest_field::Symbol,
        src_field::Symbol,
        base_field::Symbol,
        qm_override::Union{Nothing, Real},
        cell_type_imf::Union{Nothing, AMReX.JliMultiFab},
    ) where {ND, FT, P, Pv}
    L = ps.lev + 1
    geom = AMReX.geometry(grid, ps.lev)
    inv_dx = AMReX.inv_cell_sizes(geom)
    cb = FT(c_base); cs = FT(c_src); cdt = FT(c_dt)
    cx = FT(2.0 * inv_dx[1])
    cy = ND >= 2 ? FT(2.0 * inv_dx[2]) : zero(FT)
    cz = ND >= 3 ? FT(2.0 * inv_dx[3]) : zero(FT)
    cvx = FT(2.0 * grid.dv_inv[1]); cvy = FT(2.0 * grid.dv_inv[2]); cvz = FT(2.0 * grid.dv_inv[3])
    vmin = SVector{3, FT}(grid.vmin); dv = SVector{3, FT}(grid.dv)
    qm = FT(qm_override === nothing ? grid.qm : qm_override)
    has_B0 = fields.has_B0

    Dwx = basis_x.D_weak; winvx = basis_x.w_inv
    ξv = basis_v.ξ; Dwv = basis_v.D_weak; winvv = basis_v.w_inv
    nsp = P^ND

    is_native_gpu = grid.is_gpu
    patch_list = ps.patch_list
    isempty(patch_list) && return nothing
    backend = patch_list[1].backend

    ex_views = is_native_gpu ? _mf_patch_views(fields.Ex[L]) : _stage_mf_to_backend(fields.Ex[L], backend, FT)
    ey_views = is_native_gpu ? _mf_patch_views(fields.Ey[L]) : _stage_mf_to_backend(fields.Ey[L], backend, FT)
    ez_views = is_native_gpu ? _mf_patch_views(fields.Ez[L]) : _stage_mf_to_backend(fields.Ez[L], backend, FT)
    bx_views = is_native_gpu ? _mf_patch_views(fields.Bx[L]) : _stage_mf_to_backend(fields.Bx[L], backend, FT)
    by_views = is_native_gpu ? _mf_patch_views(fields.By[L]) : _stage_mf_to_backend(fields.By[L], backend, FT)
    bz_views = is_native_gpu ? _mf_patch_views(fields.Bz[L]) : _stage_mf_to_backend(fields.Bz[L], backend, FT)
    b0x_views = has_B0 ? (is_native_gpu ? _mf_patch_views(fields.B0x[L]) : _stage_mf_to_backend(fields.B0x[L], backend, FT)) : bx_views
    b0y_views = has_B0 ? (is_native_gpu ? _mf_patch_views(fields.B0y[L]) : _stage_mf_to_backend(fields.B0y[L], backend, FT)) : by_views
    b0z_views = has_B0 ? (is_native_gpu ? _mf_patch_views(fields.B0z[L]) : _stage_mf_to_backend(fields.B0z[L], backend, FT)) : bz_views
    ct_views = cell_type_imf === nothing ? nothing :
        (is_native_gpu ? _mf_patch_views(cell_type_imf) : _stage_imf_to_backend(cell_type_imf, backend))

    _with_gpu_stream(grid; sync_on_exit = false) do
        for patch in patch_list
            patch.n_active == 0 && continue
            gid = patch.gid
            blist_h = block_lists === nothing ? nothing : get(block_lists, gid, nothing)
            if blist_h !== nothing && isempty(blist_h)
                continue
            end
            nb = blist_h === nothing ? patch.n_active : length(blist_h)
            blist_d = blist_h === nothing ? nothing : Adapt.adapt(patch.backend, Int32.(blist_h))

            dest = _patch_buf(patch, dest_field)
            fsrc = _patch_buf(patch, src_field)
            fbas = _patch_buf(patch, base_field)

            ex = ex_views[gid]; ey = ey_views[gid]; ez = ez_views[gid]
            bx = bx_views[gid]; by = by_views[gid]; bz = bz_views[gid]
            b0x = b0x_views[gid]; b0y = b0y_views[gid]; b0z = b0z_views[gid]
            ct = ct_views === nothing ? nothing : ct_views[gid]

            if Pv * Pv * Pv <= _GPU_BLOCK_THREAD_LIMIT
                wg = (Pv, Pv, Pv)
                ndr = (Pv, Pv, Pv * nsp * nb)
                if ND == 1
                    _gpu_vlasov_1d_tiled_kernel!(patch.backend, wg)(
                        dest, fsrc, fbas, blist_d, cb, cs, cdt,
                        ex, ey, ez, bx, by, bz, b0x, b0y, b0z, has_B0,
                        patch.block_coords, patch.neighbors, patch.f_bc[1], patch.f_bc[2],
                        Dwx, winvx, ξv, Dwv, winvv,
                        cx, cvx, cvy, cvz, vmin, dv, qm, patch.Nv;
                        ndrange = ndr,
                    )
                elseif ND == 2
                    _gpu_vlasov_2d_tiled_kernel!(patch.backend, wg)(
                        dest, fsrc, fbas, blist_d, cb, cs, cdt,
                        ex, ey, ez, bx, by, bz, b0x, b0y, b0z, has_B0, ct,
                        patch.block_coords, patch.neighbors,
                        patch.f_bc[1], patch.f_bc[2], patch.f_bc[3], patch.f_bc[4],
                        Dwx, winvx, ξv, Dwv, winvv,
                        cx, cy, cvx, cvy, cvz, vmin, dv, qm,
                        patch.rx, patch.ry, patch.rz, patch.Nv;
                        ndrange = ndr,
                    )
                else
                    _gpu_vlasov_3d_tiled_kernel!(patch.backend, wg)(
                        dest, fsrc, fbas, blist_d, cb, cs, cdt,
                        ex, ey, ez, bx, by, bz, b0x, b0y, b0z, has_B0, ct,
                        patch.block_coords, patch.neighbors,
                        patch.f_bc[1], patch.f_bc[2], patch.f_bc[3], patch.f_bc[4],
                        patch.f_bc[5], patch.f_bc[6],
                        Dwx, winvx, ξv, Dwv, winvv,
                        cx, cy, cz, cvx, cvy, cvz, vmin, dv, qm,
                        patch.rx, patch.ry, patch.rz, patch.Nv;
                        ndrange = ndr,
                    )
                end
            else
                bcs = ntuple(d -> patch.f_bc[d], Val(2 * ND))
                _gpu_vlasov_fallback_kernel!(patch.backend)(
                    dest, fsrc, fbas, blist_d, cb, cs, cdt,
                    ex, ey, ez, bx, by, bz, b0x, b0y, b0z, has_B0, ct,
                    patch.block_coords, patch.neighbors, bcs,
                    Dwx, winvx, ξv, Dwv, winvv,
                    cx, cy, cz, cvx, cvy, cvz, vmin, dv, qm,
                    patch.rx, patch.ry, patch.rz, patch.Nv, Val(ND);
                    ndrange = (Pv, Pv, Pv, nsp, nb),
                )
            end
        end
    end
    is_native_gpu || KernelAbstractions.synchronize(backend)
    return nothing
end

# ------------------------------------------------------------------------------
# GPU Vlasov Ghost Exchange
# ------------------------------------------------------------------------------

@kernel function _gpu_copy_face_direct_kernel!(
        dst_bc, @Const(f), @Const(coords), @Const(blist),
        Nv::NTuple{3, Int}, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ::Val{ND}, ::Val{AX}, face_a::Int, P::Int,
    ) where {ND, AX}
    β, γ, δ, s, idx = @index(Global, NTuple)
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
        fc = _face_cell_for_axis(Val(AX), ci, cj, ck, rx, ry, rz)
        sp = _vol_node_from_face(Val(ND), Val(AX), face_a, s, P)
        dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
    end
end

@kernel function _gpu_copy_face_multipatch_rect_kernel!(
        dst_bc, @Const(f), @Const(coords), @Const(blist),
        Nv::NTuple{3, Int}, target_ax::Int,
        dst_rx::UnitRange{Int}, dst_ry::UnitRange{Int}, dst_rz::UnitRange{Int},
        ::Val{ND}, ::Val{AX}, face_a::Int, P::Int,
    ) where {ND, AX}
    β, γ, δ, s, idx = @index(Global, NTuple)
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ti = AX == 1 ? target_ax : ci
        tj = AX == 2 ? target_ax : cj
        tk = AX == 3 ? target_ax : ck
        if (ti in dst_rx) && (tj in dst_ry) && (tk in dst_rz)
            iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
            fc = _face_cell_for_axis(Val(AX), ti, tj, tk, dst_rx, dst_ry, dst_rz)
            sp = _vol_node_from_face(Val(ND), Val(AX), face_a, s, P)
            dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
        end
    end
end

@kernel function _gpu_pack_mpi_send_kernel!(
        buf, @Const(f), @Const(coords), @Const(blist), @Const(fc_to_slot),
        full::Bool, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        Nv::NTuple{3, Int}, ::Val{ND}, ::Val{AX}, face_a::Int, P::Int,
    ) where {ND, AX}
    β, γ, δ, s, idx = @index(Global, NTuple)
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        fc = _face_cell_for_axis(Val(AX), ci, cj, ck, rx, ry, rz)
        slot = full ? fc : fc_to_slot[fc]
        if slot != 0
            iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
            sp = _vol_node_from_face(Val(ND), Val(AX), face_a, s, P)
            buf[β, γ, δ, s, slot, iv] = f[β, γ, δ, sp, b]
        end
    end
end

@kernel function _gpu_unpack_mpi_recv_kernel!(
        dst_bc, @Const(buf), @Const(dst_fc),
    )
    β, γ, δ, s, slot, iv = @index(Global, NTuple)
    @inbounds begin
        fc = dst_fc[slot]
        dst_bc[β, γ, δ, s, fc, iv] = buf[β, γ, δ, s, slot, iv]
    end
end

function _gpu_exchange_axis_local!(
        patch_list::Vector{PP},
        vnd::Val{ND},
        vax::Val{AX},
        P::Int,
        Pv::Int,
        nf::Int,
        dlo::Int,
        dhi::Int,
        is_per::Bool,
        bc_type::Symbol,
        single_rank::Bool,
    ) where {ND, AX, FT, PP <: PhasePatch{ND, FT}}
    bc_lo_idx = 2 * AX - 1
    bc_hi_idx = 2 * AX
    single_patch = single_rank && (length(patch_list) == 1)

    for src in patch_list
        src_lo = AX == 1 ? first(src.rx) : (AX == 2 ? first(src.ry) : first(src.rz))
        src_hi = AX == 1 ? last(src.rx) : (AX == 2 ? last(src.ry) : last(src.rz))
        coords = src.block_coords
        f = src.f
        Nv = src.Nv
        b = src.backend

        blist_lo = src.boundary_blocks[bc_lo_idx]
        nb_lo = length(blist_lo)
        if nb_lo > 0
            if src_lo == dlo && !is_per
                if bc_type === :outflow
                    _gpu_copy_face_direct_kernel!(b)(
                        src.f_bc[bc_lo_idx], f, coords, blist_lo,
                        Nv, src.rx, src.ry, src.rz, vnd, vax, 1, P;
                        ndrange = (Pv, Pv, Pv, nf, nb_lo),
                    )
                end
            else
                target_ax = (src_lo == dlo && is_per) ? dhi : (src_lo - 1)
                if single_patch
                    _gpu_copy_face_direct_kernel!(b)(
                        src.f_bc[bc_hi_idx], f, coords, blist_lo,
                        Nv, src.rx, src.ry, src.rz, vnd, vax, 1, P;
                        ndrange = (Pv, Pv, Pv, nf, nb_lo),
                    )
                else
                    for dst in patch_list
                        d_ok = if AX == 1
                            (target_ax in dst.rx) && !isempty(Base.intersect(src.ry, dst.ry)) && !isempty(Base.intersect(src.rz, dst.rz))
                        elseif AX == 2
                            (target_ax in dst.ry) && !isempty(Base.intersect(src.rx, dst.rx)) && !isempty(Base.intersect(src.rz, dst.rz))
                        else
                            (target_ax in dst.rz) && !isempty(Base.intersect(src.rx, dst.rx)) && !isempty(Base.intersect(src.ry, dst.ry))
                        end
                        d_ok || continue
                        _gpu_copy_face_multipatch_rect_kernel!(b)(
                            dst.f_bc[bc_hi_idx], f, coords, blist_lo,
                            Nv, target_ax, dst.rx, dst.ry, dst.rz, vnd, vax, 1, P;
                            ndrange = (Pv, Pv, Pv, nf, nb_lo),
                        )
                    end
                end
            end
        end

        blist_hi = src.boundary_blocks[bc_hi_idx]
        nb_hi = length(blist_hi)
        if nb_hi > 0
            if src_hi == dhi && !is_per
                if bc_type === :outflow
                    _gpu_copy_face_direct_kernel!(b)(
                        src.f_bc[bc_hi_idx], f, coords, blist_hi,
                        Nv, src.rx, src.ry, src.rz, vnd, vax, P, P;
                        ndrange = (Pv, Pv, Pv, nf, nb_hi),
                    )
                end
            else
                target_ax = (src_hi == dhi && is_per) ? dlo : (src_hi + 1)
                if single_patch
                    _gpu_copy_face_direct_kernel!(b)(
                        src.f_bc[bc_lo_idx], f, coords, blist_hi,
                        Nv, src.rx, src.ry, src.rz, vnd, vax, P, P;
                        ndrange = (Pv, Pv, Pv, nf, nb_hi),
                    )
                else
                    for dst in patch_list
                        d_ok = if AX == 1
                            (target_ax in dst.rx) && !isempty(Base.intersect(src.ry, dst.ry)) && !isempty(Base.intersect(src.rz, dst.rz))
                        elseif AX == 2
                            (target_ax in dst.ry) && !isempty(Base.intersect(src.rx, dst.rx)) && !isempty(Base.intersect(src.rz, dst.rz))
                        else
                            (target_ax in dst.rz) && !isempty(Base.intersect(src.rx, dst.rx)) && !isempty(Base.intersect(src.ry, dst.ry))
                        end
                        d_ok || continue
                        _gpu_copy_face_multipatch_rect_kernel!(b)(
                            dst.f_bc[bc_lo_idx], f, coords, blist_hi,
                            Nv, target_ax, dst.rx, dst.ry, dst.rz, vnd, vax, P, P;
                            ndrange = (Pv, Pv, Pv, nf, nb_hi),
                        )
                    end
                end
            end
        end
    end
    return nothing
end

function _gpu_exchange_vlasov_ghosts!(
        ps::PhaseSpaceLevel{ND, FT},
        geom::AMReX.JlGeometry,
        grid::DGGrid{ND};
        bc_type::Symbol = :outflow,
    ) where {ND, FT}
    patch_list = ps.patch_list
    isempty(patch_list) && return nothing
    backend = patch_list[1].backend
    P, Pv = grid.P, grid.Pv
    nf = ND == 1 ? 1 : P^(ND - 1)

    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dom_lo = (first(drx), first(dry), first(drz))
    dom_hi = (last(drx), last(dry), last(drz))

    any_sparse = any(p -> p.sparse, patch_list)
    all_per = grid.is_periodic[1] && (ND < 2 || grid.is_periodic[2]) && (ND < 3 || grid.is_periodic[3])
    plan = ps.mpi_plan
    single_rank = plan === nothing || (isempty(plan.sends) && isempty(plan.recvs))

    _with_gpu_stream(grid; sync_on_exit = false) do
        if any_sparse || (!all_per && bc_type !== :outflow)
            for p in patch_list
                for buf in p.f_bc
                    fill!(buf, zero(FT))
                end
            end
        end

        if single_rank
            _gpu_exchange_axis_local!(patch_list, Val(ND), Val(1), P, Pv, nf, dom_lo[1], dom_hi[1], grid.is_periodic[1], bc_type, true)
            ND >= 2 && _gpu_exchange_axis_local!(patch_list, Val(ND), Val(2), P, Pv, nf, dom_lo[2], dom_hi[2], grid.is_periodic[2], bc_type, true)
            ND >= 3 && _gpu_exchange_axis_local!(patch_list, Val(ND), Val(3), P, Pv, nf, dom_lo[3], dom_hi[3], grid.is_periodic[3], bc_type, true)
            grid.is_gpu || KernelAbstractions.synchronize(backend)
            return nothing
        end

        # Multi-rank MPI path: pack on device, use direct GPU-aware MPI when enabled or host-stage otherwise
        sends = plan.sends
        recvs = plan.recvs
        patches = ps.patches
        reqs = AMReX.ensure_requests!(plan.reqs, length(recvs) + length(sends))

        dev_send_bufs = [KernelAbstractions.zeros(backend, FT, size(sf.buf)) for sf in sends]
        for (i, sf) in enumerate(sends)
            src = patches[sf.src_gid]
            ax = sf.ax
            face_idx = 2 * (ax - 1) + sf.src_side
            face_a = sf.src_side == 1 ? 1 : P
            blist = src.boundary_blocks[face_idx]
            nb = length(blist)
            if nb > 0
                fc_slot_dev = Adapt.adapt(backend, sf.fc_to_slot)
                _gpu_pack_mpi_send_kernel!(backend)(
                    dev_send_bufs[i], src.f, src.block_coords, blist, fc_slot_dev,
                    sf.full_face, src.rx, src.ry, src.rz, src.Nv, Val(ND), Val(ax), face_a, P;
                    ndrange = (Pv, Pv, Pv, nf, nb),
                )
            end
        end
        KernelAbstractions.synchronize(backend)

        if AMReX.amrex_gpu_aware_mpi()
            dev_recv_bufs = [
                rf.direct ? patches[rf.dst_gid].f_bc[2 * (rf.ax - 1) + rf.dst_side] :
                    KernelAbstractions.zeros(backend, FT, size(rf.buf))
                    for rf in recvs
            ]
            GC.@preserve sends recvs reqs patch_list dev_send_bufs dev_recv_bufs begin
                req_idx = 0
                for (i, rf) in enumerate(recvs)
                    req_idx += 1
                    AMReX.parallel_irecv!(dev_recv_bufs[i], rf.peer_rank, rf.tag, reqs, req_idx)
                end

                for (i, sf) in enumerate(sends)
                    req_idx += 1
                    AMReX.parallel_isend!(dev_send_bufs[i], sf.peer_rank, sf.tag, reqs, req_idx)
                end

                _gpu_exchange_axis_local!(patch_list, Val(ND), Val(1), P, Pv, nf, dom_lo[1], dom_hi[1], grid.is_periodic[1], bc_type, false)
                ND >= 2 && _gpu_exchange_axis_local!(patch_list, Val(ND), Val(2), P, Pv, nf, dom_lo[2], dom_hi[2], grid.is_periodic[2], bc_type, false)
                ND >= 3 && _gpu_exchange_axis_local!(patch_list, Val(ND), Val(3), P, Pv, nf, dom_lo[3], dom_hi[3], grid.is_periodic[3], bc_type, false)

                AMReX.parallel_waitall!(reqs, req_idx)

                for (i, rf) in enumerate(recvs)
                    rf.direct && continue
                    dst_patch = patches[rf.dst_gid]
                    bc_idx = 2 * (rf.ax - 1) + rf.dst_side
                    dst_bc = dst_patch.f_bc[bc_idx]
                    dst_fc_dev = Adapt.adapt(backend, rf.dst_fc)
                    _gpu_unpack_mpi_recv_kernel!(backend)(
                        dst_bc, dev_recv_bufs[i], dst_fc_dev;
                        ndrange = size(rf.buf),
                    )
                end
            end
        else
            recv_host_bufs = [
                rf.direct ? Array{FT, 6}(undef, size(patches[rf.dst_gid].f_bc[2 * (rf.ax - 1) + rf.dst_side])) : nothing
                    for rf in recvs
            ]
            GC.@preserve sends recvs reqs patch_list recv_host_bufs begin
                req_idx = 0
                for (i, rf) in enumerate(recvs)
                    req_idx += 1
                    rbuf = rf.direct ? recv_host_bufs[i] : rf.buf
                    AMReX.parallel_irecv!(rbuf, rf.peer_rank, rf.tag, reqs, req_idx)
                end

                for (i, sf) in enumerate(sends)
                    req_idx += 1
                    copyto!(sf.buf, dev_send_bufs[i])
                    AMReX.parallel_isend!(sf.buf, sf.peer_rank, sf.tag, reqs, req_idx)
                end

                _gpu_exchange_axis_local!(patch_list, Val(ND), Val(1), P, Pv, nf, dom_lo[1], dom_hi[1], grid.is_periodic[1], bc_type, false)
                ND >= 2 && _gpu_exchange_axis_local!(patch_list, Val(ND), Val(2), P, Pv, nf, dom_lo[2], dom_hi[2], grid.is_periodic[2], bc_type, false)
                ND >= 3 && _gpu_exchange_axis_local!(patch_list, Val(ND), Val(3), P, Pv, nf, dom_lo[3], dom_hi[3], grid.is_periodic[3], bc_type, false)

                AMReX.parallel_waitall!(reqs, req_idx)

                for (i, rf) in enumerate(recvs)
                    dst_patch = patches[rf.dst_gid]
                    bc_idx = 2 * (rf.ax - 1) + rf.dst_side
                    dst_bc = dst_patch.f_bc[bc_idx]
                    if rf.direct
                        copyto!(dst_bc, recv_host_bufs[i])
                    else
                        dev_rbuf = Adapt.adapt(backend, rf.buf)
                        dst_fc_dev = Adapt.adapt(backend, rf.dst_fc)
                        _gpu_unpack_mpi_recv_kernel!(backend)(
                            dst_bc, dev_rbuf, dst_fc_dev;
                            ndrange = size(rf.buf),
                        )
                    end
                end
            end
        end
        grid.is_gpu || KernelAbstractions.synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# GPU Sparse VDF Block Management & Masked Maxwellian Seeding
# ------------------------------------------------------------------------------

@kernel function _gpu_gather_compact_blocks_kernel!(
        dst_f, dst_f0, dst_coords,
        @Const(src_f), @Const(src_f0), @Const(src_coords), @Const(keep),
        Pv::Int, nsp::Int,
    )
    k_lin, dst_b = @index(Global, NTuple)
    @inbounds begin
        src_b = Int(keep[dst_b])
        if k_lin == 1
            for d in 1:6
                dst_coords[d, dst_b] = src_coords[d, src_b]
            end
        end
        pv2 = Pv * Pv
        pv3 = pv2 * Pv
        sp = (k_lin - 1) ÷ pv3 + 1
        rem0 = (k_lin - 1) % pv3
        δ = rem0 ÷ pv2 + 1
        rem1 = rem0 % pv2
        γ = rem1 ÷ Pv + 1
        β = rem1 % Pv + 1
        dst_f[β, γ, δ, sp, dst_b] = src_f[β, γ, δ, sp, src_b]
        dst_f0[β, γ, δ, sp, dst_b] = src_f0[β, γ, δ, sp, src_b]
    end
end

@kernel function _gpu_copy_back_blocks_kernel!(
        dst_f, dst_f0, dst_coords,
        @Const(tmp_f), @Const(tmp_f0), @Const(tmp_coords),
        Pv::Int,
    )
    k_lin, b = @index(Global, NTuple)
    @inbounds begin
        if k_lin == 1
            for d in 1:6
                dst_coords[d, b] = tmp_coords[d, b]
            end
        end
        pv2 = Pv * Pv
        pv3 = pv2 * Pv
        sp = (k_lin - 1) ÷ pv3 + 1
        rem0 = (k_lin - 1) % pv3
        δ = rem0 ÷ pv2 + 1
        rem1 = rem0 % pv2
        γ = rem1 ÷ Pv + 1
        β = rem1 % Pv + 1
        dst_f[β, γ, δ, sp, b] = tmp_f[β, γ, δ, sp, b]
        dst_f0[β, γ, δ, sp, b] = tmp_f0[β, γ, δ, sp, b]
    end
end

function _gpu_compact_patch!(patch::PhasePatch{ND, FT}, keep::Vector{Int}, periodic_v::Bool) where {ND, FT}
    n_new = length(keep)
    if n_new == 0
        patch.n_active = 0
        _build_patch_neighbors!(patch, periodic_v)
        return nothing
    end
    n_new == patch.n_active && all(i -> keep[i] == i, 1:n_new) && begin
        _build_patch_neighbors!(patch, periodic_v)
        return nothing
    end
    b = patch.backend
    Pv = patch.Pv
    nsp = patch.P^ND
    n_blk = Pv * Pv * Pv * nsp
    keep_dev = Adapt.adapt(b, Int32.(keep))
    tmp_f = KernelAbstractions.allocate(b, FT, Pv, Pv, Pv, nsp, n_new)
    tmp_f0 = KernelAbstractions.allocate(b, FT, Pv, Pv, Pv, nsp, n_new)
    tmp_coords = KernelAbstractions.allocate(b, Int32, 6, n_new)
    _gpu_gather_compact_blocks_kernel!(b)(
        tmp_f, tmp_f0, tmp_coords, patch.f, patch.f0, patch.block_coords, keep_dev, Pv, nsp;
        ndrange = (n_blk, n_new),
    )
    _gpu_copy_back_blocks_kernel!(b)(
        patch.f, patch.f0, patch.block_coords, tmp_f, tmp_f0, tmp_coords, Pv;
        ndrange = (n_blk, n_new),
    )
    KernelAbstractions.synchronize(b)
    patch.n_active = n_new
    _build_patch_neighbors!(patch, periodic_v)
    return nothing
end

@kernel function _gpu_face_peaks_kernel!(
        face_max, @Const(f), ::Val{Pv}, ::Val{Nsp},
    ) where {Pv, Nsp}
    b = @index(Global)
    @inbounds begin
        FT = eltype(f)
        m_xp = f[Pv, 1, 1, 1, b]
        m_xm = f[1, 1, 1, 1, b]
        m_yp = f[1, Pv, 1, 1, b]
        m_ym = f[1, 1, 1, 1, b]
        m_zp = f[1, 1, Pv, 1, b]
        m_zm = f[1, 1, 1, 1, b]
        for sp in 1:Nsp
            for δ in 1:Pv, γ in 1:Pv
                m_xp = max(m_xp, f[Pv, γ, δ, sp, b])
                m_xm = max(m_xm, f[1, γ, δ, sp, b])
            end
            for δ in 1:Pv, β in 1:Pv
                m_yp = max(m_yp, f[β, Pv, δ, sp, b])
                m_ym = max(m_ym, f[β, 1, δ, sp, b])
            end
            for γ in 1:Pv, β in 1:Pv
                m_zp = max(m_zp, f[β, γ, Pv, sp, b])
                m_zm = max(m_zm, f[β, γ, 1, sp, b])
            end
        end
        face_max[1, b] = m_xp
        face_max[2, b] = m_xm
        face_max[3, b] = m_yp
        face_max[4, b] = m_ym
        face_max[5, b] = m_zp
        face_max[6, b] = m_zm
    end
end

@kernel function _gpu_zero_block_range_kernel!(f, f0, offset::Int, Pv::Int)
    k_lin, idx = @index(Global, NTuple)
    @inbounds begin
        bn = offset + idx
        pv2 = Pv * Pv
        pv3 = pv2 * Pv
        sp = (k_lin - 1) ÷ pv3 + 1
        rem0 = (k_lin - 1) % pv3
        δ = rem0 ÷ pv2 + 1
        rem1 = rem0 % pv2
        γ = rem1 ÷ Pv + 1
        β = rem1 % Pv + 1
        FT = eltype(f)
        f[β, γ, δ, sp, bn] = zero(FT)
        f0[β, γ, δ, sp, bn] = zero(FT)
    end
end

function _gpu_activate_halo_blocks!(
        ps::PhaseSpaceLevel{ND, FT},
        grid::DGGrid{ND};
        f_spawn::Real = 1.0e-7,
    )::Int where {ND, FT}
    nvx, nvy, nvz = grid.Nv
    P, Pv = grid.P, grid.Pv
    nsp = P^ND
    thresh = FT(f_spawn)
    total_spawned = 0
    v_off = 2 * ND

    for patch in values(ps.patches)
        patch.sparse || continue
        n_act = patch.n_active
        n_act == 0 && continue
        b = patch.backend

        face_max_dev = KernelAbstractions.allocate(b, FT, 6, n_act)
        _gpu_face_peaks_kernel!(b)(face_max_dev, patch.f, Val(Pv), Val(nsp); ndrange = n_act)
        KernelAbstractions.synchronize(b)

        face_max_h = Array(face_max_dev)
        coords_h = Array(@view(patch.block_coords[:, 1:n_act]))
        nbrs_h = Array(@view(patch.neighbors[:, 1:n_act]))

        active_set = Set{NTuple{6, Int32}}()
        sizehint!(active_set, n_act)
        @inbounds for i in 1:n_act
            push!(active_set, (coords_h[1, i], coords_h[2, i], coords_h[3, i], coords_h[4, i], coords_h[5, i], coords_h[6, i]))
        end

        reqs = Set{NTuple{6, Int32}}()
        @inbounds for i in 1:n_act
            ci, cj, ck = coords_h[1, i], coords_h[2, i], coords_h[3, i]
            ivx, ivy, ivz = coords_h[4, i], coords_h[5, i], coords_h[6, i]
            if nbrs_h[v_off + 1, i] == 0 && ivx < nvx && face_max_h[1, i] > thresh
                t = (ci, cj, ck, ivx + Int32(1), ivy, ivz)
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs_h[v_off + 2, i] == 0 && ivx > 1 && face_max_h[2, i] > thresh
                t = (ci, cj, ck, ivx - Int32(1), ivy, ivz)
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs_h[v_off + 3, i] == 0 && ivy < nvy && face_max_h[3, i] > thresh
                t = (ci, cj, ck, ivx, ivy + Int32(1), ivz)
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs_h[v_off + 4, i] == 0 && ivy > 1 && face_max_h[4, i] > thresh
                t = (ci, cj, ck, ivx, ivy - Int32(1), ivz)
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs_h[v_off + 5, i] == 0 && ivz < nvz && face_max_h[5, i] > thresh
                t = (ci, cj, ck, ivx, ivy, ivz + Int32(1))
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs_h[v_off + 6, i] == 0 && ivz > 1 && face_max_h[6, i] > thresh
                t = (ci, cj, ck, ivx, ivy, ivz - Int32(1))
                t ∉ active_set && push!(reqs, t)
            end
        end

        isempty(reqs) && continue
        n_add = length(reqs)
        ensure_patch_capacity!(patch, n_act + n_add)
        new_coords_h = Matrix{Int32}(undef, 6, n_add)
        added = 0
        for t in reqs
            added += 1
            for d in 1:6
                new_coords_h[d, added] = t[d]
            end
        end
        copyto!(@view(patch.block_coords[:, (n_act + 1):(n_act + n_add)]), Adapt.adapt(b, new_coords_h))
        _gpu_zero_block_range_kernel!(b)(patch.f, patch.f0, n_act, Pv; ndrange = (Pv * Pv * Pv * nsp, n_add))
        KernelAbstractions.synchronize(b)
        patch.n_active = n_act + n_add
        _build_patch_neighbors!(patch, grid.periodic_v)
        total_spawned += n_add
    end
    return total_spawned
end

@kernel function _gpu_block_peaks_kernel!(peaks, @Const(f), n_blk::Int)
    b = @index(Global)
    @inbounds begin
        p = f[1, 1, 1, 1, b]
        base = (b - 1) * n_blk
        for k in 2:n_blk
            p = max(p, f[base + k])
        end
        peaks[b] = p
    end
end

function _gpu_prune_empty_blocks!(
        ps::PhaseSpaceLevel{ND, FT},
        grid::DGGrid{ND};
        f_prune::Real = 1.0e-9,
    )::Int where {ND, FT}
    thresh = FT(f_prune)
    total_pruned = 0
    ndirs = 2 * (ND + 3)
    n_blk = grid.Pv^3 * grid.P^ND

    for patch in values(ps.patches)
        patch.sparse || continue
        n_act = patch.n_active
        n_act == 0 && continue
        b = patch.backend

        peaks_dev = KernelAbstractions.allocate(b, FT, n_act)
        _gpu_block_peaks_kernel!(b)(peaks_dev, patch.f, n_blk; ndrange = n_act)
        KernelAbstractions.synchronize(b)

        peaks = Array(peaks_dev)
        nbrs = Array(@view(patch.neighbors[:, 1:n_act]))
        keep = Int[]
        sizehint!(keep, n_act)
        @inbounds for i in 1:n_act
            if peaks[i] >= thresh
                push!(keep, i)
            else
                has_hot_nbr = false
                for d in 1:ndirs
                    nb = Int(nbrs[d, i])
                    if nb > 0 && peaks[nb] >= thresh
                        has_hot_nbr = true
                        break
                    end
                end
                has_hot_nbr && push!(keep, i)
            end
        end
        n_pruned = n_act - length(keep)
        if n_pruned > 0
            _gpu_compact_patch!(patch, keep, grid.periodic_v)
            total_pruned += n_pruned
        end
    end
    return total_pruned
end

@kernel function _gpu_set_cells_maxwellian_kernel!(
        f, f0, @Const(coords), @Const(blist),
        @Const(n_arr), @Const(ux_arr), @Const(uy_arr), @Const(uz_arr), @Const(vth_arr),
        @Const(cs_arr), pred_fn::F, check_pred::Bool,
        ξv::SVector{Pv, Float64}, vmin::SVector{3, Float64}, dv::SVector{3, Float64},
        ::Type{FT}, nsp::Int,
    ) where {Pv, FT, F}
    β, γ, δ, sp_idx_group = @index(Global, NTuple)
    @inbounds begin
        sp = (sp_idx_group - 1) % nsp + 1
        idx = (sp_idx_group - 1) ÷ nsp + 1
        b = blist === nothing ? idx : Int(blist[idx])

        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        do_cell = !check_pred || pred_fn(cs_arr[ci, cj, ck, 1])
        if do_cell
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
            nv = max(0.0, Float64(n_arr[ci, cj, ck, sp]))
            ux = Float64(ux_arr[ci, cj, ck, sp])
            uy = Float64(uy_arr[ci, cj, ck, sp])
            uz = Float64(uz_arr[ci, cj, ck, sp])
            vt = max(1.0e-12, Float64(vth_arr[ci, cj, ck, sp]))
            norm_c = nv / ((2.0 * pi * vt * vt)^1.5)
            inv_2vt2 = inv(2.0 * vt * vt)
            vx = vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5)
            vy = vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
            vz = vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
            val = FT(norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vt2))
            f[β, γ, δ, sp, b] = val
            f0[β, γ, δ, sp, b] = val
        end
    end
end

function _gpu_set_cells_maxwellian!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{ND},
        n_mf::AMReX.JlMultiFab,
        ux_mf::AMReX.JlMultiFab,
        uy_mf::AMReX.JlMultiFab,
        uz_mf::AMReX.JlMultiFab,
        vth_mf::AMReX.JlMultiFab,
        cell_status_mf::AMReX.JliMultiFab,
        pred_fn::F;
        f_thresh::Real = 1.0e-7,
    ) where {ND, FT, P, Pv, F}
    _ = basis_x
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    nvx, nvy, nvz = grid.Nv
    vmin = SVector{3, Float64}(grid.vmin)
    dv = SVector{3, Float64}(grid.dv)
    nn = P^ND
    thresh = Float64(f_thresh)

    patch_list = ps.patch_list
    isempty(patch_list) && return nothing
    backend = patch_list[1].backend
    is_native_gpu = grid.is_gpu

    n_views = is_native_gpu ? _mf_patch_views(n_mf) : _stage_mf_to_backend(n_mf, backend, Float64)
    ux_views = is_native_gpu ? _mf_patch_views(ux_mf) : _stage_mf_to_backend(ux_mf, backend, Float64)
    uy_views = is_native_gpu ? _mf_patch_views(uy_mf) : _stage_mf_to_backend(uy_mf, backend, Float64)
    uz_views = is_native_gpu ? _mf_patch_views(uz_mf) : _stage_mf_to_backend(uz_mf, backend, Float64)
    vt_views = is_native_gpu ? _mf_patch_views(vth_mf) : _stage_mf_to_backend(vth_mf, backend, Float64)
    cs_views = is_native_gpu ? _mf_patch_views(cell_status_mf) : _stage_imf_to_backend(cell_status_mf, backend)

    any_sparse = any(p -> p.sparse, patch_list)
    if any_sparse
        # Copy MultiFab moments to pinned host buffers to determine active block coordinates
        host_n = is_native_gpu ? AMReX.copy_mf_to_host!(AMReX.pinned_multifab(n_mf), n_mf; nghost = 0) : n_mf
        host_ux = is_native_gpu ? AMReX.copy_mf_to_host!(AMReX.pinned_multifab(ux_mf), ux_mf; nghost = 0) : ux_mf
        host_uy = is_native_gpu ? AMReX.copy_mf_to_host!(AMReX.pinned_multifab(uy_mf), uy_mf; nghost = 0) : uy_mf
        host_uz = is_native_gpu ? AMReX.copy_mf_to_host!(AMReX.pinned_multifab(uz_mf), uz_mf; nghost = 0) : uz_mf
        host_vt = is_native_gpu ? AMReX.copy_mf_to_host!(AMReX.pinned_multifab(vth_mf), vth_mf; nghost = 0) : vth_mf
        host_cs = is_native_gpu ? AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(cell_status_mf), cell_status_mf; nghost = 0) : cell_status_mf

        AMReX.each_fab(host_n) do mfi, vbx, n_arr
            gid = Int(AMReX.index(mfi))
            patch = ps.patches[gid]
            b = patch.backend
            if !patch.sparse
                patch.n_active == 0 && return
                _with_gpu_stream(grid; sync_on_exit = false) do
                    _gpu_set_cells_maxwellian_kernel!(b)(
                        patch.f, patch.f0, patch.block_coords, nothing,
                        n_views[gid], ux_views[gid], uy_views[gid], uz_views[gid], vt_views[gid],
                        cs_views[gid], pred_fn, true, ξv, vmin, dv, FT, nn;
                        ndrange = (Pv, Pv, Pv, nn * patch.n_active),
                    )
                end
                return
            end
            ux_arr = AMReX.array4(host_ux, mfi)
            uy_arr = AMReX.array4(host_uy, mfi)
            uz_arr = AMReX.array4(host_uz, mfi)
            vth_arr = AMReX.array4(host_vt, mfi)
            cs_arr = AMReX.iarray4(host_cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)

            n_act0 = patch.n_active
            coords_h = n_act0 > 0 ? Array(@view(patch.block_coords[:, 1:n_act0])) : zeros(Int32, 6, 0)
            bmap = Dict{NTuple{6, Int32}, Int}()
            sizehint!(bmap, n_act0)
            @inbounds for idx in 1:n_act0
                bmap[(coords_h[1, idx], coords_h[2, idx], coords_h[3, idx], coords_h[4, idx], coords_h[5, idx], coords_h[6, idx])] = idx
            end

            target_blocks = Int[]
            new_coords = NTuple{6, Int32}[]
            for k in rz, j in ry, i in rx
                pred_fn(cs_arr[i, j, k, 1]) || continue
                nv_max = 0.0; vt_max = 1.0e-12
                ux_m = 0.0; uy_m = 0.0; uz_m = 0.0
                @inbounds for sp in 1:nn
                    nv_max = max(nv_max, Float64(n_arr[i, j, k, sp]))
                    vt_max = max(vt_max, Float64(vth_arr[i, j, k, sp]))
                    ux_m += Float64(ux_arr[i, j, k, sp])
                    uy_m += Float64(uy_arr[i, j, k, sp])
                    uz_m += Float64(uz_arr[i, j, k, sp])
                end
                inv_nn = inv(Float64(nn))
                ux_m *= inv_nn; uy_m *= inv_nn; uz_m *= inv_nn
                norm_m = nv_max / ((2.0 * pi * vt_max * vt_max)^1.5)
                inv_2vt2_m = inv(2.0 * vt_max * vt_max)

                core_v = Set{NTuple{3, Int}}()
                for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                    vxc = vmin[1] + (ivx - 0.5) * dv[1]
                    vyc = vmin[2] + (ivy - 0.5) * dv[2]
                    vzc = vmin[3] + (ivz - 0.5) * dv[3]
                    if norm_m * exp(-((vxc - ux_m)^2 + (vyc - uy_m)^2 + (vzc - uz_m)^2) * inv_2vt2_m) >= thresh
                        push!(core_v, (ivx, ivy, ivz))
                    end
                end
                req_v = Set{NTuple{3, Int}}()
                for (ivx, ivy, ivz) in core_v
                    push!(req_v, (ivx, ivy, ivz))
                    ivx < nvx && push!(req_v, (ivx + 1, ivy, ivz))
                    ivx > 1   && push!(req_v, (ivx - 1, ivy, ivz))
                    ivy < nvy && push!(req_v, (ivx, ivy + 1, ivz))
                    ivy > 1   && push!(req_v, (ivx, ivy - 1, ivz))
                    ivz < nvz && push!(req_v, (ivx, ivy, ivz + 1))
                    ivz > 1   && push!(req_v, (ivx, ivy, ivz - 1))
                end

                for (ivx, ivy, ivz) in req_v
                    key = (Int32(i), Int32(j), Int32(k), Int32(ivx), Int32(ivy), Int32(ivz))
                    idx = get(bmap, key, 0)
                    if idx == 0
                        idx = n_act0 + length(new_coords) + 1
                        push!(new_coords, key)
                        bmap[key] = idx
                    end
                    push!(target_blocks, idx)
                end
            end

            if !isempty(new_coords)
                n_add = length(new_coords)
                ensure_patch_capacity!(patch, n_act0 + n_add)
                add_mat = Matrix{Int32}(undef, 6, n_add)
                @inbounds for q in 1:n_add, d in 1:6
                    add_mat[d, q] = new_coords[q][d]
                end
                copyto!(@view(patch.block_coords[:, (n_act0 + 1):(n_act0 + n_add)]), Adapt.adapt(b, add_mat))
                patch.n_active = n_act0 + n_add
                _build_patch_neighbors!(patch, grid.periodic_v)
            end
            if !isempty(target_blocks)
                blist_dev = Adapt.adapt(b, Int32.(target_blocks))
                _with_gpu_stream(grid; sync_on_exit = false) do
                    _gpu_set_cells_maxwellian_kernel!(b)(
                        patch.f, patch.f0, patch.block_coords, blist_dev,
                        n_views[gid], ux_views[gid], uy_views[gid], uz_views[gid], vt_views[gid],
                        cs_views[gid], pred_fn, false, ξv, vmin, dv, FT, nn;
                        ndrange = (Pv, Pv, Pv, nn * length(target_blocks)),
                    )
                end
            end
        end
    else
        _with_gpu_stream(grid; sync_on_exit = false) do
            for patch in patch_list
                patch.n_active == 0 && continue
                gid = patch.gid
                _gpu_set_cells_maxwellian_kernel!(patch.backend)(
                    patch.f, patch.f0, patch.block_coords, nothing,
                    n_views[gid], ux_views[gid], uy_views[gid], uz_views[gid], vt_views[gid],
                    cs_views[gid], pred_fn, true, ξv, vmin, dv, FT, nn;
                    ndrange = (Pv, Pv, Pv, nn * patch.n_active),
                )
            end
        end
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

# ------------------------------------------------------------------------------
# Atomic-Free CSR / Dense Moment Kernels
# ------------------------------------------------------------------------------

const _MOMENT_WG = 64

@kernel function _gpu_moments_csr_wg_kernel!(
        n_arr, ux_arr, uy_arr, uz_arr,
        @Const(f), @Const(coords), @Const(cell_offsets), @Const(cell_blocks),
        sparse::Bool,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nv_tot::Int, n_sp_cells::Int, nn::Int,
        ξv::SVector{Pv, Float64}, wv::SVector{Pv, Float64},
        vmin::SVector{3, Float64}, dv::SVector{3, Float64},
        vol_v::Float64, floor_val::Float64,
    ) where {Pv}
    tid = @index(Local)
    ig = @index(Group)
    smem = @localmem Float64 (4, _MOMENT_WG)

    @inbounds begin
        sp = (ig - 1) % nn + 1
        ic = (ig - 1) ÷ nn + 1

        lo = sparse ? cell_offsets[ic] : 1
        hi = sparse ? (cell_offsets[ic + 1] - 1) : nv_tot
        n_b_cell = max(0, hi - lo + 1)

        s0 = 0.0; s1x = 0.0; s1y = 0.0; s1z = 0.0
        pv2 = Pv * Pv
        total_items = n_b_cell * pv2
        dvx, dvy, dvz = dv[1], dv[2], dv[3]

        item = tid
        while item <= total_items
            ib = (item - 1) ÷ pv2 + 1
            gd = (item - 1) % pv2
            γ = gd % Pv + 1
            δ = gd ÷ Pv + 1

            b = sparse ? cell_blocks[lo + ib - 1] : (ic + (ib - 1) * n_sp_cells)
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
            vx_off = vmin[1] + dvx * (ivx - 1)
            vy = vmin[2] + dvy * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
            vz = vmin[3] + dvz * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
            wgd = wv[γ] * wv[δ]

            t0 = 0.0; tx = 0.0
            for β in 1:Pv
                fv = Float64(f[β, γ, δ, sp, b]) * wv[β]
                vx = vx_off + dvx * (ξv[β] + 1.0) * 0.5
                t0 += fv
                tx += fv * vx
            end
            s0 += wgd * t0
            s1x += wgd * tx
            s1y += wgd * vy * t0
            s1z += wgd * vz * t0

            item += _MOMENT_WG
        end

        smem[1, tid] = s0
        smem[2, tid] = s1x
        smem[3, tid] = s1y
        smem[4, tid] = s1z
        @synchronize()

        stride = _MOMENT_WG ÷ 2
        while stride >= 1
            if tid <= stride
                smem[1, tid] += smem[1, tid + stride]
                smem[2, tid] += smem[2, tid + stride]
                smem[3, tid] += smem[3, tid + stride]
                smem[4, tid] += smem[4, tid + stride]
            end
            @synchronize()
            stride ÷= 2
        end

        if tid == 1
            ci, cj, ck = _gpu_decode_cell_ijk(ic, rx, ry, rz)
            nval = vol_v * smem[1, 1]
            inv_n = inv(max(nval, floor_val))
            n_arr[ci, cj, ck, sp] = nval
            ux_arr[ci, cj, ck, sp] = vol_v * smem[2, 1] * inv_n
            uy_arr[ci, cj, ck, sp] = vol_v * smem[3, 1] * inv_n
            uz_arr[ci, cj, ck, sp] = vol_v * smem[4, 1] * inv_n
        end
    end
end

function _gpu_compute_moments!(
        fields::DGHybridFields{ND},
        ps::PhaseSpaceLevel{ND, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        n_floor::Real = 1.0e-4,
        src_field::Symbol = :f,
    ) where {ND, FT, Pv}
    L = ps.lev + 1
    nn = fields.n_nodes
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    wv = SVector{Pv, Float64}(basis_v.w)
    vmin = SVector{3, Float64}(grid.vmin)
    dv = SVector{3, Float64}(grid.dv)
    floor_val = Float64(n_floor)

    patch_list = ps.patch_list
    isempty(patch_list) && return nothing
    backend = patch_list[1].backend
    is_native_gpu = grid.is_gpu

    n_views = is_native_gpu ? _mf_patch_views(fields.n[L]) : _stage_mf_to_backend(fields.n[L], backend, Float64)
    ux_views = is_native_gpu ? _mf_patch_views(fields.ux[L]) : _stage_mf_to_backend(fields.ux[L], backend, Float64)
    uy_views = is_native_gpu ? _mf_patch_views(fields.uy[L]) : _stage_mf_to_backend(fields.uy[L], backend, Float64)
    uz_views = is_native_gpu ? _mf_patch_views(fields.uz[L]) : _stage_mf_to_backend(fields.uz[L], backend, Float64)

    _with_gpu_stream(grid; sync_on_exit = false) do
        for patch in patch_list
            gid = patch.gid
            n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
            n_sp_cells == 0 && continue
            nv_tot = prod(patch.Nv)
            f = _patch_buf(patch, src_field)
            _gpu_moments_csr_wg_kernel!(patch.backend, _MOMENT_WG)(
                n_views[gid], ux_views[gid], uy_views[gid], uz_views[gid],
                f, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
                patch.sparse, patch.rx, patch.ry, patch.rz, nv_tot, n_sp_cells, nn,
                ξv, wv, vmin, dv, vol_v, floor_val;
                ndrange = _MOMENT_WG * nn * n_sp_cells,
            )
        end
    end
    if !is_native_gpu
        KernelAbstractions.synchronize(backend)
        _copy_dev_mf_views_back!(fields.n[L], n_views)
        _copy_dev_mf_views_back!(fields.ux[L], ux_views)
        _copy_dev_mf_views_back!(fields.uy[L], uy_views)
        _copy_dev_mf_views_back!(fields.uz[L], uz_views)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Multi-Species & Pressure Tensor GPU Kernels
# ------------------------------------------------------------------------------

@kernel function _gpu_accum_multispecies_mf_kernel!(
        @Const(n_tot_d), @Const(ux_tot_d), @Const(uy_tot_d), @Const(uz_tot_d),
        @Const(ns_d), @Const(uxs_d), @Const(uys_d), @Const(uzs_d),
        Zs::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = n_tot_d.n_fabs
        if n_fabs > 0
            mnz = n_tot_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e_nt = n_tot_d.entries[fab]
                nx = Int(e_nt.valid_dims[1]); ny = Int(e_nt.valid_dims[2]); nz = Int(e_nt.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e_nt.valid_lo[1]) + i0 - 1
                    j = Int(e_nt.valid_lo[2]) + j0 - 1
                    k = Int(e_nt.valid_lo[3]) + k_loc
                    nt = e_nt.arr
                    uxt = ux_tot_d.entries[fab].arr
                    uyt = uy_tot_d.entries[fab].arr
                    uzt = uz_tot_d.entries[fab].arr
                    nsa = ns_d.entries[fab].arr
                    uxsa = uxs_d.entries[fab].arr
                    uysa = uys_d.entries[fab].arr
                    uzsa = uzs_d.entries[fab].arr
                    for c in 1:nn
                        zn = Zs * nsa[i, j, k, c]
                        nt[i, j, k, c] += zn
                        uxt[i, j, k, c] += zn * uxsa[i, j, k, c]
                        uyt[i, j, k, c] += zn * uysa[i, j, k, c]
                        uzt[i, j, k, c] += zn * uzsa[i, j, k, c]
                    end
                end
            end
        end
    end
end

@kernel function _gpu_finalize_multispecies_mf_kernel!(
        @Const(n_d), @Const(ux_d), @Const(uy_d), @Const(uz_d),
        @Const(nt_d), @Const(uxt_d), @Const(uyt_d), @Const(uzt_d),
        nf::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = n_d.n_fabs
        if n_fabs > 0
            mnz = n_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e_n = n_d.entries[fab]
                nx = Int(e_n.valid_dims[1]); ny = Int(e_n.valid_dims[2]); nz = Int(e_n.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e_n.valid_lo[1]) + i0 - 1
                    j = Int(e_n.valid_lo[2]) + j0 - 1
                    k = Int(e_n.valid_lo[3]) + k_loc
                    na = e_n.arr
                    uxa = ux_d.entries[fab].arr
                    uya = uy_d.entries[fab].arr
                    uza = uz_d.entries[fab].arr
                    nt = nt_d.entries[fab].arr
                    uxt = uxt_d.entries[fab].arr
                    uyt = uyt_d.entries[fab].arr
                    uzt = uzt_d.entries[fab].arr
                    for c in 1:nn
                        nv = nt[i, j, k, c]
                        inv_n = inv(max(nv, nf))
                        na[i, j, k, c] = nv
                        uxa[i, j, k, c] = uxt[i, j, k, c] * inv_n
                        uya[i, j, k, c] = uyt[i, j, k, c] * inv_n
                        uza[i, j, k, c] = uzt[i, j, k, c] * inv_n
                    end
                end
            end
        end
    end
end

function _gpu_compute_multispecies_moments!(
        fields::DGHybridFields{ND},
        ms::MultiSpeciesState{ND, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        lev::Int = 0;
        n_floor::Real = 1.0e-4,
    ) where {ND, FT, Pv}
    L = lev + 1
    nn = fields.n_nodes
    nf = Float64(n_floor)

    n_tot = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
    ux_tot = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
    uy_tot = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
    uz_tot = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)

    isempty(ms.phases[1][L].patch_list) && return nothing
    backend = ms.phases[1][L].patch_list[1].backend

    GC.@preserve n_tot ux_tot uy_tot uz_tot begin
        _with_gpu_stream(grid; sync_on_exit = true) do
            AMReX.set_val!(fields.n[L], 0.0)
            AMReX.set_val!(fields.ux[L], 0.0)
            AMReX.set_val!(fields.uy[L], 0.0)
            AMReX.set_val!(fields.uz[L], 0.0)

            n_tot_d = _mf_desc(n_tot)
            ux_tot_d = _mf_desc(ux_tot)
            uy_tot_d = _mf_desc(uy_tot)
            uz_tot_d = _mf_desc(uz_tot)
            mx, my, mz = _mf_max_fab_dims(n_tot)
            n_fabs = n_tot_d.n_fabs
            if n_fabs > 0
                wg = _choose_wg(mx, my, mz)
                ndr = (mx, my, mz * n_fabs)
                for (s, sp_info) in enumerate(ms.species)
                    _gpu_compute_moments!(fields, ms.phases[s][L], basis_v, grid; n_floor = nf)
                    AMReX.copy!(ms.n_s[s][L], fields.n[L], 0, 0, nn, 0)
                    AMReX.copy!(ms.ux_s[s][L], fields.ux[L], 0, 0, nn, 0)
                    AMReX.copy!(ms.uy_s[s][L], fields.uy[L], 0, 0, nn, 0)
                    AMReX.copy!(ms.uz_s[s][L], fields.uz[L], 0, 0, nn, 0)
                    _gpu_accum_multispecies_mf_kernel!(backend, wg)(
                        n_tot_d, ux_tot_d, uy_tot_d, uz_tot_d,
                        _mf_desc(ms.n_s[s][L]), _mf_desc(ms.ux_s[s][L]),
                        _mf_desc(ms.uy_s[s][L]), _mf_desc(ms.uz_s[s][L]),
                        Float64(sp_info.charge), nn;
                        ndrange = ndr,
                    )
                end
                _gpu_finalize_multispecies_mf_kernel!(backend, wg)(
                    _mf_desc(fields.n[L]), _mf_desc(fields.ux[L]),
                    _mf_desc(fields.uy[L]), _mf_desc(fields.uz[L]),
                    n_tot_d, ux_tot_d, uy_tot_d, uz_tot_d, nf, nn;
                    ndrange = ndr,
                )
            end
        end
    end
    return nothing
end

@kernel function _gpu_accum_pressure_csr_kernel!(
        rho_arr, mx_arr, my_arr, mz_arr,
        pxx_arr, pyy_arr, pzz_arr, pxy_arr, pxz_arr, pyz_arr,
        @Const(f), @Const(coords), @Const(cell_offsets), @Const(cell_blocks),
        sparse::Bool,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nv_tot::Int, n_sp_cells::Int, nn::Int,
        ξv::SVector{Pv, Float64}, wv::SVector{Pv, Float64},
        vmin::SVector{3, Float64}, dv::SVector{3, Float64},
        mv_w::Float64,
    ) where {Pv}
    tid = @index(Local)
    ig = @index(Group)
    smem = @localmem Float64 (10, _MOMENT_WG)

    @inbounds begin
        sp = (ig - 1) % nn + 1
        ic = (ig - 1) ÷ nn + 1
        lo = sparse ? cell_offsets[ic] : 1
        hi = sparse ? (cell_offsets[ic + 1] - 1) : nv_tot
        n_b_cell = max(0, hi - lo + 1)

        m0 = 0.0; m1x = 0.0; m1y = 0.0; m1z = 0.0
        m2xx = 0.0; m2yy = 0.0; m2zz = 0.0
        m2xy = 0.0; m2xz = 0.0; m2yz = 0.0
        pv2 = Pv * Pv
        total_items = n_b_cell * pv2
        dvx, dvy, dvz = dv[1], dv[2], dv[3]

        item = tid
        while item <= total_items
            ib = (item - 1) ÷ pv2 + 1
            gd = (item - 1) % pv2
            γ = gd % Pv + 1
            δ = gd ÷ Pv + 1

            b = sparse ? cell_blocks[lo + ib - 1] : (ic + (ib - 1) * n_sp_cells)
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
            vx_off = vmin[1] + dvx * (ivx - 1)
            vy = vmin[2] + dvy * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
            vz = vmin[3] + dvz * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
            wgd = wv[γ] * wv[δ]

            t0 = 0.0; tx = 0.0; txx = 0.0
            for β in 1:Pv
                wβ = Float64(f[β, γ, δ, sp, b]) * wv[β]
                vx = vx_off + dvx * (ξv[β] + 1.0) * 0.5
                t0 += wβ
                tx += wβ * vx
                txx += wβ * vx * vx
            end
            m0 += wgd * t0
            m1x += wgd * tx
            m1y += wgd * vy * t0
            m1z += wgd * vz * t0
            m2xx += wgd * txx
            m2yy += wgd * vy * vy * t0
            m2zz += wgd * vz * vz * t0
            m2xy += wgd * vy * tx
            m2xz += wgd * vz * tx
            m2yz += wgd * vy * vz * t0
            item += _MOMENT_WG
        end

        smem[1, tid] = m0
        smem[2, tid] = m1x
        smem[3, tid] = m1y
        smem[4, tid] = m1z
        smem[5, tid] = m2xx
        smem[6, tid] = m2yy
        smem[7, tid] = m2zz
        smem[8, tid] = m2xy
        smem[9, tid] = m2xz
        smem[10, tid] = m2yz
        @synchronize()

        stride = _MOMENT_WG ÷ 2
        while stride >= 1
            if tid <= stride
                for c in 1:10
                    smem[c, tid] += smem[c, tid + stride]
                end
            end
            @synchronize()
            stride ÷= 2
        end

        if tid == 1
            ci, cj, ck = _gpu_decode_cell_ijk(ic, rx, ry, rz)
            rho_arr[ci, cj, ck, sp] += mv_w * smem[1, 1]
            mx_arr[ci, cj, ck, sp] += mv_w * smem[2, 1]
            my_arr[ci, cj, ck, sp] += mv_w * smem[3, 1]
            mz_arr[ci, cj, ck, sp] += mv_w * smem[4, 1]
            pxx_arr[ci, cj, ck, sp] += mv_w * smem[5, 1]
            pyy_arr[ci, cj, ck, sp] += mv_w * smem[6, 1]
            pzz_arr[ci, cj, ck, sp] += mv_w * smem[7, 1]
            pxy_arr[ci, cj, ck, sp] += mv_w * smem[8, 1]
            pxz_arr[ci, cj, ck, sp] += mv_w * smem[9, 1]
            pyz_arr[ci, cj, ck, sp] += mv_w * smem[10, 1]
        end
    end
end

@kernel function _gpu_finalize_pressure_mf_kernel!(
        @Const(rho_d), @Const(mx_d), @Const(my_d), @Const(mz_d),
        @Const(pxx_d), @Const(pyy_d), @Const(pzz_d),
        @Const(pxy_d), @Const(pxz_d), @Const(pyz_d),
        nf::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = rho_d.n_fabs
        if n_fabs > 0
            mnz = rho_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e_r = rho_d.entries[fab]
                nx = Int(e_r.valid_dims[1]); ny = Int(e_r.valid_dims[2]); nz = Int(e_r.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e_r.valid_lo[1]) + i0 - 1
                    j = Int(e_r.valid_lo[2]) + j0 - 1
                    k = Int(e_r.valid_lo[3]) + k_loc
                    rho_a = e_r.arr
                    mx_a = mx_d.entries[fab].arr
                    my_a = my_d.entries[fab].arr
                    mz_a = mz_d.entries[fab].arr
                    pxx_a = pxx_d.entries[fab].arr
                    pyy_a = pyy_d.entries[fab].arr
                    pzz_a = pzz_d.entries[fab].arr
                    pxy_a = pxy_d.entries[fab].arr
                    pxz_a = pxz_d.entries[fab].arr
                    pyz_a = pyz_d.entries[fab].arr
                    for c in 1:nn
                        r = rho_a[i, j, k, c]
                        inv_r = r > nf ? inv(r) : 0.0
                        mx = mx_a[i, j, k, c]; my = my_a[i, j, k, c]; mz = mz_a[i, j, k, c]
                        pxx_a[i, j, k, c] = max(0.0, pxx_a[i, j, k, c] - mx * mx * inv_r)
                        pyy_a[i, j, k, c] = max(0.0, pyy_a[i, j, k, c] - my * my * inv_r)
                        pzz_a[i, j, k, c] = max(0.0, pzz_a[i, j, k, c] - mz * mz * inv_r)
                        pxy_a[i, j, k, c] = pxy_a[i, j, k, c] - mx * my * inv_r
                        pxz_a[i, j, k, c] = pxz_a[i, j, k, c] - mx * mz * inv_r
                        pyz_a[i, j, k, c] = pyz_a[i, j, k, c] - my * mz * inv_r
                    end
                end
            end
        end
    end
end

function _gpu_compute_pressure_moments!(
        rho_mf::AMReX.JlMultiFab,
        mx_mf::AMReX.JlMultiFab,
        my_mf::AMReX.JlMultiFab,
        mz_mf::AMReX.JlMultiFab,
        pxx_mf::AMReX.JlMultiFab,
        pyy_mf::AMReX.JlMultiFab,
        pzz_mf::AMReX.JlMultiFab,
        pxy_mf::AMReX.JlMultiFab,
        pxz_mf::AMReX.JlMultiFab,
        pyz_mf::AMReX.JlMultiFab,
        sim,
        lev::Int = 0;
        n_floor::Real = sim.n_floor,
    )
    L = lev + 1
    grid = sim.grid
    Pv = grid.Pv
    nn = grid.P^ndim_spatial(grid)
    nf = Float64(n_floor)
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    ξv = SVector{Pv, Float64}(sim.basis_v.ξ)
    wv = SVector{Pv, Float64}(sim.basis_v.w)
    vmin = SVector{3, Float64}(grid.vmin)
    dv = SVector{3, Float64}(grid.dv)

    ps_first = sim.multispecies !== nothing ? sim.multispecies.phases[1][L] : sim.phase[L]
    isempty(ps_first.patch_list) && return nothing
    backend = ps_first.patch_list[1].backend

    _with_gpu_stream(grid; sync_on_exit = false) do
        for mf in (rho_mf, mx_mf, my_mf, mz_mf, pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf)
            AMReX.set_val!(mf, 0.0)
        end

        rho_v = _mf_patch_views(rho_mf)
        mx_v = _mf_patch_views(mx_mf)
        my_v = _mf_patch_views(my_mf)
        mz_v = _mf_patch_views(mz_mf)
        pxx_v = _mf_patch_views(pxx_mf)
        pyy_v = _mf_patch_views(pyy_mf)
        pzz_v = _mf_patch_views(pzz_mf)
        pxy_v = _mf_patch_views(pxy_mf)
        pxz_v = _mf_patch_views(pxz_mf)
        pyz_v = _mf_patch_views(pyz_mf)

        pairs = sim.multispecies !== nothing ?
            [(sim.multispecies.phases[s][L], Float64(sp_info.mass)) for (s, sp_info) in enumerate(sim.multispecies.species)] :
            [(sim.phase[L], 1.0)]

        for (ps, mass) in pairs
            mv_w = mass * vol_v
            for patch in ps.patch_list
                gid = patch.gid
                n_sp_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
                n_sp_cells == 0 && continue
                nv_tot = prod(patch.Nv)
                _gpu_accum_pressure_csr_kernel!(patch.backend, _MOMENT_WG)(
                    rho_v[gid], mx_v[gid], my_v[gid], mz_v[gid],
                    pxx_v[gid], pyy_v[gid], pzz_v[gid], pxy_v[gid], pxz_v[gid], pyz_v[gid],
                    patch.f, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
                    patch.sparse, patch.rx, patch.ry, patch.rz, nv_tot, n_sp_cells, nn,
                    ξv, wv, vmin, dv, mv_w;
                    ndrange = _MOMENT_WG * nn * n_sp_cells,
                )
            end
        end

        rho_d = _mf_desc(rho_mf)
        if rho_d.n_fabs > 0
            mx_d, my_d, mz_d = _mf_max_fab_dims(rho_mf)
            wg = _choose_wg(mx_d, my_d, mz_d)
            _gpu_finalize_pressure_mf_kernel!(backend, wg)(
                rho_d, _mf_desc(mx_mf), _mf_desc(my_mf), _mf_desc(mz_mf),
                _mf_desc(pxx_mf), _mf_desc(pyy_mf), _mf_desc(pzz_mf),
                _mf_desc(pxy_mf), _mf_desc(pxz_mf), _mf_desc(pyz_mf),
                nf, nn;
                ndrange = (mx_d, my_d, mz_d * rho_d.n_fabs),
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# GPU Positivity-Preserving Limiters (Zhang-Shu, Subcell, Moment-Preserving)
# ------------------------------------------------------------------------------

const _ZS_WG = 64

@kernel function _gpu_zhang_shu_wg_kernel!(
        f,
        wx::SVector{P, FT},
        wv::SVector{Pv, FT},
        eps_t::FT,
        inv_norm::FT,
        ::Val{ND},
    ) where {ND, FT, P, Pv}
    tid = @index(Local)
    b = @index(Group)
    s_sum = @localmem FT _ZS_WG
    s_min = @localmem FT _ZS_WG

    @inbounds begin
        pv2 = Pv * Pv
        pv3 = pv2 * Pv
        nsp = P^ND
        n_blk = nsp * pv3
        base_b = (b - 1) * n_blk

        local_sum = zero(FT)
        local_min = f[base_b + 1]
        k = tid
        while k <= n_blk
            val = f[base_b + k]
            local_min = min(local_min, val)

            sp = (k - 1) ÷ pv3 + 1
            rem0 = (k - 1) % pv3
            δ = rem0 ÷ pv2 + 1
            rem1 = rem0 % pv2
            γ = rem1 ÷ Pv + 1
            β = rem1 % Pv + 1
            ws = _spatial_weight(sp, wx, Val(ND))
            local_sum += val * (wv[β] * wv[γ] * wv[δ] * ws)
            k += _ZS_WG
        end

        s_sum[tid] = local_sum
        s_min[tid] = local_min
        @synchronize()

        stride = _ZS_WG ÷ 2
        while stride >= 1
            if tid <= stride
                s_sum[tid] += s_sum[tid + stride]
                s_min[tid] = min(s_min[tid], s_min[tid + stride])
            end
            @synchronize()
            stride ÷= 2
        end

        f_min = s_min[1]
        if f_min < zero(FT)
            f_bar = s_sum[1] * inv_norm
            theta = if f_bar > zero(FT)
                min(one(FT), f_bar / (f_bar - f_min + eps_t))
            else
                zero(FT)
            end
            k2 = tid
            while k2 <= n_blk
                val = f[base_b + k2]
                f[base_b + k2] = max(zero(FT), theta * (val - f_bar) + f_bar)
                k2 += _ZS_WG
            end
        end
    end
end

function _gpu_zhang_shu_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT};
        eps_tiny::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    wx = basis_x.w
    wv = basis_v.w
    eps_t = FT(eps_tiny)
    inv_norm = FT(1.0 / (2.0^(ND + 3)))
    vnd = Val(ND)
    for patch in ps.patch_list
        n_act = patch.n_active
        n_act == 0 && continue
        _gpu_zhang_shu_wg_kernel!(patch.backend, _ZS_WG)(
            patch.f, wx, wv, eps_t, inv_norm, vnd;
            ndrange = _ZS_WG * n_act,
        )
    end
    return nothing
end

# Static SPD Cholesky solve (N = 4 or 5) safe inside GPU kernels without LAPACK/exceptions
@muladd @inline function _gpu_chol_solve(
        A::SMatrix{N, N, FT},
        b::SVector{N, FT},
    ) where {N, FT}
    L = zero(MMatrix{N, N, FT})
    @inbounds for j in 1:N
        s = A[j, j]
        for k in 1:(j - 1)
            v = L[j, k]
            s -= v * v
        end
        s <= zero(FT) && return (false, zero(SVector{N, FT}))
        d = sqrt(s)
        L[j, j] = d
        inv_d = inv(d)
        for i in (j + 1):N
            t = A[i, j]
            for k in 1:(j - 1)
                t -= L[i, k] * L[j, k]
            end
            L[i, j] = t * inv_d
        end
    end
    y = zero(MVector{N, FT})
    @inbounds for i in 1:N
        s = b[i]
        for k in 1:(i - 1)
            s -= L[i, k] * y[k]
        end
        y[i] = s / L[i, i]
    end
    x = zero(MVector{N, FT})
    @inbounds for i in N:-1:1
        s = y[i]
        for k in (i + 1):N
            s -= L[k, i] * x[k]
        end
        x[i] = s / L[i, i]
    end
    return (true, SVector{N, FT}(x))
end

@muladd @inline function _gpu_mp_try_5!(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        m::SVector{5, FT}, vpv::Val{Pv},
    ) where {FT, Pv}
    tol = FT === Float32 ? FT(5.0e-5) : FT(1.0e-13)
    rtol = tol * m[1]
    lam = zero(SVector{5, FT})
    I5 = SMatrix{5, 5, FT}(1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1)
    for _ in 1:12
        psi, R, J, n_pos = _mp_eval_dual_5(f, base, ξv, wv, s_dv, c0, lam, m, vpv)
        res_inf = max(abs(R[1]), max(abs(R[2]), max(abs(R[3]), max(abs(R[4]), abs(R[5])))))
        if res_inf <= rtol
            stride_z = Pv * Pv
            sx, sy, sz = s_dv[1], s_dv[2], s_dv[3]
            l1, l2, l3, l4, l5 = lam[1], lam[2], lam[3], lam[4], lam[5]
            @inbounds for δ in 1:Pv
                xz = ξv[δ]
                qz = sz * xz * xz - c0
                off_d = base + (δ - 1) * stride_z
                for γ in 1:Pv
                    xy = ξv[γ]
                    qyz = sy * xy * xy + qz
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        xx = ξv[β]
                        val = f[off_gd + β] + (l1 + l2 * xx + l3 * xy + l4 * xz + l5 * (sx * xx * xx + qyz))
                        f[off_gd + β] = val > zero(FT) ? val : zero(FT)
                    end
                end
            end
            return true
        end
        n_pos < 5 && return false
        trJ = J[1, 1] + J[2, 2] + J[3, 3] + J[4, 4] + J[5, 5]
        ok, dlam_pos = _gpu_chol_solve(J + (FT(1.0e-13) * trJ) * I5, R)
        if !ok
            ok, dlam_pos = _gpu_chol_solve(J + (FT(1.0e-9) * trJ) * I5, R)
            ok || return false
        end
        dlam = -dlam_pos
        slope = R[1] * dlam[1] + R[2] * dlam[2] + R[3] * dlam[3] + R[4] * dlam[4] + R[5] * dlam[5]
        slope >= zero(FT) && return false
        alpha = one(FT)
        accepted = false
        for _ in 1:8
            cand = lam + alpha * dlam
            psi_c = _mp_eval_psi_5(f, base, ξv, wv, s_dv, c0, cand, m, vpv)
            if isfinite(psi_c) && psi_c <= psi + FT(1.0e-4) * alpha * slope
                lam = cand
                accepted = true
                break
            end
            alpha *= FT(0.5)
        end
        accepted || return false
    end
    return false
end

@muladd @inline function _gpu_mp_try_4!(
        f::AbstractArray{FT}, base::Int, ξv, wv, m4::SVector{4, FT}, vpv::Val{Pv},
    ) where {FT, Pv}
    tol = FT === Float32 ? FT(5.0e-5) : FT(1.0e-13)
    rtol = tol * m4[1]
    lam = zero(SVector{4, FT})
    I4 = SMatrix{4, 4, FT}(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    for _ in 1:12
        psi, R, J, n_pos = _mp_eval_dual_4(f, base, ξv, wv, lam, m4, vpv)
        res_inf = max(abs(R[1]), max(abs(R[2]), max(abs(R[3]), abs(R[4]))))
        if res_inf <= rtol
            stride_z = Pv * Pv
            l1, l2, l3, l4 = lam[1], lam[2], lam[3], lam[4]
            @inbounds for δ in 1:Pv
                xz = ξv[δ]
                off_d = base + (δ - 1) * stride_z
                for γ in 1:Pv
                    xy = ξv[γ]
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        val = f[off_gd + β] + (l1 + l2 * ξv[β] + l3 * xy + l4 * xz)
                        f[off_gd + β] = val > zero(FT) ? val : zero(FT)
                    end
                end
            end
            return true
        end
        n_pos < 4 && return false
        trJ = J[1, 1] + J[2, 2] + J[3, 3] + J[4, 4]
        ok, dlam_pos = _gpu_chol_solve(J + (FT(1.0e-13) * trJ) * I4, R)
        if !ok
            ok, dlam_pos = _gpu_chol_solve(J + (FT(1.0e-9) * trJ) * I4, R)
            ok || return false
        end
        dlam = -dlam_pos
        slope = R[1] * dlam[1] + R[2] * dlam[2] + R[3] * dlam[3] + R[4] * dlam[4]
        slope >= zero(FT) && return false
        alpha = one(FT)
        accepted = false
        for _ in 1:8
            cand = lam + alpha * dlam
            psi_c, _, _, _ = _mp_eval_dual_4(f, base, ξv, wv, cand, m4, vpv)
            if isfinite(psi_c) && psi_c <= psi + FT(1.0e-4) * alpha * slope
                lam = cand
                accepted = true
                break
            end
            alpha *= FT(0.5)
        end
        accepted || return false
    end
    return false
end

@muladd @inline function _gpu_mp_velocity_slice!(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        eps_tiny::FT, vpv::Val{Pv},
    ) where {FT, Pv}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        v0 = f[base + 1]
        s_min = v0
        s_max = v0
        for k in 2:stride_v
            vk = f[base + k]
            s_min = min(s_min, vk)
            s_max = max(s_max, vk)
        end
        s_min >= zero(FT) && return false
        s_max <= zero(FT) && return true

        sx, sy, sz = s_dv[1], s_dv[2], s_dv[3]
        m1 = zero(FT); m2 = zero(FT); m3 = zero(FT); m4 = zero(FT); m5 = zero(FT)
        for δ in 1:Pv
            wd = wv[δ]
            xz = ξv[δ]
            qz = sz * xz * xz - c0
            off_d = base + (δ - 1) * stride_z
            for γ in 1:Pv
                wgd = wv[γ] * wd
                xy = ξv[γ]
                qyz = sy * xy * xy + qz
                off_gd = off_d + (γ - 1) * Pv
                for β in 1:Pv
                    xx = ξv[β]
                    wf = f[off_gd + β] * (wv[β] * wgd)
                    m1 += wf
                    m2 += wf * xx
                    m3 += wf * xy
                    m4 += wf * xz
                    m5 += wf * (sx * xx * xx + qyz)
                end
            end
        end
        m1 <= zero(FT) && return true

        m5v = SVector{5, FT}(m1, m2, m3, m4, m5)
        if _gpu_mp_try_5!(f, base, ξv, wv, s_dv, c0, m5v, vpv)
            return false
        end
        m4v = SVector{4, FT}(m1, m2, m3, m4)
        if _gpu_mp_try_4!(f, base, ξv, wv, m4v, vpv)
            return false
        end
        return _subcell_velocity_slice!(f, base, wv, eps_tiny, vpv)
    end
end

@muladd @inline function _gpu_mp_block_nd!(
        f::AbstractArray{FT}, w, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        b::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND},
    ) where {FT, P, Pv, ND}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        nsp = P^ND
        n_blk = nsp * stride_v
        base_b = (b - 1) * n_blk

        f_min_blk = f[base_b + 1]
        for k in 2:n_blk
            f_min_blk = min(f_min_blk, f[base_b + k])
        end
        f_min_blk >= zero(FT) && return nothing

        inv_sp = FT(1 / 2^ND)
        any_neg_after_sp = false
        for gd in 0:(stride_z - 1)
            off = base_b + gd * Pv
            f_min_v = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off + β]), vpv))
            for s in 1:(nsp - 1)
                off_s = off + s * stride_v
                row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                f_min_v = min.(f_min_v, row_s)
            end
            has_neg = false
            for β in 1:Pv
                has_neg |= (f_min_v[β] < zero(FT))
            end
            !has_neg && continue

            s_w_v = zero(SVector{Pv, FT})
            for s in 0:(nsp - 1)
                ws = _sp_weight_flat(w, s, vp, vnd)
                off_s = off + s * stride_v
                row_s = SVector{Pv, FT}(ntuple(β -> @inbounds(f[off_s + β]), vpv))
                s_w_v = s_w_v .+ row_s .* ws
            end
            f_bar_v = s_w_v .* inv_sp

            for β in 1:Pv
                f_min_sp = f_min_v[β]
                f_min_sp >= zero(FT) && continue
                f_bar_sp = f_bar_v[β]
                if f_bar_sp > zero(FT)
                    denom = f_bar_sp - f_min_sp
                    theta = denom > zero(FT) ? min(one(FT), f_bar_sp / denom) : one(FT)
                    for s in 0:(nsp - 1)
                        i = off + s * stride_v + β
                        val = f[i]
                        f[i] = max(zero(FT), theta * (val - f_bar_sp) + f_bar_sp)
                    end
                else
                    any_neg_after_sp = true
                end
            end
        end
        !any_neg_after_sp && return nothing

        still_neg = false
        for idx in 0:(nsp - 1)
            still_neg |= _gpu_mp_velocity_slice!(f, base_b + idx * stride_v, ξv, wv, s_dv, c0, eps_tiny, vpv)
        end
        !still_neg && return nothing

        sum_w = zero(FT)
        f_min = f[base_b + 1]
        for s in 0:(nsp - 1)
            ws = _sp_weight_flat(w, s, vp, vnd)
            off_s = base_b + s * stride_v
            for δ in 1:Pv
                wd = wv[δ] * ws
                off_d = off_s + (δ - 1) * stride_z
                for γ in 1:Pv
                    wgd = wv[γ] * wd
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        val = f[off_gd + β]
                        sum_w = sum_w + val * (wv[β] * wgd)
                        f_min = min(f_min, val)
                    end
                end
            end
        end
        f_bar = sum_w * FT(1 / 2^(3 + ND))
        theta = (f_min < zero(FT) && f_bar > zero(FT)) ?
            min(one(FT), f_bar / (f_bar - f_min + eps_tiny)) :
            (f_bar <= zero(FT) ? zero(FT) : one(FT))
        for k in 1:n_blk
            val = f[base_b + k]
            f[base_b + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

@kernel function _gpu_subcell_limiter_kernel!(
        f, w::SVector{P, FT}, wv::SVector{Pv, FT}, eps_t::FT, ::Val{ND},
    ) where {ND, FT, P, Pv}
    b = @index(Global)
    _subcell_block_nd!(f, w, wv, b, eps_t, Val(P), Val(Pv), Val(ND))
end

@kernel function _gpu_mp_limiter_kernel!(
        f, w::SVector{P, FT}, ξv::SVector{Pv, FT}, wv::SVector{Pv, FT},
        s_dv::SVector{3, FT}, c0::FT, eps_t::FT, ::Val{ND},
    ) where {ND, FT, P, Pv}
    b = @index(Global)
    _gpu_mp_block_nd!(f, w, ξv, wv, s_dv, c0, b, eps_t, Val(P), Val(Pv), Val(ND))
end

function _gpu_subcell_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT};
        eps_tiny::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    wx = basis_x.w
    wv = basis_v.w
    eps_t = FT(eps_tiny)
    vnd = Val(ND)
    for patch in ps.patch_list
        n_act = patch.n_active
        n_act == 0 && continue
        _gpu_subcell_limiter_kernel!(patch.backend)(
            patch.f, wx, wv, eps_t, vnd;
            ndrange = n_act,
        )
    end
    return nothing
end

function _gpu_moment_preserving_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        eps_tiny::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    wx = basis_x.w
    ξv = basis_v.ξ
    wv = basis_v.w
    s_dv, c0 = _mp_normalize_dv2(grid.dv, FT)
    eps_t = FT(eps_tiny)
    vnd = Val(ND)
    for patch in ps.patch_list
        n_act = patch.n_active
        n_act == 0 && continue
        _gpu_mp_limiter_kernel!(patch.backend)(
            patch.f, wx, ξv, wv, s_dv, c0, eps_t, vnd;
            ndrange = n_act,
        )
    end
    return nothing
end
