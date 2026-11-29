# ==============================================================================
# Portable KernelAbstractions.jl Device Kernels (CPU / CUDA Extension Ready)
# ==============================================================================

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
and GPU backends (via `LingXiaoBaseCUDAExt`).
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
