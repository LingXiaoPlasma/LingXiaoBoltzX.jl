# ==============================================================================
# Fused SIMD-Vectorized CPU Vlasov DG Stage Update, Moments & Zhang-Shu Limiter
# ==============================================================================

@inline _patch_buf(patch::PhasePatch, sym::Symbol) =
    sym === :f ? patch.f : (sym === :f0 ? patch.f0 : patch.rhs)

@inline _vrow(f, γ::Int, δ::Int, sp::Int, b::Int, ::Val{Pv}) where {Pv} =
    SVector{Pv}(ntuple(β -> @inbounds(f[β, γ, δ, sp, b]), Val(Pv)))

@inline _bcrow(bc, γ::Int, δ::Int, s::Int, fc::Int, iv::Int, ::Val{Pv}) where {Pv} =
    SVector{Pv}(ntuple(β -> @inbounds(bc[β, γ, δ, s, fc, iv]), Val(Pv)))

@inline _upwind(a::SVector{Pv, FT}, fm::SVector{Pv, FT}, fp::SVector{Pv, FT}) where {Pv, FT} =
    ifelse.(a .> zero(FT), a .* fm, a .* fp)

"""
    vlasov_stage_update!(ps, fields, basis_x, basis_v, grid, c_base, c_src, c_dt;
                         use_f_as_src=true, write_to_rhs=true)

Evaluate fused DG Vlasov RK stage `dest = c_base * f_base + c_src * f_src + c_dt * L(f_src)`
over all local AMReX patches on `ps.lev`. Reads `E, B` directly from zero-copy AMReX
`OffsetArray` views and reads patch-boundary spatial traces from `patch.f_bc`.
"""
function vlasov_stage_update!(
        ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        c_base::Real,
        c_src::Real,
        c_dt::Real;
        dest_field::Symbol = :rhs,
        src_field::Symbol = :f,
        base_field::Symbol = :f0,
        qm_override::Union{Nothing, Real} = nothing,
        cell_type_imf::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT, P, Pv}
    L = ps.lev + 1
    geom = AMReX.geometry(grid, ps.lev)
    inv_dx = AMReX.inv_cell_sizes(geom)
    cb = FT(c_base); cs = FT(c_src); cdt = FT(c_dt)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    dvinv = SVector{3, FT}(grid.dv_inv)
    qm = FT(qm_override === nothing ? grid.qm : qm_override)

    has_B0 = fields.has_B0
    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_arr
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        patch.n_active == 0 && return

        ey_arr = AMReX.array4(fields.Ey[L], mfi)
        ez_arr = AMReX.array4(fields.Ez[L], mfi)
        bx_arr = AMReX.array4(fields.Bx[L], mfi)
        by_arr = AMReX.array4(fields.By[L], mfi)
        bz_arr = AMReX.array4(fields.Bz[L], mfi)
        ct_arr = cell_type_imf === nothing ? nothing : AMReX.iarray4(cell_type_imf, mfi)

        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx_arr
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by_arr
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz_arr

        dest = _patch_buf(patch, dest_field)
        fsrc = _patch_buf(patch, src_field)
        fbas = _patch_buf(patch, base_field)

        _vlasov_patch_stage!(
            dest, fsrc, fbas, cb, cs, cdt,
            ex_arr, ey_arr, ez_arr, bx_arr, by_arr, bz_arr,
            patch, basis_x, basis_v, inv_dx, vmin, dv, dvinv, qm,
            Val(ND), Val(P), Val(Pv), ct_arr,
            b0x, b0y, b0z, has_B0,
        )
    end
    return nothing
end

const _MIN_VLASOV_BATCH = 32

struct _VlasovStageParams{FT <: AbstractFloat, P, Pv, DxM, DvM}
    c_base::FT
    c_src::FT
    c_dt::FT
    qm::FT
    has_B0::Bool
    cx::FT
    cy::FT
    cz::FT
    cvx::FT
    cvy::FT
    cvz::FT
    vmin::SVector{3, FT}
    dv::SVector{3, FT}
    vx_ref::SVector{Pv, FT}
    vy_ref::SVector{Pv, FT}
    vz_ref::SVector{Pv, FT}
    Dwx::DxM
    winvx::SVector{P, FT}
    Dwv::DvM
    winvv::SVector{Pv, FT}
    lane1::SVector{Pv, Bool}
    laneP::SVector{Pv, Bool}
    rx::UnitRange{Int}
    ry::UnitRange{Int}
    rz::UnitRange{Int}
    Nv::NTuple{3, Int}
end

@inline function _build_stage_params(
        c_base::FT, c_src::FT, c_dt::FT,
        patch::PhasePatch{ND, FT},
        basis_x::GLLBasis{P, FT, DxM},
        basis_v::GLLBasis{Pv, FT, DvM},
        inv_dx::NTuple{3, Float64},
        vmin::SVector{3, FT},
        dv::SVector{3, FT},
        dv_inv::SVector{3, FT},
        qm::FT,
        has_B0::Bool,
    ) where {ND, FT, P, Pv, DxM, DvM}
    two = FT(2); half = FT(0.5)
    ξv = basis_v.ξ
    cx = two * FT(inv_dx[1])
    cy = ND >= 2 ? two * FT(inv_dx[2]) : zero(FT)
    cz = ND >= 3 ? two * FT(inv_dx[3]) : zero(FT)
    cvx = two * dv_inv[1]; cvy = two * dv_inv[2]; cvz = two * dv_inv[3]
    vx_ref = SVector{Pv, FT}(ntuple(β -> dv[1] * ((ξv[β] + one(FT)) * half), Val(Pv)))
    vy_ref = SVector{Pv, FT}(ntuple(γ -> dv[2] * ((ξv[γ] + one(FT)) * half), Val(Pv)))
    vz_ref = SVector{Pv, FT}(ntuple(δ -> dv[3] * ((ξv[δ] + one(FT)) * half), Val(Pv)))
    lane1 = SVector{Pv, Bool}(ntuple(β -> β == 1, Val(Pv)))
    laneP = SVector{Pv, Bool}(ntuple(β -> β == Pv, Val(Pv)))
    return _VlasovStageParams{FT, P, Pv, DxM, DvM}(
        c_base, c_src, c_dt, qm, has_B0,
        cx, cy, cz, cvx, cvy, cvz,
        vmin, dv, vx_ref, vy_ref, vz_ref,
        basis_x.D_weak, basis_x.w_inv, basis_v.D_weak, basis_v.w_inv,
        lane1, laneP,
        patch.rx, patch.ry, patch.rz, patch.Nv,
    )
end

# ------------------------------------------------------------------------------
# 1D3V Fused Stage Update
# ------------------------------------------------------------------------------
@muladd @inline function _vlasov_block_1d!(
        b::Int,
        dest, f, f_base,
        coords, nbrs, bcs,
        em,
        p::_VlasovStageParams{FT, P, Pv},
    ) where {FT, P, Pv}
    Ex, Ey, Ez, Bx, By, Bz, B0x, B0y, B0z = em
    Dwx = p.Dwx; winvx = p.winvx
    Dwv = p.Dwv; winvv = p.winvv
    z = zero(SVector{Pv, FT})
    bc_xm = bcs[1]
    bc_xp = bcs[2]
    has_B0 = p.has_B0
    qm = p.qm
    vmin = p.vmin; dv = p.dv
    cx = p.cx; cvx = p.cvx; cvy = p.cvy; cvz = p.cvz
    c_base = p.c_base; c_src = p.c_src; c_dt = p.c_dt
    lane1 = p.lane1; laneP = p.laneP

    @inbounds begin
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = _v_linear(ivx, ivy, ivz, p.Nv)

        n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
        n_vxp = Int(nbrs[3, b]); n_vxm = Int(nbrs[4, b])
        n_vyp = Int(nbrs[5, b]); n_vym = Int(nbrs[6, b])
        n_vzp = Int(nbrs[7, b]); n_vzm = Int(nbrs[8, b])

        vx = p.vx_ref .+ (vmin[1] + dv[1] * FT(ivx - 1))
        vy_v = p.vy_ref .+ (vmin[2] + dv[2] * FT(ivy - 1))
        vz_v = p.vz_ref .+ (vmin[3] + dv[3] * FT(ivz - 1))

        for ax in 1:P
            ex = FT(Ex[ci, cj, ck, ax]); ey = FT(Ey[ci, cj, ck, ax]); ez = FT(Ez[ci, cj, ck, ax])
            bx = has_B0 ? FT(Bx[ci, cj, ck, ax] + B0x[ci, cj, ck, ax]) : FT(Bx[ci, cj, ck, ax])
            by = has_B0 ? FT(By[ci, cj, ck, ax] + B0y[ci, cj, ck, ax]) : FT(By[ci, cj, ck, ax])
            bz = has_B0 ? FT(Bz[ci, cj, ck, ax] + B0z[ci, cj, ck, ax]) : FT(Bz[ci, cj, ck, ax])

            for δ in 1:Pv, γ in 1:Pv
                vy = vy_v[γ]
                vz = vz_v[δ]

                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{Pv, FT})
                a_y = qm .* ((ey + vz * bx) .- vx .* bz)
                a_z = qm .* ((ez - vy * bx) .+ vx .* by)

                # Velocity volume terms
                Lvx = z; Lvy = z; Lvz = z
                for m in 1:Pv
                    Lvx = Lvx .+ Dwv[:, m] .* f[m, γ, δ, ax, b]
                    Lvy = Lvy .+ Dwv[γ, m] .* _vrow(f, m, δ, ax, b, Val(Pv))
                    Lvz = Lvz .+ Dwv[δ, m] .* _vrow(f, γ, m, ax, b, Val(Pv))
                end
                Lvx = Lvx .* a_x; Lvy = Lvy .* a_y; Lvz = Lvz .* a_z

                # Velocity surface terms
                fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, ax, n_vxp]
                fmx = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, ax, n_vxm]
                tP = a_x[Pv] > 0 ? a_x[Pv] * f[Pv, γ, δ, ax, b] : a_x[Pv] * fpx
                t1 = a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, ax, b]
                Lvx = ifelse.(laneP, Lvx .+ tP .* winvv[Pv], ifelse.(lane1, Lvx .- t1 .* winvv[1], Lvx))

                own = _vrow(f, γ, δ, ax, b, Val(Pv))
                if γ == Pv
                    nbr = n_vyp == 0 ? z : _vrow(f, 1, δ, ax, n_vyp, Val(Pv))
                    Lvy = Lvy .+ _upwind(a_y, own, nbr) .* winvv[Pv]
                elseif γ == 1
                    nbr = n_vym == 0 ? z : _vrow(f, Pv, δ, ax, n_vym, Val(Pv))
                    Lvy = Lvy .- _upwind(a_y, nbr, own) .* winvv[1]
                end
                if δ == Pv
                    nbr = n_vzp == 0 ? z : _vrow(f, γ, 1, ax, n_vzp, Val(Pv))
                    Lvz = Lvz .+ _upwind(a_z, own, nbr) .* winvv[Pv]
                elseif δ == 1
                    nbr = n_vzm == 0 ? z : _vrow(f, γ, Pv, ax, n_vzm, Val(Pv))
                    Lvz = Lvz .- _upwind(a_z, nbr, own) .* winvv[1]
                end

                # Spatial x volume + surface
                Lx = z
                for m in 1:P
                    Lx = Lx .+ Dwx[ax, m] .* _vrow(f, γ, δ, m, b, Val(Pv))
                end
                Lx = Lx .* vx
                if ax == P
                    nbr = n_xp > 0 ? _vrow(f, γ, δ, 1, n_xp, Val(Pv)) : (n_xp < 0 ? _bcrow(bc_xp, γ, δ, 1, 1, iv, Val(Pv)) : z)
                    Lx = Lx .+ _upwind(vx, own, nbr) .* winvx[P]
                elseif ax == 1
                    nbr = n_xm > 0 ? _vrow(f, γ, δ, P, n_xm, Val(Pv)) : (n_xm < 0 ? _bcrow(bc_xm, γ, δ, 1, 1, iv, Val(Pv)) : z)
                    Lx = Lx .- _upwind(vx, nbr, own) .* winvx[1]
                end

                rhs_v = .-(cx .* Lx .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = c_base .* _vrow(f_base, γ, δ, ax, b, Val(Pv)) .+ c_src .* own .+ c_dt .* rhs_v
                for β in 1:Pv
                    dest[β, γ, δ, ax, b] = res[β]
                end
            end
        end
    end
    return nothing
end

function _vlasov_patch_stage!(
        dest::Array{FT, 5}, f::Array{FT, 5}, f_base::Array{FT, 5},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz,
        patch::PhasePatch{1, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        inv_dx::NTuple{3, Float64},
        vmin::SVector{3, FT},
        dv::SVector{3, FT},
        dv_inv::SVector{3, FT},
        qm::FT,
        ::Val{1}, ::Val{P}, ::Val{Pv},
        ct_arr = nothing,
        B0x = Bx, B0y = By, B0z = Bz, has_B0::Bool = false,
    ) where {FT, P, Pv}
    em = (Ex, Ey, Ez, Bx, By, Bz, B0x, B0y, B0z)
    params = _build_stage_params(c_base, c_src, c_dt, patch, basis_x, basis_v, inv_dx, vmin, dv, dv_inv, qm, has_B0)
    coords = patch.block_coords
    nbrs = patch.neighbors
    bcs = (patch.f_bc[1], patch.f_bc[2])
    n_act = patch.n_active
    if n_act >= _MIN_VLASOV_BATCH
        @_cpu_batch for b in 1:n_act
            _vlasov_block_1d!(b, dest, f, f_base, coords, nbrs, bcs, em, params)
        end
    else
        @inbounds for b in 1:n_act
            _vlasov_block_1d!(b, dest, f, f_base, coords, nbrs, bcs, em, params)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 2D3V Fused Stage Update
# ------------------------------------------------------------------------------
@muladd @inline function _vlasov_block_2d!(
        b::Int,
        dest, f, f_base,
        coords, nbrs, bcs,
        em,
        p::_VlasovStageParams{FT, P, Pv},
        ct_arr,
    ) where {FT, P, Pv}
    Ex, Ey, Ez, Bx, By, Bz, B0x, B0y, B0z = em
    Dwx = p.Dwx; winvx = p.winvx
    Dwv = p.Dwv; winvv = p.winvv
    z = zero(SVector{Pv, FT})
    bc_xm = bcs[1]; bc_xp = bcs[2]
    bc_ym = bcs[3]; bc_yp = bcs[4]
    rx, ry, rz = p.rx, p.ry, p.rz
    has_B0 = p.has_B0
    qm = p.qm
    vmin = p.vmin; dv = p.dv
    cx = p.cx; cy = p.cy; cvx = p.cvx; cvy = p.cvy; cvz = p.cvz
    c_base = p.c_base; c_src = p.c_src; c_dt = p.c_dt
    lane1 = p.lane1; laneP = p.laneP

    @inbounds begin
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = _v_linear(ivx, ivy, ivz, p.Nv)
        fc_x = _face_cell_index_x(cj, ck, ry, rz)
        fc_y = _face_cell_index_y(ci, ck, rx, rz)

        n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
        n_yp = Int(nbrs[3, b]); n_ym = Int(nbrs[4, b])
        n_vxp = Int(nbrs[5, b]); n_vxm = Int(nbrs[6, b])
        n_vyp = Int(nbrs[7, b]); n_vym = Int(nbrs[8, b])
        n_vzp = Int(nbrs[9, b]); n_vzm = Int(nbrs[10, b])

        vx = p.vx_ref .+ (vmin[1] + dv[1] * FT(ivx - 1))
        vy_v = p.vy_ref .+ (vmin[2] + dv[2] * FT(ivy - 1))
        vz_v = p.vz_ref .+ (vmin[3] + dv[3] * FT(ivz - 1))
        is_cut = ct_arr !== nothing && ct_arr[ci, cj, ck, 1] == Int32(1)

        for ay in 1:P, ax in 1:P
            sp = node_index_2d(ax, ay, P)
            ex = FT(Ex[ci, cj, ck, sp]); ey = FT(Ey[ci, cj, ck, sp]); ez = FT(Ez[ci, cj, ck, sp])
            bx = has_B0 ? FT(Bx[ci, cj, ck, sp] + B0x[ci, cj, ck, sp]) : FT(Bx[ci, cj, ck, sp])
            by = has_B0 ? FT(By[ci, cj, ck, sp] + B0y[ci, cj, ck, sp]) : FT(By[ci, cj, ck, sp])
            bz = has_B0 ? FT(Bz[ci, cj, ck, sp] + B0z[ci, cj, ck, sp]) : FT(Bz[ci, cj, ck, sp])

            for δ in 1:Pv, γ in 1:Pv
                vy = vy_v[γ]
                vz = vz_v[δ]
                vyv = fill(vy, SVector{Pv, FT})

                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{Pv, FT})
                a_y = qm .* ((ey + vz * bx) .- vx .* bz)
                a_z = qm .* ((ez - vy * bx) .+ vx .* by)

                Lvx = z; Lvy = z; Lvz = z
                for m in 1:Pv
                    Lvx = Lvx .+ Dwv[:, m] .* f[m, γ, δ, sp, b]
                    Lvy = Lvy .+ Dwv[γ, m] .* _vrow(f, m, δ, sp, b, Val(Pv))
                    Lvz = Lvz .+ Dwv[δ, m] .* _vrow(f, γ, m, sp, b, Val(Pv))
                end
                Lvx = Lvx .* a_x; Lvy = Lvy .* a_y; Lvz = Lvz .* a_z

                fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, sp, n_vxp]
                fmx = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, sp, n_vxm]
                tP = a_x[Pv] > 0 ? a_x[Pv] * f[Pv, γ, δ, sp, b] : a_x[Pv] * fpx
                t1 = a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, sp, b]
                Lvx = ifelse.(laneP, Lvx .+ tP .* winvv[Pv], ifelse.(lane1, Lvx .- t1 .* winvv[1], Lvx))

                own = _vrow(f, γ, δ, sp, b, Val(Pv))
                if γ == Pv
                    nbr = n_vyp == 0 ? z : _vrow(f, 1, δ, sp, n_vyp, Val(Pv))
                    Lvy = Lvy .+ _upwind(a_y, own, nbr) .* winvv[Pv]
                elseif γ == 1
                    nbr = n_vym == 0 ? z : _vrow(f, Pv, δ, sp, n_vym, Val(Pv))
                    Lvy = Lvy .- _upwind(a_y, nbr, own) .* winvv[1]
                end
                if δ == Pv
                    nbr = n_vzp == 0 ? z : _vrow(f, γ, 1, sp, n_vzp, Val(Pv))
                    Lvz = Lvz .+ _upwind(a_z, own, nbr) .* winvv[Pv]
                elseif δ == 1
                    nbr = n_vzm == 0 ? z : _vrow(f, γ, Pv, sp, n_vzm, Val(Pv))
                    Lvz = Lvz .- _upwind(a_z, nbr, own) .* winvv[1]
                end

                # Spatial x & y (switches to conservative GLL sub-cell upwind FV on obstacle cut cells)
                if is_cut
                    fl_x = ax == 1 ? (n_xm > 0 ? _vrow(f, γ, δ, node_index_2d(P, ay, P), n_xm, Val(Pv)) : (n_xm < 0 ? _bcrow(bc_xm, γ, δ, ay, fc_x, iv, Val(Pv)) : z)) : _vrow(f, γ, δ, node_index_2d(ax - 1, ay, P), b, Val(Pv))
                    fr_x = ax == P ? (n_xp > 0 ? _vrow(f, γ, δ, node_index_2d(1, ay, P), n_xp, Val(Pv)) : (n_xp < 0 ? _bcrow(bc_xp, γ, δ, ay, fc_x, iv, Val(Pv)) : z)) : _vrow(f, γ, δ, node_index_2d(ax + 1, ay, P), b, Val(Pv))
                    Lx = (_upwind(vx, own, fr_x) .- _upwind(vx, fl_x, own)) .* winvx[ax]
                    fl_y = ay == 1 ? (n_ym > 0 ? _vrow(f, γ, δ, node_index_2d(ax, P, P), n_ym, Val(Pv)) : (n_ym < 0 ? _bcrow(bc_ym, γ, δ, ax, fc_y, iv, Val(Pv)) : z)) : _vrow(f, γ, δ, node_index_2d(ax, ay - 1, P), b, Val(Pv))
                    fr_y = ay == P ? (n_yp > 0 ? _vrow(f, γ, δ, node_index_2d(ax, 1, P), n_yp, Val(Pv)) : (n_yp < 0 ? _bcrow(bc_yp, γ, δ, ax, fc_y, iv, Val(Pv)) : z)) : _vrow(f, γ, δ, node_index_2d(ax, ay + 1, P), b, Val(Pv))
                    Ly = (_upwind(vyv, own, fr_y) .- _upwind(vyv, fl_y, own)) .* winvx[ay]
                else
                    Lx = z; Ly = z
                    for m in 1:P
                        Lx = Lx .+ Dwx[ax, m] .* _vrow(f, γ, δ, node_index_2d(m, ay, P), b, Val(Pv))
                        Ly = Ly .+ Dwx[ay, m] .* _vrow(f, γ, δ, node_index_2d(ax, m, P), b, Val(Pv))
                    end
                    Lx = Lx .* vx
                    Ly = Ly .* vy

                    if ax == P
                        nbr = n_xp > 0 ? _vrow(f, γ, δ, node_index_2d(1, ay, P), n_xp, Val(Pv)) : (n_xp < 0 ? _bcrow(bc_xp, γ, δ, ay, fc_x, iv, Val(Pv)) : z)
                        Lx = Lx .+ _upwind(vx, own, nbr) .* winvx[P]
                    elseif ax == 1
                        nbr = n_xm > 0 ? _vrow(f, γ, δ, node_index_2d(P, ay, P), n_xm, Val(Pv)) : (n_xm < 0 ? _bcrow(bc_xm, γ, δ, ay, fc_x, iv, Val(Pv)) : z)
                        Lx = Lx .- _upwind(vx, nbr, own) .* winvx[1]
                    end
                    if ay == P
                        nbr = n_yp > 0 ? _vrow(f, γ, δ, node_index_2d(ax, 1, P), n_yp, Val(Pv)) : (n_yp < 0 ? _bcrow(bc_yp, γ, δ, ax, fc_y, iv, Val(Pv)) : z)
                        Ly = Ly .+ _upwind(vyv, own, nbr) .* winvx[P]
                    elseif ay == 1
                        nbr = n_ym > 0 ? _vrow(f, γ, δ, node_index_2d(ax, P, P), n_ym, Val(Pv)) : (n_ym < 0 ? _bcrow(bc_ym, γ, δ, ax, fc_y, iv, Val(Pv)) : z)
                        Ly = Ly .- _upwind(vyv, nbr, own) .* winvx[1]
                    end
                end

                rhs_v = .-(cx .* Lx .+ cy .* Ly .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = c_base .* _vrow(f_base, γ, δ, sp, b, Val(Pv)) .+ c_src .* own .+ c_dt .* rhs_v
                for β in 1:Pv
                    dest[β, γ, δ, sp, b] = res[β]
                end
            end
        end
    end
    return nothing
end

function _vlasov_patch_stage!(
        dest::Array{FT, 5}, f::Array{FT, 5}, f_base::Array{FT, 5},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz,
        patch::PhasePatch{2, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        inv_dx::NTuple{3, Float64},
        vmin::SVector{3, FT},
        dv::SVector{3, FT},
        dv_inv::SVector{3, FT},
        qm::FT,
        ::Val{2}, ::Val{P}, ::Val{Pv},
        ct_arr = nothing,
        B0x = Bx, B0y = By, B0z = Bz, has_B0::Bool = false,
    ) where {FT, P, Pv}
    em = (Ex, Ey, Ez, Bx, By, Bz, B0x, B0y, B0z)
    params = _build_stage_params(c_base, c_src, c_dt, patch, basis_x, basis_v, inv_dx, vmin, dv, dv_inv, qm, has_B0)
    coords = patch.block_coords
    nbrs = patch.neighbors
    bcs = (patch.f_bc[1], patch.f_bc[2], patch.f_bc[3], patch.f_bc[4])
    n_act = patch.n_active
    if n_act >= _MIN_VLASOV_BATCH
        @_cpu_batch for b in 1:n_act
            _vlasov_block_2d!(b, dest, f, f_base, coords, nbrs, bcs, em, params, ct_arr)
        end
    else
        @inbounds for b in 1:n_act
            _vlasov_block_2d!(b, dest, f, f_base, coords, nbrs, bcs, em, params, ct_arr)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 3D3V Fused Stage Update
# ------------------------------------------------------------------------------
@muladd @inline function _vlasov_block_3d!(
        b::Int,
        dest, f, f_base,
        coords, nbrs, bcs,
        em,
        p::_VlasovStageParams{FT, P, Pv},
        ct_arr,
    ) where {FT, P, Pv}
    Ex, Ey, Ez, Bx, By, Bz, B0x, B0y, B0z = em
    Dwx = p.Dwx; winvx = p.winvx
    Dwv = p.Dwv; winvv = p.winvv
    z = zero(SVector{Pv, FT})
    bc_xm = bcs[1]; bc_xp = bcs[2]
    bc_ym = bcs[3]; bc_yp = bcs[4]
    bc_zm = bcs[5]; bc_zp = bcs[6]
    rx, ry, rz = p.rx, p.ry, p.rz
    has_B0 = p.has_B0
    qm = p.qm
    vmin = p.vmin; dv = p.dv
    cx = p.cx; cy = p.cy; cz = p.cz; cvx = p.cvx; cvy = p.cvy; cvz = p.cvz
    c_base = p.c_base; c_src = p.c_src; c_dt = p.c_dt
    lane1 = p.lane1; laneP = p.laneP

    @inbounds begin
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = _v_linear(ivx, ivy, ivz, p.Nv)
        fc_x = _face_cell_index_x(cj, ck, ry, rz)
        fc_y = _face_cell_index_y(ci, ck, rx, rz)
        fc_z = _face_cell_index_z(ci, cj, rx, ry)

        n_xp = Int(nbrs[1, b]); n_xm = Int(nbrs[2, b])
        n_yp = Int(nbrs[3, b]); n_ym = Int(nbrs[4, b])
        n_zp = Int(nbrs[5, b]); n_zm = Int(nbrs[6, b])
        n_vxp = Int(nbrs[7, b]); n_vxm = Int(nbrs[8, b])
        n_vyp = Int(nbrs[9, b]); n_vym = Int(nbrs[10, b])
        n_vzp = Int(nbrs[11, b]); n_vzm = Int(nbrs[12, b])

        vx = p.vx_ref .+ (vmin[1] + dv[1] * FT(ivx - 1))
        vy_v = p.vy_ref .+ (vmin[2] + dv[2] * FT(ivy - 1))
        vz_v = p.vz_ref .+ (vmin[3] + dv[3] * FT(ivz - 1))

        for az in 1:P, ay in 1:P, ax in 1:P
            sp = node_index_3d(ax, ay, az, P)
            ex = FT(Ex[ci, cj, ck, sp]); ey = FT(Ey[ci, cj, ck, sp]); ez = FT(Ez[ci, cj, ck, sp])
            bx = has_B0 ? FT(Bx[ci, cj, ck, sp] + B0x[ci, cj, ck, sp]) : FT(Bx[ci, cj, ck, sp])
            by = has_B0 ? FT(By[ci, cj, ck, sp] + B0y[ci, cj, ck, sp]) : FT(By[ci, cj, ck, sp])
            bz = has_B0 ? FT(Bz[ci, cj, ck, sp] + B0z[ci, cj, ck, sp]) : FT(Bz[ci, cj, ck, sp])
            sx = ay + P * (az - 1)
            sy = ax + P * (az - 1)
            sz = ax + P * (ay - 1)

            for δ in 1:Pv, γ in 1:Pv
                vy = vy_v[γ]
                vz = vz_v[δ]
                vyv = fill(vy, SVector{Pv, FT})
                vzv = fill(vz, SVector{Pv, FT})

                a_x = fill(qm * (ex + vy * bz - vz * by), SVector{Pv, FT})
                a_y = qm .* ((ey + vz * bx) .- vx .* bz)
                a_z = qm .* ((ez - vy * bx) .+ vx .* by)

                Lvx = z; Lvy = z; Lvz = z
                for m in 1:Pv
                    Lvx = Lvx .+ Dwv[:, m] .* f[m, γ, δ, sp, b]
                    Lvy = Lvy .+ Dwv[γ, m] .* _vrow(f, m, δ, sp, b, Val(Pv))
                    Lvz = Lvz .+ Dwv[δ, m] .* _vrow(f, γ, m, sp, b, Val(Pv))
                end
                Lvx = Lvx .* a_x; Lvy = Lvy .* a_y; Lvz = Lvz .* a_z

                fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, sp, n_vxp]
                fmx = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, sp, n_vxm]
                tP = a_x[Pv] > 0 ? a_x[Pv] * f[Pv, γ, δ, sp, b] : a_x[Pv] * fpx
                t1 = a_x[1] > 0 ? a_x[1] * fmx : a_x[1] * f[1, γ, δ, sp, b]
                Lvx = ifelse.(laneP, Lvx .+ tP .* winvv[Pv], ifelse.(lane1, Lvx .- t1 .* winvv[1], Lvx))

                own = _vrow(f, γ, δ, sp, b, Val(Pv))
                if γ == Pv
                    nbr = n_vyp == 0 ? z : _vrow(f, 1, δ, sp, n_vyp, Val(Pv))
                    Lvy = Lvy .+ _upwind(a_y, own, nbr) .* winvv[Pv]
                elseif γ == 1
                    nbr = n_vym == 0 ? z : _vrow(f, Pv, δ, sp, n_vym, Val(Pv))
                    Lvy = Lvy .- _upwind(a_y, nbr, own) .* winvv[1]
                end
                if δ == Pv
                    nbr = n_vzp == 0 ? z : _vrow(f, γ, 1, sp, n_vzp, Val(Pv))
                    Lvz = Lvz .+ _upwind(a_z, own, nbr) .* winvv[Pv]
                elseif δ == 1
                    nbr = n_vzm == 0 ? z : _vrow(f, γ, Pv, sp, n_vzm, Val(Pv))
                    Lvz = Lvz .- _upwind(a_z, nbr, own) .* winvv[1]
                end

                Lx = z; Ly = z; Lz = z
                for m in 1:P
                    Lx = Lx .+ Dwx[ax, m] .* _vrow(f, γ, δ, node_index_3d(m, ay, az, P), b, Val(Pv))
                    Ly = Ly .+ Dwx[ay, m] .* _vrow(f, γ, δ, node_index_3d(ax, m, az, P), b, Val(Pv))
                    Lz = Lz .+ Dwx[az, m] .* _vrow(f, γ, δ, node_index_3d(ax, ay, m, P), b, Val(Pv))
                end
                Lx = Lx .* vx; Ly = Ly .* vy; Lz = Lz .* vz

                if ax == P
                    nbr = n_xp > 0 ? _vrow(f, γ, δ, node_index_3d(1, ay, az, P), n_xp, Val(Pv)) : (n_xp < 0 ? _bcrow(bc_xp, γ, δ, sx, fc_x, iv, Val(Pv)) : z)
                    Lx = Lx .+ _upwind(vx, own, nbr) .* winvx[P]
                elseif ax == 1
                    nbr = n_xm > 0 ? _vrow(f, γ, δ, node_index_3d(P, ay, az, P), n_xm, Val(Pv)) : (n_xm < 0 ? _bcrow(bc_xm, γ, δ, sx, fc_x, iv, Val(Pv)) : z)
                    Lx = Lx .- _upwind(vx, nbr, own) .* winvx[1]
                end
                if ay == P
                    nbr = n_yp > 0 ? _vrow(f, γ, δ, node_index_3d(ax, 1, az, P), n_yp, Val(Pv)) : (n_yp < 0 ? _bcrow(bc_yp, γ, δ, sy, fc_y, iv, Val(Pv)) : z)
                    Ly = Ly .+ _upwind(vyv, own, nbr) .* winvx[P]
                elseif ay == 1
                    nbr = n_ym > 0 ? _vrow(f, γ, δ, node_index_3d(ax, P, az, P), n_ym, Val(Pv)) : (n_ym < 0 ? _bcrow(bc_ym, γ, δ, sy, fc_y, iv, Val(Pv)) : z)
                    Ly = Ly .- _upwind(vyv, nbr, own) .* winvx[1]
                end
                if az == P
                    nbr = n_zp > 0 ? _vrow(f, γ, δ, node_index_3d(ax, ay, 1, P), n_zp, Val(Pv)) : (n_zp < 0 ? _bcrow(bc_zp, γ, δ, sz, fc_z, iv, Val(Pv)) : z)
                    Lz = Lz .+ _upwind(vzv, own, nbr) .* winvx[P]
                elseif az == 1
                    nbr = n_zm > 0 ? _vrow(f, γ, δ, node_index_3d(ax, ay, P, P), n_zm, Val(Pv)) : (n_zm < 0 ? _bcrow(bc_zm, γ, δ, sz, fc_z, iv, Val(Pv)) : z)
                    Lz = Lz .- _upwind(vzv, nbr, own) .* winvx[1]
                end

                rhs_v = .-(cx .* Lx .+ cy .* Ly .+ cz .* Lz .+ cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz)
                res = c_base .* _vrow(f_base, γ, δ, sp, b, Val(Pv)) .+ c_src .* own .+ c_dt .* rhs_v
                for β in 1:Pv
                    dest[β, γ, δ, sp, b] = res[β]
                end
            end
        end
    end
    return nothing
end

function _vlasov_patch_stage!(
        dest::Array{FT, 5}, f::Array{FT, 5}, f_base::Array{FT, 5},
        c_base::FT, c_src::FT, c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz,
        patch::PhasePatch{3, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        inv_dx::NTuple{3, Float64},
        vmin::SVector{3, FT},
        dv::SVector{3, FT},
        dv_inv::SVector{3, FT},
        qm::FT,
        ::Val{3}, ::Val{P}, ::Val{Pv},
        ct_arr = nothing,
        B0x = Bx, B0y = By, B0z = Bz, has_B0::Bool = false,
    ) where {FT, P, Pv}
    em = (Ex, Ey, Ez, Bx, By, Bz, B0x, B0y, B0z)
    params = _build_stage_params(c_base, c_src, c_dt, patch, basis_x, basis_v, inv_dx, vmin, dv, dv_inv, qm, has_B0)
    coords = patch.block_coords
    nbrs = patch.neighbors
    bcs = (patch.f_bc[1], patch.f_bc[2], patch.f_bc[3], patch.f_bc[4], patch.f_bc[5], patch.f_bc[6])
    n_act = patch.n_active
    if n_act >= _MIN_VLASOV_BATCH
        @_cpu_batch for b in 1:n_act
            _vlasov_block_3d!(b, dest, f, f_base, coords, nbrs, bcs, em, params, ct_arr)
        end
    else
        @inbounds for b in 1:n_act
            _vlasov_block_3d!(b, dest, f, f_base, coords, nbrs, bcs, em, params, ct_arr)
        end
    end
    return nothing
end

# ==============================================================================
# Moment Reduction directly into AMReX MultiFabs (n, ux, uy, uz)
# ==============================================================================

"""
    compute_moments!(fields, ps, basis_v, grid; n_floor=1e-4)

Integrate `n = ∫ f d³v` and `u = (1/max(n, n_floor)) ∫ v f d³v` from per-patch
`PhaseSpaceLevel` directly into the AMReX `MultiFab`s `fields.n, ux, uy, uz`.
"""
@muladd @inline function _compute_moments_dense_node!(
        n_arr, ux_arr, uy_arr, uz_arr, f,
        ci::Int, cj::Int, ck::Int, ic::Int, sp::Int,
        n_sp_cells::Int, nvx::Int, nvy::Int, nvz::Int,
        wv::SVector{Pv, Float64},
        vx_tbl, vy_tbl, vz_tbl,
        dvx::Float64, dvy::Float64, dvz::Float64,
        vol_v::Float64, floor_val::Float64,
        ::Val{Pv},
    ) where {Pv}
    @inbounds begin
        s0 = 0.0; s1x = 0.0; s1y = 0.0; s1z = 0.0
        b = ic
        for ivz in 1:nvz
            vz_off = (ivz - 1) * dvz
            for ivy in 1:nvy
                vy_off = (ivy - 1) * dvy
                for ivx in 1:nvx
                    vx_off = (ivx - 1) * dvx
                    for δ in 1:Pv
                        wδ = wv[δ]; vzδ = vz_tbl[δ] + vz_off
                        for γ in 1:Pv
                            wγδ = wv[γ] * wδ; vyγ = vy_tbl[γ] + vy_off
                            t0 = 0.0; tx = 0.0
                            for β in 1:Pv
                                fv = Float64(f[β, γ, δ, sp, b]) * wv[β]
                                t0 += fv
                                tx += fv * (vx_tbl[β] + vx_off)
                            end
                            s0 += wγδ * t0
                            s1x += wγδ * tx
                            s1y += wγδ * vyγ * t0
                            s1z += wγδ * vzδ * t0
                        end
                    end
                    b += n_sp_cells
                end
            end
        end
        nval = vol_v * s0
        inv_n = inv(max(nval, floor_val))
        n_arr[ci, cj, ck, sp] = nval
        ux_arr[ci, cj, ck, sp] = vol_v * s1x * inv_n
        uy_arr[ci, cj, ck, sp] = vol_v * s1y * inv_n
        uz_arr[ci, cj, ck, sp] = vol_v * s1z * inv_n
    end
    return nothing
end

@muladd function _compute_moments_dense_patch!(
        n_arr, ux_arr, uy_arr, uz_arr,
        patch::PhasePatch{ND, FT},
        ξv::SVector{Pv, Float64},
        wv::SVector{Pv, Float64},
        vmin::SVector{3, Float64},
        dv::SVector{3, Float64},
        vol_v::Float64,
        floor_val::Float64,
        nn::Int,
        vpv::Val{Pv},
    ) where {ND, FT, Pv}
    rx, ry, rz = patch.rx, patch.ry, patch.rz
    ilo, jlo, klo = first(rx), first(ry), first(rz)
    nx, ny, nz = length(rx), length(ry), length(rz)
    n_sp_cells = nx * ny * nz
    nvx, nvy, nvz = patch.Nv
    f = patch.f

    # Precompute 1D velocity node tables (tiny stack/L1 arrays)
    vx_tbl = ntuple(β -> vmin[1] + dv[1] * (ξv[β] + 1.0) * 0.5, Val(Pv))
    vy_tbl = ntuple(γ -> vmin[2] + dv[2] * (ξv[γ] + 1.0) * 0.5, Val(Pv))
    vz_tbl = ntuple(δ -> vmin[3] + dv[3] * (ξv[δ] + 1.0) * 0.5, Val(Pv))
    dvx, dvy, dvz = dv[1], dv[2], dv[3]

    n_sp_nodes = n_sp_cells * nn
    if n_sp_cells >= max(32, 2 * Threads.nthreads())
        @_cpu_batch for ic in 1:n_sp_cells
            @inbounds begin
                rem0 = ic - 1
                di = rem0 % nx
                rem1 = rem0 ÷ nx
                dj = rem1 % ny
                dk = rem1 ÷ ny
                ci = ilo + di; cj = jlo + dj; ck = klo + dk
                for sp in 1:nn
                    _compute_moments_dense_node!(
                        n_arr, ux_arr, uy_arr, uz_arr, f,
                        ci, cj, ck, ic, sp, n_sp_cells, nvx, nvy, nvz,
                        wv, vx_tbl, vy_tbl, vz_tbl, dvx, dvy, dvz, vol_v, floor_val, vpv,
                    )
                end
            end
        end
    elseif n_sp_nodes >= 32 && n_sp_nodes * nvx * nvy * nvz >= 4096
        @_cpu_batch for idx in 1:n_sp_nodes
            @inbounds begin
                rem_n = idx - 1
                sp = rem_n % nn + 1
                ic = rem_n ÷ nn + 1
                rem0 = ic - 1
                di = rem0 % nx
                rem1 = rem0 ÷ nx
                dj = rem1 % ny
                dk = rem1 ÷ ny
                ci = ilo + di; cj = jlo + dj; ck = klo + dk
                _compute_moments_dense_node!(
                    n_arr, ux_arr, uy_arr, uz_arr, f,
                    ci, cj, ck, ic, sp, n_sp_cells, nvx, nvy, nvz,
                    wv, vx_tbl, vy_tbl, vz_tbl, dvx, dvy, dvz, vol_v, floor_val, vpv,
                )
            end
        end
    else
        @inbounds for ic in 1:n_sp_cells
            rem0 = ic - 1
            di = rem0 % nx
            rem1 = rem0 ÷ nx
            dj = rem1 % ny
            dk = rem1 ÷ ny
            ci = ilo + di; cj = jlo + dj; ck = klo + dk
            for sp in 1:nn
                _compute_moments_dense_node!(
                    n_arr, ux_arr, uy_arr, uz_arr, f,
                    ci, cj, ck, ic, sp, n_sp_cells, nvx, nvy, nvz,
                    wv, vx_tbl, vy_tbl, vz_tbl, dvx, dvy, dvz, vol_v, floor_val, vpv,
                )
            end
        end
    end
    return nothing
end

@muladd function _compute_moments_sparse_patch!(
        n_arr, ux_arr, uy_arr, uz_arr,
        patch::PhasePatch{ND, FT},
        ξv::SVector{Pv, Float64}, wv::SVector{Pv, Float64},
        vmin::SVector{3, Float64}, dv::SVector{3, Float64},
        vol_v::Float64, floor_val::Float64, nn::Int, ::Val{Pv},
    ) where {ND, FT, Pv}
    rx, ry, rz = patch.rx, patch.ry, patch.rz
    nx = length(rx); ny = length(ry)
    ilo = first(rx); jlo = first(ry); klo = first(rz)
    offsets = patch.cell_offsets
    blocks = patch.cell_blocks
    coords = patch.block_coords
    f = patch.f

    @inbounds for k in rz, j in ry, i in rx
        ic = (i - ilo) + nx * ((j - jlo) + ny * (k - klo)) + 1
        lo = offsets[ic]
        hi = offsets[ic + 1] - 1
        for sp in 1:nn
            s0 = 0.0; s1x = 0.0; s1y = 0.0; s1z = 0.0
            for idx in lo:hi
                b = blocks[idx]
                ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
                vx = SVector{Pv, Float64}(ntuple(β -> vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5), Val(Pv)))
                vy = SVector{Pv, Float64}(ntuple(γ -> vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5), Val(Pv)))
                vz = SVector{Pv, Float64}(ntuple(δ -> vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5), Val(Pv)))
                for δ in 1:Pv
                    wδ = wv[δ]; vzδ = vz[δ]
                    for γ in 1:Pv
                        wγδ = wv[γ] * wδ; vyγ = vy[γ]
                        t0 = 0.0; tx = 0.0
                        for β in 1:Pv
                            fv = Float64(f[β, γ, δ, sp, b]) * wv[β]
                            t0 += fv
                            tx += fv * vx[β]
                        end
                        s0 += wγδ * t0
                        s1x += wγδ * tx
                        s1y += wγδ * vyγ * t0
                        s1z += wγδ * vzδ * t0
                    end
                end
            end
            n_val = vol_v * s0
            inv_n = inv(max(n_val, floor_val))
            n_arr[i, j, k, sp] = n_val
            ux_arr[i, j, k, sp] = vol_v * s1x * inv_n
            uy_arr[i, j, k, sp] = vol_v * s1y * inv_n
            uz_arr[i, j, k, sp] = vol_v * s1z * inv_n
        end
    end
    return nothing
end

"""
    compute_moments!(fields, ps, basis_v, grid; n_floor=1e-4)

Integrate the 0th and 1st velocity moments `(n, ux, uy, uz)` from `ps` into `fields`
using exact GLL quadrature weights.
"""
@muladd function compute_moments!(
        fields::DGHybridFields{ND},
        ps::PhaseSpaceLevel{ND, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        n_floor::Real = 1.0e-4,
    ) where {ND, FT, Pv}
    L = ps.lev + 1
    nn = fields.n_nodes
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    wv = SVector{Pv, Float64}(basis_v.w)
    vmin = grid.vmin
    dv = grid.dv
    floor_val = Float64(n_floor)

    AMReX.each_fab(fields.n[L]) do mfi, vbx, n_arr
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        ux_arr = AMReX.array4(fields.ux[L], mfi)
        uy_arr = AMReX.array4(fields.uy[L], mfi)
        uz_arr = AMReX.array4(fields.uz[L], mfi)

        if !patch.sparse
            _compute_moments_dense_patch!(
                n_arr, ux_arr, uy_arr, uz_arr,
                patch, ξv, wv, vmin, dv, vol_v, floor_val, nn, Val(Pv),
            )
            return
        end
        _compute_moments_sparse_patch!(
            n_arr, ux_arr, uy_arr, uz_arr,
            patch, ξv, wv, vmin, dv, vol_v, floor_val, nn, Val(Pv),
        )
    end
    return nothing
end

# ==============================================================================
# Positivity-Preserving Zhang-Shu Limiter
# ==============================================================================

@inline function _spatial_weight(sp::Int, wx::SVector{P, FT}, ::Val{1}) where {P, FT}
    return @inbounds wx[sp]
end
@inline function _spatial_weight(sp::Int, wx::SVector{P, FT}, ::Val{2}) where {P, FT}
    ax = (sp - 1) % P + 1
    ay = (sp - 1) ÷ P + 1
    return @inbounds wx[ax] * wx[ay]
end
@inline function _spatial_weight(sp::Int, wx::SVector{P, FT}, ::Val{3}) where {P, FT}
    rem0 = sp - 1
    ax = rem0 % P + 1
    rem1 = rem0 ÷ P
    ay = rem1 % P + 1
    az = rem1 ÷ P + 1
    return @inbounds wx[ax] * wx[ay] * wx[az]
end

const _MIN_LIMITER_BATCH = 64

@inline function _zhang_shu_block!(
        b::Int,
        f,
        wx::SVector{P, FT},
        wv::SVector{Pv, FT},
        eps_t::FT,
        inv_norm::FT,
        nn::Int,
        ::Val{ND},
    ) where {ND, FT, P, Pv}
    @inbounds begin
        has_neg = false
        for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            if f[β, γ, δ, sp, b] < zero(FT)
                has_neg = true
                break
            end
        end
        !has_neg && return nothing

        sum_w = zero(FT)
        f_min = f[1, 1, 1, 1, b]
        for sp in 1:nn
            ws = _spatial_weight(sp, wx, Val(ND))
            for δ in 1:Pv, γ in 1:Pv
                wgs = wv[γ] * wv[δ] * ws
                for β in 1:Pv
                    v = f[β, γ, δ, sp, b]
                    sum_w += v * (wv[β] * wgs)
                    f_min = min(f_min, v)
                end
            end
        end
        f_min >= zero(FT) && return nothing

        f_bar = sum_w * inv_norm
        theta = if f_bar > zero(FT)
            min(one(FT), f_bar / (f_bar - f_min + eps_t))
        else
            zero(FT)
        end

        for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            v = f[β, γ, δ, sp, b]
            f[β, γ, δ, sp, b] = max(zero(FT), theta * (v - f_bar) + f_bar)
        end
    end
    return nothing
end

function _zhang_shu_patch!(
        patch::PhasePatch{ND, FT},
        wx::SVector{P, FT},
        wv::SVector{Pv, FT},
        eps_t::FT,
        inv_norm::FT,
        nn::Int,
    ) where {ND, FT, P, Pv}
    f = patch.f
    n_act = patch.n_active
    vnd = Val(ND)
    if n_act >= _MIN_LIMITER_BATCH
        @_cpu_batch for b in 1:n_act
            _zhang_shu_block!(b, f, wx, wv, eps_t, inv_norm, nn, vnd)
        end
    else
        @inbounds for b in 1:n_act
            _zhang_shu_block!(b, f, wx, wv, eps_t, inv_norm, nn, vnd)
        end
    end
    return nothing
end

"""
    zhang_shu_limiter!(ps, basis_x, basis_v; eps_tiny=1e-12)

Apply the conservative positivity-preserving Zhang-Shu linear scaling limiter
to every active phase-space element across all local AMReX patches.
"""
function zhang_shu_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT};
        eps_tiny::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    wx = basis_x.w
    wv = basis_v.w
    eps_t = FT(eps_tiny)
    inv_norm = FT(1.0 / (2.0^(ND + 3)))
    nn = P^ND

    for patch in values(ps.patches)
        _zhang_shu_patch!(patch, wx, wv, eps_t, inv_norm, nn)
    end
    return nothing
end

@inline function _subcell_block!(
        b::Int,
        f,
        q_v::SVector{Pv, FT},
        wv::SVector{Pv, FT},
        nn::Int,
    ) where {FT, Pv}
    @inbounds begin
        has_neg = false
        for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            if f[β, γ, δ, sp, b] < zero(FT)
                has_neg = true
                break
            end
        end
        !has_neg && return nothing
        # Project out 50% of highest Legendre mode along vx (conserves cell mean)
        for sp in 1:nn, δ in 1:Pv, γ in 1:Pv
            c_hi = zero(FT)
            for β in 1:Pv
                c_hi += wv[β] * q_v[β] * f[β, γ, δ, sp, b]
            end
            half_c = FT(0.5) * c_hi
            for β in 1:Pv
                f[β, γ, δ, sp, b] -= half_c * q_v[β]
            end
        end
    end
    return nothing
end

function _subcell_patch!(
        patch::PhasePatch{ND, FT},
        q_v::SVector{Pv, FT},
        wv::SVector{Pv, FT},
        nn::Int,
    ) where {ND, FT, Pv}
    f = patch.f
    n_act = patch.n_active
    if n_act >= _MIN_LIMITER_BATCH
        @_cpu_batch for b in 1:n_act
            _subcell_block!(b, f, q_v, wv, nn)
        end
    else
        @inbounds for b in 1:n_act
            _subcell_block!(b, f, q_v, wv, nn)
        end
    end
    return nothing
end

"""
    subcell_limiter!(ps, basis_x, basis_v; eps_tiny=1e-12)

Modal-filtered sub-cell positivity limiter: damps the highest Legendre mode along
spatial/velocity axes when an element has negative undershoots, then enforces
positivity via conservative Zhang-Shu scaling.
"""
function subcell_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT};
        eps_tiny::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    q_v = basis_v.modal_hi
    wv = basis_v.w
    nn = P^ND
    for patch in values(ps.patches)
        _subcell_patch!(patch, q_v, wv, nn)
    end
    return zhang_shu_limiter!(ps, basis_x, basis_v; eps_tiny = eps_tiny)
end

function _moment_preserving_patch!(
        patch::PhasePatch{ND, FT},
        ξv::SVector{Pv, FT},
        wv::SVector{Pv, FT},
        vmin::SVector{3, Float64},
        dv::SVector{3, Float64},
        vol_v::Float64,
        nn::Int,
    ) where {ND, FT, Pv}
    patch.n_active == 0 && return nothing
    coords = patch.block_coords; f = patch.f
    # Check if patch has any negative values at all (fast path)
    any_neg = false
    @inbounds for b in 1:patch.n_active, sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        if f[β, γ, δ, sp, b] < zero(FT)
            any_neg = true; break
        end
    end
    !any_neg && return nothing

    cell_map = Dict{NTuple{3, Int32}, Vector{Int}}()
    for b in 1:patch.n_active
        push!(get!(cell_map, (coords[1, b], coords[2, b], coords[3, b]), Int[]), b)
    end

    for blist in values(cell_map)
        for sp in 1:nn
            # Record pre-limiter moments
            m_pre = zero(MVector{5, Float64})
            has_neg_node = false
            @inbounds for b in blist
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    fv = Float64(f[β, γ, δ, sp, b])
                    fv < 0.0 && (has_neg_node = true)
                    vx = vmin[1] + dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                    vy = vmin[2] + dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                    vz = vmin[3] + dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                    wt = Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                    fw = fv * wt
                    m_pre[1] += fw; m_pre[2] += fw * vx; m_pre[3] += fw * vy; m_pre[4] += fw * vz
                    m_pre[5] += fw * (vx * vx + vy * vy + vz * vz)
                end
            end
            !has_neg_node && continue
            m_pre[1] <= 1.0e-12 && continue

            # Clamp negative values to zero
            @inbounds for b in blist, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                f[β, γ, δ, sp, b] < zero(FT) && (f[β, γ, δ, sp, b] = zero(FT))
            end

            # Compute moment defect & 5x5 Gram matrix weighted by positive f
            G = zero(MMatrix{5, 5, Float64})
            dm = copy(m_pre)
            @inbounds for b in blist
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    fv = Float64(f[β, γ, δ, sp, b])
                    fv <= 0.0 && continue
                    vx = vmin[1] + dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                    vy = vmin[2] + dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                    vz = vmin[3] + dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                    wt = Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                    fw = fv * wt
                    ψ = SVector{5, Float64}(1.0, vx, vy, vz, vx * vx + vy * vy + vz * vz)
                    for j in 1:5
                        dm[j] -= fw * ψ[j]
                        for i in 1:5
                            G[i, j] += fw * ψ[i] * ψ[j]
                        end
                    end
                end
            end
            λ = (SMatrix{5, 5, Float64}(G) + 1.0e-12 * I) \ SVector{5, Float64}(dm)
            # Apply multiplicative correction f <- f * max(0, 1 + λ·ψ)
            @inbounds for b in blist
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    fv = Float64(f[β, γ, δ, sp, b])
                    fv <= 0.0 && continue
                    vx = vmin[1] + dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                    vy = vmin[2] + dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                    vz = vmin[3] + dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                    c = λ[1] + λ[2] * vx + λ[3] * vy + λ[4] * vz + λ[5] * (vx * vx + vy * vy + vz * vz)
                    f[β, γ, δ, sp, b] = FT(max(0.0, fv * (1.0 + c)))
                end
            end
        end
    end
    return nothing
end

"""
    moment_preserving_limiter!(ps, basis_x, basis_v, grid; eps_tiny=1e-12)

Positivity limiter that first records exact discrete 0th/1st/2nd velocity moments
`(n, n u, E_kin)` per spatial node, applies Zhang-Shu positivity clamping, and then
applies a conservative 5x5 Lagrange-multiplier projection on positive nodes so that
mass, momentum, and kinetic energy are preserved.
"""
function moment_preserving_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        eps_tiny::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    ξv = basis_v.ξ; wv = basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    nn = P^ND

    for patch in values(ps.patches)
        _moment_preserving_patch!(patch, ξv, wv, grid.vmin, grid.dv, vol_v, nn)
    end
    return nothing
end

"Dispatch to the selected positivity limiter (`:zhang_shu`, `:subcell`, or `:moment_preserving`)."
function apply_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        mode::Symbol = :zhang_shu,
    ) where {ND, FT, P, Pv}
    if mode === :zhang_shu
        zhang_shu_limiter!(ps, basis_x, basis_v)
    elseif mode === :subcell
        subcell_limiter!(ps, basis_x, basis_v)
    elseif mode === :moment_preserving
        moment_preserving_limiter!(ps, basis_x, basis_v, grid)
    else
        throw(ArgumentError("Unsupported limiter_mode :$mode"))
    end
    return nothing
end
