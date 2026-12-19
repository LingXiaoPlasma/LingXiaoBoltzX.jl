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

@inline function _add_ends(v::SVector{Pv, FT}, d1::FT, dP::FT) where {Pv, FT}
    return SVector{Pv, FT}(
        ntuple(β -> β == 1 ? @inbounds(v[1]) + d1 : (β == Pv ? @inbounds(v[Pv]) + dP : @inbounds(v[β])), Val(Pv))
    )
end

@inline function _upwind_vx_pos_face(
        vx::SVector{Pv, FT}, vx_all_pos::Bool, own::SVector{Pv, FT}, f, bc,
        n_p::Int, γ::Int, δ::Int, sp_nbr::Int, s_bc::Int, fc::Int, iv::Int,
        ::Val{Pv},
    ) where {Pv, FT}
    vx_all_pos && return vx .* own
    nbr = n_p > 0 ? _vrow(f, γ, δ, sp_nbr, n_p, Val(Pv)) : (n_p < 0 ? _bcrow(bc, γ, δ, s_bc, fc, iv, Val(Pv)) : zero(SVector{Pv, FT}))
    return _upwind(vx, own, nbr)
end

@inline function _upwind_vx_neg_face(
        vx::SVector{Pv, FT}, vx_all_neg::Bool, own::SVector{Pv, FT}, f, bc,
        n_m::Int, γ::Int, δ::Int, sp_nbr::Int, s_bc::Int, fc::Int, iv::Int,
        ::Val{Pv},
    ) where {Pv, FT}
    vx_all_neg && return vx .* own
    nbr = n_m > 0 ? _vrow(f, γ, δ, sp_nbr, n_m, Val(Pv)) : (n_m < 0 ? _bcrow(bc, γ, δ, s_bc, fc, iv, Val(Pv)) : zero(SVector{Pv, FT}))
    return _upwind(vx, nbr, own)
end

@inline function _upwind_scalar_pos_face(
        a::FT, own::SVector{Pv, FT}, f, bc,
        n_p::Int, γ::Int, δ::Int, sp_nbr::Int, s_bc::Int, fc::Int, iv::Int,
        ::Val{Pv},
    ) where {Pv, FT}
    if a > zero(FT)
        return a .* own
    elseif a < zero(FT)
        nbr = n_p > 0 ? _vrow(f, γ, δ, sp_nbr, n_p, Val(Pv)) : (n_p < 0 ? _bcrow(bc, γ, δ, s_bc, fc, iv, Val(Pv)) : zero(SVector{Pv, FT}))
        return a .* nbr
    else
        return zero(SVector{Pv, FT})
    end
end

@inline function _upwind_scalar_neg_face(
        a::FT, own::SVector{Pv, FT}, f, bc,
        n_m::Int, γ::Int, δ::Int, sp_nbr::Int, s_bc::Int, fc::Int, iv::Int,
        ::Val{Pv},
    ) where {Pv, FT}
    if a < zero(FT)
        return a .* own
    elseif a > zero(FT)
        nbr = n_m > 0 ? _vrow(f, γ, δ, sp_nbr, n_m, Val(Pv)) : (n_m < 0 ? _bcrow(bc, γ, δ, s_bc, fc, iv, Val(Pv)) : zero(SVector{Pv, FT}))
        return a .* nbr
    else
        return zero(SVector{Pv, FT})
    end
end

@muladd @inline function _vlasov_vel_rhs(
        own::SVector{Pv, FT}, f,
        γ::Int, δ::Int, sp::Int, b::Int,
        ax_s::FT, a_y::SVector{Pv, FT}, a_z::SVector{Pv, FT},
        n_vxp::Int, n_vxm::Int, n_vyp::Int, n_vym::Int, n_vzp::Int, n_vzm::Int,
        Dwv::SMatrix{Pv, Pv, FT}, winvv::SVector{Pv, FT},
        cvx::FT, cvy::FT, cvz::FT,
        ::Val{Pv},
    ) where {Pv, FT}
    z = zero(SVector{Pv, FT})
    @inbounds begin
        Lvx = z
        Lvy = z
        Lvz = z
        for m in 1:Pv
            Lvx = Lvx .+ Dwv[:, m] .* own[m]
            Lvy = Lvy .+ Dwv[γ, m] .* _vrow(f, m, δ, sp, b, Val(Pv))
            Lvz = Lvz .+ Dwv[δ, m] .* _vrow(f, γ, m, sp, b, Val(Pv))
        end
        Lvx = Lvx .* ax_s
        Lvy = Lvy .* a_y
        Lvz = Lvz .* a_z

        fpx = n_vxp == 0 ? zero(FT) : f[1, γ, δ, sp, n_vxp]
        fmx = n_vxm == 0 ? zero(FT) : f[Pv, γ, δ, sp, n_vxm]
        tP = ax_s > zero(FT) ? ax_s * own[Pv] : ax_s * fpx
        t1 = ax_s > zero(FT) ? ax_s * fmx : ax_s * own[1]
        Lvx = _add_ends(Lvx, -t1 * winvv[1], tP * winvv[Pv])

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

        return cvx .* Lvx .+ cvy .* Lvy .+ cvz .* Lvz
    end
end

@muladd @inline function _write_stage_row!(
        dest, f_base, own::SVector{Pv, FT}, rhs_v::SVector{Pv, FT},
        c_base::FT, c_src::FT, c_dt::FT,
        γ::Int, δ::Int, sp::Int, b::Int, ::Val{Pv},
    ) where {Pv, FT}
    res = c_base == zero(FT) ?
        (c_src .* own .+ c_dt .* rhs_v) :
        (c_base .* _vrow(f_base, γ, δ, sp, b, Val(Pv)) .+ c_src .* own .+ c_dt .* rhs_v)
    @inbounds for β in 1:Pv
        dest[β, γ, δ, sp, b] = res[β]
    end
    return nothing
end

function _vlasov_stage_impl!(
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
    if grid.is_gpu || _is_gpu_ps(ps)
        return _gpu_vlasov_stage_impl!(
            ps, fields, basis_x, basis_v, grid, c_base, c_src, c_dt, block_lists,
            dest_field, src_field, base_field, qm_override, cell_type_imf,
        )
    end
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
        blist = block_lists === nothing ? nothing : get(block_lists, gid, nothing)
        if blist !== nothing && isempty(blist)
            return
        end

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

        if blist === nothing
            _vlasov_patch_stage!(
                dest, fsrc, fbas, cb, cs, cdt,
                ex_arr, ey_arr, ez_arr, bx_arr, by_arr, bz_arr,
                patch, basis_x, basis_v, inv_dx, vmin, dv, dvinv, qm,
                Val(ND), Val(P), Val(Pv), ct_arr,
                b0x, b0y, b0z, has_B0,
            )
        else
            _vlasov_patch_stage_subset!(
                dest, fsrc, fbas, cb, cs, cdt, blist,
                ex_arr, ey_arr, ez_arr, bx_arr, by_arr, bz_arr,
                patch, basis_x, basis_v, inv_dx, vmin, dv, dvinv, qm,
                Val(ND), Val(P), Val(Pv), ct_arr,
                b0x, b0y, b0z, has_B0,
            )
        end
    end
    return nothing
end

"""
    vlasov_stage_update!(ps, fields, basis_x, basis_v, grid, c_base, c_src, c_dt;
                         dest_field=:rhs, src_field=:f, base_field=:f0, qm_override=nothing, cell_type_imf=nothing)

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
    return _vlasov_stage_impl!(
        ps, fields, basis_x, basis_v, grid, c_base, c_src, c_dt, nothing,
        dest_field, src_field, base_field, qm_override, cell_type_imf,
    )
end

"""
    vlasov_stage_update_subset!(ps, fields, basis_x, basis_v, grid, c_base, c_src, c_dt, block_lists;
                                dest_field=:rhs, src_field=:f, base_field=:f0, qm_override=nothing, cell_type_imf=nothing)

Evaluate `dest = c_base * f_base + c_src * f_src + c_dt * L(f_src)` strictly on the block
indices specified in `block_lists[gid]` for each patch `gid`.
"""
function vlasov_stage_update_subset!(
        ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        c_base::Real,
        c_src::Real,
        c_dt::Real,
        block_lists::AbstractDict{Int, Vector{Int}};
        dest_field::Symbol = :rhs,
        src_field::Symbol = :f,
        base_field::Symbol = :f0,
        qm_override::Union{Nothing, Real} = nothing,
        cell_type_imf::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT, P, Pv}
    return _vlasov_stage_impl!(
        ps, fields, basis_x, basis_v, grid, c_base, c_src, c_dt, block_lists,
        dest_field, src_field, base_field, qm_override, cell_type_imf,
    )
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
    return _VlasovStageParams{FT, P, Pv, DxM, DvM}(
        c_base, c_src, c_dt, qm, has_B0,
        cx, cy, cz, cvx, cvy, cvz,
        vmin, dv, vx_ref, vy_ref, vz_ref,
        basis_x.D_weak, basis_x.w_inv, basis_v.D_weak, basis_v.w_inv,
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
    vpv = Val(Pv)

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
        vx_all_pos = vx[1] >= zero(FT)
        vx_all_neg = vx[Pv] <= zero(FT)

        for ax in 1:P
            qex = qm * FT(Ex[ci, cj, ck, ax])
            qey = qm * FT(Ey[ci, cj, ck, ax])
            qez = qm * FT(Ez[ci, cj, ck, ax])
            qbx = qm * (has_B0 ? FT(Bx[ci, cj, ck, ax] + B0x[ci, cj, ck, ax]) : FT(Bx[ci, cj, ck, ax]))
            qby = qm * (has_B0 ? FT(By[ci, cj, ck, ax] + B0y[ci, cj, ck, ax]) : FT(By[ci, cj, ck, ax]))
            qbz = qm * (has_B0 ? FT(Bz[ci, cj, ck, ax] + B0z[ci, cj, ck, ax]) : FT(Bz[ci, cj, ck, ax]))
            vx_qbz = vx .* qbz
            vx_qby = vx .* qby

            for δ in 1:Pv
                vz = vz_v[δ]
                vz_qby = vz * qby
                a_y = (qey + vz * qbx) .- vx_qbz

                for γ in 1:Pv
                    vy = vy_v[γ]
                    ax_s = qex + vy * qbz - vz_qby
                    a_z = (qez - vy * qbx) .+ vx_qby
                    own = _vrow(f, γ, δ, ax, b, vpv)

                    Lv = _vlasov_vel_rhs(
                        own, f, γ, δ, ax, b,
                        ax_s, a_y, a_z,
                        n_vxp, n_vxm, n_vyp, n_vym, n_vzp, n_vzm,
                        Dwv, winvv, cvx, cvy, cvz, vpv,
                    )

                    # Spatial x volume + surface
                    Lx = z
                    for m in 1:P
                        Lx = Lx .+ Dwx[ax, m] .* _vrow(f, γ, δ, m, b, vpv)
                    end
                    Lx = Lx .* vx
                    if ax == P
                        Lx = Lx .+ _upwind_vx_pos_face(vx, vx_all_pos, own, f, bc_xp, n_xp, γ, δ, 1, 1, 1, iv, vpv) .* winvx[P]
                    elseif ax == 1
                        Lx = Lx .- _upwind_vx_neg_face(vx, vx_all_neg, own, f, bc_xm, n_xm, γ, δ, P, 1, 1, iv, vpv) .* winvx[1]
                    end

                    rhs_v = .-(cx .* Lx .+ Lv)
                    _write_stage_row!(dest, f_base, own, rhs_v, c_base, c_src, c_dt, γ, δ, ax, b, vpv)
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
    vpv = Val(Pv)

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
        vx_all_pos = vx[1] >= zero(FT)
        vx_all_neg = vx[Pv] <= zero(FT)
        is_cut = ct_arr !== nothing && ct_arr[ci, cj, ck, 1] == Int32(1)

        for ay in 1:P, ax in 1:P
            sp = node_index_2d(ax, ay, P)
            qex = qm * FT(Ex[ci, cj, ck, sp])
            qey = qm * FT(Ey[ci, cj, ck, sp])
            qez = qm * FT(Ez[ci, cj, ck, sp])
            qbx = qm * (has_B0 ? FT(Bx[ci, cj, ck, sp] + B0x[ci, cj, ck, sp]) : FT(Bx[ci, cj, ck, sp]))
            qby = qm * (has_B0 ? FT(By[ci, cj, ck, sp] + B0y[ci, cj, ck, sp]) : FT(By[ci, cj, ck, sp]))
            qbz = qm * (has_B0 ? FT(Bz[ci, cj, ck, sp] + B0z[ci, cj, ck, sp]) : FT(Bz[ci, cj, ck, sp]))
            vx_qbz = vx .* qbz
            vx_qby = vx .* qby

            for δ in 1:Pv
                vz = vz_v[δ]
                vz_qby = vz * qby
                a_y = (qey + vz * qbx) .- vx_qbz

                for γ in 1:Pv
                    vy = vy_v[γ]
                    ax_s = qex + vy * qbz - vz_qby
                    a_z = (qez - vy * qbx) .+ vx_qby
                    own = _vrow(f, γ, δ, sp, b, vpv)

                    Lv = _vlasov_vel_rhs(
                        own, f, γ, δ, sp, b,
                        ax_s, a_y, a_z,
                        n_vxp, n_vxm, n_vyp, n_vym, n_vzp, n_vzm,
                        Dwv, winvv, cvx, cvy, cvz, vpv,
                    )

                    # Spatial x & y (switches to conservative GLL sub-cell upwind FV on obstacle cut cells)
                    if is_cut
                        vyv = fill(vy, SVector{Pv, FT})
                        fl_x = ax == 1 ? (n_xm > 0 ? _vrow(f, γ, δ, node_index_2d(P, ay, P), n_xm, vpv) : (n_xm < 0 ? _bcrow(bc_xm, γ, δ, ay, fc_x, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_2d(ax - 1, ay, P), b, vpv)
                        fr_x = ax == P ? (n_xp > 0 ? _vrow(f, γ, δ, node_index_2d(1, ay, P), n_xp, vpv) : (n_xp < 0 ? _bcrow(bc_xp, γ, δ, ay, fc_x, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_2d(ax + 1, ay, P), b, vpv)
                        Lx = (_upwind(vx, own, fr_x) .- _upwind(vx, fl_x, own)) .* winvx[ax]
                        fl_y = ay == 1 ? (n_ym > 0 ? _vrow(f, γ, δ, node_index_2d(ax, P, P), n_ym, vpv) : (n_ym < 0 ? _bcrow(bc_ym, γ, δ, ax, fc_y, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_2d(ax, ay - 1, P), b, vpv)
                        fr_y = ay == P ? (n_yp > 0 ? _vrow(f, γ, δ, node_index_2d(ax, 1, P), n_yp, vpv) : (n_yp < 0 ? _bcrow(bc_yp, γ, δ, ax, fc_y, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_2d(ax, ay + 1, P), b, vpv)
                        Ly = (_upwind(vyv, own, fr_y) .- _upwind(vyv, fl_y, own)) .* winvx[ay]
                    else
                        Lx = z; Ly = z
                        for m in 1:P
                            Lx = Lx .+ Dwx[ax, m] .* _vrow(f, γ, δ, node_index_2d(m, ay, P), b, vpv)
                            Ly = Ly .+ Dwx[ay, m] .* _vrow(f, γ, δ, node_index_2d(ax, m, P), b, vpv)
                        end
                        Lx = Lx .* vx
                        Ly = Ly .* vy

                        if ax == P
                            Lx = Lx .+ _upwind_vx_pos_face(vx, vx_all_pos, own, f, bc_xp, n_xp, γ, δ, node_index_2d(1, ay, P), ay, fc_x, iv, vpv) .* winvx[P]
                        elseif ax == 1
                            Lx = Lx .- _upwind_vx_neg_face(vx, vx_all_neg, own, f, bc_xm, n_xm, γ, δ, node_index_2d(P, ay, P), ay, fc_x, iv, vpv) .* winvx[1]
                        end
                        if ay == P
                            Ly = Ly .+ _upwind_scalar_pos_face(vy, own, f, bc_yp, n_yp, γ, δ, node_index_2d(ax, 1, P), ax, fc_y, iv, vpv) .* winvx[P]
                        elseif ay == 1
                            Ly = Ly .- _upwind_scalar_neg_face(vy, own, f, bc_ym, n_ym, γ, δ, node_index_2d(ax, P, P), ax, fc_y, iv, vpv) .* winvx[1]
                        end
                    end

                    rhs_v = .-(cx .* Lx .+ cy .* Ly .+ Lv)
                    _write_stage_row!(dest, f_base, own, rhs_v, c_base, c_src, c_dt, γ, δ, sp, b, vpv)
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
    vpv = Val(Pv)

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
        vx_all_pos = vx[1] >= zero(FT)
        vx_all_neg = vx[Pv] <= zero(FT)
        is_cut = ct_arr !== nothing && ct_arr[ci, cj, ck, 1] == Int32(1)

        for az in 1:P, ay in 1:P, ax in 1:P
            sp = node_index_3d(ax, ay, az, P)
            qex = qm * FT(Ex[ci, cj, ck, sp])
            qey = qm * FT(Ey[ci, cj, ck, sp])
            qez = qm * FT(Ez[ci, cj, ck, sp])
            qbx = qm * (has_B0 ? FT(Bx[ci, cj, ck, sp] + B0x[ci, cj, ck, sp]) : FT(Bx[ci, cj, ck, sp]))
            qby = qm * (has_B0 ? FT(By[ci, cj, ck, sp] + B0y[ci, cj, ck, sp]) : FT(By[ci, cj, ck, sp]))
            qbz = qm * (has_B0 ? FT(Bz[ci, cj, ck, sp] + B0z[ci, cj, ck, sp]) : FT(Bz[ci, cj, ck, sp]))
            vx_qbz = vx .* qbz
            vx_qby = vx .* qby
            sx = ay + P * (az - 1)
            sy = ax + P * (az - 1)
            sz = ax + P * (ay - 1)

            for δ in 1:Pv
                vz = vz_v[δ]
                vz_qby = vz * qby
                a_y = (qey + vz * qbx) .- vx_qbz

                for γ in 1:Pv
                    vy = vy_v[γ]
                    ax_s = qex + vy * qbz - vz_qby
                    a_z = (qez - vy * qbx) .+ vx_qby
                    own = _vrow(f, γ, δ, sp, b, vpv)

                    Lv = _vlasov_vel_rhs(
                        own, f, γ, δ, sp, b,
                        ax_s, a_y, a_z,
                        n_vxp, n_vxm, n_vyp, n_vym, n_vzp, n_vzm,
                        Dwv, winvv, cvx, cvy, cvz, vpv,
                    )

                    # Spatial x, y & z (switches to conservative GLL sub-cell upwind FV on obstacle cut cells)
                    if is_cut
                        vyv = fill(vy, SVector{Pv, FT})
                        vzv = fill(vz, SVector{Pv, FT})
                        fl_x = ax == 1 ? (n_xm > 0 ? _vrow(f, γ, δ, node_index_3d(P, ay, az, P), n_xm, vpv) : (n_xm < 0 ? _bcrow(bc_xm, γ, δ, sx, fc_x, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_3d(ax - 1, ay, az, P), b, vpv)
                        fr_x = ax == P ? (n_xp > 0 ? _vrow(f, γ, δ, node_index_3d(1, ay, az, P), n_xp, vpv) : (n_xp < 0 ? _bcrow(bc_xp, γ, δ, sx, fc_x, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_3d(ax + 1, ay, az, P), b, vpv)
                        Lx = (_upwind(vx, own, fr_x) .- _upwind(vx, fl_x, own)) .* winvx[ax]

                        fl_y = ay == 1 ? (n_ym > 0 ? _vrow(f, γ, δ, node_index_3d(ax, P, az, P), n_ym, vpv) : (n_ym < 0 ? _bcrow(bc_ym, γ, δ, sy, fc_y, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_3d(ax, ay - 1, az, P), b, vpv)
                        fr_y = ay == P ? (n_yp > 0 ? _vrow(f, γ, δ, node_index_3d(ax, 1, az, P), n_yp, vpv) : (n_yp < 0 ? _bcrow(bc_yp, γ, δ, sy, fc_y, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_3d(ax, ay + 1, az, P), b, vpv)
                        Ly = (_upwind(vyv, own, fr_y) .- _upwind(vyv, fl_y, own)) .* winvx[ay]

                        fl_z = az == 1 ? (n_zm > 0 ? _vrow(f, γ, δ, node_index_3d(ax, ay, P, P), n_zm, vpv) : (n_zm < 0 ? _bcrow(bc_zm, γ, δ, sz, fc_z, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_3d(ax, ay, az - 1, P), b, vpv)
                        fr_z = az == P ? (n_zp > 0 ? _vrow(f, γ, δ, node_index_3d(ax, ay, 1, P), n_zp, vpv) : (n_zp < 0 ? _bcrow(bc_zp, γ, δ, sz, fc_z, iv, vpv) : z)) : _vrow(f, γ, δ, node_index_3d(ax, ay, az + 1, P), b, vpv)
                        Lz = (_upwind(vzv, own, fr_z) .- _upwind(vzv, fl_z, own)) .* winvx[az]
                    else
                        Lx = z; Ly = z; Lz = z
                        for m in 1:P
                            Lx = Lx .+ Dwx[ax, m] .* _vrow(f, γ, δ, node_index_3d(m, ay, az, P), b, vpv)
                            Ly = Ly .+ Dwx[ay, m] .* _vrow(f, γ, δ, node_index_3d(ax, m, az, P), b, vpv)
                            Lz = Lz .+ Dwx[az, m] .* _vrow(f, γ, δ, node_index_3d(ax, ay, m, P), b, vpv)
                        end
                        Lx = Lx .* vx; Ly = Ly .* vy; Lz = Lz .* vz

                        if ax == P
                            Lx = Lx .+ _upwind_vx_pos_face(vx, vx_all_pos, own, f, bc_xp, n_xp, γ, δ, node_index_3d(1, ay, az, P), sx, fc_x, iv, vpv) .* winvx[P]
                        elseif ax == 1
                            Lx = Lx .- _upwind_vx_neg_face(vx, vx_all_neg, own, f, bc_xm, n_xm, γ, δ, node_index_3d(P, ay, az, P), sx, fc_x, iv, vpv) .* winvx[1]
                        end
                        if ay == P
                            Ly = Ly .+ _upwind_scalar_pos_face(vy, own, f, bc_yp, n_yp, γ, δ, node_index_3d(ax, 1, az, P), sy, fc_y, iv, vpv) .* winvx[P]
                        elseif ay == 1
                            Ly = Ly .- _upwind_scalar_neg_face(vy, own, f, bc_ym, n_ym, γ, δ, node_index_3d(ax, P, az, P), sy, fc_y, iv, vpv) .* winvx[1]
                        end
                        if az == P
                            Lz = Lz .+ _upwind_scalar_pos_face(vz, own, f, bc_zp, n_zp, γ, δ, node_index_3d(ax, ay, 1, P), sz, fc_z, iv, vpv) .* winvx[P]
                        elseif az == 1
                            Lz = Lz .- _upwind_scalar_neg_face(vz, own, f, bc_zm, n_zm, γ, δ, node_index_3d(ax, ay, P, P), sz, fc_z, iv, vpv) .* winvx[1]
                        end
                    end

                    rhs_v = .-(cx .* Lx .+ cy .* Ly .+ cz .* Lz .+ Lv)
                    _write_stage_row!(dest, f_base, own, rhs_v, c_base, c_src, c_dt, γ, δ, sp, b, vpv)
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

function _vlasov_patch_stage_subset!(
        dest::Array{FT, 5}, f::Array{FT, 5}, f_base::Array{FT, 5},
        c_base::FT, c_src::FT, c_dt::FT, blist::Vector{Int},
        Ex, Ey, Ez, Bx, By, Bz,
        patch::PhasePatch{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        inv_dx::NTuple{3, Float64},
        vmin::SVector{3, FT},
        dv::SVector{3, FT},
        dv_inv::SVector{3, FT},
        qm::FT,
        ::Val{ND}, ::Val{P}, ::Val{Pv},
        ct_arr = nothing,
        B0x = Bx, B0y = By, B0z = Bz, has_B0::Bool = false,
    ) where {ND, FT, P, Pv}
    em = (Ex, Ey, Ez, Bx, By, Bz, B0x, B0y, B0z)
    params = _build_stage_params(c_base, c_src, c_dt, patch, basis_x, basis_v, inv_dx, vmin, dv, dv_inv, qm, has_B0)
    coords = patch.block_coords
    nbrs = patch.neighbors
    bcs = ntuple(d -> patch.f_bc[d], Val(2 * ND))
    nb = length(blist)
    if nb >= _MIN_VLASOV_BATCH
        @_cpu_batch for idx in 1:nb
            b = blist[idx]
            if ND == 1
                _vlasov_block_1d!(b, dest, f, f_base, coords, nbrs, bcs, em, params)
            elseif ND == 2
                _vlasov_block_2d!(b, dest, f, f_base, coords, nbrs, bcs, em, params, ct_arr)
            else
                _vlasov_block_3d!(b, dest, f, f_base, coords, nbrs, bcs, em, params, ct_arr)
            end
        end
    else
        @inbounds for idx in 1:nb
            b = blist[idx]
            if ND == 1
                _vlasov_block_1d!(b, dest, f, f_base, coords, nbrs, bcs, em, params)
            elseif ND == 2
                _vlasov_block_2d!(b, dest, f, f_base, coords, nbrs, bcs, em, params, ct_arr)
            else
                _vlasov_block_3d!(b, dest, f, f_base, coords, nbrs, bcs, em, params, ct_arr)
            end
        end
    end
    return nothing
end

# ==============================================================================
# Moment Reduction directly into AMReX MultiFabs (n, ux, uy, uz)
# ==============================================================================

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

@inline function _decode_cell_ijk(ic::Int, ilo::Int, jlo::Int, klo::Int, nx::Int, ny::Int)
    rem0 = ic - 1
    di = rem0 % nx
    rem1 = rem0 ÷ nx
    dj = rem1 % ny
    dk = rem1 ÷ ny
    return (ilo + di, jlo + dj, klo + dk)
end

@muladd function _compute_moments_dense_patch!(
        n_arr, ux_arr, uy_arr, uz_arr,
        patch::PhasePatch{ND, FT},
        f::Array{FT, 5},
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

    # Precompute 1D velocity node tables (tiny stack/L1 arrays)
    vx_tbl = ntuple(β -> vmin[1] + dv[1] * (ξv[β] + 1.0) * 0.5, Val(Pv))
    vy_tbl = ntuple(γ -> vmin[2] + dv[2] * (ξv[γ] + 1.0) * 0.5, Val(Pv))
    vz_tbl = ntuple(δ -> vmin[3] + dv[3] * (ξv[δ] + 1.0) * 0.5, Val(Pv))
    dvx, dvy, dvz = dv[1], dv[2], dv[3]

    n_sp_nodes = n_sp_cells * nn
    if n_sp_cells >= max(32, 2 * Threads.nthreads())
        @_cpu_batch for ic in 1:n_sp_cells
            @inbounds begin
                ci, cj, ck = _decode_cell_ijk(ic, ilo, jlo, klo, nx, ny)
                for sp in 1:nn
                    _compute_moments_dense_node!(
                        n_arr, ux_arr, uy_arr, uz_arr, f,
                        ci, cj, ck, ic, sp, n_sp_cells, nvx, nvy, nvz,
                        wv, vx_tbl, vy_tbl, vz_tbl, dvx, dvy, dvz, vol_v, floor_val, vpv,
                    )
                end
            end
        end
    elseif n_sp_nodes >= max(8, 2 * Threads.nthreads()) && n_sp_nodes * nvx * nvy * nvz >= 1024
        @_cpu_batch for idx in 1:n_sp_nodes
            @inbounds begin
                rem_n = idx - 1
                sp = rem_n % nn + 1
                ic = rem_n ÷ nn + 1
                ci, cj, ck = _decode_cell_ijk(ic, ilo, jlo, klo, nx, ny)
                _compute_moments_dense_node!(
                    n_arr, ux_arr, uy_arr, uz_arr, f,
                    ci, cj, ck, ic, sp, n_sp_cells, nvx, nvy, nvz,
                    wv, vx_tbl, vy_tbl, vz_tbl, dvx, dvy, dvz, vol_v, floor_val, vpv,
                )
            end
        end
    else
        @inbounds for ic in 1:n_sp_cells
            ci, cj, ck = _decode_cell_ijk(ic, ilo, jlo, klo, nx, ny)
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

@inline function _compute_moments_dense_patch!(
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
    return _compute_moments_dense_patch!(
        n_arr, ux_arr, uy_arr, uz_arr,
        patch, patch.f, ξv, wv, vmin, dv, vol_v, floor_val, nn, vpv,
    )
end

@muladd function _compute_moments_sparse_patch!(
        n_arr, ux_arr, uy_arr, uz_arr,
        patch::PhasePatch{ND, FT},
        f::Array{FT, 5},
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
    compute_moments!(fields, ps, basis_v, grid; n_floor=1e-4, src_field=:f)

Integrate the 0th and 1st velocity moments `(n, ux, uy, uz)` from `ps` (`src_field`
in `:f`, `:f0`, or `:rhs`) into `fields` using exact GLL quadrature weights.
"""
@muladd function compute_moments!(
        fields::DGHybridFields{ND},
        ps::PhaseSpaceLevel{ND, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        n_floor::Real = 1.0e-4,
        src_field::Symbol = :f,
    ) where {ND, FT, Pv}
    if grid.is_gpu || _is_gpu_ps(ps)
        return _gpu_compute_moments!(
            fields, ps, basis_v, grid;
            n_floor = n_floor, src_field = src_field,
        )
    end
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
        f = _patch_buf(patch, src_field)
        ux_arr = AMReX.array4(fields.ux[L], mfi)
        uy_arr = AMReX.array4(fields.uy[L], mfi)
        uz_arr = AMReX.array4(fields.uz[L], mfi)

        if !patch.sparse
            _compute_moments_dense_patch!(
                n_arr, ux_arr, uy_arr, uz_arr,
                patch, f, ξv, wv, vmin, dv, vol_v, floor_val, nn, Val(Pv),
            )
            return
        end
        _compute_moments_sparse_patch!(
            n_arr, ux_arr, uy_arr, uz_arr,
            patch, f, ξv, wv, vmin, dv, vol_v, floor_val, nn, Val(Pv),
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
    if _is_gpu_ps(ps)
        return _gpu_zhang_shu_limiter!(ps, basis_x, basis_v; eps_tiny = eps_tiny)
    end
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

@inline _sp_weight_flat(w, idx::Int, ::Val{P}, ::Val{1}) where {P} = @inbounds w[idx + 1]
@inline function _sp_weight_flat(w, idx::Int, ::Val{P}, ::Val{2}) where {P}
    ix = idx % P + 1
    iy = idx ÷ P + 1
    return @inbounds w[ix] * w[iy]
end
@inline function _sp_weight_flat(w, idx::Int, ::Val{P}, ::Val{3}) where {P}
    ix = idx % P + 1
    t = idx ÷ P
    iy = t % P + 1
    iz = t ÷ P + 1
    return @inbounds w[ix] * w[iy] * w[iz]
end

@muladd @inline function _subcell_velocity_slice!(
        f::AbstractArray{FT}, base::Int, wv, eps_tiny::FT, ::Val{Pv},
    ) where {FT, Pv}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        v0 = f[base + 1]
        s_min = v0
        s_max = v0
        @simd for k in 2:stride_v
            vk = f[base + k]
            s_min = min(s_min, vk)
            s_max = max(s_max, vk)
        end
        s_min >= zero(FT) && return false
        s_max <= zero(FT) && return true

        for round in 1:2
            still_neg_round = false
            for δ in 1:Pv
                wd = wv[δ]
                off_d = base + (δ - 1) * stride_z
                for γ in 1:Pv
                    wg = wv[γ]
                    wgd = wg * wd
                    off_gd = off_d + (γ - 1) * Pv
                    for β in 1:Pv
                        i = off_gd + β
                        val = f[i]
                        val >= zero(FT) && continue
                        wb = wv[β]
                        w_i = wb * wgd
                        D = -val * w_i

                        v1 = β > 1 ? f[i - 1] : zero(FT)
                        v2 = β < Pv ? f[i + 1] : zero(FT)
                        v3 = γ > 1 ? f[i - Pv] : zero(FT)
                        v4 = γ < Pv ? f[i + Pv] : zero(FT)
                        v5 = δ > 1 ? f[i - stride_z] : zero(FT)
                        v6 = δ < Pv ? f[i + stride_z] : zero(FT)

                        m_tot = zero(FT)
                        v1 > zero(FT) && (m_tot = m_tot + v1 * (wv[β - 1] * wgd))
                        v2 > zero(FT) && (m_tot = m_tot + v2 * (wv[β + 1] * wgd))
                        v3 > zero(FT) && (m_tot = m_tot + v3 * (wb * wv[γ - 1] * wd))
                        v4 > zero(FT) && (m_tot = m_tot + v4 * (wb * wv[γ + 1] * wd))
                        v5 > zero(FT) && (m_tot = m_tot + v5 * (wb * wg * wv[δ - 1]))
                        v6 > zero(FT) && (m_tot = m_tot + v6 * (wb * wg * wv[δ + 1]))

                        if m_tot > D
                            keep = one(FT) - D / m_tot
                            v1 > zero(FT) && (f[i - 1] = v1 * keep)
                            v2 > zero(FT) && (f[i + 1] = v2 * keep)
                            v3 > zero(FT) && (f[i - Pv] = v3 * keep)
                            v4 > zero(FT) && (f[i + Pv] = v4 * keep)
                            v5 > zero(FT) && (f[i - stride_z] = v5 * keep)
                            v6 > zero(FT) && (f[i + stride_z] = v6 * keep)
                            f[i] = zero(FT)
                        elseif m_tot > zero(FT)
                            v1 > zero(FT) && (f[i - 1] = zero(FT))
                            v2 > zero(FT) && (f[i + 1] = zero(FT))
                            v3 > zero(FT) && (f[i - Pv] = zero(FT))
                            v4 > zero(FT) && (f[i + Pv] = zero(FT))
                            v5 > zero(FT) && (f[i - stride_z] = zero(FT))
                            v6 > zero(FT) && (f[i + stride_z] = zero(FT))
                            new_val = val + m_tot / w_i
                            f[i] = new_val
                            still_neg_round |= (new_val < zero(FT))
                        else
                            still_neg_round = true
                        end
                    end
                end
            end
            !still_neg_round && return false
            round == 2 && break
        end

        s_min2 = f[base + 1]
        @simd for k in 2:stride_v
            s_min2 = min(s_min2, f[base + k])
        end
        s_min2 >= zero(FT) && return false

        sum_w = zero(FT)
        for δ in 1:Pv
            wd = wv[δ]
            off_d = base + (δ - 1) * stride_z
            for γ in 1:Pv
                wgd = wv[γ] * wd
                off_gd = off_d + (γ - 1) * Pv
                for β in 1:Pv
                    sum_w = sum_w + f[off_gd + β] * (wv[β] * wgd)
                end
            end
        end

        f_bar = sum_w * FT(0.125)
        if f_bar > zero(FT)
            denom = f_bar - s_min2
            theta = denom > zero(FT) ? min(one(FT), f_bar / denom) : one(FT)
            @simd for k in 1:stride_v
                val = f[base + k]
                f[base + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
            end
            return false
        end
        return true
    end
end

# Shared spatial-fiber Zhang-Shu pass across P^ND spatial nodes at fixed (β, γ, δ).
# Returns `true` if any spatial fiber still has a non-positive mean (needs velocity-slice fallback).
@muladd @inline function _spatial_fiber_zhang_shu_block!(
        f::AbstractArray{FT}, w, base_b::Int, nsp::Int, stride_z::Int, stride_v::Int,
        vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND},
    )::Bool where {FT, P, Pv, ND}
    inv_sp = FT(1 / 2^ND)
    any_neg_after_sp = false
    @inbounds for gd in 0:(stride_z - 1)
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
    return any_neg_after_sp
end

# Shared block-wise Zhang-Shu fallback for subcell and moment-preserving limiters.
@muladd @inline function _blockwise_zhang_shu_fallback!(
        f::AbstractArray{FT}, w, wv, base_b::Int, nsp::Int, n_blk::Int,
        stride_z::Int, stride_v::Int, eps_tiny::FT,
        vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND},
    ) where {FT, P, Pv, ND}
    @inbounds begin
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
        @simd for k in 1:n_blk
            val = f[base_b + k]
            f[base_b + k] = max(zero(FT), theta * (val - f_bar) + f_bar)
        end
    end
    return nothing
end

@muladd @inline function _subcell_block_nd!(
        f::AbstractArray{FT}, w, wv, b::Int, eps_tiny::FT, vp::Val{P}, vpv::Val{Pv}, vnd::Val{ND},
    ) where {FT, P, Pv, ND}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        nsp = P^ND
        n_blk = nsp * stride_v
        base_b = (b - 1) * n_blk

        f_min_blk = f[base_b + 1]
        @simd for k in 2:n_blk
            f_min_blk = min(f_min_blk, f[base_b + k])
        end
        f_min_blk >= zero(FT) && return nothing

        _spatial_fiber_zhang_shu_block!(f, w, base_b, nsp, stride_z, stride_v, vp, vpv, vnd) || return nothing

        still_neg = false
        for idx in 0:(nsp - 1)
            still_neg |= _subcell_velocity_slice!(f, base_b + idx * stride_v, wv, eps_tiny, vpv)
        end
        !still_neg && return nothing

        _blockwise_zhang_shu_fallback!(f, w, wv, base_b, nsp, n_blk, stride_z, stride_v, eps_tiny, vp, vpv, vnd)
    end
    return nothing
end

function _subcell_patch!(
        patch::PhasePatch{ND, FT},
        wx::SVector{P, FT},
        wv::SVector{Pv, FT},
        eps_t::FT,
    ) where {ND, FT, P, Pv}
    f = patch.f
    n_act = patch.n_active
    vp, vpv, vnd = Val(P), Val(Pv), Val(ND)
    if n_act >= _MIN_LIMITER_BATCH
        @_cpu_batch for b in 1:n_act
            _subcell_block_nd!(f, wx, wv, b, eps_t, vp, vpv, vnd)
        end
    else
        @inbounds for b in 1:n_act
            _subcell_block_nd!(f, wx, wv, b, eps_t, vp, vpv, vnd)
        end
    end
    return nothing
end

"""
    subcell_limiter!(ps, basis_x, basis_v; eps_tiny=1e-12)

Two-stage sub-cell positivity limiter:
1. Spatial-fiber Zhang–Shu limiting across `P^ND` spatial nodes at fixed `(β, γ, δ)`,
   preserving velocity moments and kinetic energy identically when spatial fiber means are positive.
2. Isotropic 6-neighbor positive-mass sub-cell borrowing on each `Pv³` velocity slice
   (plus slice-wise and block-wise Zhang–Shu fallbacks).
"""
function subcell_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT};
        eps_tiny::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    if _is_gpu_ps(ps)
        return _gpu_subcell_limiter!(ps, basis_x, basis_v; eps_tiny = eps_tiny)
    end
    wx = basis_x.w
    wv = basis_v.w
    eps_t = FT(eps_tiny)
    for patch in values(ps.patches)
        _subcell_patch!(patch, wx, wv, eps_t)
    end
    return nothing
end

@inline function _mp_normalize_dv2(dv, ::Type{FT}) where {FT}
    dx2 = FT(dv[1]) * FT(dv[1])
    dy2 = FT(dv[2]) * FT(dv[2])
    dz2 = FT(dv[3]) * FT(dv[3])
    dmax = max(dx2, max(dy2, dz2))
    inv_d = dmax > zero(FT) ? inv(dmax) : one(FT)
    sx = dx2 * inv_d
    sy = dy2 * inv_d
    sz = dz2 * inv_d
    c0 = (sx + sy + sz) * FT(1 / 3)
    return SVector{3, FT}(sx, sy, sz), c0
end

# Cancellation-free per-node increment of shifted dual objective:
#   Δψ_k(Δ) = 0.5 * max(0, fk + Δ)^2 - 0.5 * max(0, fk)^2 - fk * Δ
# Avoids O(f_pos^2) cancellation when |f_neg| << |f_pos|.
@muladd @inline function _mp_dpsi_node(fk::FT, d::FT, val::FT) where {FT}
    half = FT(0.5)
    if fk > zero(FT)
        return val > zero(FT) ? (half * d * d) : (fk * (half * fk - val))
    else
        return val > zero(FT) ? (half * (fk * fk + d * d)) : (-fk * d)
    end
end

@muladd @inline function _mp_eval_dual_5(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        lam::SVector{5, FT}, ::Val{Pv},
    ) where {FT, Pv}
    stride_z = Pv * Pv
    sx, sy, sz = s_dv[1], s_dv[2], s_dv[3]
    l1, l2, l3, l4, l5 = lam[1], lam[2], lam[3], lam[4], lam[5]
    r1 = zero(FT); r2 = zero(FT); r3 = zero(FT); r4 = zero(FT); r5 = zero(FT)
    j11 = zero(FT); j12 = zero(FT); j13 = zero(FT); j14 = zero(FT); j15 = zero(FT)
    j22 = zero(FT); j23 = zero(FT); j24 = zero(FT); j25 = zero(FT)
    j33 = zero(FT); j34 = zero(FT); j35 = zero(FT)
    j44 = zero(FT); j45 = zero(FT); j55 = zero(FT)
    dpsi = zero(FT)
    n_pos = 0
    @inbounds for δ in 1:Pv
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
                wt = wv[β] * wgd
                xx = ξv[β]
                p5 = sx * xx * xx + qyz
                fk = f[off_gd + β]
                d = l1 + l2 * xx + l3 * xy + l4 * xz + l5 * p5
                val = fk + d
                dpsi += wt * _mp_dpsi_node(fk, d, val)
                diff = val > zero(FT) ? d : -fk
                wdiff = wt * diff
                r1 += wdiff
                r2 += wdiff * xx
                r3 += wdiff * xy
                r4 += wdiff * xz
                r5 += wdiff * p5
                if val > zero(FT)
                    n_pos += 1
                    j11 += wt
                    j12 += wt * xx
                    j13 += wt * xy
                    j14 += wt * xz
                    j15 += wt * p5
                    j22 += wt * xx * xx
                    j23 += wt * xx * xy
                    j24 += wt * xx * xz
                    j25 += wt * xx * p5
                    j33 += wt * xy * xy
                    j34 += wt * xy * xz
                    j35 += wt * xy * p5
                    j44 += wt * xz * xz
                    j45 += wt * xz * p5
                    j55 += wt * p5 * p5
                end
            end
        end
    end
    R = SVector{5, FT}(r1, r2, r3, r4, r5)
    J = @SMatrix [
        j11 j12 j13 j14 j15;
        j12 j22 j23 j24 j25;
        j13 j23 j33 j34 j35;
        j14 j24 j34 j44 j45;
        j15 j25 j35 j45 j55
    ]
    return dpsi, R, J, n_pos
end

@muladd @inline function _mp_eval_psi_5(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        lam::SVector{5, FT}, ::Val{Pv},
    ) where {FT, Pv}
    stride_z = Pv * Pv
    sx, sy, sz = s_dv[1], s_dv[2], s_dv[3]
    l1, l2, l3, l4, l5 = lam[1], lam[2], lam[3], lam[4], lam[5]
    dpsi = zero(FT)
    @inbounds for δ in 1:Pv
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
                fk = f[off_gd + β]
                d = l1 + l2 * xx + l3 * xy + l4 * xz + l5 * (sx * xx * xx + qyz)
                dpsi += (wv[β] * wgd) * _mp_dpsi_node(fk, d, fk + d)
            end
        end
    end
    return dpsi
end

# Static SPD Cholesky solve (N = 4 or 5), portable across CPU and GPU kernels
@muladd @inline function _chol_solve(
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

@muladd @inline function _mp_try_5!(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        m1::FT, vpv::Val{Pv},
    ) where {FT, Pv}
    tol = FT === Float32 ? FT(5.0e-5) : FT(1.0e-13)
    rtol = tol * m1
    lam = zero(SVector{5, FT})
    I5 = SMatrix{5, 5, FT}(1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1)
    for _ in 1:12
        psi, R, J, n_pos = _mp_eval_dual_5(f, base, ξv, wv, s_dv, c0, lam, vpv)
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
        ok, dlam_pos = _chol_solve(J + (FT(1.0e-13) * trJ) * I5, R)
        if !ok
            ok, dlam_pos = _chol_solve(J + (FT(1.0e-9) * trJ) * I5, R)
            ok || return false
        end
        dlam = -dlam_pos
        slope = R[1] * dlam[1] + R[2] * dlam[2] + R[3] * dlam[3] + R[4] * dlam[4] + R[5] * dlam[5]
        slope >= zero(FT) && return false
        alpha = one(FT)
        accepted = false
        for _ in 1:8
            cand = lam + alpha * dlam
            psi_c = _mp_eval_psi_5(f, base, ξv, wv, s_dv, c0, cand, vpv)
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

@muladd @inline function _mp_eval_dual_4(
        f::AbstractArray{FT}, base::Int, ξv, wv, lam::SVector{4, FT}, ::Val{Pv},
    ) where {FT, Pv}
    stride_z = Pv * Pv
    l1, l2, l3, l4 = lam[1], lam[2], lam[3], lam[4]
    r1 = zero(FT); r2 = zero(FT); r3 = zero(FT); r4 = zero(FT)
    j11 = zero(FT); j12 = zero(FT); j13 = zero(FT); j14 = zero(FT)
    j22 = zero(FT); j23 = zero(FT); j24 = zero(FT)
    j33 = zero(FT); j34 = zero(FT); j44 = zero(FT)
    dpsi = zero(FT)
    n_pos = 0
    @inbounds for δ in 1:Pv
        wd = wv[δ]
        xz = ξv[δ]
        off_d = base + (δ - 1) * stride_z
        for γ in 1:Pv
            wgd = wv[γ] * wd
            xy = ξv[γ]
            off_gd = off_d + (γ - 1) * Pv
            for β in 1:Pv
                wt = wv[β] * wgd
                xx = ξv[β]
                fk = f[off_gd + β]
                d = l1 + l2 * xx + l3 * xy + l4 * xz
                val = fk + d
                dpsi += wt * _mp_dpsi_node(fk, d, val)
                diff = val > zero(FT) ? d : -fk
                wdiff = wt * diff
                r1 += wdiff
                r2 += wdiff * xx
                r3 += wdiff * xy
                r4 += wdiff * xz
                if val > zero(FT)
                    n_pos += 1
                    j11 += wt
                    j12 += wt * xx
                    j13 += wt * xy
                    j14 += wt * xz
                    j22 += wt * xx * xx
                    j23 += wt * xx * xy
                    j24 += wt * xx * xz
                    j33 += wt * xy * xy
                    j34 += wt * xy * xz
                    j44 += wt * xz * xz
                end
            end
        end
    end
    R = SVector{4, FT}(r1, r2, r3, r4)
    J = @SMatrix [
        j11 j12 j13 j14;
        j12 j22 j23 j24;
        j13 j23 j33 j34;
        j14 j24 j34 j44
    ]
    return dpsi, R, J, n_pos
end

@muladd @inline function _mp_eval_psi_4(
        f::AbstractArray{FT}, base::Int, ξv, wv, lam::SVector{4, FT}, ::Val{Pv},
    ) where {FT, Pv}
    stride_z = Pv * Pv
    l1, l2, l3, l4 = lam[1], lam[2], lam[3], lam[4]
    dpsi = zero(FT)
    @inbounds for δ in 1:Pv
        wd = wv[δ]
        xz = ξv[δ]
        off_d = base + (δ - 1) * stride_z
        for γ in 1:Pv
            wgd = wv[γ] * wd
            xy = ξv[γ]
            off_gd = off_d + (γ - 1) * Pv
            for β in 1:Pv
                fk = f[off_gd + β]
                d = l1 + l2 * ξv[β] + l3 * xy + l4 * xz
                dpsi += (wv[β] * wgd) * _mp_dpsi_node(fk, d, fk + d)
            end
        end
    end
    return dpsi
end

@muladd @inline function _mp_try_4!(
        f::AbstractArray{FT}, base::Int, ξv, wv, m1::FT, vpv::Val{Pv},
    ) where {FT, Pv}
    tol = FT === Float32 ? FT(5.0e-5) : FT(1.0e-13)
    rtol = tol * m1
    lam = zero(SVector{4, FT})
    I4 = SMatrix{4, 4, FT}(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    for _ in 1:12
        psi, R, J, n_pos = _mp_eval_dual_4(f, base, ξv, wv, lam, vpv)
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
        ok, dlam_pos = _chol_solve(J + (FT(1.0e-13) * trJ) * I4, R)
        if !ok
            ok, dlam_pos = _chol_solve(J + (FT(1.0e-9) * trJ) * I4, R)
            ok || return false
        end
        dlam = -dlam_pos
        slope = R[1] * dlam[1] + R[2] * dlam[2] + R[3] * dlam[3] + R[4] * dlam[4]
        slope >= zero(FT) && return false
        alpha = one(FT)
        accepted = false
        for _ in 1:8
            cand = lam + alpha * dlam
            psi_c = _mp_eval_psi_4(f, base, ξv, wv, cand, vpv)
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

@muladd @inline function _moment_preserving_velocity_slice!(
        f::AbstractArray{FT}, base::Int, ξv, wv, s_dv::SVector{3, FT}, c0::FT,
        eps_tiny::FT, vpv::Val{Pv},
    ) where {FT, Pv}
    @inbounds begin
        stride_z = Pv * Pv
        stride_v = Pv * stride_z
        v0 = f[base + 1]
        s_min = v0
        s_max = v0
        @simd for k in 2:stride_v
            vk = f[base + k]
            s_min = min(s_min, vk)
            s_max = max(s_max, vk)
        end
        s_min >= zero(FT) && return false
        s_max <= zero(FT) && return true

        m1 = zero(FT)
        for δ in 1:Pv
            wd = wv[δ]
            off_d = base + (δ - 1) * stride_z
            for γ in 1:Pv
                wgd = wv[γ] * wd
                off_gd = off_d + (γ - 1) * Pv
                for β in 1:Pv
                    m1 += f[off_gd + β] * (wv[β] * wgd)
                end
            end
        end
        m1 <= zero(FT) && return true

        if _mp_try_5!(f, base, ξv, wv, s_dv, c0, m1, vpv)
            return false
        end
        if _mp_try_4!(f, base, ξv, wv, m1, vpv)
            return false
        end
        return _subcell_velocity_slice!(f, base, wv, eps_tiny, vpv)
    end
end

@muladd @inline function _mp_block_nd!(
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
        @simd for k in 2:n_blk
            f_min_blk = min(f_min_blk, f[base_b + k])
        end
        f_min_blk >= zero(FT) && return nothing

        _spatial_fiber_zhang_shu_block!(f, w, base_b, nsp, stride_z, stride_v, vp, vpv, vnd) || return nothing

        still_neg = false
        for idx in 0:(nsp - 1)
            still_neg |= _moment_preserving_velocity_slice!(f, base_b + idx * stride_v, ξv, wv, s_dv, c0, eps_tiny, vpv)
        end
        !still_neg && return nothing

        _blockwise_zhang_shu_fallback!(f, w, wv, base_b, nsp, n_blk, stride_z, stride_v, eps_tiny, vp, vpv, vnd)
    end
    return nothing
end

function _moment_preserving_patch!(
        patch::PhasePatch{ND, FT},
        wx::SVector{P, FT},
        ξv::SVector{Pv, FT},
        wv::SVector{Pv, FT},
        s_dv::SVector{3, FT},
        c0::FT,
        eps_t::FT,
    ) where {ND, FT, P, Pv}
    f = patch.f
    n_act = patch.n_active
    vp, vpv, vnd = Val(P), Val(Pv), Val(ND)
    if n_act >= _MIN_LIMITER_BATCH
        @_cpu_batch for b in 1:n_act
            _mp_block_nd!(f, wx, ξv, wv, s_dv, c0, b, eps_t, vp, vpv, vnd)
        end
    else
        @inbounds for b in 1:n_act
            _mp_block_nd!(f, wx, ξv, wv, s_dv, c0, b, eps_t, vp, vpv, vnd)
        end
    end
    return nothing
end

"""
    moment_preserving_limiter!(ps, basis_x, basis_v, grid; eps_tiny=1e-12)

Convex semismooth-Newton moment-preserving positivity limiter:
1. Spatial-fiber Zhang–Shu limiting across `P^ND` spatial nodes at fixed `(β, γ, δ)`.
2. Per-velocity-slice strictly convex projection `min_{g >= 0} 0.5 ∑ w_k (g_k - f_k)^2`
   preserving the 5 moments `(1, ξx, ξy, ξz, s_x ξx² + s_y ξy² + s_z ξz² - c0)` via
   regularized Cholesky + Armijo backtracking, with 4-moment, sub-cell, and block-wise
   Zhang–Shu fallbacks. Zero heap allocations per call.
"""
function moment_preserving_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        eps_tiny::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    if _is_gpu_ps(ps)
        return _gpu_moment_preserving_limiter!(ps, basis_x, basis_v, grid; eps_tiny = eps_tiny)
    end
    wx = basis_x.w
    ξv = basis_v.ξ
    wv = basis_v.w
    s_dv, c0 = _mp_normalize_dv2(grid.dv, FT)
    eps_t = FT(eps_tiny)
    for patch in values(ps.patches)
        _moment_preserving_patch!(patch, wx, ξv, wv, s_dv, c0, eps_t)
    end
    return nothing
end

@inline _apply_limiter!(ps, basis_x, basis_v, grid, ::Val{:zhang_shu}) =
    zhang_shu_limiter!(ps, basis_x, basis_v)
@inline _apply_limiter!(ps, basis_x, basis_v, grid, ::Val{:subcell}) =
    subcell_limiter!(ps, basis_x, basis_v)
@inline _apply_limiter!(ps, basis_x, basis_v, grid, ::Val{:moment_preserving}) =
    moment_preserving_limiter!(ps, basis_x, basis_v, grid)
@noinline _apply_limiter!(ps, basis_x, basis_v, grid, ::Val{LM}) where {LM} =
    throw(ArgumentError("Unknown limiter mode :$LM; expected :zhang_shu, :subcell, or :moment_preserving"))

"Dispatch to the selected positivity limiter (`:zhang_shu`, `:subcell`, or `:moment_preserving`)."
function apply_limiter!(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        mode::Union{Symbol, Val} = :zhang_shu,
    ) where {ND, FT, P, Pv}
    if mode isa Val
        return _apply_limiter!(ps, basis_x, basis_v, grid, mode)
    elseif mode === :zhang_shu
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
