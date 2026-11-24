# ==============================================================================
# Exact High-Order GLL Spatial AMR (1D/2D/3D Prolongation, L² Restriction,
# MPI-Safe Coarse–Fine Mortars & Fine-Preserving Dynamic Regridding)
# ==============================================================================

"""
    prolongate_dg_1d!(u_left, u_right, u_coarse, basis)

Exact Lagrange prolongation of a 1D `P`-node GLL polynomial on `[-1, 1]` onto its
two 2:1 child elements `[-1, 0]` (`u_left`) and `[0, 1]` (`u_right`).
"""
@inline function prolongate_dg_1d!(
        u_left::AbstractVector{FT},
        u_right::AbstractVector{FT},
        u_coarse::AbstractVector{FT},
        basis::GLLBasis{P},
    ) where {P, FT}
    PL = basis.P_left
    PR = basis.P_right
    @inbounds for i in 1:P
        sl = zero(FT)
        sr = zero(FT)
        for j in 1:P
            uc = u_coarse[j]
            sl += FT(PL[i, j]) * uc
            sr += FT(PR[i, j]) * uc
        end
        u_left[i] = sl
        u_right[i] = sr
    end
    return nothing
end

"""
    restrict_dg_1d!(u_coarse, u_left, u_right, basis)

Exact conservative `L²` restriction of two 1D child GLL elements (`u_left`, `u_right`)
onto their parent coarse element (`u_coarse`). Satisfies exact polynomial reproduction
(`R_L P_L + R_R P_R = I`) and exact integral conservation.
"""
@inline function restrict_dg_1d!(
        u_coarse::AbstractVector{FT},
        u_left::AbstractVector{FT},
        u_right::AbstractVector{FT},
        basis::GLLBasis{P},
    ) where {P, FT}
    RL = basis.R_left
    RR = basis.R_right
    @inbounds for i in 1:P
        s = zero(FT)
        for j in 1:P
            s += FT(RL[i, j]) * u_left[j] + FT(RR[i, j]) * u_right[j]
        end
        u_coarse[i] = s
    end
    return nothing
end

"""
    prolongate_dg_2d!(u_00, u_10, u_01, u_11, u_coarse, basis)

Tensor-product 2D exact Lagrange prolongation of a `P × P` GLL element (stored in
column-major linear order `ax + P*(ay-1)`) onto its 4 children `(cx, cy) ∈ {0,1}²`.
"""
function prolongate_dg_2d!(
        u_00::AbstractVector{FT},
        u_10::AbstractVector{FT},
        u_01::AbstractVector{FT},
        u_11::AbstractVector{FT},
        u_coarse::AbstractVector{FT},
        basis::GLLBasis{P},
    ) where {P, FT}
    PL = basis.P_left
    PR = basis.P_right
    tmp_L = MMatrix{P, P, FT}(undef)
    tmp_R = MMatrix{P, P, FT}(undef)
    @inbounds for ay in 1:P, ix in 1:P
        sl = zero(FT); sr = zero(FT)
        for jx in 1:P
            uc = u_coarse[node_index_2d(jx, ay, P)]
            sl += FT(PL[ix, jx]) * uc
            sr += FT(PR[ix, jx]) * uc
        end
        tmp_L[ix, ay] = sl
        tmp_R[ix, ay] = sr
    end
    @inbounds for iy in 1:P, ix in 1:P
        s00 = zero(FT); s10 = zero(FT); s01 = zero(FT); s11 = zero(FT)
        for jy in 1:P
            ply = FT(PL[iy, jy])
            pry = FT(PR[iy, jy])
            tl = tmp_L[ix, jy]
            tr = tmp_R[ix, jy]
            s00 += ply * tl
            s10 += ply * tr
            s01 += pry * tl
            s11 += pry * tr
        end
        idx = node_index_2d(ix, iy, P)
        u_00[idx] = s00
        u_10[idx] = s10
        u_01[idx] = s01
        u_11[idx] = s11
    end
    return nothing
end

"""
    restrict_dg_2d!(u_coarse, u_00, u_10, u_01, u_11, basis)

Tensor-product 2D exact conservative `L²` restriction of 4 child `P × P` GLL elements
onto their parent coarse element.
"""
function restrict_dg_2d!(
        u_coarse::AbstractVector{FT},
        u_00::AbstractVector{FT},
        u_10::AbstractVector{FT},
        u_01::AbstractVector{FT},
        u_11::AbstractVector{FT},
        basis::GLLBasis{P},
    ) where {P, FT}
    RL = basis.R_left
    RR = basis.R_right
    tmp_B = MMatrix{P, P, FT}(undef)
    tmp_T = MMatrix{P, P, FT}(undef)
    @inbounds for jy in 1:P, ix in 1:P
        sb = zero(FT); st = zero(FT)
        for jx in 1:P
            idx = node_index_2d(jx, jy, P)
            rl = FT(RL[ix, jx]); rr = FT(RR[ix, jx])
            sb += rl * u_00[idx] + rr * u_10[idx]
            st += rl * u_01[idx] + rr * u_11[idx]
        end
        tmp_B[ix, jy] = sb
        tmp_T[ix, jy] = st
    end
    @inbounds for iy in 1:P, ix in 1:P
        s = zero(FT)
        for jy in 1:P
            s += FT(RL[iy, jy]) * tmp_B[ix, jy] + FT(RR[iy, jy]) * tmp_T[ix, jy]
        end
        u_coarse[node_index_2d(ix, iy, P)] = s
    end
    return nothing
end

"""
    prolongate_dg_child!(u_child, u_coarse, cx, cy, cz, basis, ::Val{ND})

Exact tensor-product Lagrange prolongation of a single `ND`-dimensional child
`(cx, cy, cz) ∈ {0, 1}^ND` from `u_coarse`.
"""
@inline function prolongate_dg_child!(
        u_child::AbstractVector{FT},
        u_coarse::AbstractVector{FT},
        cx::Int, cy::Int, cz::Int,
        basis::GLLBasis{P},
        ::Val{1},
    ) where {P, FT}
    Px = cx == 0 ? basis.P_left : basis.P_right
    @inbounds for ix in 1:P
        s = zero(FT)
        for jx in 1:P
            s += FT(Px[ix, jx]) * u_coarse[jx]
        end
        u_child[ix] = s
    end
    return nothing
end

function prolongate_dg_child!(
        u_child::AbstractVector{FT},
        u_coarse::AbstractVector{FT},
        cx::Int, cy::Int, cz::Int,
        basis::GLLBasis{P},
        ::Val{2},
    ) where {P, FT}
    Px = cx == 0 ? basis.P_left : basis.P_right
    Py = cy == 0 ? basis.P_left : basis.P_right
    tmp = MMatrix{P, P, FT}(undef)
    @inbounds for jy in 1:P, ix in 1:P
        s = zero(FT)
        for jx in 1:P
            s += FT(Px[ix, jx]) * u_coarse[node_index_2d(jx, jy, P)]
        end
        tmp[ix, jy] = s
    end
    @inbounds for iy in 1:P, ix in 1:P
        s = zero(FT)
        for jy in 1:P
            s += FT(Py[iy, jy]) * tmp[ix, jy]
        end
        u_child[node_index_2d(ix, iy, P)] = s
    end
    return nothing
end

function prolongate_dg_child!(
        u_child::AbstractVector{FT},
        u_coarse::AbstractVector{FT},
        cx::Int, cy::Int, cz::Int,
        basis::GLLBasis{P},
        ::Val{3},
    ) where {P, FT}
    Px = cx == 0 ? basis.P_left : basis.P_right
    Py = cy == 0 ? basis.P_left : basis.P_right
    Pz = cz == 0 ? basis.P_left : basis.P_right
    tmp1 = MArray{Tuple{P, P, P}, FT}(undef)
    tmp2 = MArray{Tuple{P, P, P}, FT}(undef)
    @inbounds for jz in 1:P, jy in 1:P, ix in 1:P
        s = zero(FT)
        for jx in 1:P
            s += FT(Px[ix, jx]) * u_coarse[node_index_3d(jx, jy, jz, P)]
        end
        tmp1[ix, jy, jz] = s
    end
    @inbounds for jz in 1:P, iy in 1:P, ix in 1:P
        s = zero(FT)
        for jy in 1:P
            s += FT(Py[iy, jy]) * tmp1[ix, jy, jz]
        end
        tmp2[ix, iy, jz] = s
    end
    @inbounds for iz in 1:P, iy in 1:P, ix in 1:P
        s = zero(FT)
        for jz in 1:P
            s += FT(Pz[iz, jz]) * tmp2[ix, iy, jz]
        end
        u_child[node_index_3d(ix, iy, iz, P)] = s
    end
    return nothing
end

"""
    prolongate_dg_3d!(children, u_coarse, basis)

Tensor-product 3D exact Lagrange prolongation of a `P × P × P` GLL element onto
its 8 children `children[1 + cx + 2*cy + 4*cz]` for `(cx, cy, cz) ∈ {0, 1}³`.
"""
function prolongate_dg_3d!(
        children::NTuple{8, AbstractVector{FT}},
        u_coarse::AbstractVector{FT},
        basis::GLLBasis{P},
    ) where {P, FT}
    for cz in 0:1, cy in 0:1, cx in 0:1
        prolongate_dg_child!(children[1 + cx + 2 * cy + 4 * cz], u_coarse, cx, cy, cz, basis, Val(3))
    end
    return nothing
end

"""
    restrict_dg_3d!(u_coarse, children, basis)

Tensor-product 3D exact conservative `L²` restriction of 8 child `P × P × P` GLL
elements `children[1 + cx + 2*cy + 4*cz]` onto their parent coarse element.
"""
function restrict_dg_3d!(
        u_coarse::AbstractVector{FT},
        children::NTuple{8, AbstractVector{FT}},
        basis::GLLBasis{P},
    ) where {P, FT}
    RL = basis.R_left
    RR = basis.R_right
    # Stage 1: restrict along x for each (cy, cz) ∈ {0,1}²
    tx = ntuple(_ -> MArray{Tuple{P, P, P}, FT}(undef), Val(4))
    @inbounds for cz in 0:1, cy in 0:1
        uL = children[1 + 0 + 2 * cy + 4 * cz]
        uR = children[1 + 1 + 2 * cy + 4 * cz]
        dst = tx[1 + cy + 2 * cz]
        for jz in 1:P, jy in 1:P, ix in 1:P
            s = zero(FT)
            for jx in 1:P
                idx = node_index_3d(jx, jy, jz, P)
                s += FT(RL[ix, jx]) * uL[idx] + FT(RR[ix, jx]) * uR[idx]
            end
            dst[ix, jy, jz] = s
        end
    end
    # Stage 2: restrict along y for each cz ∈ {0,1}
    ty = ntuple(_ -> MArray{Tuple{P, P, P}, FT}(undef), Val(2))
    @inbounds for cz in 0:1
        tB = tx[1 + 0 + 2 * cz]
        tT = tx[1 + 1 + 2 * cz]
        dst = ty[1 + cz]
        for jz in 1:P, iy in 1:P, ix in 1:P
            s = zero(FT)
            for jy in 1:P
                s += FT(RL[iy, jy]) * tB[ix, jy, jz] + FT(RR[iy, jy]) * tT[ix, jy, jz]
            end
            dst[ix, iy, jz] = s
        end
    end
    # Stage 3: restrict along z
    t0 = ty[1]; t1 = ty[2]
    @inbounds for iz in 1:P, iy in 1:P, ix in 1:P
        s = zero(FT)
        for jz in 1:P
            s += FT(RL[iz, jz]) * t0[ix, iy, jz] + FT(RR[iz, jz]) * t1[ix, iy, jz]
        end
        u_coarse[node_index_3d(ix, iy, iz, P)] = s
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Zero-Dict, MPI-Safe Multi-Level Field Synchronization (AMReX coarsened_multifab)
# ------------------------------------------------------------------------------

"""
    average_down_dg_fields!(mf_coarse, mf_fine, basis, grid, lev_coarse)

Conservatively restrict every coarse element covered by `lev_coarse + 1` fine
elements using exact GLL `L²` restriction (`R_left`, `R_right`).
MPI-safe and allocation-light via `AMReX.coarsened_multifab` + `AMReX.parallel_copy!`.
"""
function average_down_dg_fields!(
        mf_coarse::AMReX.JlMultiFab,
        mf_fine::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev_coarse::Int,
    ) where {ND, P}
    nn = P^ND
    lev_fine = lev_coarse + 1
    geom_c = AMReX.geometry(grid, lev_coarse)

    # Coarsened-fine staging MultiFab shares mf_fine's DistributionMapping -> 1:1 local FABs
    mf_stage = AMReX.coarsened_multifab(grid.amr, lev_fine, nn, 0)
    uc = Vector{Float64}(undef, nn)
    if ND == 1
        ul = Vector{Float64}(undef, nn)
        ur = Vector{Float64}(undef, nn)
        AMReX.each_fab(mf_stage) do mfi, vbx, c_arr
            f_arr = AMReX.array4(mf_fine, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                for c in 1:nn
                    ul[c] = f_arr[2i,     j, k, c]
                    ur[c] = f_arr[2i + 1, j, k, c]
                end
                restrict_dg_1d!(uc, ul, ur, basis)
                for c in 1:nn
                    c_arr[i, j, k, c] = uc[c]
                end
            end
        end
    elseif ND == 2
        u00 = Vector{Float64}(undef, nn); u10 = Vector{Float64}(undef, nn)
        u01 = Vector{Float64}(undef, nn); u11 = Vector{Float64}(undef, nn)
        AMReX.each_fab(mf_stage) do mfi, vbx, c_arr
            f_arr = AMReX.array4(mf_fine, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                for c in 1:nn
                    u00[c] = f_arr[2i,     2j,     k, c]
                    u10[c] = f_arr[2i + 1, 2j,     k, c]
                    u01[c] = f_arr[2i,     2j + 1, k, c]
                    u11[c] = f_arr[2i + 1, 2j + 1, k, c]
                end
                restrict_dg_2d!(uc, u00, u10, u01, u11, basis)
                for c in 1:nn
                    c_arr[i, j, k, c] = uc[c]
                end
            end
        end
    else
        ch = ntuple(_ -> Vector{Float64}(undef, nn), Val(8))
        AMReX.each_fab(mf_stage) do mfi, vbx, c_arr
            f_arr = AMReX.array4(mf_fine, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                for cz in 0:1, cy in 0:1, cx in 0:1
                    buf = ch[1 + cx + 2 * cy + 4 * cz]
                    fi = 2i + cx; fj = 2j + cy; fk = 2k + cz
                    for c in 1:nn
                        buf[c] = f_arr[fi, fj, fk, c]
                    end
                end
                restrict_dg_3d!(uc, ch, basis)
                for c in 1:nn
                    c_arr[i, j, k, c] = uc[c]
                end
            end
        end
    end

    # MPI-safe copy from coarsened-fine layout into mf_coarse
    AMReX.parallel_copy!(mf_coarse, mf_stage, geom_c; snghost = 0, dnghost = 0)
    return nothing
end

"""
    prolongate_dg_fields!(mf_fine, mf_coarse, basis, grid, lev_fine)

MPI-safe exact GLL prolongation of `mf_coarse` (level `lev_fine - 1`) onto all
valid elements of `mf_fine` (level `lev_fine`) via `AMReX.coarsened_multifab`
+ `AMReX.parallel_copy!`.
"""
function prolongate_dg_fields!(
        mf_fine::AMReX.JlMultiFab,
        mf_coarse::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev_fine::Int,
    ) where {ND, P}
    nn = P^ND
    geom_c = AMReX.geometry(grid, lev_fine - 1)
    mf_stage = AMReX.coarsened_multifab(grid.amr, lev_fine, nn, 0)
    AMReX.parallel_copy!(mf_stage, mf_coarse, geom_c; snghost = 0, dnghost = 0)

    uc = Vector{Float64}(undef, nn)
    uf = Vector{Float64}(undef, nn)
    AMReX.each_fab(mf_fine) do mfi, vbx, f_arr
        c_arr = AMReX.array4(mf_stage, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            ic = fld(i, 2)
            jc = ND >= 2 ? fld(j, 2) : j
            kc = ND >= 3 ? fld(k, 2) : k
            for c in 1:nn
                uc[c] = c_arr[ic, jc, kc, c]
            end
            cx = mod(i, 2)
            cy = ND >= 2 ? mod(j, 2) : 0
            cz = ND >= 3 ? mod(k, 2) : 0
            prolongate_dg_child!(uf, uc, cx, cy, cz, basis, Val(ND))
            for c in 1:nn
                f_arr[i, j, k, c] = uf[c]
            end
        end
    end
    return nothing
end

"""
    fill_coarse_fine_mortar_fields!(mf_fine, mf_coarse, basis, grid, lev_fine)

Fill coarse–fine ghost elements of `mf_fine` (at level `lev_fine = lev_coarse + 1`)
by exact GLL prolongation of the adjacent coarse element in `mf_coarse`.
100% MPI-safe in 1D/2D/3D via `AMReX.coarsened_multifab`, `AMReX.parallel_copy!`,
and `AMReX.contains_cell`.
"""
function fill_coarse_fine_mortar_fields!(
        mf_fine::AMReX.JlMultiFab,
        mf_coarse::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev_fine::Int,
    ) where {ND, P}
    nn = P^ND
    geom_f = AMReX.geometry(grid, lev_fine)
    geom_c = AMReX.geometry(grid, lev_fine - 1)
    fill_field_ghosts!(mf_coarse, geom_c, P, Val(ND); is_periodic = grid.is_periodic)
    fill_field_ghosts!(mf_fine, geom_f, P, Val(ND); is_periodic = grid.is_periodic)

    ng_c = (1, ND >= 2 ? 1 : 0, ND >= 3 ? 1 : 0)
    mf_stage = AMReX.coarsened_multifab(grid.amr, lev_fine, nn, ng_c)
    AMReX.parallel_copy!(mf_stage, mf_coarse, geom_c; snghost = ng_c, dnghost = ng_c)

    fba = AMReX.box_array(grid, lev_fine)
    dom_f = AMReX.domain(geom_f)
    drx, dry, drz = AMReX.bounds(dom_f)
    nx_f = length(drx); ny_f = length(dry); nz_f = length(drz)
    xlo_f = first(drx); ylo_f = first(dry); zlo_f = first(drz)
    xhi_f = last(drx);  yhi_f = last(dry);  zhi_f = last(drz)
    per1 = grid.is_periodic[1]
    per2 = ND >= 2 && grid.is_periodic[2]
    per3 = ND >= 3 && grid.is_periodic[3]

    uc = Vector{Float64}(undef, nn)
    uf = Vector{Float64}(undef, nn)

    AMReX.each_fab(mf_fine) do mfi, vbx, f_arr
        c_arr = AMReX.array4(mf_stage, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        frx, fry, frz = axes(f_arr)[1:3]
        crx, cry, crz = axes(c_arr)[1:3]
        @inbounds for k in frz, j in fry, i in frx
            (i in rx && j in ry && k in rz) && continue
            # Skip non-periodic physical domain exterior (handled by fill_field_ghosts!)
            (!per1 && (i < xlo_f || i > xhi_f)) && continue
            (ND >= 2 && !per2 && (j < ylo_f || j > yhi_f)) && continue
            (ND >= 3 && !per3 && (k < zlo_f || k > zhi_f)) && continue

            iw = per1 ? mod(i - xlo_f, nx_f) + xlo_f : i
            jw = per2 ? mod(j - ylo_f, ny_f) + ylo_f : j
            kw = per3 ? mod(k - zlo_f, nz_f) + zlo_f : k
            # Skip fine–fine ghost cells (already filled by AMReX.fill_boundary!)
            AMReX.contains_cell(fba, Int32(iw), Int32(jw), Int32(kw)) && continue

            ic = fld(i, 2)
            jc = ND >= 2 ? fld(j, 2) : j
            kc = ND >= 3 ? fld(k, 2) : k
            (ic in crx && jc in cry && kc in crz) || continue

            for c in 1:nn
                uc[c] = c_arr[ic, jc, kc, c]
            end
            cx = mod(i, 2)
            cy = ND >= 2 ? mod(j, 2) : 0
            cz = ND >= 3 ? mod(k, 2) : 0
            prolongate_dg_child!(uf, uc, cx, cy, cz, basis, Val(ND))
            for c in 1:nn
                f_arr[i, j, k, c] = uf[c]
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# MPI-Safe Multi-Level Vlasov Prolongation, Restriction, Overlap Copy & Mortars
# ------------------------------------------------------------------------------

@inline function _dense_block_idx(
        patch::PhasePatch, i::Int, j::Int, k::Int, iv::Int,
    )::Int
    nx = length(patch.rx)
    ny = length(patch.ry)
    nz = length(patch.rz)
    return (i - first(patch.rx)) + nx * ((j - first(patch.ry)) + ny * ((k - first(patch.rz)) + nz * (iv - 1))) + 1
end

function _build_sparse_block_map(patch::PhasePatch)
    m = Dict{NTuple{4, Int32}, Int}()
    sizehint!(m, patch.n_active)
    c = patch.block_coords
    Nv = patch.Nv
    @inbounds for b in 1:patch.n_active
        iv = _v_linear(c[4, b], c[5, b], c[6, b], Nv)
        m[(c[1, b], c[2, b], c[3, b], Int32(iv))] = b
    end
    return m
end

@inline function _lookup_block(
        patch::PhasePatch,
        smap::Union{Nothing, Dict{NTuple{4, Int32}, Int}},
        i::Int, j::Int, k::Int, iv::Int,
    )::Int
    if smap === nothing
        return _dense_block_idx(patch, i, j, k, iv)
    else
        return get(smap, (Int32(i), Int32(j), Int32(k), Int32(iv)), 0)
    end
end

@inline function _restrict_vlasov_cell!(
        dst_vec::AbstractVector{FT},
        pf::PhasePatch{ND, FT},
        fmap::Union{Nothing, Dict{NTuple{4, Int32}, Int}},
        ci::Int, cj::Int, ck::Int, iv::Int,
        β::Int, γ::Int, δ::Int,
        basis_x::GLLBasis{P, FT},
        work,
    )::Bool where {ND, FT, P}
    nn = P^ND
    if ND == 1
        bL = _lookup_block(pf, fmap, 2ci,     cj, ck, iv)
        bR = _lookup_block(pf, fmap, 2ci + 1, cj, ck, iv)
        (bL == 0 || bR == 0) && return false
        ul, ur = work
        @inbounds for sp in 1:nn
            ul[sp] = pf.f[β, γ, δ, sp, bL]
            ur[sp] = pf.f[β, γ, δ, sp, bR]
        end
        restrict_dg_1d!(dst_vec, ul, ur, basis_x)
        return true
    elseif ND == 2
        b00 = _lookup_block(pf, fmap, 2ci,     2cj,     ck, iv)
        b10 = _lookup_block(pf, fmap, 2ci + 1, 2cj,     ck, iv)
        b01 = _lookup_block(pf, fmap, 2ci,     2cj + 1, ck, iv)
        b11 = _lookup_block(pf, fmap, 2ci + 1, 2cj + 1, ck, iv)
        (b00 == 0 || b10 == 0 || b01 == 0 || b11 == 0) && return false
        u00, u10, u01, u11 = work
        @inbounds for sp in 1:nn
            u00[sp] = pf.f[β, γ, δ, sp, b00]
            u10[sp] = pf.f[β, γ, δ, sp, b10]
            u01[sp] = pf.f[β, γ, δ, sp, b01]
            u11[sp] = pf.f[β, γ, δ, sp, b11]
        end
        restrict_dg_2d!(dst_vec, u00, u10, u01, u11, basis_x)
        return true
    else
        ch = work
        @inbounds for cz in 0:1, cy in 0:1, cx in 0:1
            b = _lookup_block(pf, fmap, 2ci + cx, 2cj + cy, 2ck + cz, iv)
            b == 0 && return false
            buf = ch[1 + cx + 2 * cy + 4 * cz]
            for sp in 1:nn
                buf[sp] = pf.f[β, γ, δ, sp, b]
            end
        end
        restrict_dg_3d!(dst_vec, ch, basis_x)
        return true
    end
end

function _make_restrict_work(::Type{FT}, nn::Int, ::Val{1}) where {FT}
    return (Vector{FT}(undef, nn), Vector{FT}(undef, nn))
end
function _make_restrict_work(::Type{FT}, nn::Int, ::Val{2}) where {FT}
    return (Vector{FT}(undef, nn), Vector{FT}(undef, nn), Vector{FT}(undef, nn), Vector{FT}(undef, nn))
end
function _make_restrict_work(::Type{FT}, nn::Int, ::Val{3}) where {FT}
    return ntuple(_ -> Vector{FT}(undef, nn), Val(8))
end

"""
    average_down_dg_vlasov!(ps_coarse, ps_fine, basis_x, grid)

Conservatively restrict fine-level Vlasov distribution `f` onto covered coarse
elements using exact GLL `L²` restriction in spatial nodes for every velocity node.
Supports 1D3V, 2D3V, and 3D3V across single-rank and multi-rank MPI decompositions.
"""
function average_down_dg_vlasov!(
        ps_coarse::PhaseSpaceLevel{ND, FT},
        ps_fine::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND},
    ) where {ND, FT, P}
    Pv = grid.Pv
    nn = P^ND
    nv_tot = prod(grid.Nv)
    myproc = Int(AMReX.parallel_myproc())
    ba_c = AMReX.box_array(grid, ps_coarse.lev)
    dm_c = AMReX.dist_map(grid, ps_coarse.lev)
    ba_f = AMReX.box_array(grid, ps_fine.lev)
    dm_f = AMReX.dist_map(grid, ps_fine.lev)
    rr = AMReX.ref_ratio_tuple(grid.amr, ps_coarse.lev)

    nc_boxes = Int(AMReX.size(ba_c))
    nf_boxes = Int(AMReX.size(ba_f))

    # Prebuild sparse maps only for sparse local patches
    fmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pf) in ps_fine.patches
        fmaps[g] = pf.sparse ? _build_sparse_block_map(pf) : nothing
    end
    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    uc = Vector{FT}(undef, nn)
    work = _make_restrict_work(FT, nn, Val(ND))

    # Remote MPI transfers (only used when rank(fg) != rank(cg))
    send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
    recv_items = Tuple{Int, Cint, UnitRange{Int}, UnitRange{Int}, UnitRange{Int}, Array{FT, 6}}[]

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
                pf = ps_fine.patches[fg]
                pc = ps_coarse.patches[cg]
                fmap = fmaps[fg]
                cmap = cmaps[cg]
                @inbounds for iv in 1:nv_tot, k in orz, j in ory, i in orx
                    bc = _lookup_block(pc, cmap, i, j, k, iv)
                    bc == 0 && continue
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        if _restrict_vlasov_cell!(uc, pf, fmap, i, j, k, iv, β, γ, δ, basis_x, work)
                            for sp in 1:nn
                                pc.f[β, γ, δ, sp, bc] = uc[sp]
                            end
                        end
                    end
                end
            else
                tag = Cint(((fg * max(nc_boxes, 1) + cg) * 3 + 1) % 32760 + 1)
                if fr == myproc
                    pf = ps_fine.patches[fg]
                    fmap = fmaps[fg]
                    sbuf = zeros(FT, Pv, Pv, Pv, nn, n_ov, nv_tot)
                    @inbounds for iv in 1:nv_tot
                        slot = 0
                        for k in orz, j in ory, i in orx
                            slot += 1
                            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                if _restrict_vlasov_cell!(uc, pf, fmap, i, j, k, iv, β, γ, δ, basis_x, work)
                                    for sp in 1:nn
                                        sbuf[β, γ, δ, sp, slot, iv] = uc[sp]
                                    end
                                end
                            end
                        end
                    end
                    push!(send_bufs, (cr, tag, sbuf))
                else
                    rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nn, n_ov, nv_tot)
                    push!(recv_items, (cg, tag, orx, ory, orz, rbuf))
                end
            end
        end
    end

    if !isempty(send_bufs) || !isempty(recv_items)
        dtype = _mpi_datatype(FT)
        reqs = Vector{Cint}(undef, length(send_bufs) + length(recv_items))
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (cg, tag, _, _, _, rbuf) in recv_items
                ridx += 1
                # Any source matching tag
                ccall(
                    (:MPI_Irecv, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(rbuf), Cint(length(rbuf)), dtype,
                    Cint(-2), tag, _MPI_COMM_WORLD, pointer(reqs, ridx), # MPI_ANY_SOURCE = -2 in MPICH
                )
            end
            for (cr, tag, sbuf) in send_bufs
                ridx += 1
                ccall(
                    (:MPI_Isend, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(sbuf), Cint(length(sbuf)), dtype,
                    Cint(cr), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            ccall(
                (:MPI_Waitall, _LIBMPI), Cint,
                (Cint, Ptr{Cint}, Ptr{Cvoid}),
                Cint(ridx), pointer(reqs), _MPI_STATUSES_IGNORE,
            )
        end
        for (cg, _, orx, ory, orz, rbuf) in recv_items
            pc = ps_coarse.patches[cg]
            cmap = cmaps[cg]
            @inbounds for iv in 1:nv_tot
                slot = 0
                for k in orz, j in ory, i in orx
                    slot += 1
                    bc = _lookup_block(pc, cmap, i, j, k, iv)
                    bc == 0 && continue
                    for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        pc.f[β, γ, δ, sp, bc] = rbuf[β, γ, δ, sp, slot, iv]
                    end
                end
            end
        end
    end
    return nothing
end

"""
    prolongate_vlasov_from_coarse!(ps_fine, ps_coarse, basis_x, grid)

MPI-safe exact GLL prolongation of Vlasov distribution `f` (and `f0`) from
`ps_coarse` onto all active elements of `ps_fine` in 1D3V, 2D3V, or 3D3V.
"""
function prolongate_vlasov_from_coarse!(
        ps_fine::PhaseSpaceLevel{ND, FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND},
    ) where {ND, FT, P}
    Pv = grid.Pv
    nn = P^ND
    nv_tot = prod(grid.Nv)
    myproc = Int(AMReX.parallel_myproc())
    ba_c = AMReX.box_array(grid, ps_coarse.lev)
    dm_c = AMReX.dist_map(grid, ps_coarse.lev)
    ba_f = AMReX.box_array(grid, ps_fine.lev)
    dm_f = AMReX.dist_map(grid, ps_fine.lev)
    rr = AMReX.ref_ratio_tuple(grid.amr, ps_coarse.lev)

    nc_boxes = Int(AMReX.size(ba_c))
    nf_boxes = Int(AMReX.size(ba_f))

    fmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pf) in ps_fine.patches
        fmaps[g] = pf.sparse ? _build_sparse_block_map(pf) : nothing
    end
    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    uc = Vector{FT}(undef, nn)
    uf = Vector{FT}(undef, nn)

    send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
    recv_items = Tuple{Int, Cint, UnitRange{Int}, UnitRange{Int}, UnitRange{Int}, Array{FT, 6}}[]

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
                pf = ps_fine.patches[fg]
                pc = ps_coarse.patches[cg]
                fmap = fmaps[fg]
                cmap = cmaps[cg]
                @inbounds for iv in 1:nv_tot, kc in orz, jc in ory, ic in orx
                    bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
                    bc == 0 && continue
                    for cz in 0:(ND >= 3 ? 1 : 0), cy in 0:(ND >= 2 ? 1 : 0), cx in 0:1
                        fi = 2ic + cx
                        fj = ND >= 2 ? (2jc + cy) : jc
                        fk = ND >= 3 ? (2kc + cz) : kc
                        bf = _lookup_block(pf, fmap, fi, fj, fk, iv)
                        bf == 0 && continue
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            for sp in 1:nn
                                uc[sp] = pc.f[β, γ, δ, sp, bc]
                            end
                            prolongate_dg_child!(uf, uc, cx, cy, cz, basis_x, Val(ND))
                            for sp in 1:nn
                                pf.f[β, γ, δ, sp, bf] = uf[sp]
                                pf.f0[β, γ, δ, sp, bf] = uf[sp]
                            end
                        end
                    end
                end
            else
                tag = Cint(((cg * max(nf_boxes, 1) + fg) * 3 + 2) % 32760 + 1)
                if cr == myproc
                    pc = ps_coarse.patches[cg]
                    cmap = cmaps[cg]
                    sbuf = zeros(FT, Pv, Pv, Pv, nn, n_ov, nv_tot)
                    @inbounds for iv in 1:nv_tot
                        slot = 0
                        for kc in orz, jc in ory, ic in orx
                            slot += 1
                            bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
                            bc == 0 && continue
                            for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                sbuf[β, γ, δ, sp, slot, iv] = pc.f[β, γ, δ, sp, bc]
                            end
                        end
                    end
                    push!(send_bufs, (fr, tag, sbuf))
                else
                    rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nn, n_ov, nv_tot)
                    push!(recv_items, (fg, tag, orx, ory, orz, rbuf))
                end
            end
        end
    end

    if !isempty(send_bufs) || !isempty(recv_items)
        dtype = _mpi_datatype(FT)
        reqs = Vector{Cint}(undef, length(send_bufs) + length(recv_items))
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (fg, tag, _, _, _, rbuf) in recv_items
                ridx += 1
                ccall(
                    (:MPI_Irecv, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(rbuf), Cint(length(rbuf)), dtype,
                    Cint(-2), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            for (fr, tag, sbuf) in send_bufs
                ridx += 1
                ccall(
                    (:MPI_Isend, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(sbuf), Cint(length(sbuf)), dtype,
                    Cint(fr), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            ccall(
                (:MPI_Waitall, _LIBMPI), Cint,
                (Cint, Ptr{Cint}, Ptr{Cvoid}),
                Cint(ridx), pointer(reqs), _MPI_STATUSES_IGNORE,
            )
        end
        for (fg, _, orx, ory, orz, rbuf) in recv_items
            pf = ps_fine.patches[fg]
            fmap = fmaps[fg]
            @inbounds for iv in 1:nv_tot
                slot = 0
                for kc in orz, jc in ory, ic in orx
                    slot += 1
                    for cz in 0:(ND >= 3 ? 1 : 0), cy in 0:(ND >= 2 ? 1 : 0), cx in 0:1
                        fi = 2ic + cx
                        fj = ND >= 2 ? (2jc + cy) : jc
                        fk = ND >= 3 ? (2kc + cz) : kc
                        bf = _lookup_block(pf, fmap, fi, fj, fk, iv)
                        bf == 0 && continue
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            for sp in 1:nn
                                uc[sp] = rbuf[β, γ, δ, sp, slot, iv]
                            end
                            prolongate_dg_child!(uf, uc, cx, cy, cz, basis_x, Val(ND))
                            for sp in 1:nn
                                pf.f[β, γ, δ, sp, bf] = uf[sp]
                                pf.f0[β, γ, δ, sp, bf] = uf[sp]
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    copy_vlasov_overlap!(ps_new, ps_old, ba_new, dm_new, ba_old, dm_old, grid)

MPI-safe fine-to-fine copy of overlapping spatial elements from `ps_old` into
`ps_new`, preserving fine-scale phase-space structure across dynamic regrids.
"""
function copy_vlasov_overlap!(
        ps_new::PhaseSpaceLevel{ND, FT},
        ps_old::PhaseSpaceLevel{ND, FT},
        ba_new::AMReX.JlBoxArray,
        dm_new::AMReX.JlDistributionMapping,
        ba_old::AMReX.JlBoxArray,
        dm_old::AMReX.JlDistributionMapping,
        grid::DGGrid{ND},
    ) where {ND, FT}
    Pv = grid.Pv
    nn = grid.P^ND
    nv_tot = prod(grid.Nv)
    myproc = Int(AMReX.parallel_myproc())
    n_old = Int(AMReX.size(ba_old))
    n_new = Int(AMReX.size(ba_new))

    omaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, po) in ps_old.patches
        omaps[g] = po.sparse ? _build_sparse_block_map(po) : nothing
    end
    nmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pn) in ps_new.patches
        nmaps[g] = pn.sparse ? _build_sparse_block_map(pn) : nothing
    end

    send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
    recv_items = Tuple{Int, Cint, UnitRange{Int}, UnitRange{Int}, UnitRange{Int}, Array{FT, 6}}[]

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
                po = ps_old.patches[og]
                pn = ps_new.patches[ng]
                omap = omaps[og]
                nmap = nmaps[ng]
                @inbounds for iv in 1:nv_tot, k in orz, j in ory, i in orx
                    bo = _lookup_block(po, omap, i, j, k, iv)
                    bn = _lookup_block(pn, nmap, i, j, k, iv)
                    (bo == 0 || bn == 0) && continue
                    for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        val = po.f[β, γ, δ, sp, bo]
                        pn.f[β, γ, δ, sp, bn] = val
                        pn.f0[β, γ, δ, sp, bn] = val
                    end
                end
            else
                tag = Cint(((og * max(n_new, 1) + ng) * 3 + 3) % 32760 + 1)
                if orank == myproc
                    po = ps_old.patches[og]
                    omap = omaps[og]
                    sbuf = zeros(FT, Pv, Pv, Pv, nn, n_ov, nv_tot)
                    @inbounds for iv in 1:nv_tot
                        slot = 0
                        for k in orz, j in ory, i in orx
                            slot += 1
                            bo = _lookup_block(po, omap, i, j, k, iv)
                            bo == 0 && continue
                            for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                sbuf[β, γ, δ, sp, slot, iv] = po.f[β, γ, δ, sp, bo]
                            end
                        end
                    end
                    push!(send_bufs, (nrank, tag, sbuf))
                else
                    rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nn, n_ov, nv_tot)
                    push!(recv_items, (ng, tag, orx, ory, orz, rbuf))
                end
            end
        end
    end

    if !isempty(send_bufs) || !isempty(recv_items)
        dtype = _mpi_datatype(FT)
        reqs = Vector{Cint}(undef, length(send_bufs) + length(recv_items))
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (ng, tag, _, _, _, rbuf) in recv_items
                ridx += 1
                ccall(
                    (:MPI_Irecv, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(rbuf), Cint(length(rbuf)), dtype,
                    Cint(-2), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            for (nrank, tag, sbuf) in send_bufs
                ridx += 1
                ccall(
                    (:MPI_Isend, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(sbuf), Cint(length(sbuf)), dtype,
                    Cint(nrank), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            ccall(
                (:MPI_Waitall, _LIBMPI), Cint,
                (Cint, Ptr{Cint}, Ptr{Cvoid}),
                Cint(ridx), pointer(reqs), _MPI_STATUSES_IGNORE,
            )
        end
        for (ng, _, orx, ory, orz, rbuf) in recv_items
            pn = ps_new.patches[ng]
            nmap = nmaps[ng]
            @inbounds for iv in 1:nv_tot
                slot = 0
                for k in orz, j in ory, i in orx
                    slot += 1
                    bn = _lookup_block(pn, nmap, i, j, k, iv)
                    bn == 0 && continue
                    for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        val = rbuf[β, γ, δ, sp, slot, iv]
                        pn.f[β, γ, δ, sp, bn] = val
                        pn.f0[β, γ, δ, sp, bn] = val
                    end
                end
            end
        end
    end
    return nothing
end

# Extract a coarse face slice (Pv, Pv, Pv, nf) from coarse element `bc` along axis `ax` at `face_c_node ∈ {1, P}`
@inline function _extract_coarse_face_trace!(
        dst::Array{FT, 6}, slot::Int, iv::Int,
        pc::PhasePatch{ND, FT}, bc::Int,
        ::Val{ND}, ::Val{AX}, face_c_node::Int, P::Int, Pv::Int, nf::Int,
    ) where {ND, AX, FT}
    @inbounds for s in 1:nf
        sp = _vol_node_from_face(Val(ND), Val(AX), face_c_node, s, P)
        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            dst[β, γ, δ, s, slot, iv] = pc.f[β, γ, δ, sp, bc]
        end
    end
    return nothing
end

# Prolongate a coarse face trace (length nf = P^(ND-1)) onto a fine mortar face cell
@inline function _prolongate_face_trace!(
        bc_buf::Array{FT, 6}, fc::Int, iv::Int,
        src_face::Array{FT, 6}, slot::Int,
        c1::Int, c2::Int,
        basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{1},
    ) where {P, FT}
    @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        bc_buf[β, γ, δ, 1, fc, iv] = src_face[β, γ, δ, 1, slot, iv]
    end
    return nothing
end

@inline function _prolongate_face_trace!(
        bc_buf::Array{FT, 6}, fc::Int, iv::Int,
        src_face::Array{FT, 6}, slot::Int,
        c1::Int, c2::Int,
        basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{2},
    ) where {P, FT}
    Pmat = c1 == 0 ? basis_x.P_left : basis_x.P_right
    @inbounds for a in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        s = zero(FT)
        for m in 1:P
            s += FT(Pmat[a, m]) * src_face[β, γ, δ, m, slot, iv]
        end
        bc_buf[β, γ, δ, a, fc, iv] = s
    end
    return nothing
end

function _prolongate_face_trace!(
        bc_buf::Array{FT, 6}, fc::Int, iv::Int,
        src_face::Array{FT, 6}, slot::Int,
        c1::Int, c2::Int,
        basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{3},
    ) where {P, FT}
    P1 = c1 == 0 ? basis_x.P_left : basis_x.P_right
    P2 = c2 == 0 ? basis_x.P_left : basis_x.P_right
    tmp = MMatrix{P, P, FT}(undef)
    @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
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
    return nothing
end

"""
    fill_coarse_fine_mortar_vlasov!(ps_fine, ps_coarse, basis_x, grid)

Populate coarse–fine boundary face traces in `ps_fine`'s `f_bc` buffers by exact
GLL mortar projection from `ps_coarse`:
- 1D3V: exact point trace
- 2D3V: exact 1D Lagrange prolongation (`P_left`/`P_right`) along the transverse edge
- 3D3V: exact 2D tensor-product Lagrange prolongation along the transverse face

Fully MPI-safe across arbitrary coarse/fine `DistributionMapping`s.
"""
function fill_coarse_fine_mortar_vlasov!(
        ps_fine::PhaseSpaceLevel{ND, FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND},
    ) where {ND, FT, P}
    Pv = grid.Pv
    nf = ND == 1 ? 1 : P^(ND - 1)
    nv_tot = prod(grid.Nv)
    myproc = Int(AMReX.parallel_myproc())

    geom_f = AMReX.geometry(grid, ps_fine.lev)
    geom_c = AMReX.geometry(grid, ps_coarse.lev)
    dom_f = AMReX.domain(geom_f)
    dom_c = AMReX.domain(geom_c)
    drx_f, dry_f, drz_f = AMReX.bounds(dom_f)
    drx_c, dry_c, drz_c = AMReX.bounds(dom_c)
    dlo_f = (first(drx_f), first(dry_f), first(drz_f))
    dhi_f = (last(drx_f),  last(dry_f),  last(drz_f))
    dn_f  = (length(drx_f), length(dry_f), length(drz_f))
    dlo_c = (first(drx_c), first(dry_c), first(drz_c))
    dn_c  = (length(drx_c), length(dry_c), length(drz_c))

    ba_f = AMReX.box_array(grid, ps_fine.lev)
    dm_f = AMReX.dist_map(grid, ps_fine.lev)
    ba_c = AMReX.box_array(grid, ps_coarse.lev)
    dm_c = AMReX.dist_map(grid, ps_coarse.lev)
    nf_boxes = Int(AMReX.size(ba_f))
    nc_boxes = Int(AMReX.size(ba_c))

    cboxes = [AMReX.bounds(AMReX.get_box(ba_c, Int64(cg))) for cg in 0:(nc_boxes - 1)]
    cranks = [Int(AMReX.get_rank(dm_c, Int64(cg))) for cg in 0:(nc_boxes - 1)]
    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    @inline wrap_idx(idx, lo, n, per) = per ? (mod(idx - lo, n) + lo) : idx

    function find_coarse_gid(ic::Int, jc::Int, kc::Int)::Int
        @inbounds for cg in 0:(nc_boxes - 1)
            crx, cry, crz = cboxes[cg + 1]
            if (ic in crx) && (jc in cry) && (kc in crz)
                return cg
            end
        end
        return -1
    end

    # Collect remote MPI face transfers and execute local ones directly
    send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
    # (fg, bc_idx, ax, tag, cell_info::Vector{NTuple{4,Int}}, rbuf) where cell_info = (fc, c1, c2, slot)
    recv_items = Tuple{Int, Int, Int, Cint, Vector{NTuple{4, Int}}, Array{FT, 6}}[]

    for fg in 0:(nf_boxes - 1)
        fr = Int(AMReX.get_rank(dm_f, Int64(fg)))
        frx, fry, frz = AMReX.bounds(AMReX.get_box(ba_f, Int64(fg)))
        for ax in 1:ND
            per_ax = grid.is_periodic[ax]
            for side in 1:2
                bc_idx = 2 * (ax - 1) + side
                face_c_node = side == 1 ? P : 1
                f_adj = side == 1 ?
                    (ax == 1 ? first(frx) - 1 : ax == 2 ? first(fry) - 1 : first(frz) - 1) :
                    (ax == 1 ? last(frx)  + 1 : ax == 2 ? last(fry)  + 1 : last(frz)  + 1)

                # Skip non-periodic physical domain boundaries
                (!per_ax && (f_adj < dlo_f[ax] || f_adj > dhi_f[ax])) && continue
                f_adj_w = wrap_idx(f_adj, dlo_f[ax], dn_f[ax], per_ax)

                # Group coarse–fine face cells by owning coarse box `cg`
                # Each entry: (cg => Vector of (ic, jc, kc, fc, c1, c2))
                by_cg = Dict{Int, Vector{NTuple{6, Int}}}()
                if ax == 1
                    for k in frz, j in fry
                        AMReX.contains_cell(ba_f, Int32(f_adj_w), Int32(j), Int32(k)) && continue
                        ic = wrap_idx(fld(f_adj, 2), dlo_c[1], dn_c[1], grid.is_periodic[1])
                        jc = ND >= 2 ? wrap_idx(fld(j, 2), dlo_c[2], dn_c[2], grid.is_periodic[2]) : j
                        kc = ND >= 3 ? wrap_idx(fld(k, 2), dlo_c[3], dn_c[3], grid.is_periodic[3]) : k
                        cg = find_coarse_gid(ic, jc, kc)
                        cg < 0 && continue
                        cr = cranks[cg + 1]
                        (fr != myproc && cr != myproc) && continue
                        fc = _face_cell_index_x(j, k, fry, frz)
                        c1 = ND >= 2 ? mod(j, 2) : 0
                        c2 = ND >= 3 ? mod(k, 2) : 0
                        push!(get!(by_cg, cg, NTuple{6, Int}[]), (ic, jc, kc, fc, c1, c2))
                    end
                elseif ax == 2
                    for k in frz, i in frx
                        AMReX.contains_cell(ba_f, Int32(i), Int32(f_adj_w), Int32(k)) && continue
                        ic = wrap_idx(fld(i, 2), dlo_c[1], dn_c[1], grid.is_periodic[1])
                        jc = wrap_idx(fld(f_adj, 2), dlo_c[2], dn_c[2], grid.is_periodic[2])
                        kc = ND >= 3 ? wrap_idx(fld(k, 2), dlo_c[3], dn_c[3], grid.is_periodic[3]) : k
                        cg = find_coarse_gid(ic, jc, kc)
                        cg < 0 && continue
                        cr = cranks[cg + 1]
                        (fr != myproc && cr != myproc) && continue
                        fc = _face_cell_index_y(i, k, frx, frz)
                        c1 = mod(i, 2)
                        c2 = ND >= 3 ? mod(k, 2) : 0
                        push!(get!(by_cg, cg, NTuple{6, Int}[]), (ic, jc, kc, fc, c1, c2))
                    end
                else
                    for j in fry, i in frx
                        AMReX.contains_cell(ba_f, Int32(i), Int32(j), Int32(f_adj_w)) && continue
                        ic = wrap_idx(fld(i, 2), dlo_c[1], dn_c[1], grid.is_periodic[1])
                        jc = wrap_idx(fld(j, 2), dlo_c[2], dn_c[2], grid.is_periodic[2])
                        kc = wrap_idx(fld(f_adj, 2), dlo_c[3], dn_c[3], grid.is_periodic[3])
                        cg = find_coarse_gid(ic, jc, kc)
                        cg < 0 && continue
                        cr = cranks[cg + 1]
                        (fr != myproc && cr != myproc) && continue
                        fc = _face_cell_index_z(i, j, frx, fry)
                        c1 = mod(i, 2)
                        c2 = mod(j, 2)
                        push!(get!(by_cg, cg, NTuple{6, Int}[]), (ic, jc, kc, fc, c1, c2))
                    end
                end

                for (cg, entries) in by_cg
                    cr = cranks[cg + 1]
                    # Deduplicate coarse cells so each coarse face is packed/sent once
                    unique_c = NTuple{3, Int}[]
                    c_to_slot = Dict{NTuple{3, Int}, Int}()
                    cell_info = Vector{NTuple{4, Int}}(undef, length(entries))
                    for (idx, (ic, jc, kc, fc, c1, c2)) in enumerate(entries)
                        key = (ic, jc, kc)
                        slot = get(c_to_slot, key, 0)
                        if slot == 0
                            push!(unique_c, key)
                            slot = length(unique_c)
                            c_to_slot[key] = slot
                        end
                        cell_info[idx] = (fc, c1, c2, slot)
                    end
                    n_uc = length(unique_c)
                    vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))

                    if cr == myproc && fr == myproc
                        pc = ps_coarse.patches[cg]
                        pf = ps_fine.patches[fg]
                        cmap = cmaps[cg]
                        tmp_face = zeros(FT, Pv, Pv, Pv, nf, n_uc, nv_tot)
                        for iv in 1:nv_tot, (slot, (ic, jc, kc)) in enumerate(unique_c)
                            bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
                            bc == 0 && continue
                            _extract_coarse_face_trace!(tmp_face, slot, iv, pc, bc, Val(ND), vax, face_c_node, P, Pv, nf)
                        end
                        bc_buf = pf.f_bc[bc_idx]
                        for iv in 1:nv_tot, (fc, c1, c2, slot) in cell_info
                            _prolongate_face_trace!(bc_buf, fc, iv, tmp_face, slot, c1, c2, basis_x, Pv, Val(ND))
                        end
                    else
                        tag = Cint((((cg * max(nf_boxes, 1) + fg) * 6 + bc_idx)) % 32760 + 1)
                        if cr == myproc
                            pc = ps_coarse.patches[cg]
                            cmap = cmaps[cg]
                            sbuf = zeros(FT, Pv, Pv, Pv, nf, n_uc, nv_tot)
                            for iv in 1:nv_tot, (slot, (ic, jc, kc)) in enumerate(unique_c)
                                bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
                                bc == 0 && continue
                                _extract_coarse_face_trace!(sbuf, slot, iv, pc, bc, Val(ND), vax, face_c_node, P, Pv, nf)
                            end
                            push!(send_bufs, (fr, tag, sbuf))
                        else
                            rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nf, n_uc, nv_tot)
                            push!(recv_items, (fg, bc_idx, ax, tag, cell_info, rbuf))
                        end
                    end
                end
            end
        end
    end

    if !isempty(send_bufs) || !isempty(recv_items)
        dtype = _mpi_datatype(FT)
        reqs = Vector{Cint}(undef, length(send_bufs) + length(recv_items))
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (_, _, _, tag, _, rbuf) in recv_items
                ridx += 1
                ccall(
                    (:MPI_Irecv, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(rbuf), Cint(length(rbuf)), dtype,
                    Cint(-2), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            for (fr, tag, sbuf) in send_bufs
                ridx += 1
                ccall(
                    (:MPI_Isend, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(sbuf), Cint(length(sbuf)), dtype,
                    Cint(fr), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            ccall(
                (:MPI_Waitall, _LIBMPI), Cint,
                (Cint, Ptr{Cint}, Ptr{Cvoid}),
                Cint(ridx), pointer(reqs), _MPI_STATUSES_IGNORE,
            )
        end
        for (fg, bc_idx, _, _, cell_info, rbuf) in recv_items
            pf = ps_fine.patches[fg]
            bc_buf = pf.f_bc[bc_idx]
            for iv in 1:nv_tot, (fc, c1, c2, slot) in cell_info
                _prolongate_face_trace!(bc_buf, fc, iv, rbuf, slot, c1, c2, basis_x, Pv, Val(ND))
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Conservative DG Mortar Refluxing (Exact Machine-Precision Mass Conservation)
# ------------------------------------------------------------------------------

@inline function _face_flux_restrict!(
        dst::Array{FT, 6}, slot::Int, iv::Int,
        f_ch, basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{1},
    ) where {P, FT}
    f0 = f_ch[1]
    @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        dst[β, γ, δ, 1, slot, iv] = f0[β, γ, δ, 1]
    end
    return nothing
end

function _face_flux_restrict!(
        dst::Array{FT, 6}, slot::Int, iv::Int,
        f_ch, basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{2},
    ) where {P, FT}
    RL = basis_x.R_left
    RR = basis_x.R_right
    f0, f1 = f_ch[1], f_ch[2]
    @inbounds for a in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        s = zero(FT)
        for m in 1:P
            s += FT(RL[a, m]) * f0[β, γ, δ, m] + FT(RR[a, m]) * f1[β, γ, δ, m]
        end
        dst[β, γ, δ, a, slot, iv] = s
    end
    return nothing
end

function _face_flux_restrict!(
        dst::Array{FT, 6}, slot::Int, iv::Int,
        f_ch, basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{3},
    ) where {P, FT}
    RL = basis_x.R_left
    RR = basis_x.R_right
    f00, f10, f01, f11 = f_ch[1], f_ch[2], f_ch[3], f_ch[4]
    tmpB = MMatrix{P, P, FT}(undef)
    tmpT = MMatrix{P, P, FT}(undef)
    @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        for m2 in 1:P, a1 in 1:P
            sb = zero(FT); st = zero(FT)
            for m1 in 1:P
                idx = m1 + P * (m2 - 1)
                rl = FT(RL[a1, m1]); rr = FT(RR[a1, m1])
                sb += rl * f00[β, γ, δ, idx] + rr * f10[β, γ, δ, idx]
                st += rl * f01[β, γ, δ, idx] + rr * f11[β, γ, δ, idx]
            end
            tmpB[a1, m2] = sb
            tmpT[a1, m2] = st
        end
        for a2 in 1:P, a1 in 1:P
            s = zero(FT)
            for m2 in 1:P
                s += FT(RL[a2, m2]) * tmpB[a1, m2] + FT(RR[a2, m2]) * tmpT[a1, m2]
            end
            dst[β, γ, δ, a1 + P * (a2 - 1), slot, iv] = s
        end
    end
    return nothing
end

@inline function _upwind_scalar(a::FT, fm::FT, fp::FT)::FT where {FT}
    return a > zero(FT) ? a * fm : a * fp
end

@inline function _vel_coord_axis(
        ::Val{1}, β::Int, γ::Int, δ::Int, ivx::Int, ivy::Int, ivz::Int,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, ξv,
    )::FT where {FT}
    return vmin[1] + dv[1] * (FT(ivx - 1) + (ξv[β] + one(FT)) * FT(0.5))
end

@inline function _vel_coord_axis(
        ::Val{2}, β::Int, γ::Int, δ::Int, ivx::Int, ivy::Int, ivz::Int,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, ξv,
    )::FT where {FT}
    return vmin[2] + dv[2] * (FT(ivy - 1) + (ξv[γ] + one(FT)) * FT(0.5))
end

@inline function _vel_coord_axis(
        ::Val{3}, β::Int, γ::Int, δ::Int, ivx::Int, ivy::Int, ivz::Int,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, ξv,
    )::FT where {FT}
    return vmin[3] + dv[3] * (FT(ivz - 1) + (ξv[δ] + one(FT)) * FT(0.5))
end

function _apply_coarse_reflux_face!(
        pc::PhasePatch{ND, FT},
        cmap::Union{Nothing, Dict{NTuple{4, Int32}, Int}},
        dest_field::Symbol,
        src_field::Symbol,
        mortar_flux::Array{FT, 6},
        unique_c::Vector{NTuple{3, Int}},
        side::Int,
        ::Val{AX},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        inv_dx_c::Float64,
        c_dt::FT,
    ) where {ND, AX, FT, P, Pv}
    nf = ND == 1 ? 1 : P^(ND - 1)
    Nv = pc.Nv
    nvx, nvy, nvz = Nv
    vmin = SVector{3, FT}(grid.vmin)
    dv   = SVector{3, FT}(grid.dv)
    ξv   = basis_v.ξ
    dest = getfield(pc, dest_field)
    fsrc = getfield(pc, src_field)

    # side == 1 (fine lo face) => coarse +AX face (face_a = P, sign = -1, nbr_idx = 2*AX - 1, bc_c_idx = 2*AX)
    # side == 2 (fine hi face) => coarse -AX face (face_a = 1, sign = +1, nbr_idx = 2*AX,     bc_c_idx = 2*AX - 1)
    coarse_face_a = side == 1 ? P : 1
    nbr_face_a    = side == 1 ? 1 : P
    nbr_idx       = side == 1 ? (2 * AX - 1) : (2 * AX)
    bc_c_idx      = side == 1 ? (2 * AX) : (2 * AX - 1)
    bc_c          = pc.f_bc[bc_c_idx]
    w_inv_face    = basis_x.w_inv[coarse_face_a]
    scale         = (side == 1 ? -one(FT) : one(FT)) * c_dt * FT(2.0 * inv_dx_c) * w_inv_face

    rx, ry, rz = pc.rx, pc.ry, pc.rz
    @inbounds for (slot, (ic, jc, kc)) in enumerate(unique_c)
        fc_c = _face_cell_for_axis(Val(AX), ic, jc, kc, rx, ry, rz)
        for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
            iv = _v_linear(ivx, ivy, ivz, Nv)
            bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
            bc == 0 && continue
            n_c = Int(pc.neighbors[nbr_idx, bc])
            for s in 1:nf
                sp_own = _vol_node_from_face(Val(ND), Val(AX), coarse_face_a, s, P)
                sp_nbr = _vol_node_from_face(Val(ND), Val(AX), nbr_face_a, s, P)
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    v_ax = _vel_coord_axis(Val(AX), β, γ, δ, ivx, ivy, ivz, vmin, dv, ξv)
                    f_own = fsrc[β, γ, δ, sp_own, bc]
                    f_nbr = n_c == 0 ? bc_c[β, γ, δ, s, fc_c, iv] : fsrc[β, γ, δ, sp_nbr, n_c]
                    f_orig = side == 1 ? _upwind_scalar(v_ax, f_own, f_nbr) : _upwind_scalar(v_ax, f_nbr, f_own)
                    f_mort = mortar_flux[β, γ, δ, s, slot, iv]
                    dest[β, γ, δ, sp_own, bc] += scale * (f_mort - f_orig)
                end
            end
        end
    end
    return nothing
end

"""
    reflux_coarse_fine_vlasov!(ps_coarse, ps_fine, basis_x, basis_v, grid, c_dt;
                               dest_field=:rhs, src_field=:f)

Conservative SBP-SAT DG mortar refluxing for the Vlasov equation at coarse–fine
interfaces. Must be called immediately after `vlasov_stage_update!` (before copying
`dest_field` into `src_field`) so that `src_field` and `f_bc` hold the pre-stage
traces. Replaces the coarse face numerical flux on uncovered coarse elements
adjacent to `ps_fine` with the exact `L²`-projected fine mortar flux, guaranteeing
machine-precision composite mass conservation across 1D3V, 2D3V, and 3D3V (single-rank
and MPI).
"""
function reflux_coarse_fine_vlasov!(
        ps_coarse::PhaseSpaceLevel{ND, FT},
        ps_fine::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        c_dt::Real;
        dest_field::Symbol = :rhs,
        src_field::Symbol = :f,
    ) where {ND, FT, P, Pv}
    cdt = FT(c_dt)
    nf = ND == 1 ? 1 : P^(ND - 1)
    n_ch = 2^(ND - 1)
    Nv = grid.Nv
    nvx, nvy, nvz = Nv
    nv_tot = prod(Nv)
    vmin = SVector{3, FT}(grid.vmin)
    dv   = SVector{3, FT}(grid.dv)
    ξv   = basis_v.ξ
    myproc = Int(AMReX.parallel_myproc())

    geom_f = AMReX.geometry(grid, ps_fine.lev)
    geom_c = AMReX.geometry(grid, ps_coarse.lev)
    inv_dx_c = AMReX.inv_cell_sizes(geom_c)
    dom_f = AMReX.domain(geom_f)
    dom_c = AMReX.domain(geom_c)
    drx_f, dry_f, drz_f = AMReX.bounds(dom_f)
    drx_c, dry_c, drz_c = AMReX.bounds(dom_c)
    dlo_f = (first(drx_f), first(dry_f), first(drz_f))
    dhi_f = (last(drx_f),  last(dry_f),  last(drz_f))
    dn_f  = (length(drx_f), length(dry_f), length(drz_f))
    dlo_c = (first(drx_c), first(dry_c), first(drz_c))
    dn_c  = (length(drx_c), length(dry_c), length(drz_c))

    ba_f = AMReX.box_array(grid, ps_fine.lev)
    dm_f = AMReX.dist_map(grid, ps_fine.lev)
    ba_c = AMReX.box_array(grid, ps_coarse.lev)
    dm_c = AMReX.dist_map(grid, ps_coarse.lev)
    nf_boxes = Int(AMReX.size(ba_f))
    nc_boxes = Int(AMReX.size(ba_c))

    cboxes = [AMReX.bounds(AMReX.get_box(ba_c, Int64(cg))) for cg in 0:(nc_boxes - 1)]
    cranks = [Int(AMReX.get_rank(dm_c, Int64(cg))) for cg in 0:(nc_boxes - 1)]

    fmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pf) in ps_fine.patches
        fmaps[g] = pf.sparse ? _build_sparse_block_map(pf) : nothing
    end
    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    @inline wrap_idx(idx, lo, n, per) = per ? (mod(idx - lo, n) + lo) : idx

    function find_coarse_gid(ic::Int, jc::Int, kc::Int)::Int
        @inbounds for cg in 0:(nc_boxes - 1)
            crx, cry, crz = cboxes[cg + 1]
            if (ic in crx) && (jc in cry) && (kc in crz)
                return cg
            end
        end
        return -1
    end

    f_ch_work = ntuple(_ -> zeros(FT, Pv, Pv, Pv, nf), n_ch)
    send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
    recv_items = Tuple{Int, Int, Int, Cint, Vector{NTuple{3, Int}}, Array{FT, 6}}[]

    for fg in 0:(nf_boxes - 1)
        fr = Int(AMReX.get_rank(dm_f, Int64(fg)))
        frx, fry, frz = AMReX.bounds(AMReX.get_box(ba_f, Int64(fg)))
        for ax in 1:ND
            per_ax = grid.is_periodic[ax]
            vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
            for side in 1:2
                bc_idx = 2 * (ax - 1) + side
                fine_face_a = side == 1 ? 1 : P
                f_own_ax = side == 1 ?
                    (ax == 1 ? first(frx) : ax == 2 ? first(fry) : first(frz)) :
                    (ax == 1 ? last(frx)  : ax == 2 ? last(fry)  : last(frz))
                f_adj = side == 1 ? (f_own_ax - 1) : (f_own_ax + 1)
                (!per_ax && (f_adj < dlo_f[ax] || f_adj > dhi_f[ax])) && continue
                f_adj_w = wrap_idx(f_adj, dlo_f[ax], dn_f[ax], per_ax)

                # Group coarse–fine face cells by owning coarse box `cg` and coarse cell `(ic, jc, kc)`
                by_cg = Dict{Int, Dict{NTuple{3, Int}, Vector{NTuple{6, Int}}}}()
                if ax == 1
                    for k in frz, j in fry
                        AMReX.contains_cell(ba_f, Int32(f_adj_w), Int32(j), Int32(k)) && continue
                        ic = wrap_idx(fld(f_adj, 2), dlo_c[1], dn_c[1], grid.is_periodic[1])
                        jc = ND >= 2 ? wrap_idx(fld(j, 2), dlo_c[2], dn_c[2], grid.is_periodic[2]) : j
                        kc = ND >= 3 ? wrap_idx(fld(k, 2), dlo_c[3], dn_c[3], grid.is_periodic[3]) : k
                        cg = find_coarse_gid(ic, jc, kc)
                        cg < 0 && continue
                        cr = cranks[cg + 1]
                        (fr != myproc && cr != myproc) && continue
                        fc = _face_cell_index_x(j, k, fry, frz)
                        ch_id = 1 + (ND >= 2 ? mod(j, 2) : 0) + 2 * (ND >= 3 ? mod(k, 2) : 0)
                        cdict = get!(by_cg, cg, Dict{NTuple{3, Int}, Vector{NTuple{6, Int}}}())
                        push!(get!(cdict, (ic, jc, kc), NTuple{6, Int}[]), (f_own_ax, j, k, fc, ch_id, 0))
                    end
                elseif ax == 2
                    for k in frz, i in frx
                        AMReX.contains_cell(ba_f, Int32(i), Int32(f_adj_w), Int32(k)) && continue
                        ic = wrap_idx(fld(i, 2), dlo_c[1], dn_c[1], grid.is_periodic[1])
                        jc = wrap_idx(fld(f_adj, 2), dlo_c[2], dn_c[2], grid.is_periodic[2])
                        kc = ND >= 3 ? wrap_idx(fld(k, 2), dlo_c[3], dn_c[3], grid.is_periodic[3]) : k
                        cg = find_coarse_gid(ic, jc, kc)
                        cg < 0 && continue
                        cr = cranks[cg + 1]
                        (fr != myproc && cr != myproc) && continue
                        fc = _face_cell_index_y(i, k, frx, frz)
                        ch_id = 1 + mod(i, 2) + 2 * (ND >= 3 ? mod(k, 2) : 0)
                        cdict = get!(by_cg, cg, Dict{NTuple{3, Int}, Vector{NTuple{6, Int}}}())
                        push!(get!(cdict, (ic, jc, kc), NTuple{6, Int}[]), (i, f_own_ax, k, fc, ch_id, 0))
                    end
                else
                    for j in fry, i in frx
                        AMReX.contains_cell(ba_f, Int32(i), Int32(j), Int32(f_adj_w)) && continue
                        ic = wrap_idx(fld(i, 2), dlo_c[1], dn_c[1], grid.is_periodic[1])
                        jc = wrap_idx(fld(j, 2), dlo_c[2], dn_c[2], grid.is_periodic[2])
                        kc = wrap_idx(fld(f_adj, 2), dlo_c[3], dn_c[3], grid.is_periodic[3])
                        cg = find_coarse_gid(ic, jc, kc)
                        cg < 0 && continue
                        cr = cranks[cg + 1]
                        (fr != myproc && cr != myproc) && continue
                        fc = _face_cell_index_z(i, j, frx, fry)
                        ch_id = 1 + mod(i, 2) + 2 * mod(j, 2)
                        cdict = get!(by_cg, cg, Dict{NTuple{3, Int}, Vector{NTuple{6, Int}}}())
                        push!(get!(cdict, (ic, jc, kc), NTuple{6, Int}[]), (i, j, f_own_ax, fc, ch_id, 0))
                    end
                end

                for (cg, cdict) in by_cg
                    cr = cranks[cg + 1]
                    unique_c = sort!(collect(keys(cdict)))
                    n_uc = length(unique_c)
                    n_uc == 0 && continue

                    # Pack restricted mortar fluxes on fine rank `fr`
                    mortar_buf = nothing
                    if fr == myproc
                        pf = ps_fine.patches[fg]
                        fmap = fmaps[fg]
                        fsrc_f = getfield(pf, src_field)
                        bc_f = pf.f_bc[bc_idx]
                        mortar_buf = zeros(FT, Pv, Pv, Pv, nf, n_uc, nv_tot)

                        @inbounds for (slot, ckey) in enumerate(unique_c)
                            ch_list = cdict[ckey]
                            length(ch_list) == n_ch || continue
                            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                                iv = _v_linear(ivx, ivy, ivz, Nv)
                                for (fi, fj, fk, fc, ch_id, _) in ch_list
                                    bf = _lookup_block(pf, fmap, fi, fj, fk, iv)
                                    fbuf = f_ch_work[ch_id]
                                    if bf == 0
                                        fill!(fbuf, zero(FT))
                                        continue
                                    end
                                    for s in 1:nf
                                        sp_f = _vol_node_from_face(Val(ND), vax, fine_face_a, s, P)
                                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                            v_ax = _vel_coord_axis(vax, β, γ, δ, ivx, ivy, ivz, vmin, dv, ξv)
                                            f_in = fsrc_f[β, γ, δ, sp_f, bf]
                                            f_ex = bc_f[β, γ, δ, s, fc, iv]
                                            # side == 1 (fine lo face): exterior is left (fm), interior is right (fp)
                                            # side == 2 (fine hi face): interior is left (fm), exterior is right (fp)
                                            fbuf[β, γ, δ, s] = side == 1 ?
                                                _upwind_scalar(v_ax, f_ex, f_in) :
                                                _upwind_scalar(v_ax, f_in, f_ex)
                                        end
                                    end
                                end
                                _face_flux_restrict!(mortar_buf, slot, iv, f_ch_work, basis_x, Pv, Val(ND))
                            end
                        end
                    end

                    if fr == myproc && cr == myproc
                        _apply_coarse_reflux_face!(
                            ps_coarse.patches[cg], cmaps[cg], dest_field, src_field,
                            mortar_buf, unique_c, side, vax,
                            basis_x, basis_v, grid, inv_dx_c[ax], cdt,
                        )
                    else
                        tag = Cint((((fg * max(nc_boxes, 1) + cg) * 6 + bc_idx)) % 32760 + 1)
                        if fr == myproc
                            push!(send_bufs, (cr, tag, mortar_buf))
                        else
                            rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nf, n_uc, nv_tot)
                            push!(recv_items, (cg, ax, side, tag, unique_c, rbuf))
                        end
                    end
                end
            end
        end
    end

    if !isempty(send_bufs) || !isempty(recv_items)
        dtype = _mpi_datatype(FT)
        reqs = Vector{Cint}(undef, length(send_bufs) + length(recv_items))
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (_, _, _, tag, _, rbuf) in recv_items
                ridx += 1
                ccall(
                    (:MPI_Irecv, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(rbuf), Cint(length(rbuf)), dtype,
                    Cint(-2), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            for (cr, tag, sbuf) in send_bufs
                ridx += 1
                ccall(
                    (:MPI_Isend, _LIBMPI), Cint,
                    (Ptr{Cvoid}, Cint, Cint, Cint, Cint, Cint, Ptr{Cint}),
                    pointer(sbuf), Cint(length(sbuf)), dtype,
                    Cint(cr), tag, _MPI_COMM_WORLD, pointer(reqs, ridx),
                )
            end
            ccall(
                (:MPI_Waitall, _LIBMPI), Cint,
                (Cint, Ptr{Cint}, Ptr{Cvoid}),
                Cint(ridx), pointer(reqs), _MPI_STATUSES_IGNORE,
            )
        end
        for (cg, ax, side, _, unique_c, rbuf) in recv_items
            vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
            _apply_coarse_reflux_face!(
                ps_coarse.patches[cg], cmaps[cg], dest_field, src_field,
                rbuf, unique_c, side, vax,
                basis_x, basis_v, grid, inv_dx_c[ax], cdt,
            )
        end
    end
    return nothing
end

function _all_synced_field_vecs(fields::DGHybridFields)
    vecs = [
        fields.Bx, fields.By, fields.Bz, fields.psi,
        fields.Ex, fields.Ey, fields.Ez, fields.Phi,
        fields.n, fields.ux, fields.uy, fields.uz, fields.Pe,
    ]
    if fields.has_cgl
        push!(vecs, fields.Pe_par, fields.Pe_perp)
    end
    return vecs
end

function _all_field_vecs(fields::DGHybridFields)
    return (
        fields.Bx, fields.By, fields.Bz, fields.psi,
        fields.Ex, fields.Ey, fields.Ez, fields.Phi,
        fields.n, fields.ux, fields.uy, fields.uz, fields.Pe,
        fields.Pe_par, fields.Pe_perp,
        fields.B0x, fields.B0y, fields.B0z,
        fields.Jx, fields.Jy, fields.Jz,
        fields.d1, fields.d2, fields.d3,
        fields.Bx0, fields.By0, fields.Bz0, fields.psi0,
        fields.rhs_Bx, fields.rhs_By, fields.rhs_Bz, fields.rhs_psi,
    )
end

"""
    prolongate_level_from_coarse!(ps_fine, ps_coarse, fields, basis_f64, basis_ft, grid, lev_fine)

Initialize a newly created fine level (`lev_fine = lev_coarse + 1`) by exact GLL
prolongation of both electromagnetic fields and the Vlasov distribution `f`.
"""
function prolongate_level_from_coarse!(
        ps_fine::PhaseSpaceLevel{ND, FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_f64::GLLBasis{P, Float64},
        basis_ft::GLLBasis{P, FT},
        grid::DGGrid{ND},
        lev_fine::Int,
    ) where {ND, FT, P}
    Lc = lev_fine
    Lf = lev_fine + 1

    for field_vec in _all_synced_field_vecs(fields)
        prolongate_dg_fields!(field_vec[Lf], field_vec[Lc], basis_f64, grid, lev_fine)
    end
    prolongate_vlasov_from_coarse!(ps_fine, ps_coarse, basis_ft, grid)
    return nothing
end

"""
    regrid_simulation!(sim, tag_fn)

Dynamically regrid `sim.grid.amr` using the user callback `tag_fn(lev, tags, time)`
registered via `AMReX.on_error_est!`, then rebuild fine-level `MultiFab`s and
`PhaseSpaceLevel`s conservatively while **preserving fine-scale data on overlapping
regions** (standard AMReX `RemakeLevel` semantics: prolongate from coarse first,
then overwrite overlaps from the previous fine level via `AMReX.parallel_copy!`
and `copy_vlasov_overlap!`).
"""
function regrid_simulation!(sim, tag_fn::Function)
    grid = sim.grid
    grid.max_level >= 1 || throw(ArgumentError("regrid_simulation! requires max_level >= 1"))
    old_nlev = n_levels(grid)
    ms = sim.multispecies
    phase_lists = ms !== nothing ? ms.phases : (sim.phase,)

    # 1. Synchronize existing fine levels conservatively down to level 0
    synced_vecs = _all_synced_field_vecs(sim.fields)
    for lev in (old_nlev - 1):-1:1
        for fv in synced_vecs
            average_down_dg_fields!(fv[lev], fv[lev + 1], sim.basis_f64, grid, lev - 1)
        end
        for pl in phase_lists
            average_down_dg_vlasov!(pl[lev], pl[lev + 1], sim.basis_x, grid)
        end
    end

    # 2. Snapshot old fine-level MultiFabs, BoxArrays, DistributionMappings & PhaseSpaceLevels
    old_bas = [AMReX.box_array(grid, lev) for lev in 0:(old_nlev - 1)]
    old_dms = [AMReX.dist_map(grid, lev) for lev in 0:(old_nlev - 1)]
    old_fields = Dict{Int, Vector{AMReX.JlMultiFabAllocated}}()
    for lev in 1:(old_nlev - 1)
        old_fields[lev] = [fv[lev + 1] for fv in synced_vecs]
    end
    old_phases = [[pl[lev + 1] for lev in 1:(old_nlev - 1)] for pl in phase_lists]

    # 3. Trigger AMReX regrid from level 0
    AMReX.clear_refine_boxes!(grid.amr)
    AMReX.on_error_est!(tag_fn, grid.amr)
    AMReX.regrid_levels!(grid.amr, 0, sim.t)
    AMReX.on_error_est!(nothing, grid.amr)

    # 4. Resize & rebuild fine levels > 0
    nlev = n_levels(grid)
    all_fvecs = _all_field_vecs(sim.fields)
    for fv in all_fvecs
        resize!(fv, nlev)
    end
    for pl in phase_lists
        resize!(pl, nlev)
    end
    if ms !== nothing
        for s in 1:length(ms.species)
            resize!(ms.n_s[s], nlev)
            resize!(ms.ux_s[s], nlev)
            resize!(ms.uy_s[s], nlev)
            resize!(ms.uz_s[s], nlev)
        end
    end

    FT = eltype(sim.basis_x.ξ)
    nn = sim.fields.n_nodes
    low_st = (sim.stepper in (:lowstorage_rk2, :poisson_rk2, :quasineutral))

    for lev in 1:(nlev - 1)
        L = lev + 1
        geom_lev = AMReX.geometry(grid, lev)
        new_ba = AMReX.box_array(grid, lev)
        new_dm = AMReX.dist_map(grid, lev)

        for fv in all_fvecs
            fv[L] = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
        end
        if ms !== nothing
            for s in 1:length(ms.species)
                ms.n_s[s][L]  = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
                ms.ux_s[s][L] = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
                ms.uy_s[s][L] = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
                ms.uz_s[s][L] = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
            end
        end

        # Prolongate fields from coarse, then preserve old fine data on overlaps
        for (idx, fv) in enumerate(synced_vecs)
            prolongate_dg_fields!(fv[L], fv[L - 1], sim.basis_f64, grid, lev)
            if haskey(old_fields, lev)
                AMReX.parallel_copy!(fv[L], old_fields[lev][idx], geom_lev; snghost = 0, dnghost = 0)
            end
        end
        if sim.fields.has_B0
            for fv in (sim.fields.B0x, sim.fields.B0y, sim.fields.B0z)
                prolongate_dg_fields!(fv[L], fv[L - 1], sim.basis_f64, grid, lev)
            end
        end

        # Rebuild PhaseSpaceLevel(s), prolongate from coarse, then preserve fine overlaps
        for (sp_idx, pl) in enumerate(phase_lists)
            pl[L] = PhaseSpaceLevel(
                FT, grid, lev;
                sparse = sim.sparse,
                low_storage = low_st,
                chunk_v = sim.chunk_v,
            )
            prolongate_vlasov_from_coarse!(pl[L], pl[L - 1], sim.basis_x, grid)
            if lev < old_nlev
                copy_vlasov_overlap!(
                    pl[L], old_phases[sp_idx][lev],
                    new_ba, new_dm, old_bas[lev + 1], old_dms[lev + 1], grid,
                )
            end
        end
    end

    if sim.obstacle !== nothing
        sim.obstacle_masks = build_obstacle_masks(sim.obstacle, sim.basis_f64, grid)
    end
    _sync_amr_levels!(sim)
    return sim
end
