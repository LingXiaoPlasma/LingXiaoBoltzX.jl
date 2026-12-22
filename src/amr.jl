# ==============================================================================
# Exact High-Order GLL Spatial AMR (1D/2D/3D Prolongation, L² Restriction,
# MPI-Safe Coarse–Fine Mortars & Fine-Preserving Dynamic Regridding)
# ==============================================================================

const _BasisOrMortar{P} = Union{GLLBasis{P}, GLLMortar{P}}
@inline _as_mortar(m::GLLMortar) = m
@inline _as_mortar(b::GLLBasis) = gll_mortar(b)

"""
    prolongate_dg_1d!(u_left, u_right, u_coarse, basis)

Exact Lagrange prolongation of a 1D `P`-node GLL polynomial on `[-1, 1]` onto its
two 2:1 child elements `[-1, 0]` (`u_left`) and `[0, 1]` (`u_right`).
"""
@inline function prolongate_dg_1d!(
        u_left::AbstractVector{FT},
        u_right::AbstractVector{FT},
        u_coarse::AbstractVector{FT},
        basis::_BasisOrMortar{P},
    ) where {P, FT}
    m = _as_mortar(basis)
    PL = m.P_left
    PR = m.P_right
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
        basis::_BasisOrMortar{P},
    ) where {P, FT}
    m = _as_mortar(basis)
    RL = m.R_left
    RR = m.R_right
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
        basis::_BasisOrMortar{P},
    ) where {P, FT}
    m = _as_mortar(basis)
    PL = m.P_left
    PR = m.P_right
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
        basis::_BasisOrMortar{P},
    ) where {P, FT}
    m = _as_mortar(basis)
    RL = m.R_left
    RR = m.R_right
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
        basis::_BasisOrMortar{P},
        ::Val{1},
    ) where {P, FT}
    m = _as_mortar(basis)
    Px = cx == 0 ? m.P_left : m.P_right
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
        basis::_BasisOrMortar{P},
        ::Val{2},
    ) where {P, FT}
    m = _as_mortar(basis)
    Px = cx == 0 ? m.P_left : m.P_right
    Py = cy == 0 ? m.P_left : m.P_right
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
        basis::_BasisOrMortar{P},
        ::Val{3},
    ) where {P, FT}
    m = _as_mortar(basis)
    Px = cx == 0 ? m.P_left : m.P_right
    Py = cy == 0 ? m.P_left : m.P_right
    Pz = cz == 0 ? m.P_left : m.P_right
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
        basis::_BasisOrMortar{P},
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
        basis::_BasisOrMortar{P},
    ) where {P, FT}
    mt = _as_mortar(basis)
    RL = mt.R_left
    RR = mt.R_right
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
    grid.is_gpu && return _gpu_average_down_dg_fields!(mf_coarse, mf_fine, basis, grid, lev_coarse)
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
                    ul[c] = f_arr[2i, j, k, c]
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
                    u00[c] = f_arr[2i, 2j, k, c]
                    u10[c] = f_arr[2i + 1, 2j, k, c]
                    u01[c] = f_arr[2i, 2j + 1, k, c]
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
    grid.is_gpu && return _gpu_prolongate_dg_fields!(mf_fine, mf_coarse, basis, grid, lev_fine)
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
    grid.is_gpu && return _gpu_fill_coarse_fine_mortar_fields!(mf_fine, mf_coarse, basis, grid, lev_fine)
    nn = P^ND
    geom_f = AMReX.geometry(grid, lev_fine)
    geom_c = AMReX.geometry(grid, lev_fine - 1)
    _cpu_fill_field_ghosts!(mf_coarse, geom_c, P, Val(ND); is_periodic = grid.is_periodic)
    _cpu_fill_field_ghosts!(mf_fine, geom_f, P, Val(ND); is_periodic = grid.is_periodic)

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

function _get_or_alloc_sparse_block!(
        patch::PhasePatch,
        smap::Union{Nothing, Dict{NTuple{4, Int32}, Int}},
        i::Int, j::Int, k::Int, iv::Int,
    )::Int
    smap === nothing && return _dense_block_idx(patch, i, j, k, iv)
    key = (Int32(i), Int32(j), Int32(k), Int32(iv))
    b = get(smap, key, 0)
    b > 0 && return b
    ensure_patch_capacity!(patch, patch.n_active + 1)
    nvx, nvy, _ = patch.Nv
    iv0 = iv - 1
    ivx = mod(iv0, nvx) + 1
    iv1 = fld(iv0, nvx)
    ivy = mod(iv1, nvy) + 1
    ivz = fld(iv1, nvy) + 1
    patch.n_active += 1
    b = patch.n_active
    @inbounds begin
        patch.block_coords[1, b] = Int32(i)
        patch.block_coords[2, b] = Int32(j)
        patch.block_coords[3, b] = Int32(k)
        patch.block_coords[4, b] = Int32(ivx)
        patch.block_coords[5, b] = Int32(ivy)
        patch.block_coords[6, b] = Int32(ivz)
    end
    smap[key] = b
    return b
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
        bL = _lookup_block(pf, fmap, 2ci, cj, ck, iv)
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
        b00 = _lookup_block(pf, fmap, 2ci, 2cj, ck, iv)
        b10 = _lookup_block(pf, fmap, 2ci + 1, 2cj, ck, iv)
        b01 = _lookup_block(pf, fmap, 2ci, 2cj + 1, ck, iv)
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
    if AMReX.parallel_nprocs() == 1 && (_is_gpu_ps(ps_coarse) || _is_gpu_ps(ps_fine))
        return _gpu_average_down_dg_vlasov!(ps_coarse, ps_fine, basis_x, grid)
    end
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
        reqs = AMReX.MPIRequestBuffer(length(send_bufs) + length(recv_items))
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (cg, tag, _, _, _, rbuf) in recv_items
                ridx += 1
                AMReX.parallel_irecv!(rbuf, AMReX.PARALLEL_ANY_SOURCE, tag, reqs, ridx)
            end
            for (cr, tag, sbuf) in send_bufs
                ridx += 1
                AMReX.parallel_isend!(sbuf, cr, tag, reqs, ridx)
            end
            AMReX.parallel_waitall!(reqs, ridx)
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
    if AMReX.parallel_nprocs() == 1 && (_is_gpu_ps(ps_fine) || _is_gpu_ps(ps_coarse))
        return _gpu_prolongate_vlasov_from_coarse!(ps_fine, ps_coarse, basis_x, grid)
    end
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
                        bf = _get_or_alloc_sparse_block!(pf, fmap, fi, fj, fk, iv)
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
        reqs = AMReX.MPIRequestBuffer(length(send_bufs) + length(recv_items))
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (fg, tag, _, _, _, rbuf) in recv_items
                ridx += 1
                AMReX.parallel_irecv!(rbuf, AMReX.PARALLEL_ANY_SOURCE, tag, reqs, ridx)
            end
            for (fr, tag, sbuf) in send_bufs
                ridx += 1
                AMReX.parallel_isend!(sbuf, fr, tag, reqs, ridx)
            end
            AMReX.parallel_waitall!(reqs, ridx)
        end
        for (fg, _, orx, ory, orz, rbuf) in recv_items
            pf = ps_fine.patches[fg]
            fmap = fmaps[fg]
            @inbounds for iv in 1:nv_tot
                slot = 0
                for kc in orz, jc in ory, ic in orx
                    slot += 1
                    has_nz = false
                    for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        rbuf[β, γ, δ, sp, slot, iv] != zero(FT) && (has_nz = true; break)
                    end
                    !has_nz && fmap !== nothing && continue
                    for cz in 0:(ND >= 3 ? 1 : 0), cy in 0:(ND >= 2 ? 1 : 0), cx in 0:1
                        fi = 2ic + cx
                        fj = ND >= 2 ? (2jc + cy) : jc
                        fk = ND >= 3 ? (2kc + cz) : kc
                        bf = _get_or_alloc_sparse_block!(pf, fmap, fi, fj, fk, iv)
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
    for pf in values(ps_fine.patches)
        pf.sparse && _build_patch_neighbors!(pf, grid.periodic_v)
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
    if AMReX.parallel_nprocs() == 1 && (_is_gpu_ps(ps_new) || _is_gpu_ps(ps_old))
        return _gpu_copy_vlasov_overlap!(ps_new, ps_old, ba_new, dm_new, ba_old, dm_old, grid)
    end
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
                    bo == 0 && continue
                    bn = _get_or_alloc_sparse_block!(pn, nmap, i, j, k, iv)
                    bn == 0 && continue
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
        reqs = AMReX.MPIRequestBuffer(length(send_bufs) + length(recv_items))
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (ng, tag, _, _, _, rbuf) in recv_items
                ridx += 1
                AMReX.parallel_irecv!(rbuf, AMReX.PARALLEL_ANY_SOURCE, tag, reqs, ridx)
            end
            for (nrank, tag, sbuf) in send_bufs
                ridx += 1
                AMReX.parallel_isend!(sbuf, nrank, tag, reqs, ridx)
            end
            AMReX.parallel_waitall!(reqs, ridx)
        end
        for (ng, _, orx, ory, orz, rbuf) in recv_items
            pn = ps_new.patches[ng]
            nmap = nmaps[ng]
            @inbounds for iv in 1:nv_tot
                slot = 0
                for k in orz, j in ory, i in orx
                    slot += 1
                    has_nz = false
                    for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        rbuf[β, γ, δ, sp, slot, iv] != zero(FT) && (has_nz = true; break)
                    end
                    !has_nz && nmap !== nothing && continue
                    bn = _get_or_alloc_sparse_block!(pn, nmap, i, j, k, iv)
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
    for pn in values(ps_new.patches)
        pn.sparse && _build_patch_neighbors!(pn, grid.periodic_v)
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
    mx = gll_mortar(basis_x)
    Pmat = c1 == 0 ? mx.P_left : mx.P_right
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
    mx = gll_mortar(basis_x)
    P1 = c1 == 0 ? mx.P_left : mx.P_right
    P2 = c2 == 0 ? mx.P_left : mx.P_right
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

struct C2FMortarEntry
    fg::Int
    cg::Int
    fr::Int
    cr::Int
    ax::Int
    side::Int
    bc_idx::Int
    tag::Cint
    unique_c::Vector{NTuple{3, Int}}
    fine_cells::Vector{NTuple{4, Int}}   # (fc, c1, c2, c_slot)
end

struct CoarseRefluxFace
    cg::Int
    ax::Int
    side::Int
    unique_c::Vector{NTuple{3, Int}}
end

struct F2CRefluxEntry
    fg::Int
    cg::Int
    fr::Int
    cr::Int
    ax::Int
    side::Int
    bc_idx::Int
    tag::Cint
    face_idx::Int                        # index into plan.coarse_faces when cr == myproc (else 0)
    unique_c_sub::Vector{NTuple{3, Int}}
    coarse_slots::Vector{Int}            # slot in coarse_faces[face_idx].unique_c when cr == myproc
    child_entries::Vector{NTuple{6, Int}} # (fi, fj, fk, fc, ch_id, sub_slot)
end

"""
    AMRMortarPlan

Cached coarse-fine mortar and partial-reflux topology for `(fine_lev, fine_lev - 1)`.
Supports multi-box child splitting across arbitrary fine/coarse `BoxArray`s and MPI ranks.
"""
struct AMRMortarPlan
    fine_lev::Int
    coarse_lev::Int
    c2f_local::Vector{C2FMortarEntry}
    c2f_sends::Vector{C2FMortarEntry}
    c2f_recvs::Vector{C2FMortarEntry}
    coarse_faces::Vector{CoarseRefluxFace}
    f2c_local::Vector{F2CRefluxEntry}
    f2c_sends::Vector{F2CRefluxEntry}
    f2c_recvs::Vector{F2CRefluxEntry}
    reqs::AMReX.MPIRequestBuffer
end

struct _RawF2CReflux
    fg::Int
    cg::Int
    fr::Int
    cr::Int
    ax::Int
    side::Int
    bc_idx::Int
    tag::Cint
    unique_c_sub::Vector{NTuple{3, Int}}
    child_entries::Vector{NTuple{6, Int}}
end

function build_amr_mortar_plan(grid::DGGrid{ND}, fine_lev::Int)::AMRMortarPlan where {ND}
    coarse_lev = fine_lev - 1
    myproc = Int(AMReX.parallel_myproc())
    geom_f = AMReX.geometry(grid, fine_lev)
    geom_c = AMReX.geometry(grid, coarse_lev)
    drx_f, dry_f, drz_f = AMReX.bounds(AMReX.domain(geom_f))
    drx_c, dry_c, drz_c = AMReX.bounds(AMReX.domain(geom_c))
    dlo_f = (first(drx_f), first(dry_f), first(drz_f))
    dhi_f = (last(drx_f), last(dry_f), last(drz_f))
    dn_f = (length(drx_f), length(dry_f), length(drz_f))
    dlo_c = (first(drx_c), first(dry_c), first(drz_c))
    dn_c = (length(drx_c), length(dry_c), length(drz_c))

    ba_f = AMReX.box_array(grid, fine_lev)
    dm_f = AMReX.dist_map(grid, fine_lev)
    ba_c = AMReX.box_array(grid, coarse_lev)
    dm_c = AMReX.dist_map(grid, coarse_lev)
    nf_boxes = Int(AMReX.size(ba_f))
    nc_boxes = Int(AMReX.size(ba_c))

    cboxes = [AMReX.bounds(AMReX.get_box(ba_c, Int64(cg))) for cg in 0:(nc_boxes - 1)]
    cranks = [Int(AMReX.get_rank(dm_c, Int64(cg))) for cg in 0:(nc_boxes - 1)]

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

    c2f_local = C2FMortarEntry[]
    c2f_sends = C2FMortarEntry[]
    c2f_recvs = C2FMortarEntry[]

    # Unified coarse faces per (cg, ax, side) owned by myproc (supports multi-box child sets)
    unified_c_sets = Dict{NTuple{3, Int}, Set{NTuple{3, Int}}}()
    raw_f2c = _RawF2CReflux[]

    for fg in 0:(nf_boxes - 1)
        fr = Int(AMReX.get_rank(dm_f, Int64(fg)))
        frx, fry, frz = AMReX.bounds(AMReX.get_box(ba_f, Int64(fg)))
        for ax in 1:ND
            per_ax = grid.is_periodic[ax]
            for side in 1:2
                bc_idx = 2 * (ax - 1) + side
                f_own_ax = side == 1 ?
                    (ax == 1 ? first(frx) : ax == 2 ? first(fry) : first(frz)) :
                    (ax == 1 ? last(frx) : ax == 2 ? last(fry) : last(frz))
                f_adj = side == 1 ? (f_own_ax - 1) : (f_own_ax + 1)
                (!per_ax && (f_adj < dlo_f[ax] || f_adj > dhi_f[ax])) && continue
                f_adj_w = wrap_idx(f_adj, dlo_f[ax], dn_f[ax], per_ax)

                # Group coarse–fine face cells by owning coarse box `cg`
                # (ic, jc, kc, fi, fj, fk, fc, c1, c2, ch_id)
                by_cg = Dict{Int, Vector{NTuple{10, Int}}}()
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
                        ch_id = 1 + c1 + 2 * c2
                        push!(get!(by_cg, cg, NTuple{10, Int}[]), (ic, jc, kc, f_own_ax, j, k, fc, c1, c2, ch_id))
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
                        ch_id = 1 + c1 + 2 * c2
                        push!(get!(by_cg, cg, NTuple{10, Int}[]), (ic, jc, kc, i, f_own_ax, k, fc, c1, c2, ch_id))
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
                        ch_id = 1 + c1 + 2 * c2
                        push!(get!(by_cg, cg, NTuple{10, Int}[]), (ic, jc, kc, i, j, f_own_ax, fc, c1, c2, ch_id))
                    end
                end

                for cg in sort!(collect(keys(by_cg)))
                    entries = by_cg[cg]
                    cr = cranks[cg + 1]
                    unique_c = NTuple{3, Int}[]
                    c_to_slot = Dict{NTuple{3, Int}, Int}()
                    for (ic, jc, kc, _, _, _, _, _, _, _) in entries
                        ckey = (ic, jc, kc)
                        if !haskey(c_to_slot, ckey)
                            push!(unique_c, ckey)
                            c_to_slot[ckey] = length(unique_c)
                        end
                    end
                    sort!(unique_c)
                    for (slot, ckey) in enumerate(unique_c)
                        c_to_slot[ckey] = slot
                    end
                    fine_cells = NTuple{4, Int}[
                        (fc, c1, c2, c_to_slot[(ic, jc, kc)])
                            for (ic, jc, kc, _, _, _, fc, c1, c2, _) in entries
                    ]
                    c2f_tag = Cint(mod((cg * max(nf_boxes, 1) + fg) * 6 + bc_idx, 32760) + 1)
                    c2f_ent = C2FMortarEntry(fg, cg, fr, cr, ax, side, bc_idx, c2f_tag, unique_c, fine_cells)
                    if cr == myproc && fr == myproc
                        push!(c2f_local, c2f_ent)
                    elseif cr == myproc
                        push!(c2f_sends, c2f_ent)
                    else
                        push!(c2f_recvs, c2f_ent)
                    end

                    if cr == myproc
                        cset = get!(unified_c_sets, (cg, ax, side), Set{NTuple{3, Int}}())
                        for ckey in unique_c
                            push!(cset, ckey)
                        end
                    end
                    child_entries = NTuple{6, Int}[
                        (fi, fj, fk, fc, ch_id, c_to_slot[(ic, jc, kc)])
                            for (ic, jc, kc, fi, fj, fk, fc, _, _, ch_id) in entries
                    ]
                    f2c_tag = Cint(mod((fg * max(nc_boxes, 1) + cg) * 6 + bc_idx, 32760) + 1)
                    push!(raw_f2c, _RawF2CReflux(fg, cg, fr, cr, ax, side, bc_idx, f2c_tag, unique_c, child_entries))
                end
            end
        end
    end

    coarse_faces = CoarseRefluxFace[]
    face_lookup = Dict{NTuple{3, Int}, Int}()
    for key in sort!(collect(keys(unified_c_sets)))
        uc = sort!(collect(unified_c_sets[key]))
        push!(coarse_faces, CoarseRefluxFace(key[1], key[2], key[3], uc))
        face_lookup[key] = length(coarse_faces)
    end
    face_slot_maps = [
        Dict{NTuple{3, Int}, Int}(ckey => slot for (slot, ckey) in enumerate(cf.unique_c))
            for cf in coarse_faces
    ]

    f2c_local = F2CRefluxEntry[]
    f2c_sends = F2CRefluxEntry[]
    f2c_recvs = F2CRefluxEntry[]
    for r in raw_f2c
        face_idx = r.cr == myproc ? face_lookup[(r.cg, r.ax, r.side)] : 0
        cslots = if r.cr == myproc
            smap = face_slot_maps[face_idx]
            Int[smap[ckey] for ckey in r.unique_c_sub]
        else
            Int[]
        end
        ent = F2CRefluxEntry(
            r.fg, r.cg, r.fr, r.cr, r.ax, r.side, r.bc_idx, r.tag,
            face_idx, r.unique_c_sub, cslots, r.child_entries,
        )
        if r.cr == myproc && r.fr == myproc
            push!(f2c_local, ent)
        elseif r.fr == myproc
            push!(f2c_sends, ent)
        else
            push!(f2c_recvs, ent)
        end
    end

    n_req = max(
        length(c2f_sends) + length(c2f_recvs),
        length(f2c_sends) + length(f2c_recvs),
        1,
    )
    return AMRMortarPlan(
        fine_lev, coarse_lev,
        c2f_local, c2f_sends, c2f_recvs,
        coarse_faces, f2c_local, f2c_sends, f2c_recvs,
        AMReX.MPIRequestBuffer(n_req),
    )
end

@inline function get_amr_mortar_plan(sim, fine_lev::Int)::AMRMortarPlan
    return get!(sim.amr_mortar_plans, fine_lev) do
        build_amr_mortar_plan(sim.grid, fine_lev)
    end
end

"""
    fill_coarse_fine_mortar_vlasov!(ps_fine, ps_coarse, basis_x, grid; plan=nothing)

Populate coarse–fine boundary face traces in `ps_fine`'s `f_bc` buffers by exact
GLL mortar projection from `ps_coarse`:
- 1D3V: exact point trace
- 2D3V: exact 1D Lagrange prolongation (`P_left`/`P_right`) along the transverse edge
- 3D3V: exact 2D tensor-product Lagrange prolongation along the transverse face

Fully MPI-safe across arbitrary coarse/fine `DistributionMapping`s and multi-box fine regions.
"""
function fill_coarse_fine_mortar_vlasov!(
        ps_fine::PhaseSpaceLevel{ND, FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND};
        plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P}
    if AMReX.parallel_nprocs() == 1 && (_is_gpu_ps(ps_fine) || _is_gpu_ps(ps_coarse))
        return _gpu_fill_coarse_fine_mortar_vlasov!(ps_fine, ps_coarse, basis_x, grid; plan = plan)
    end
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, ps_fine.lev) : plan
    Pv = grid.Pv
    nf = ND == 1 ? 1 : P^(ND - 1)
    nv_tot = prod(grid.Nv)

    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    for ent in mortar_plan.c2f_local
        pc = ps_coarse.patches[ent.cg]
        pf = ps_fine.patches[ent.fg]
        cmap = cmaps[ent.cg]
        vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
        face_c_node = ent.side == 1 ? P : 1
        tmp_face = zeros(FT, Pv, Pv, Pv, nf, length(ent.unique_c), nv_tot)
        for iv in 1:nv_tot, (slot, (ic, jc, kc)) in enumerate(ent.unique_c)
            bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
            bc == 0 && continue
            _extract_coarse_face_trace!(tmp_face, slot, iv, pc, bc, Val(ND), vax, face_c_node, P, Pv, nf)
        end
        bc_buf = pf.f_bc[ent.bc_idx]
        for iv in 1:nv_tot, (fc, c1, c2, slot) in ent.fine_cells
            _prolongate_face_trace!(bc_buf, fc, iv, tmp_face, slot, c1, c2, basis_x, Pv, Val(ND))
        end
    end

    if !isempty(mortar_plan.c2f_sends) || !isempty(mortar_plan.c2f_recvs)
        send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
        recv_items = Tuple{C2FMortarEntry, Array{FT, 6}}[]
        for ent in mortar_plan.c2f_sends
            pc = ps_coarse.patches[ent.cg]
            cmap = cmaps[ent.cg]
            vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
            face_c_node = ent.side == 1 ? P : 1
            sbuf = zeros(FT, Pv, Pv, Pv, nf, length(ent.unique_c), nv_tot)
            for iv in 1:nv_tot, (slot, (ic, jc, kc)) in enumerate(ent.unique_c)
                bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
                bc == 0 && continue
                _extract_coarse_face_trace!(sbuf, slot, iv, pc, bc, Val(ND), vax, face_c_node, P, Pv, nf)
            end
            push!(send_bufs, (ent.fr, ent.tag, sbuf))
        end
        for ent in mortar_plan.c2f_recvs
            rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nf, length(ent.unique_c), nv_tot)
            push!(recv_items, (ent, rbuf))
        end

        reqs = mortar_plan.reqs
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (ent, rbuf) in recv_items
                ridx += 1
                AMReX.parallel_irecv!(rbuf, Cint(ent.cr), ent.tag, reqs, ridx)
            end
            for (fr, tag, sbuf) in send_bufs
                ridx += 1
                AMReX.parallel_isend!(sbuf, fr, tag, reqs, ridx)
            end
            AMReX.parallel_waitall!(reqs, ridx)
        end
        for (ent, rbuf) in recv_items
            pf = ps_fine.patches[ent.fg]
            bc_buf = pf.f_bc[ent.bc_idx]
            for iv in 1:nv_tot, (fc, c1, c2, slot) in ent.fine_cells
                _prolongate_face_trace!(bc_buf, fc, iv, rbuf, slot, c1, c2, basis_x, Pv, Val(ND))
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Conservative DG Mortar Refluxing (Exact Machine-Precision Mass Conservation)
# ------------------------------------------------------------------------------

@inline function _face_flux_add_child!(
        dst::Array{FT, 6}, slot::Int, iv::Int, ch_id::Int,
        f_ch::Array{FT, 4}, basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{1},
    ) where {P, FT}
    @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        dst[β, γ, δ, 1, slot, iv] += f_ch[β, γ, δ, 1]
    end
    return nothing
end

function _face_flux_add_child!(
        dst::Array{FT, 6}, slot::Int, iv::Int, ch_id::Int,
        f_ch::Array{FT, 4}, basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{2},
    ) where {P, FT}
    mx = gll_mortar(basis_x)
    Rmat = ch_id == 1 ? mx.R_left : mx.R_right
    @inbounds for a in 1:P, m in 1:P
        rm = FT(Rmat[a, m])
        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            dst[β, γ, δ, a, slot, iv] += rm * f_ch[β, γ, δ, m]
        end
    end
    return nothing
end

function _face_flux_add_child!(
        dst::Array{FT, 6}, slot::Int, iv::Int, ch_id::Int,
        f_ch::Array{FT, 4}, basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{3},
    ) where {P, FT}
    mx = gll_mortar(basis_x)
    c1 = (ch_id - 1) & 1
    c2 = (ch_id - 1) >> 1
    R1 = c1 == 0 ? mx.R_left : mx.R_right
    R2 = c2 == 0 ? mx.R_left : mx.R_right
    tmp = MMatrix{P, P, FT}(undef)
    @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        for m2 in 1:P, a1 in 1:P
            s = zero(FT)
            for m1 in 1:P
                s += FT(R1[a1, m1]) * f_ch[β, γ, δ, m1 + P * (m2 - 1)]
            end
            tmp[a1, m2] = s
        end
        for a2 in 1:P, a1 in 1:P
            s = zero(FT)
            for m2 in 1:P
                s += FT(R2[a2, m2]) * tmp[a1, m2]
            end
            dst[β, γ, δ, a1 + P * (a2 - 1), slot, iv] += s
        end
    end
    return nothing
end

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
    mx = gll_mortar(basis_x)
    RL = mx.R_left
    RR = mx.R_right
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
    mx = gll_mortar(basis_x)
    RL = mx.R_left
    RR = mx.R_right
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
    dv = SVector{3, FT}(grid.dv)
    ξv = basis_v.ξ
    dest = _patch_buf(pc, dest_field)
    fsrc = _patch_buf(pc, src_field)

    # side == 1 (fine lo face) => coarse +AX face (face_a = P, sign = -1, nbr_idx = 2*AX - 1, bc_c_idx = 2*AX)
    # side == 2 (fine hi face) => coarse -AX face (face_a = 1, sign = +1, nbr_idx = 2*AX,     bc_c_idx = 2*AX - 1)
    coarse_face_a = side == 1 ? P : 1
    nbr_face_a = side == 1 ? 1 : P
    nbr_idx = side == 1 ? (2 * AX - 1) : (2 * AX)
    bc_c_idx = side == 1 ? (2 * AX) : (2 * AX - 1)
    bc_c = pc.f_bc[bc_c_idx]
    w_inv_face = basis_x.w_inv[coarse_face_a]
    scale = (side == 1 ? -one(FT) : one(FT)) * c_dt * FT(2.0 * inv_dx_c) * w_inv_face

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
                    f_nbr = n_c > 0 ? fsrc[β, γ, δ, sp_nbr, n_c] :
                        (n_c == -1 ? bc_c[β, γ, δ, s, fc_c, iv] : zero(FT))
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
        plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P, Pv}
    if AMReX.parallel_nprocs() == 1 && (_is_gpu_ps(ps_coarse) || _is_gpu_ps(ps_fine))
        return _gpu_reflux_coarse_fine_vlasov!(
            ps_coarse, ps_fine, basis_x, basis_v, grid, c_dt;
            dest_field = dest_field, src_field = src_field, plan = plan,
        )
    end
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, ps_fine.lev) : plan
    cdt = FT(c_dt)
    nf = ND == 1 ? 1 : P^(ND - 1)
    Nv = grid.Nv
    nvx, nvy, nvz = Nv
    nv_tot = prod(Nv)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    ξv = basis_v.ξ
    inv_dx_c = AMReX.inv_cell_sizes(AMReX.geometry(grid, ps_coarse.lev))

    fmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pf) in ps_fine.patches
        fmaps[g] = pf.sparse ? _build_sparse_block_map(pf) : nothing
    end
    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    # Unified mortar buffers keyed by face_idx into mortar_plan.coarse_faces (cr == myproc)
    unified_bufs = [
        zeros(FT, Pv, Pv, Pv, nf, length(cf.unique_c), nv_tot)
            for cf in mortar_plan.coarse_faces
    ]
    f_ch_buf = zeros(FT, Pv, Pv, Pv, nf)

    function _pack_fine_partial!(ent::F2CRefluxEntry)
        pf = ps_fine.patches[ent.fg]
        fmap = fmaps[ent.fg]
        fsrc_f = _patch_buf(pf, src_field)
        bc_f = pf.f_bc[ent.bc_idx]
        vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
        fine_face_a = ent.side == 1 ? 1 : P
        mbuf = zeros(FT, Pv, Pv, Pv, nf, length(ent.unique_c_sub), nv_tot)
        @inbounds for (fi, fj, fk, fc, ch_id, sub_slot) in ent.child_entries
            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                iv = _v_linear(ivx, ivy, ivz, Nv)
                bf = _lookup_block(pf, fmap, fi, fj, fk, iv)
                bf == 0 && continue
                for s in 1:nf
                    sp_f = _vol_node_from_face(Val(ND), vax, fine_face_a, s, P)
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        v_ax = _vel_coord_axis(vax, β, γ, δ, ivx, ivy, ivz, vmin, dv, ξv)
                        f_in = fsrc_f[β, γ, δ, sp_f, bf]
                        f_ex = bc_f[β, γ, δ, s, fc, iv]
                        f_ch_buf[β, γ, δ, s] = ent.side == 1 ?
                            _upwind_scalar(v_ax, f_ex, f_in) :
                            _upwind_scalar(v_ax, f_in, f_ex)
                    end
                end
                _face_flux_add_child!(mbuf, sub_slot, iv, ch_id, f_ch_buf, basis_x, Pv, Val(ND))
            end
        end
        return mbuf
    end

    for ent in mortar_plan.f2c_local
        mbuf = _pack_fine_partial!(ent)
        ubuf = unified_bufs[ent.face_idx]
        @inbounds for (sub_slot, cslot) in enumerate(ent.coarse_slots)
            @view(ubuf[:, :, :, :, cslot, :]) .+= @view(mbuf[:, :, :, :, sub_slot, :])
        end
    end

    if !isempty(mortar_plan.f2c_sends) || !isempty(mortar_plan.f2c_recvs)
        send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
        recv_items = Tuple{F2CRefluxEntry, Array{FT, 6}}[]
        for ent in mortar_plan.f2c_sends
            push!(send_bufs, (ent.cr, ent.tag, _pack_fine_partial!(ent)))
        end
        for ent in mortar_plan.f2c_recvs
            rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nf, length(ent.unique_c_sub), nv_tot)
            push!(recv_items, (ent, rbuf))
        end

        reqs = mortar_plan.reqs
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (ent, rbuf) in recv_items
                ridx += 1
                AMReX.parallel_irecv!(rbuf, Cint(ent.fr), ent.tag, reqs, ridx)
            end
            for (cr, tag, sbuf) in send_bufs
                ridx += 1
                AMReX.parallel_isend!(sbuf, cr, tag, reqs, ridx)
            end
            AMReX.parallel_waitall!(reqs, ridx)
        end
        for (ent, rbuf) in recv_items
            ubuf = unified_bufs[ent.face_idx]
            @inbounds for (sub_slot, cslot) in enumerate(ent.coarse_slots)
                @view(ubuf[:, :, :, :, cslot, :]) .+= @view(rbuf[:, :, :, :, sub_slot, :])
            end
        end
    end

    for (face_idx, cf) in enumerate(mortar_plan.coarse_faces)
        vax = cf.ax == 1 ? Val(1) : (cf.ax == 2 ? Val(2) : Val(3))
        _apply_coarse_reflux_face!(
            ps_coarse.patches[cf.cg], cmaps[cf.cg], dest_field, src_field,
            unified_bufs[face_idx], cf.unique_c, cf.side, vax,
            basis_x, basis_v, grid, inv_dx_c[cf.ax], cdt,
        )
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
    AMReX.clear_tag_masks!(grid.amr)
    AMReX.on_error_est!(tag_fn, grid.amr)
    try
        AMReX.regrid_levels!(grid.amr, 0, sim.t)
    finally
        AMReX.on_error_est!(nothing, grid.amr)
        AMReX.clear_tag_masks!(grid.amr)
    end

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
    low_st = (sim.stepper in (:lowstorage_rk2, :poisson_rk2, :quasineutral)) && sim.collisions === nothing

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
                ms.n_s[s][L] = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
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
                max_blocks_per_cell = sim.max_blocks_per_cell,
                sparse_growth_factor = sim.sparse_growth_factor,
                low_storage = low_st,
                chunk_v = sim.chunk_v,
                backend = sim.backend,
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

    empty!(sim.amr_mortar_plans)
    empty!(sim.sldg_ws)
    empty!(sim.fields.closure_ws.slots)
    empty!(sim.fields.closure_ws.obstacle_laplace)
    if sim.fields.has_B0 && sim.background_field !== nothing
        fill_background_field!(sim.fields, sim.background_field, sim.basis_f64, grid)
    end
    if sim.obstacle !== nothing
        sim.obstacle_masks = build_obstacle_masks(sim.obstacle, sim.basis_f64, grid)
    end
    _sync_amr_levels!(sim)
    return sim
end

# ==============================================================================
# Berger–Colella Recursive Temporal Subcycling Across AMR Levels
# ==============================================================================

"""
    compute_level_vlasov_dt(sim, lev; c_cfl=sim.cfl) -> Float64

Compute the explicit CFL time step for a single AMR level `lev` (MPI-global).
"""
function compute_level_vlasov_dt(sim, lev::Int; c_cfl::Real = sim.cfl)::Float64
    grid = sim.grid
    ND = ndim_spatial(grid)
    p = max(grid.P, grid.Pv) - 1
    v_abs_max = max(
        abs(grid.vmin[1]), abs(grid.vmax[1]),
        abs(grid.vmin[2]), abs(grid.vmax[2]),
        abs(grid.vmin[3]), abs(grid.vmax[3]),
    )
    inv_dx = AMReX.inv_cell_sizes(grid, lev)
    L = lev + 1
    nn = sim.fields.n_nodes
    loc_emax = 0.0
    loc_bmax = ND == 1 ? abs(grid.Bx0) : 0.0
    for mf in (sim.fields.Ex[L], sim.fields.Ey[L], sim.fields.Ez[L])
        for c in 0:(nn - 1)
            loc_emax = max(loc_emax, Float64(AMReX.norm0(mf, Int32(c), Int32(0))))
        end
    end
    for mf in (sim.fields.Bx[L], sim.fields.By[L], sim.fields.Bz[L])
        for c in 0:(nn - 1)
            loc_bmax = max(loc_bmax, Float64(AMReX.norm0(mf, Int32(c), Int32(0))))
        end
    end
    if sim.fields.has_B0
        if grid.is_gpu
            loc_bmax = max(loc_bmax, _gpu_level_max_B_tot(sim, lev))
        else
            AMReX.each_fab(sim.fields.Bx[L]) do mfi, vbx, bx
                by = AMReX.array4(sim.fields.By[L], mfi)
                bz = AMReX.array4(sim.fields.Bz[L], mfi)
                b0x = AMReX.array4(sim.fields.B0x[L], mfi)
                b0y = AMReX.array4(sim.fields.B0y[L], mfi)
                b0z = AMReX.array4(sim.fields.B0z[L], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                bmax_f = loc_bmax
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    bt2 = (bx[i, j, k, c] + b0x[i, j, k, c])^2 +
                        (by[i, j, k, c] + b0y[i, j, k, c])^2 +
                        (bz[i, j, k, c] + b0z[i, j, k, c])^2
                    bmax_f = max(bmax_f, sqrt(bt2))
                end
                loc_bmax = bmax_f
            end
        end
    end
    emax = Float64(AMReX.parallel_reduce_max_real(loc_emax))
    bmax = Float64(AMReX.parallel_reduce_max_real(loc_bmax))
    qm_max = sim.multispecies !== nothing ?
        maximum(sp -> abs(sp.qm), sim.multispecies.species) : abs(grid.qm)
    a_max = qm_max * (emax + v_abs_max * bmax)

    rate_x = 0.0
    for d in 1:ND
        rate_x += v_abs_max * inv_dx[d]
    end
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])
    denom = max(rate_x + rate_v, 1.0e-12)
    return (Float64(c_cfl) / (2 * p + 1)) / denom
end

"""
    compute_subcycle_dt(sim; c_cfl=sim.cfl) -> Float64

Compute the coarse (level-0) time step for Berger–Colella temporal subcycling:
`Δt_0 = min_{lev} (r^lev * Δt_CFL(lev))`, so every refined level `lev` automatically
satisfies its CFL bound when subcycled with `Δt_lev = Δt_0 / r^lev`.
"""
function compute_subcycle_dt(sim; c_cfl::Real = sim.cfl)::Float64
    grid = sim.grid
    dt0 = compute_level_vlasov_dt(sim, 0; c_cfl = c_cfl)
    ratio_prod = 1
    for lev in 1:finest_level(grid)
        ratio_prod *= AMReX.ref_ratio_tuple(grid.amr, lev - 1)[1]
        dt_lev = compute_level_vlasov_dt(sim, lev; c_cfl = c_cfl)
        dt0 = min(dt0, ratio_prod * dt_lev)
    end
    return dt0
end

# Snapshot / time-interpolate MultiFab fields for coarse-fine temporal interpolation
function _snapshot_field_level(sim, lev::Int)
    L = lev + 1
    nn = sim.fields.n_nodes
    vecs = _all_synced_field_vecs(sim.fields)
    snaps = Vector{AMReX.JlMultiFabAllocated}(undef, length(vecs))
    for (idx, fv) in enumerate(vecs)
        mf_copy = allocate_field_mf(sim.grid, lev, nn, 1; init_val = 0.0)
        AMReX.copy!(mf_copy, fv[L], 0, 0, nn, 1)
        snaps[idx] = mf_copy
    end
    return snaps
end

function _snapshot_vlasov_level(ps::PhaseSpaceLevel{ND, FT}) where {ND, FT}
    _is_gpu_ps(ps) && return _gpu_snapshot_vlasov_level(ps)
    snap = Dict{Int, Array{FT, 5}}()
    for (g, p) in ps.patches
        snap[g] = copy(p.f)
    end
    return snap
end

function _fill_mortar_fields_time_interp!(
        sim, lev_fine::Int,
        old_crse_fields::Vector{AMReX.JlMultiFabAllocated},
        theta::Float64,
    )
    grid = sim.grid
    lev_c = lev_fine - 1
    Lc = lev_fine
    Lf = lev_fine + 1
    nn = sim.fields.n_nodes
    vecs = _all_synced_field_vecs(sim.fields)
    mf_interp = allocate_field_mf(grid, lev_c, nn, 1; init_val = 0.0)
    w_old = 1.0 - theta
    w_new = theta
    GC.@preserve mf_interp old_crse_fields begin
        for (idx, fv) in enumerate(vecs)
            AMReX.lincomb!(mf_interp, w_old, old_crse_fields[idx], 0, w_new, fv[Lc], 0, 0, nn, 0)
            fill_coarse_fine_mortar_fields!(fv[Lf], mf_interp, sim.basis_f64, grid, lev_fine)
        end
        grid.is_gpu && AMReX.sync_julia_stream!()
    end
    return nothing
end

function _fill_mortar_vlasov_time_interp!(
        ps_fine::PhaseSpaceLevel{ND, FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        old_crse_f::Dict{Int, Arr5},
        theta::Float64,
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND};
        plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P, Arr5 <: AbstractArray{FT, 5}}
    if _is_gpu_ps(ps_fine) || _is_gpu_ps(ps_coarse)
        return _gpu_fill_mortar_vlasov_time_interp!(ps_fine, ps_coarse, old_crse_f, theta, basis_x, grid; plan = plan)
    end
    # Temporarily blend ps_coarse.f <- (1-θ) f_old + θ f_new, fill fine mortar f_bc, then restore f_new
    saved = Dict{Int, Array{FT, 5}}()
    w_old = FT(1.0 - theta)
    w_new = FT(theta)
    for (g, pc) in ps_coarse.patches
        saved[g] = copy(pc.f)
        fold = old_crse_f[g]
        fcur = pc.f
        @inbounds for i in eachindex(fcur)
            fcur[i] = w_old * fold[i] + w_new * fcur[i]
        end
    end
    fill_coarse_fine_mortar_vlasov!(ps_fine, ps_coarse, basis_x, grid; plan = plan)
    for (g, pc) in ps_coarse.patches
        copyto!(pc.f, saved[g])
    end
    return nothing
end

# Accumulate time-integrated Vlasov numerical flux mismatch (fine - coarse) on uncovered coarse faces
# Keyed by (cg, ax, side) -> (unique_c, flux_diff::Array{FT, 6})
struct SubcycleVlasovFluxReg{FT <: AbstractFloat}
    entries::Dict{Tuple{Int, Int, Int}, Tuple{Vector{NTuple{3, Int}}, AbstractArray{FT, 6}}}
end
SubcycleVlasovFluxReg{FT}() where {FT} = SubcycleVlasovFluxReg{FT}(Dict{Tuple{Int, Int, Int}, Tuple{Vector{NTuple{3, Int}}, AbstractArray{FT, 6}}}())

function _accumulate_subcycle_vlasov_flux!(
        reg::SubcycleVlasovFluxReg{FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        ps_fine::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        weight::Real;
        is_fine::Bool,
        src_field::Symbol = :f,
        plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P, Pv}
    if AMReX.parallel_nprocs() == 1 && (_is_gpu_ps(ps_coarse) || _is_gpu_ps(ps_fine))
        return _gpu_accumulate_subcycle_vlasov_flux!(
            reg, ps_coarse, ps_fine, basis_x, basis_v, grid, weight;
            is_fine = is_fine, src_field = src_field, plan = plan,
        )
    end
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, ps_fine.lev) : plan
    wt = FT(weight)
    nf = ND == 1 ? 1 : P^(ND - 1)
    Nv = grid.Nv
    nvx, nvy, nvz = Nv
    nv_tot = prod(Nv)
    vmin = SVector{3, FT}(grid.vmin)
    dv = SVector{3, FT}(grid.dv)
    ξv = basis_v.ξ

    if !is_fine
        cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
        for (g, pc) in ps_coarse.patches
            cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
        end
        for cf in mortar_plan.coarse_faces
            cg, ax, side, unique_c = cf.cg, cf.ax, cf.side, cf.unique_c
            pc = ps_coarse.patches[cg]
            cmap = cmaps[cg]
            fsrc_c = _patch_buf(pc, src_field)
            vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
            coarse_face_a = side == 1 ? P : 1
            nbr_face_a = side == 1 ? 1 : P
            nbr_idx = side == 1 ? (2 * ax - 1) : (2 * ax)
            bc_c_idx = side == 1 ? (2 * ax) : (2 * ax - 1)
            bc_c = pc.f_bc[bc_c_idx]
            rx, ry, rz = pc.rx, pc.ry, pc.rz

            key = (cg, ax, side)
            if !haskey(reg.entries, key)
                reg.entries[key] = (unique_c, zeros(FT, Pv, Pv, Pv, nf, length(unique_c), nv_tot))
            end
            _, accum = reg.entries[key]
            @inbounds for (slot, (ic, jc, kc)) in enumerate(unique_c)
                fc_c = _face_cell_for_axis(vax, ic, jc, kc, rx, ry, rz)
                for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                    iv = _v_linear(ivx, ivy, ivz, Nv)
                    bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
                    bc == 0 && continue
                    n_c = Int(pc.neighbors[nbr_idx, bc])
                    for s in 1:nf
                        sp_own = _vol_node_from_face(Val(ND), vax, coarse_face_a, s, P)
                        sp_nbr = _vol_node_from_face(Val(ND), vax, nbr_face_a, s, P)
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            v_ax = _vel_coord_axis(vax, β, γ, δ, ivx, ivy, ivz, vmin, dv, ξv)
                            f_own = fsrc_c[β, γ, δ, sp_own, bc]
                            f_nbr = n_c > 0 ? fsrc_c[β, γ, δ, sp_nbr, n_c] :
                                (n_c == -1 ? bc_c[β, γ, δ, s, fc_c, iv] : zero(FT))
                            f_orig = side == 1 ? _upwind_scalar(v_ax, f_own, f_nbr) : _upwind_scalar(v_ax, f_nbr, f_own)
                            accum[β, γ, δ, s, slot, iv] -= wt * f_orig
                        end
                    end
                end
            end
        end
        return nothing
    end

    # Fine side: partial-child L² restriction scatter-added into unified coarse slots
    fmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pf) in ps_fine.patches
        fmaps[g] = pf.sparse ? _build_sparse_block_map(pf) : nothing
    end
    f_ch_buf = zeros(FT, Pv, Pv, Pv, nf)

    function _pack_fine_subcycle!(ent::F2CRefluxEntry)
        pf = ps_fine.patches[ent.fg]
        fmap = fmaps[ent.fg]
        fsrc_f = _patch_buf(pf, src_field)
        bc_f = pf.f_bc[ent.bc_idx]
        vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
        fine_face_a = ent.side == 1 ? 1 : P
        mbuf = zeros(FT, Pv, Pv, Pv, nf, length(ent.unique_c_sub), nv_tot)
        @inbounds for (fi, fj, fk, fc, ch_id, sub_slot) in ent.child_entries
            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                iv = _v_linear(ivx, ivy, ivz, Nv)
                bf = _lookup_block(pf, fmap, fi, fj, fk, iv)
                bf == 0 && continue
                for s in 1:nf
                    sp_f = _vol_node_from_face(Val(ND), vax, fine_face_a, s, P)
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        v_ax = _vel_coord_axis(vax, β, γ, δ, ivx, ivy, ivz, vmin, dv, ξv)
                        f_in = fsrc_f[β, γ, δ, sp_f, bf]
                        f_ex = bc_f[β, γ, δ, s, fc, iv]
                        f_ch_buf[β, γ, δ, s] = ent.side == 1 ?
                            _upwind_scalar(v_ax, f_ex, f_in) :
                            _upwind_scalar(v_ax, f_in, f_ex)
                    end
                end
                _face_flux_add_child!(mbuf, sub_slot, iv, ch_id, f_ch_buf, basis_x, Pv, Val(ND))
            end
        end
        mbuf .*= wt
        return mbuf
    end

    function _scatter_to_reg!(ent::F2CRefluxEntry, buf::Array{FT, 6})
        cf = mortar_plan.coarse_faces[ent.face_idx]
        key = (ent.cg, ent.ax, ent.side)
        if !haskey(reg.entries, key)
            reg.entries[key] = (cf.unique_c, zeros(FT, Pv, Pv, Pv, nf, length(cf.unique_c), nv_tot))
        end
        _, accum = reg.entries[key]
        @inbounds for (sub_slot, cslot) in enumerate(ent.coarse_slots)
            @view(accum[:, :, :, :, cslot, :]) .+= @view(buf[:, :, :, :, sub_slot, :])
        end
        return nothing
    end

    for ent in mortar_plan.f2c_local
        _scatter_to_reg!(ent, _pack_fine_subcycle!(ent))
    end

    if !isempty(mortar_plan.f2c_sends) || !isempty(mortar_plan.f2c_recvs)
        send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
        recv_items = Tuple{F2CRefluxEntry, Array{FT, 6}}[]
        for ent in mortar_plan.f2c_sends
            push!(send_bufs, (ent.cr, ent.tag, _pack_fine_subcycle!(ent)))
        end
        for ent in mortar_plan.f2c_recvs
            rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nf, length(ent.unique_c_sub), nv_tot)
            push!(recv_items, (ent, rbuf))
        end
        reqs = mortar_plan.reqs
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (ent, rbuf) in recv_items
                ridx += 1
                AMReX.parallel_irecv!(rbuf, Cint(ent.fr), ent.tag, reqs, ridx)
            end
            for (cr, tag, sbuf) in send_bufs
                ridx += 1
                AMReX.parallel_isend!(sbuf, cr, tag, reqs, ridx)
            end
            AMReX.parallel_waitall!(reqs, ridx)
        end
        for (ent, rbuf) in recv_items
            _scatter_to_reg!(ent, rbuf)
        end
    end
    return nothing
end

function _apply_subcycle_vlasov_reflux!(
        reg::SubcycleVlasovFluxReg{FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND},
    ) where {ND, FT, P}
    _is_gpu_ps(ps_coarse) && return _gpu_apply_subcycle_vlasov_reflux!(reg, ps_coarse, basis_x, grid)
    Pv = grid.Pv
    nf = ND == 1 ? 1 : P^(ND - 1)
    nv_tot = prod(grid.Nv)
    inv_dx_c = AMReX.inv_cell_sizes(AMReX.geometry(grid, ps_coarse.lev))
    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    for ((cg, ax, side), (unique_c, accum_diff)) in reg.entries
        pc = ps_coarse.patches[cg]
        cmap = cmaps[cg]
        vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
        coarse_face_a = side == 1 ? P : 1
        w_inv_face = basis_x.w_inv[coarse_face_a]
        scale = (side == 1 ? -one(FT) : one(FT)) * FT(2.0 * inv_dx_c[ax]) * w_inv_face
        @inbounds for (slot, (ic, jc, kc)) in enumerate(unique_c), iv in 1:nv_tot
            bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
            bc == 0 && continue
            for s in 1:nf
                sp_own = _vol_node_from_face(Val(ND), vax, coarse_face_a, s, P)
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    pc.f[β, γ, δ, sp_own, bc] += scale * accum_diff[β, γ, δ, s, slot, iv]
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Conservative Subcycle Electromagnetic Field (B, ψ) Flux Register
# ------------------------------------------------------------------------------

"""
    SubcycleFieldFluxReg

Flux register accumulating time-integrated Faraday–GLM interface flux mismatch
`+w_f R(F_fine) - w_c F_coarse` for `(Bx, By, Bz, ψ)` across coarse–fine faces.
"""
struct SubcycleFieldFluxReg
    entries::Dict{NTuple{3, Int}, Array{Float64, 3}}  # (cg, ax, side) => (4, nf, n_slots)
end
SubcycleFieldFluxReg() = SubcycleFieldFluxReg(Dict{NTuple{3, Int}, Array{Float64, 3}}())

@inline function _eval_faraday_face_flux!(
        out::AbstractVector{Float64},
        bxL::Float64, byL::Float64, bzL::Float64, psiL::Float64, exL::Float64, eyL::Float64, ezL::Float64,
        bxR::Float64, byR::Float64, bzR::Float64, psiR::Float64, exR::Float64, eyR::Float64, ezR::Float64,
        ::Val{AX}, ::Val{ND}, ch2::Float64, upwind_alpha::Float64,
    ) where {AX, ND}
    ex_a = 0.5 * (exL + exR)
    ey_a = 0.5 * (eyL + eyR)
    ez_a = 0.5 * (ezL + ezR)
    bx_a = 0.5 * (bxL + bxR)
    by_a = 0.5 * (byL + byR)
    bz_a = 0.5 * (bzL + bzR)
    psi_a = 0.5 * (psiL + psiR)

    diss = upwind_alpha > 0.0 ? (-0.5 * upwind_alpha) : 0.0
    dx_b = (ND >= 2 && upwind_alpha > 0.0) ? diss * (bxR - bxL) : 0.0
    dy_b = upwind_alpha > 0.0 ? diss * (byR - byL) : 0.0
    dz_b = upwind_alpha > 0.0 ? diss * (bzR - bzL) : 0.0

    @inbounds if AX == 1
        out[1] = (ND >= 2 && ch2 > 0.0 ? psi_a : 0.0) + dx_b
        out[2] = -ez_a + dy_b
        out[3] = ey_a + dz_b
        out[4] = (ND >= 2 && ch2 > 0.0) ? ch2 * bx_a : 0.0
    elseif AX == 2
        out[1] = ez_a + dx_b
        out[2] = (ch2 > 0.0 ? psi_a : 0.0) + dy_b
        out[3] = -ex_a + dz_b
        out[4] = ch2 > 0.0 ? ch2 * by_a : 0.0
    else
        out[1] = -ey_a + dx_b
        out[2] = ex_a + dy_b
        out[3] = (ch2 > 0.0 ? psi_a : 0.0) + dz_b
        out[4] = ch2 > 0.0 ? ch2 * bz_a : 0.0
    end
    return nothing
end

function _field_flux_add_child!(
        dst::Array{Float64, 3}, slot::Int, ch_id::Int,
        f_ch::Matrix{Float64}, basis_x::GLLBasis{P, Float64}, ::Val{1},
    ) where {P}
    @inbounds for comp in 1:4
        dst[comp, 1, slot] += f_ch[comp, 1]
    end
    return nothing
end

function _field_flux_add_child!(
        dst::Array{Float64, 3}, slot::Int, ch_id::Int,
        f_ch::Matrix{Float64}, basis_x::GLLBasis{P, Float64}, ::Val{2},
    ) where {P}
    mx = gll_mortar(basis_x)
    Rmat = ch_id == 1 ? mx.R_left : mx.R_right
    @inbounds for a in 1:P, m in 1:P
        rm = Rmat[a, m]
        for comp in 1:4
            dst[comp, a, slot] += rm * f_ch[comp, m]
        end
    end
    return nothing
end

function _field_flux_add_child!(
        dst::Array{Float64, 3}, slot::Int, ch_id::Int,
        f_ch::Matrix{Float64}, basis_x::GLLBasis{P, Float64}, ::Val{3},
    ) where {P}
    mx = gll_mortar(basis_x)
    c1 = (ch_id - 1) & 1
    c2 = (ch_id - 1) >> 1
    R1 = c1 == 0 ? mx.R_left : mx.R_right
    R2 = c2 == 0 ? mx.R_left : mx.R_right
    tmp = MMatrix{P, P, Float64}(undef)
    @inbounds for comp in 1:4
        for m2 in 1:P, a1 in 1:P
            s = 0.0
            for m1 in 1:P
                s += R1[a1, m1] * f_ch[comp, m1 + P * (m2 - 1)]
            end
            tmp[a1, m2] = s
        end
        for a2 in 1:P, a1 in 1:P
            s = 0.0
            for m2 in 1:P
                s += R2[a2, m2] * tmp[a1, m2]
            end
            dst[comp, a1 + P * (a2 - 1), slot] += s
        end
    end
    return nothing
end

function _accumulate_subcycle_field_flux!(
        reg::SubcycleFieldFluxReg,
        fields::DGHybridFields{ND},
        basis_f64::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        fine_lev::Int,
        weight::Real;
        is_fine::Bool,
        plan::Union{Nothing, AMRMortarPlan} = nothing,
        ch::Float64 = grid.ch,
        upwind_fields::Bool = false,
        upwind_alpha::Real = 0.5,
    ) where {ND, P}
    if grid.is_gpu && AMReX.parallel_nprocs() == 1
        return _gpu_accumulate_subcycle_field_flux!(
            reg, fields, basis_f64, grid, fine_lev, weight;
            is_fine = is_fine, plan = plan, ch = ch,
            upwind_fields = upwind_fields, upwind_alpha = upwind_alpha,
        )
    end
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, fine_lev) : plan
    wt = Float64(weight)
    nf = ND == 1 ? 1 : P^(ND - 1)
    ch2 = ch * ch
    alpha = upwind_fields ? Float64(upwind_alpha) : 0.0
    f4 = MVector{4, Float64}(undef)

    if !is_fine
        isempty(mortar_plan.coarse_faces) && return nothing
        Lc = fine_lev # coarse_lev + 1
        by_cg = Dict{Int, Vector{CoarseRefluxFace}}()
        for cf in mortar_plan.coarse_faces
            push!(get!(by_cg, cf.cg, CoarseRefluxFace[]), cf)
        end
        AMReX.each_fab(fields.Bx[Lc]) do mfi, _, bx_a
            cg = Int(AMReX.index(mfi))
            cflist = get(by_cg, cg, nothing)
            cflist === nothing && return
            by_a = AMReX.array4(fields.By[Lc], mfi)
            bz_a = AMReX.array4(fields.Bz[Lc], mfi)
            psi_a = AMReX.array4(fields.psi[Lc], mfi)
            ex_a = AMReX.array4(fields.Ex[Lc], mfi)
            ey_a = AMReX.array4(fields.Ey[Lc], mfi)
            ez_a = AMReX.array4(fields.Ez[Lc], mfi)

            for cf in cflist
                ax, side, unique_c = cf.ax, cf.side, cf.unique_c
                vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
                coarse_face_a = side == 1 ? P : 1
                nbr_face_a = side == 1 ? 1 : P
                di = ax == 1 ? (side == 1 ? 1 : -1) : 0
                dj = ax == 2 ? (side == 1 ? 1 : -1) : 0
                dk = ax == 3 ? (side == 1 ? 1 : -1) : 0

                key = (cg, ax, side)
                accum = get!(reg.entries, key) do
                    zeros(Float64, 4, nf, length(unique_c))
                end
                @inbounds for (slot, (ic, jc, kc)) in enumerate(unique_c)
                    ni, nj, nk = ic + di, jc + dj, kc + dk
                    for s in 1:nf
                        sp_own = _vol_node_from_face(Val(ND), vax, coarse_face_a, s, P)
                        sp_nbr = _vol_node_from_face(Val(ND), vax, nbr_face_a, s, P)
                        if side == 1
                            _eval_faraday_face_flux!(
                                f4,
                                Float64(bx_a[ic, jc, kc, sp_own]), Float64(by_a[ic, jc, kc, sp_own]),
                                Float64(bz_a[ic, jc, kc, sp_own]), Float64(psi_a[ic, jc, kc, sp_own]),
                                Float64(ex_a[ic, jc, kc, sp_own]), Float64(ey_a[ic, jc, kc, sp_own]), Float64(ez_a[ic, jc, kc, sp_own]),
                                Float64(bx_a[ni, nj, nk, sp_nbr]), Float64(by_a[ni, nj, nk, sp_nbr]),
                                Float64(bz_a[ni, nj, nk, sp_nbr]), Float64(psi_a[ni, nj, nk, sp_nbr]),
                                Float64(ex_a[ni, nj, nk, sp_nbr]), Float64(ey_a[ni, nj, nk, sp_nbr]), Float64(ez_a[ni, nj, nk, sp_nbr]),
                                vax, Val(ND), ch2, alpha,
                            )
                        else
                            _eval_faraday_face_flux!(
                                f4,
                                Float64(bx_a[ni, nj, nk, sp_nbr]), Float64(by_a[ni, nj, nk, sp_nbr]),
                                Float64(bz_a[ni, nj, nk, sp_nbr]), Float64(psi_a[ni, nj, nk, sp_nbr]),
                                Float64(ex_a[ni, nj, nk, sp_nbr]), Float64(ey_a[ni, nj, nk, sp_nbr]), Float64(ez_a[ni, nj, nk, sp_nbr]),
                                Float64(bx_a[ic, jc, kc, sp_own]), Float64(by_a[ic, jc, kc, sp_own]),
                                Float64(bz_a[ic, jc, kc, sp_own]), Float64(psi_a[ic, jc, kc, sp_own]),
                                Float64(ex_a[ic, jc, kc, sp_own]), Float64(ey_a[ic, jc, kc, sp_own]), Float64(ez_a[ic, jc, kc, sp_own]),
                                vax, Val(ND), ch2, alpha,
                            )
                        end
                        for comp in 1:4
                            accum[comp, s, slot] -= wt * f4[comp]
                        end
                    end
                end
            end
        end
        return nothing
    end

    # Fine side: partial restriction into unified coarse slots
    Lf = fine_lev + 1
    local_by_fg = Dict{Int, Vector{F2CRefluxEntry}}()
    send_by_fg = Dict{Int, Vector{F2CRefluxEntry}}()
    for ent in mortar_plan.f2c_local
        push!(get!(local_by_fg, ent.fg, F2CRefluxEntry[]), ent)
    end
    for ent in mortar_plan.f2c_sends
        push!(get!(send_by_fg, ent.fg, F2CRefluxEntry[]), ent)
    end

    function _scatter_field_reg!(ent::F2CRefluxEntry, buf::Array{Float64, 3})
        cf = mortar_plan.coarse_faces[ent.face_idx]
        key = (ent.cg, ent.ax, ent.side)
        accum = get!(reg.entries, key) do
            zeros(Float64, 4, nf, length(cf.unique_c))
        end
        @inbounds for (sub_slot, cslot) in enumerate(ent.coarse_slots), s in 1:nf, comp in 1:4
            accum[comp, s, cslot] += buf[comp, s, sub_slot]
        end
        return nothing
    end

    f_ch_f = zeros(Float64, 4, nf)
    send_bufs = Tuple{Int, Cint, Array{Float64, 3}}[]

    if !isempty(local_by_fg) || !isempty(send_by_fg)
        AMReX.each_fab(fields.Bx[Lf]) do mfi, _, bx_a
            fg = Int(AMReX.index(mfi))
            lents = get(local_by_fg, fg, nothing)
            sents = get(send_by_fg, fg, nothing)
            (lents === nothing && sents === nothing) && return
            by_a = AMReX.array4(fields.By[Lf], mfi)
            bz_a = AMReX.array4(fields.Bz[Lf], mfi)
            psi_a = AMReX.array4(fields.psi[Lf], mfi)
            ex_a = AMReX.array4(fields.Ex[Lf], mfi)
            ey_a = AMReX.array4(fields.Ey[Lf], mfi)
            ez_a = AMReX.array4(fields.Ez[Lf], mfi)

            function _pack_fine_field(ent::F2CRefluxEntry)
                vax = ent.ax == 1 ? Val(1) : (ent.ax == 2 ? Val(2) : Val(3))
                fine_face_a = ent.side == 1 ? 1 : P
                adj_face_a = ent.side == 1 ? P : 1
                di = ent.ax == 1 ? (ent.side == 1 ? -1 : 1) : 0
                dj = ent.ax == 2 ? (ent.side == 1 ? -1 : 1) : 0
                dk = ent.ax == 3 ? (ent.side == 1 ? -1 : 1) : 0
                mbuf = zeros(Float64, 4, nf, length(ent.unique_c_sub))
                @inbounds for (fi, fj, fk, _, ch_id, sub_slot) in ent.child_entries
                    ai, aj, ak = fi + di, fj + dj, fk + dk
                    for s in 1:nf
                        sp_f = _vol_node_from_face(Val(ND), vax, fine_face_a, s, P)
                        sp_a = _vol_node_from_face(Val(ND), vax, adj_face_a, s, P)
                        if ent.side == 1
                            _eval_faraday_face_flux!(
                                f4,
                                Float64(bx_a[ai, aj, ak, sp_a]), Float64(by_a[ai, aj, ak, sp_a]),
                                Float64(bz_a[ai, aj, ak, sp_a]), Float64(psi_a[ai, aj, ak, sp_a]),
                                Float64(ex_a[ai, aj, ak, sp_a]), Float64(ey_a[ai, aj, ak, sp_a]), Float64(ez_a[ai, aj, ak, sp_a]),
                                Float64(bx_a[fi, fj, fk, sp_f]), Float64(by_a[fi, fj, fk, sp_f]),
                                Float64(bz_a[fi, fj, fk, sp_f]), Float64(psi_a[fi, fj, fk, sp_f]),
                                Float64(ex_a[fi, fj, fk, sp_f]), Float64(ey_a[fi, fj, fk, sp_f]), Float64(ez_a[fi, fj, fk, sp_f]),
                                vax, Val(ND), ch2, alpha,
                            )
                        else
                            _eval_faraday_face_flux!(
                                f4,
                                Float64(bx_a[fi, fj, fk, sp_f]), Float64(by_a[fi, fj, fk, sp_f]),
                                Float64(bz_a[fi, fj, fk, sp_f]), Float64(psi_a[fi, fj, fk, sp_f]),
                                Float64(ex_a[fi, fj, fk, sp_f]), Float64(ey_a[fi, fj, fk, sp_f]), Float64(ez_a[fi, fj, fk, sp_f]),
                                Float64(bx_a[ai, aj, ak, sp_a]), Float64(by_a[ai, aj, ak, sp_a]),
                                Float64(bz_a[ai, aj, ak, sp_a]), Float64(psi_a[ai, aj, ak, sp_a]),
                                Float64(ex_a[ai, aj, ak, sp_a]), Float64(ey_a[ai, aj, ak, sp_a]), Float64(ez_a[ai, aj, ak, sp_a]),
                                vax, Val(ND), ch2, alpha,
                            )
                        end
                        for comp in 1:4
                            f_ch_f[comp, s] = f4[comp]
                        end
                    end
                    _field_flux_add_child!(mbuf, sub_slot, ch_id, f_ch_f, basis_f64, Val(ND))
                end
                mbuf .*= wt
                return mbuf
            end

            if lents !== nothing
                for ent in lents
                    _scatter_field_reg!(ent, _pack_fine_field(ent))
                end
            end
            if sents !== nothing
                for ent in sents
                    push!(send_bufs, (ent.cr, ent.tag, _pack_fine_field(ent)))
                end
            end
        end
    end

    if !isempty(send_bufs) || !isempty(mortar_plan.f2c_recvs)
        recv_items = Tuple{F2CRefluxEntry, Array{Float64, 3}}[]
        for ent in mortar_plan.f2c_recvs
            push!(recv_items, (ent, Array{Float64, 3}(undef, 4, nf, length(ent.unique_c_sub))))
        end
        reqs = mortar_plan.reqs
        GC.@preserve send_bufs recv_items reqs begin
            ridx = 0
            for (ent, rbuf) in recv_items
                ridx += 1
                AMReX.parallel_irecv!(rbuf, Cint(ent.fr), ent.tag, reqs, ridx)
            end
            for (cr, tag, sbuf) in send_bufs
                ridx += 1
                AMReX.parallel_isend!(sbuf, cr, tag, reqs, ridx)
            end
            AMReX.parallel_waitall!(reqs, ridx)
        end
        for (ent, rbuf) in recv_items
            _scatter_field_reg!(ent, rbuf)
        end
    end
    return nothing
end

"""
    reflux_coarse_fine_fields!(reg, fields, basis_f64, grid, fine_lev; plan=nothing)

Apply accumulated coarse–fine `(Bx, By, Bz, ψ)` interface flux mismatch `reg` onto
the coarse level `fine_lev - 1`, preserving composite magnetic flux conservation across
subcycled AMR steps.
"""
function reflux_coarse_fine_fields!(
        reg::SubcycleFieldFluxReg,
        fields::DGHybridFields{ND},
        basis_f64::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        fine_lev::Int;
        plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, P}
    isempty(reg.entries) && return nothing
    if grid.is_gpu
        return _gpu_reflux_coarse_fine_fields!(reg, fields, basis_f64, grid, fine_lev; plan = plan)
    end
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, fine_lev) : plan
    coarse_lev = mortar_plan.coarse_lev
    Lc = coarse_lev + 1
    nf = ND == 1 ? 1 : P^(ND - 1)
    inv_dx_c = AMReX.inv_cell_sizes(AMReX.geometry(grid, coarse_lev))

    by_cg = Dict{Int, Vector{CoarseRefluxFace}}()
    for cf in mortar_plan.coarse_faces
        haskey(reg.entries, (cf.cg, cf.ax, cf.side)) || continue
        push!(get!(by_cg, cf.cg, CoarseRefluxFace[]), cf)
    end
    isempty(by_cg) && return nothing

    AMReX.each_fab(fields.Bx[Lc]) do mfi, _, bx_a
        cg = Int(AMReX.index(mfi))
        cflist = get(by_cg, cg, nothing)
        cflist === nothing && return
        by_a = AMReX.array4(fields.By[Lc], mfi)
        bz_a = AMReX.array4(fields.Bz[Lc], mfi)
        psi_a = AMReX.array4(fields.psi[Lc], mfi)

        for cf in cflist
            accum = reg.entries[(cf.cg, cf.ax, cf.side)]
            vax = cf.ax == 1 ? Val(1) : (cf.ax == 2 ? Val(2) : Val(3))
            coarse_face_a = cf.side == 1 ? P : 1
            scale = (cf.side == 1 ? -1.0 : 1.0) * (2.0 * inv_dx_c[cf.ax]) * basis_f64.w_inv[coarse_face_a]
            @inbounds for (slot, (ic, jc, kc)) in enumerate(cf.unique_c), s in 1:nf
                sp_own = _vol_node_from_face(Val(ND), vax, coarse_face_a, s, P)
                if ND >= 2
                    bx_a[ic, jc, kc, sp_own] += scale * accum[1, s, slot]
                    psi_a[ic, jc, kc, sp_own] += scale * accum[4, s, slot]
                end
                by_a[ic, jc, kc, sp_own] += scale * accum[2, s, slot]
                bz_a[ic, jc, kc, sp_own] += scale * accum[3, s, slot]
            end
        end
    end
    return nothing
end

@inline function _compose_post_ohm(f1, f2, f3)
    if f1 === nothing && f2 === nothing && f3 === nothing
        return nothing
    end
    return l -> begin
        f1 !== nothing && f1(l)
        f2 !== nothing && f2(l)
        f3 !== nothing && f3(l)
        nothing
    end
end

@inline function _solve_level_fields!(sim, dt_eval::Float64, lev::Int, n_sub::Int, pre_ohm, post_ohm, stage_flux_fn)
    grid = sim.grid
    if sim.field_solver === :implicit_midpoint
        solve_fields_implicit_midpoint!(
            sim.fields, sim.basis_f64, grid, dt_eval, lev;
            pre_ohm_fn = pre_ohm, post_ohm_fn = post_ohm, stage_flux_fn = stage_flux_fn,
            Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
            electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
            eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
            upwind_alpha = sim.upwind_alpha, upwind_mode = sim.upwind_mode,
            upwind_floor = sim.upwind_floor, upwind_alpha_w = sim.upwind_alpha_w,
            n_floor = sim.n_floor,
        )
    else
        solve_fields_subcycled!(
            sim.fields, sim.basis_f64, grid, dt_eval, lev;
            n_sub = n_sub, pre_ohm_fn = pre_ohm, post_ohm_fn = post_ohm, stage_flux_fn = stage_flux_fn,
            Te = sim.Te, gamma_e = sim.gamma_e, electron_model = Val(sim.electron_model),
            electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
            eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
            upwind_alpha = sim.upwind_alpha, upwind_mode = sim.upwind_mode,
            upwind_floor = sim.upwind_floor, upwind_alpha_w = sim.upwind_alpha_w,
            n_floor = sim.n_floor,
        )
    end
    return nothing
end

function _advance_single_level_hybrid!(
        sim, lev::Int, t_lev::Float64, dt_lev::Float64;
        parent_old_fields = nothing,
        parent_old_vlasov = nothing,
        t_parent::Float64 = 0.0,
        dt_parent::Float64 = 1.0,
        crse_flux_regs = nothing,
        parent_flux_regs = nothing,
        crse_field_reg = nothing,
        parent_field_reg = nothing,
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        pin_phase_fn = nothing,
    )
    grid = sim.grid
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_lev)
    n_half = max(1, cld(n_sub, 2))
    obs = sim.obstacle
    masks = sim.obstacle_masks

    obs_fn = (obs !== nothing && masks !== nothing) ? _ObstaclePostOhm(sim.fields, obs, masks, sim.basis_f64, grid) : nothing
    iono_fn = if sim.ionosphere !== nothing && ndim_spatial(grid) == 3
        if !sim.ionosphere.initialized
            update_ionosphere!(sim.ionosphere, sim.fields, sim.basis_f64, grid, sim.t)
        end
        l -> apply_ionosphere_fields_3d!(sim.fields, sim.ionosphere, sim.basis_f64, grid, l)
    else
        nothing
    end
    post_ohm_eff = _compose_post_ohm(obs_fn, iono_fn, post_ohm_fn)

    stage_flux_fn = (crse_field_reg !== nothing || parent_field_reg !== nothing) ?
        (
            (l, w_f) -> begin
                if crse_field_reg !== nothing
                    _accumulate_subcycle_field_flux!(
                        crse_field_reg, sim.fields, sim.basis_f64, grid, l + 1, w_f;
                        is_fine = false, plan = get_amr_mortar_plan(sim, l + 1),
                        ch = grid.ch, upwind_fields = (sim.upwind_fields && sim.upwind_mode === :isotropic),
                        upwind_alpha = sim.upwind_alpha,
                    )
            end
                if parent_field_reg !== nothing
                    _accumulate_subcycle_field_flux!(
                        parent_field_reg, sim.fields, sim.basis_f64, grid, l, w_f;
                        is_fine = true, plan = get_amr_mortar_plan(sim, l),
                        ch = grid.ch, upwind_fields = (sim.upwind_fields && sim.upwind_mode === :isotropic),
                        upwind_alpha = sim.upwind_alpha,
                    )
            end
            end
        ) : nothing

    # Helper to refresh time-interpolated coarse–fine field ghosts when lev > 0
    function refresh_cf_fields!(t_eval::Float64)
        return if lev > 0 && parent_old_fields !== nothing
            theta = clamp((t_eval - t_parent) / dt_parent, 0.0, 1.0)
            _fill_mortar_fields_time_interp!(sim, lev, parent_old_fields, theta)
        end
    end

    # 1. First Faraday half-step on level `lev`
    refresh_cf_fields!(t_lev)
    _solve_level_fields!(sim, 0.5 * dt_lev, lev, n_half, pre_ohm_fn, post_ohm_eff, stage_flux_fn)
    if sim.electron_model === :pe
        advance_electron_pressure_pe!(sim.fields, sim.basis_f64, grid, 0.5 * dt_lev, lev; gamma_e = sim.gamma_e, eta = sim.eta, n_floor = sim.n_floor)
    elseif sim.electron_model === :cgl
        advance_electron_pressure_cgl!(sim.fields, sim.basis_f64, grid, 0.5 * dt_lev, lev; n_floor = sim.n_floor, isotropization_rate = sim.cgl_isotropization_rate, isotropization_mode = sim.cgl_isotropization_mode)
    end
    refresh_cf_fields!(t_lev + 0.5 * dt_lev)

    # Save f0 = f^n on level `lev`
    for s in 1:n_sp
        ps = ms === nothing ? sim.phase[L] : ms.phases[s][L]
        _copy_patch_f_to_f0!(ps)
    end

    plan_crse = crse_flux_regs !== nothing ? get_amr_mortar_plan(sim, lev + 1) : nothing
    plan_parent = (lev > 0 && (parent_flux_regs !== nothing || parent_old_vlasov !== nothing)) ? get_amr_mortar_plan(sim, lev) : nothing

    # 2. 3-stage SSP-RK3 Vlasov step on level `lev`
    # Exact Shu-Osher conservation weights: (1/6, 1/6, 2/3) * dt_lev
    stages = (
        (0.0, 1.0, dt_lev, t_lev, dt_lev / 6.0),
        (0.75, 0.25, 0.25 * dt_lev, t_lev + dt_lev, dt_lev / 6.0),
        (1.0 / 3.0, 2.0 / 3.0, (2.0 / 3.0) * dt_lev, t_lev + 0.5 * dt_lev, (2.0 / 3.0) * dt_lev),
    )
    for (cb, cs, cdt, t_stage, w_cons) in stages
        pin_phase_fn !== nothing && pin_phase_fn(t_stage)
        for s in 1:n_sp
            pl = ms === nothing ? sim.phase : ms.phases[s]
            ps = pl[L]
            exchange_vlasov_ghosts!(ps, geom, grid; bc_type = sim.bc_type)
            if sim.bcs !== nothing
                apply_domain_boundaries_vlasov!(ps, geom, sim.basis_v, grid, sim.bcs)
            end
            if lev > 0 && parent_old_vlasov !== nothing
                theta = clamp((t_stage - t_parent) / dt_parent, 0.0, 1.0)
                _fill_mortar_vlasov_time_interp!(ps, pl[lev], parent_old_vlasov[s], theta, sim.basis_x, grid; plan = plan_parent)
            end

            # Accumulate coarse-side or fine-side stage fluxes for subcycle conservation
            if crse_flux_regs !== nothing
                _accumulate_subcycle_vlasov_flux!(
                    crse_flux_regs[s], ps, pl[L + 1], sim.basis_x, sim.basis_v, grid, w_cons;
                    is_fine = false, src_field = :f, plan = plan_crse,
                )
            end
            if parent_flux_regs !== nothing
                _accumulate_subcycle_vlasov_flux!(
                    parent_flux_regs[s], pl[lev], ps, sim.basis_x, sim.basis_v, grid, w_cons;
                    is_fine = true, src_field = :f, plan = plan_parent,
                )
            end

            qm_s = ms === nothing ? nothing : ms.species[s].qm
            ct_imf = _obstacle_mask_for_level(sim, lev)
            vlasov_stage_update!(
                ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                cb, cs, cdt; dest_field = :rhs, src_field = :f, base_field = :f0,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
            _swap_patch_f_rhs!(ps)
            if sim.use_limiter
                _apply_limiter!(ps, sim.basis_x, sim.basis_v, grid, Val(sim.limiter_mode))
            end
        end

        if ms !== nothing
            compute_multispecies_moments!(sim.fields, ms, sim.basis_v, grid, lev; n_floor = sim.n_floor)
        else
            compute_moments!(sim.fields, sim.phase[L], sim.basis_v, grid; n_floor = sim.n_floor)
        end
        refresh_cf_fields!(t_stage)
        pre_ohm_fn !== nothing && pre_ohm_fn(lev)
        compute_ohm_electric_field!(
            sim.fields, sim.basis_f64, grid, lev;
            Te = sim.Te, gamma_e = sim.gamma_e, electron_model = Val(sim.electron_model),
            electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
            eta = sim.eta, n_floor = sim.n_floor,
        )
        post_ohm_eff !== nothing && post_ohm_eff(lev)
    end

    # 3. Second Faraday half-step on level `lev`
    refresh_cf_fields!(t_lev + 0.5 * dt_lev)
    _solve_level_fields!(sim, 0.5 * dt_lev, lev, n_half, pre_ohm_fn, post_ohm_eff, stage_flux_fn)
    if sim.electron_model === :pe
        advance_electron_pressure_pe!(sim.fields, sim.basis_f64, grid, 0.5 * dt_lev, lev; gamma_e = sim.gamma_e, eta = sim.eta, n_floor = sim.n_floor)
    elseif sim.electron_model === :cgl
        advance_electron_pressure_cgl!(sim.fields, sim.basis_f64, grid, 0.5 * dt_lev, lev; n_floor = sim.n_floor, isotropization_rate = sim.cgl_isotropization_rate, isotropization_mode = sim.cgl_isotropization_mode)
    end
    if sim.bcs !== nothing
        apply_domain_boundaries_fields!(sim.fields, grid, sim.bcs, lev)
    end
    return nothing
end

function _advance_amr_level_recursive!(
        sim, lev::Int, t::Float64, dt_lev::Float64;
        parent_old_fields = nothing,
        parent_old_vlasov = nothing,
        t_parent::Float64 = 0.0,
        dt_parent::Float64 = 1.0,
        parent_flux_regs = nothing,
        parent_field_reg = nothing,
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        pin_phase_fn = nothing,
    )
    grid = sim.grid
    lmax = finest_level(grid)
    FT = eltype(sim.basis_x.ξ)
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    has_finer = lev < lmax

    if !has_finer
        _advance_single_level_hybrid!(
            sim, lev, t, dt_lev;
            parent_old_fields = parent_old_fields,
            parent_old_vlasov = parent_old_vlasov,
            t_parent = t_parent,
            dt_parent = dt_parent,
            crse_flux_regs = nothing,
            parent_flux_regs = parent_flux_regs,
            crse_field_reg = nothing,
            parent_field_reg = parent_field_reg,
            pre_ohm_fn = pre_ohm_fn,
            post_ohm_fn = post_ohm_fn,
            pin_phase_fn = pin_phase_fn,
        )
        return nothing
    end

    old_fields = _snapshot_field_level(sim, lev)
    old_vlasov = [
        _snapshot_vlasov_level(ms === nothing ? sim.phase[lev + 1] : ms.phases[s][lev + 1])
            for s in 1:n_sp
    ]
    crse_flux_regs = [SubcycleVlasovFluxReg{FT}() for _ in 1:n_sp]
    crse_field_reg = SubcycleFieldFluxReg()

    # Advance current level `lev` by `dt_lev`
    _advance_single_level_hybrid!(
        sim, lev, t, dt_lev;
        parent_old_fields = parent_old_fields,
        parent_old_vlasov = parent_old_vlasov,
        t_parent = t_parent,
        dt_parent = dt_parent,
        crse_flux_regs = crse_flux_regs,
        parent_flux_regs = parent_flux_regs,
        crse_field_reg = crse_field_reg,
        parent_field_reg = parent_field_reg,
        pre_ohm_fn = pre_ohm_fn,
        post_ohm_fn = post_ohm_fn,
        pin_phase_fn = pin_phase_fn,
    )

    r_sub = AMReX.ref_ratio_tuple(grid.amr, lev)[1]
    dt_fine = dt_lev / r_sub
    for k in 0:(r_sub - 1)
        _advance_amr_level_recursive!(
            sim, lev + 1, t + k * dt_fine, dt_fine;
            parent_old_fields = old_fields,
            parent_old_vlasov = old_vlasov,
            t_parent = t,
            dt_parent = dt_lev,
            parent_flux_regs = crse_flux_regs,
            parent_field_reg = crse_field_reg,
            pre_ohm_fn = pre_ohm_fn,
            post_ohm_fn = post_ohm_fn,
            pin_phase_fn = pin_phase_fn,
        )
    end

    # Synchronize level `lev + 1` -> `lev`: conservative reflux + L² restriction
    phase_lists = ms !== nothing ? ms.phases : (sim.phase,)
    for s in 1:n_sp
        _apply_subcycle_vlasov_reflux!(crse_flux_regs[s], phase_lists[s][lev + 1], sim.basis_x, grid)
        average_down_dg_vlasov!(phase_lists[s][lev + 1], phase_lists[s][lev + 2], sim.basis_x, grid)
    end
    reflux_coarse_fine_fields!(
        crse_field_reg, sim.fields, sim.basis_f64, grid, lev + 1;
        plan = get_amr_mortar_plan(sim, lev + 1),
    )
    for fv in _all_synced_field_vecs(sim.fields)
        average_down_dg_fields!(fv[lev + 1], fv[lev + 2], sim.basis_f64, grid, lev)
    end
    if ms !== nothing
        compute_multispecies_moments!(sim.fields, ms, sim.basis_v, grid, lev; n_floor = sim.n_floor)
    else
        compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, grid; n_floor = sim.n_floor)
    end
    obs_fn = (sim.obstacle !== nothing && sim.obstacle_masks !== nothing) ?
        _ObstaclePostOhm(sim.fields, sim.obstacle, sim.obstacle_masks, sim.basis_f64, grid) : nothing
    iono_fn = (sim.ionosphere !== nothing && ndim_spatial(grid) == 3) ?
        (l -> apply_ionosphere_fields_3d!(sim.fields, sim.ionosphere, sim.basis_f64, grid, l)) : nothing
    post_ohm_eff = _compose_post_ohm(obs_fn, iono_fn, post_ohm_fn)

    pre_ohm_fn !== nothing && pre_ohm_fn(lev)
    compute_ohm_electric_field!(
        sim.fields, sim.basis_f64, grid, lev;
        Te = sim.Te, gamma_e = sim.gamma_e, electron_model = Val(sim.electron_model),
        electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
        eta = sim.eta, n_floor = sim.n_floor,
    )
    post_ohm_eff !== nothing && post_ohm_eff(lev)
    for fv in _all_synced_field_vecs(sim.fields)
        fill_coarse_fine_mortar_fields!(fv[lev + 2], fv[lev + 1], sim.basis_f64, grid, lev + 1)
    end
    return nothing
end

"""
    subcycle_amr_step!(sim, dt_coarse; pre_ohm_fn=nothing, post_ohm_fn=nothing, pin_phase_fn=nothing)

Advance `sim` by coarse time step `dt_coarse` using recursive Berger–Colella
temporal subcycling across all AMR levels (`r` fine steps of `dt_lev / r` per
coarse step), with linear time interpolation of coarse–fine mortars, exact
conservative stage-weighted DG Vlasov & Faraday–GLM field refluxing at level
synchronization, and full forwarding of Ohm/phase coupling hooks.
"""
function subcycle_amr_step!(
        sim, dt_coarse::Real;
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        pin_phase_fn = nothing,
    )
    dt0 = Float64(dt_coarse)
    if n_levels(sim.grid) <= 1
        return ssp_rk3_hybrid_step!(
            sim, dt0;
            pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn, pin_phase_fn = pin_phase_fn,
        )
    end
    _advance_amr_level_recursive!(
        sim, 0, sim.t, dt0;
        pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn, pin_phase_fn = pin_phase_fn,
    )
    _apply_physics_hooks_after_vlasov!(sim, dt0)
    if sim.collisions !== nothing || sim.ion_source !== nothing || sim.obstacle !== nothing || sim.ionosphere !== nothing
        ms = sim.multispecies
        for lev in 0:finest_level(sim.grid)
            if ms !== nothing
                compute_multispecies_moments!(sim.fields, ms, sim.basis_v, sim.grid, lev; n_floor = sim.n_floor)
            else
                compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, sim.grid; n_floor = sim.n_floor)
            end
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end

# ==============================================================================
# Physics-Driven Refinement Taggers & Dynamic Regrid Callback
# ==============================================================================

"""
    tag_by_current!(sim, lev, tags; threshold, relative=false)

Tag level-`lev` cells for AMR refinement where the maximum nodal current density
magnitude `|J| = |∇ × B|` meets or exceeds `threshold` (or `threshold * max_global(|J|)`
when `relative = true`, MPI-safe).
"""
function tag_by_current!(
        sim, lev::Int, tags::Union{AMReX.JlTagBoxArray, AMReX.TagBoxArrayHandle};
        threshold::Real, relative::Bool = false,
    )
    sim.grid.is_gpu && return _gpu_tag_by_current!(sim, lev, tags; threshold = threshold, relative = relative)
    grid = sim.grid
    L = lev + 1
    nn = sim.fields.n_nodes
    compute_current_density!(sim.fields, sim.basis_f64, grid, lev)
    Jx, Jy, Jz = sim.fields.Jx[L], sim.fields.Jy[L], sim.fields.Jz[L]

    thresh = Float64(threshold)
    if relative
        loc_max = 0.0
        AMReX.each_fab(Jx) do mfi, vbx, jx
            jy = AMReX.array4(Jy, mfi); jz = AMReX.array4(Jz, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx, c in 1:nn
                jmag = sqrt(jx[i, j, k, c]^2 + jy[i, j, k, c]^2 + jz[i, j, k, c]^2)
                loc_max = max(loc_max, jmag)
            end
        end
        glob_max = Float64(AMReX.parallel_reduce_max_real(loc_max))
        thresh *= glob_max
    end

    AMReX.each_fab(tags) do mfi, vbx, tarr
        jx = AMReX.array4(Jx, mfi); jy = AMReX.array4(Jy, mfi); jz = AMReX.array4(Jz, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            jmax = 0.0
            for c in 1:nn
                jmag = sqrt(jx[i, j, k, c]^2 + jy[i, j, k, c]^2 + jz[i, j, k, c]^2)
                jmax = max(jmax, jmag)
            end
            if jmax >= thresh && thresh > 0.0
                tarr[i, j, k, 1] = Int8(AMReX.TagSet)
            end
        end
    end
    return nothing
end

"""
    tag_by_density_gradient!(sim, lev, tags; threshold, relative=false)

Tag level-`lev` cells for AMR refinement where the normalized density gradient
`|∇n| / max(n, n_floor)` meets or exceeds `threshold` (or `threshold * max_global`
when `relative = true`, MPI-safe).
"""
function tag_by_density_gradient!(
        sim, lev::Int, tags::Union{AMReX.JlTagBoxArray, AMReX.TagBoxArrayHandle};
        threshold::Real, relative::Bool = false,
    )
    sim.grid.is_gpu && return _gpu_tag_by_density_gradient!(sim, lev, tags; threshold = threshold, relative = relative)
    grid = sim.grid
    ND = ndim_spatial(grid)
    L = lev + 1
    nn = sim.fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    n_mf = sim.fields.n[L]
    d1, d2, d3 = sim.fields.d1[L], sim.fields.d2[L], sim.fields.d3[L]
    nf = sim.n_floor

    _cpu_fill_field_ghosts!(n_mf, geom, grid.P, Val(ND); is_periodic = per)
    _cpu_spatial_derivative_mf!(d1, n_mf, sim.basis_f64, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
    if ND >= 2
        _cpu_spatial_derivative_mf!(d2, n_mf, sim.basis_f64, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
    else
        AMReX.set_val!(d2, 0.0)
    end
    if ND >= 3
        _cpu_spatial_derivative_mf!(d3, n_mf, sim.basis_f64, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
    else
        AMReX.set_val!(d3, 0.0)
    end

    thresh = Float64(threshold)
    if relative
        loc_max = 0.0
        AMReX.each_fab(n_mf) do mfi, vbx, na
            gx = AMReX.array4(d1, mfi); gy = AMReX.array4(d2, mfi); gz = AMReX.array4(d3, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx, c in 1:nn
                gn = sqrt(gx[i, j, k, c]^2 + gy[i, j, k, c]^2 + gz[i, j, k, c]^2) / max(na[i, j, k, c], nf)
                loc_max = max(loc_max, gn)
            end
        end
        glob_max = Float64(AMReX.parallel_reduce_max_real(loc_max))
        thresh *= glob_max
    end

    AMReX.each_fab(tags) do mfi, vbx, tarr
        na = AMReX.array4(n_mf, mfi)
        gx = AMReX.array4(d1, mfi); gy = AMReX.array4(d2, mfi); gz = AMReX.array4(d3, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            gmax = 0.0
            for c in 1:nn
                gn = sqrt(gx[i, j, k, c]^2 + gy[i, j, k, c]^2 + gz[i, j, k, c]^2) / max(na[i, j, k, c], nf)
                gmax = max(gmax, gn)
            end
            if gmax >= thresh && thresh > 0.0
                tarr[i, j, k, 1] = Int8(AMReX.TagSet)
            end
        end
    end
    return nothing
end

"""
    tag_by_modal_sensor!(sim, lev, tags; field=:n, threshold=1e-2)

Persson–Peraire DG spectral modal-decay sensor: computes the fraction of element
`L²` energy residing in the highest polynomial mode `(P - 1)` of `field`
(e.g. `:n`, `:By`, `:Bz`, `:Bx`, `:Pe`) and tags cells where `η_e >= threshold`.
"""
function tag_by_modal_sensor!(
        sim, lev::Int, tags::Union{AMReX.JlTagBoxArray, AMReX.TagBoxArrayHandle};
        field::Symbol = :n, threshold::Real = 1.0e-2,
    )
    sim.grid.is_gpu && return _gpu_tag_by_modal_sensor!(sim, lev, tags; field = field, threshold = threshold)
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    L = lev + 1
    mf = getfield(sim.fields, field)[L]
    basis = sim.basis_f64
    w = basis.w
    phi_hi = basis.modal_hi
    inv_norm_hi = 1.0 / max(sum(w[a] * phi_hi[a]^2 for a in 1:P), 1.0e-30)
    thresh = Float64(threshold)

    AMReX.each_fab(tags) do mfi, vbx, tarr
        arr = AMReX.array4(mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            e_tot = 0.0
            e_hi = 0.0
            if ND == 1
                c_hi = 0.0
                for ax in 1:P
                    u = arr[i, j, k, ax]
                    e_tot += w[ax] * u^2
                    c_hi += w[ax] * u * phi_hi[ax]
                end
                e_hi = (c_hi^2) * inv_norm_hi
            elseif ND == 2
                # Highest-mode energy along x (integrated over y) + along y (integrated over x)
                for ay in 1:P
                    cx = 0.0
                    for ax in 1:P
                        u = arr[i, j, k, node_index_2d(ax, ay, P)]
                        e_tot += w[ax] * w[ay] * u^2
                        cx += w[ax] * u * phi_hi[ax]
                    end
                    e_hi += w[ay] * (cx^2) * inv_norm_hi
                end
                for ax in 1:P
                    cy = 0.0
                    for ay in 1:P
                        u = arr[i, j, k, node_index_2d(ax, ay, P)]
                        cy += w[ay] * u * phi_hi[ay]
                    end
                    e_hi += w[ax] * (cy^2) * inv_norm_hi
                end
                e_hi *= 0.5
            else
                for az in 1:P, ay in 1:P
                    cx = 0.0
                    for ax in 1:P
                        u = arr[i, j, k, node_index_3d(ax, ay, az, P)]
                        e_tot += w[ax] * w[ay] * w[az] * u^2
                        cx += w[ax] * u * phi_hi[ax]
                    end
                    e_hi += w[ay] * w[az] * (cx^2) * inv_norm_hi
                end
                for az in 1:P, ax in 1:P
                    cy = 0.0
                    for ay in 1:P
                        u = arr[i, j, k, node_index_3d(ax, ay, az, P)]
                        cy += w[ay] * u * phi_hi[ay]
                    end
                    e_hi += w[ax] * w[az] * (cy^2) * inv_norm_hi
                end
                for ay in 1:P, ax in 1:P
                    cz = 0.0
                    for az in 1:P
                        u = arr[i, j, k, node_index_3d(ax, ay, az, P)]
                        cz += w[az] * u * phi_hi[az]
                    end
                    e_hi += w[ax] * w[ay] * (cz^2) * inv_norm_hi
                end
                e_hi /= 3.0
            end
            eta = e_hi / (e_tot + 1.0e-30)
            if eta >= thresh
                tarr[i, j, k, 1] = Int8(AMReX.TagSet)
            end
        end
    end
    return nothing
end
