# ==============================================================================
# Exact High-Order GLL Spatial AMR (Prolongation, L² Restriction & Mortars)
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
    # Intermediate contraction along x for left (cx=0) and right (cx=1)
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
    # Restrict along x first for bottom (cy=0) and top (cy=1)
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

# ------------------------------------------------------------------------------
# Multi-Level Field Synchronization (Fine -> Coarse Conservative L² Restriction)
# ------------------------------------------------------------------------------

"""
    average_down_dg_fields!(mf_coarse, mf_fine, basis, grid, lev_coarse)

Conservatively restrict every coarse element covered by `lev_coarse + 1` fine
elements using exact GLL `L²` restriction (`R_left`, `R_right`).
"""
function average_down_dg_fields!(
        mf_coarse::AMReX.JlMultiFab,
        mf_fine::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev_coarse::Int,
    ) where {ND, P}
    nn = P^ND
    # Gather fine elements into a temporary coarsened MultiFab on fine's coarsened BoxArray,
    # then parallel_copy_from! into mf_coarse (MPI-safe).
    # For single-rank or general MPI: build a dict of fine valid data on local rank when
    # fine & coarse share cells, or use AMReX's coarsened box mapping.
    fine_map = Dict{NTuple{3, Int}, Vector{Float64}}()
    AMReX.each_fab(mf_fine) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            v = Vector{Float64}(undef, nn)
            for c in 1:nn
                v[c] = arr[i, j, k, c]
            end
            fine_map[(i, j, k)] = v
        end
    end

    uc = Vector{Float64}(undef, nn)
    AMReX.each_fab(mf_coarse) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            if ND == 1
                ul = get(fine_map, (2i, j, k), nothing)
                ur = get(fine_map, (2i + 1, j, k), nothing)
                if ul !== nothing && ur !== nothing
                    restrict_dg_1d!(uc, ul, ur, basis)
                    for c in 1:nn
                        arr[i, j, k, c] = uc[c]
                    end
                end
            elseif ND == 2
                u00 = get(fine_map, (2i, 2j, k), nothing)
                u10 = get(fine_map, (2i + 1, 2j, k), nothing)
                u01 = get(fine_map, (2i, 2j + 1, k), nothing)
                u11 = get(fine_map, (2i + 1, 2j + 1, k), nothing)
                if u00 !== nothing && u10 !== nothing && u01 !== nothing && u11 !== nothing
                    restrict_dg_2d!(uc, u00, u10, u01, u11, basis)
                    for c in 1:nn
                        arr[i, j, k, c] = uc[c]
                    end
                end
            end
        end
    end
    return nothing
end

"""
    fill_coarse_fine_mortar_fields!(mf_fine, mf_coarse, basis, grid, lev_fine)

Fill coarse-fine ghost elements of `mf_fine` (at level `lev_fine = lev_coarse + 1`)
by exact GLL prolongation of the adjacent coarse element in `mf_coarse`.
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

    # Track which fine cells are valid on lev_fine
    valid_fine = Set{NTuple{3, Int}}()
    AMReX.each_fab(mf_fine) do _, vbx, _
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            push!(valid_fine, (i, j, k))
        end
    end

    # Collect coarse cells (including 1 ghost layer)
    coarse_map = Dict{NTuple{3, Int}, Vector{Float64}}()
    AMReX.each_fab(mf_coarse) do _, vbx, arr
        frx, fry, frz = axes(arr)[1:3]
        @inbounds for k in frz, j in fry, i in frx
            v = Vector{Float64}(undef, nn)
            for c in 1:nn
                v[c] = arr[i, j, k, c]
            end
            coarse_map[(i, j, k)] = v
        end
    end

    dom_f = AMReX.domain(geom_f)
    drx, dry, drz = AMReX.bounds(dom_f)
    nx_f = length(drx); ny_f = length(dry)

    ul = Vector{Float64}(undef, nn)
    ur = Vector{Float64}(undef, nn)
    u00 = Vector{Float64}(undef, nn); u10 = Vector{Float64}(undef, nn)
    u01 = Vector{Float64}(undef, nn); u11 = Vector{Float64}(undef, nn)

    AMReX.each_fab(mf_fine) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        frx, fry, frz = axes(arr)[1:3]
        @inbounds for k in frz, j in fry, i in frx
            (i in rx && j in ry && k in rz) && continue
            # Periodic wrap check for fine valid membership
            iw = grid.is_periodic[1] ? mod(i - first(drx), nx_f) + first(drx) : i
            jw = (ND >= 2 && grid.is_periodic[2]) ? mod(j - first(dry), ny_f) + first(dry) : j
            (iw, jw, k) in valid_fine && continue

            ic = fld(i, 2)
            jc = ND >= 2 ? fld(j, 2) : j
            uc = get(coarse_map, (ic, jc, k), nothing)
            uc === nothing && continue

            if ND == 1
                prolongate_dg_1d!(ul, ur, uc, basis)
                src = iseven(i) ? ul : ur
                for c in 1:nn
                    arr[i, j, k, c] = src[c]
                end
            elseif ND == 2
                prolongate_dg_2d!(u00, u10, u01, u11, uc, basis)
                cx = mod(i, 2); cy = mod(j, 2)
                src = cx == 0 ? (cy == 0 ? u00 : u01) : (cy == 0 ? u10 : u11)
                for c in 1:nn
                    arr[i, j, k, c] = src[c]
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Multi-Level Vlasov Distribution Prolongation, Restriction & Mortar Traces
# ------------------------------------------------------------------------------

"""
    average_down_dg_vlasov!(ps_coarse, ps_fine, basis_x, grid)

Conservatively restrict fine-level Vlasov distribution `f` onto covered coarse
elements using exact GLL `L²` restriction in spatial nodes for every velocity node.
"""
function average_down_dg_vlasov!(
        ps_coarse::PhaseSpaceLevel{ND, FT},
        ps_fine::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND},
    ) where {ND, FT, P}
    Pv = grid.Pv
    nn = P^ND

    # Build lookup of fine blocks: (i, j, k, ivx, ivy, ivz) => (patch, b)
    fine_lookup = Dict{NTuple{6, Int32}, Tuple{PhasePatch{ND, FT}, Int}}()
    for pf in values(ps_fine.patches)
        c = pf.block_coords
        @inbounds for b in 1:pf.n_active
            fine_lookup[(c[1, b], c[2, b], c[3, b], c[4, b], c[5, b], c[6, b])] = (pf, b)
        end
    end

    uc = Vector{FT}(undef, nn)
    ul = Vector{FT}(undef, nn); ur = Vector{FT}(undef, nn)
    u00 = Vector{FT}(undef, nn); u10 = Vector{FT}(undef, nn)
    u01 = Vector{FT}(undef, nn); u11 = Vector{FT}(undef, nn)

    for pc in values(ps_coarse.patches)
        c = pc.block_coords
        fc = pc.f
        @inbounds for b in 1:pc.n_active
            ci, cj, ck = c[1, b], c[2, b], c[3, b]
            ivx, ivy, ivz = c[4, b], c[5, b], c[6, b]
            if ND == 1
                eL = get(fine_lookup, (Int32(2ci), cj, ck, ivx, ivy, ivz), nothing)
                eR = get(fine_lookup, (Int32(2ci + 1), cj, ck, ivx, ivy, ivz), nothing)
                (eL === nothing || eR === nothing) && continue
                pL, bL = eL; pR, bR = eR
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    for sp in 1:nn
                        ul[sp] = pL.f[β, γ, δ, sp, bL]
                        ur[sp] = pR.f[β, γ, δ, sp, bR]
                    end
                    restrict_dg_1d!(uc, ul, ur, basis_x)
                    for sp in 1:nn
                        fc[β, γ, δ, sp, b] = uc[sp]
                    end
                end
            elseif ND == 2
                e00 = get(fine_lookup, (Int32(2ci),     Int32(2cj),     ck, ivx, ivy, ivz), nothing)
                e10 = get(fine_lookup, (Int32(2ci + 1), Int32(2cj),     ck, ivx, ivy, ivz), nothing)
                e01 = get(fine_lookup, (Int32(2ci),     Int32(2cj + 1), ck, ivx, ivy, ivz), nothing)
                e11 = get(fine_lookup, (Int32(2ci + 1), Int32(2cj + 1), ck, ivx, ivy, ivz), nothing)
                (e00 === nothing || e10 === nothing || e01 === nothing || e11 === nothing) && continue
                p00, b00 = e00; p10, b10 = e10; p01, b01 = e01; p11, b11 = e11
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    for sp in 1:nn
                        u00[sp] = p00.f[β, γ, δ, sp, b00]
                        u10[sp] = p10.f[β, γ, δ, sp, b10]
                        u01[sp] = p01.f[β, γ, δ, sp, b01]
                        u11[sp] = p11.f[β, γ, δ, sp, b11]
                    end
                    restrict_dg_2d!(uc, u00, u10, u01, u11, basis_x)
                    for sp in 1:nn
                        fc[β, γ, δ, sp, b] = uc[sp]
                    end
                end
            end
        end
    end
    return nothing
end

"""
    fill_coarse_fine_mortar_vlasov!(ps_fine, ps_coarse, basis_x, grid)

Populate coarse-fine boundary face traces in `ps_fine`'s `f_bc` buffers by exact
GLL mortar projection from `ps_coarse` (exact point trace in 1D3V; exact 1D
Lagrange prolongation `P_left`/`P_right` along the transverse face in 2D3V).
"""
function fill_coarse_fine_mortar_vlasov!(
        ps_fine::PhaseSpaceLevel{ND, FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND},
    ) where {ND, FT, P}
    Pv = grid.Pv
    geom_f = AMReX.geometry(grid, ps_fine.lev)
    geom_c = AMReX.geometry(grid, ps_coarse.lev)
    dom_f = AMReX.domain(geom_f)
    dom_c = AMReX.domain(geom_c)
    drx_f, dry_f, _ = AMReX.bounds(dom_f)
    drx_c, dry_c, _ = AMReX.bounds(dom_c)
    nx_f = length(drx_f); ny_f = length(dry_f)
    nx_c = length(drx_c); ny_c = length(dry_c)

    valid_fine = Set{NTuple{3, Int}}()
    for pf in values(ps_fine.patches)
        for k in pf.rz, j in pf.ry, i in pf.rx
            push!(valid_fine, (i, j, k))
        end
    end

    coarse_lookup = Dict{NTuple{6, Int32}, Tuple{PhasePatch{ND, FT}, Int}}()
    for pc in values(ps_coarse.patches)
        c = pc.block_coords
        @inbounds for b in 1:pc.n_active
            coarse_lookup[(c[1, b], c[2, b], c[3, b], c[4, b], c[5, b], c[6, b])] = (pc, b)
        end
    end

    wrap_c(idx, lo, n, per) = per ? (mod(idx - lo, n) + lo) : idx
    wrap_f(idx, lo, n, per) = per ? (mod(idx - lo, n) + lo) : idx

    PL = basis_x.P_left
    PR = basis_x.P_right

    for pf in values(ps_fine.patches)
        rx, ry, rz = pf.rx, pf.ry, pf.rz
        Nv = pf.Nv
        bc_xm, bc_xp = pf.f_bc[1], pf.f_bc[2]

        # ±x coarse-fine faces
        ilo, ihi = first(rx), last(rx)
        for (is_lo, i_adj, face_c_node, bc_buf) in (
                (true,  ilo - 1, P, bc_xm),
                (false, ihi + 1, 1, bc_xp),
            )
            iw = wrap_f(i_adj, first(drx_f), nx_f, grid.is_periodic[1])
            for k in rz, j in ry
                (iw, j, k) in valid_fine && continue
                ic = wrap_c(fld(i_adj, 2), first(drx_c), nx_c, grid.is_periodic[1])
                jc = ND >= 2 ? wrap_c(fld(j, 2), first(dry_c), ny_c, grid.is_periodic[2]) : j
                fc_x = _face_cell_index_x(j, k, ry, rz)
                for ivz in 1:Nv[3], ivy in 1:Nv[2], ivx in 1:Nv[1]
                    entry = get(coarse_lookup, (Int32(ic), Int32(jc), Int32(k), Int32(ivx), Int32(ivy), Int32(ivz)), nothing)
                    entry === nothing && continue
                    pc, bc = entry
                    iv = _v_linear(ivx, ivy, ivz, Nv)
                    if ND == 1
                        @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            bc_buf[β, γ, δ, 1, fc_x, iv] = pc.f[β, γ, δ, face_c_node, bc]
                        end
                    elseif ND == 2
                        Pmat = iseven(j) ? PL : PR
                        @inbounds for ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            s = zero(FT)
                            for m in 1:P
                                s += FT(Pmat[ay, m]) * pc.f[β, γ, δ, node_index_2d(face_c_node, m, P), bc]
                            end
                            bc_buf[β, γ, δ, ay, fc_x, iv] = s
                        end
                    end
                end
            end
        end

        if ND >= 2
            bc_ym, bc_yp = pf.f_bc[3], pf.f_bc[4]
            jlo, jhi = first(ry), last(ry)
            for (is_lo, j_adj, face_c_node, bc_buf) in (
                    (true,  jlo - 1, P, bc_ym),
                    (false, jhi + 1, 1, bc_yp),
                )
                jw = wrap_f(j_adj, first(dry_f), ny_f, grid.is_periodic[2])
                for k in rz, i in rx
                    (i, jw, k) in valid_fine && continue
                    ic = wrap_c(fld(i, 2), first(drx_c), nx_c, grid.is_periodic[1])
                    jc = wrap_c(fld(j_adj, 2), first(dry_c), ny_c, grid.is_periodic[2])
                    fc_y = _face_cell_index_y(i, k, rx, rz)
                    Pmat = iseven(i) ? PL : PR
                    for ivz in 1:Nv[3], ivy in 1:Nv[2], ivx in 1:Nv[1]
                        entry = get(coarse_lookup, (Int32(ic), Int32(jc), Int32(k), Int32(ivx), Int32(ivy), Int32(ivz)), nothing)
                        entry === nothing && continue
                        pc, bc = entry
                        iv = _v_linear(ivx, ivy, ivz, Nv)
                        @inbounds for ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            s = zero(FT)
                            for m in 1:P
                                s += FT(Pmat[ax, m]) * pc.f[β, γ, δ, node_index_2d(m, face_c_node, P), bc]
                            end
                            bc_buf[β, γ, δ, ax, fc_y, iv] = s
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    prolongate_level_from_coarse!(ps_fine, ps_coarse, fields, basis_x_f, basis_x_ft, grid, lev_fine)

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
    nn = P^ND
    Pv = grid.Pv
    Lc = lev_fine
    Lf = lev_fine + 1

    # 1. Prolongate all field MultiFabs
    for field_vec in (fields.Bx, fields.By, fields.Bz, fields.psi, fields.Ex, fields.Ey, fields.Ez, fields.n, fields.ux, fields.uy, fields.uz, fields.Pe)
        mc = field_vec[Lc]
        mf = field_vec[Lf]
        cmap = Dict{NTuple{3, Int}, Vector{Float64}}()
        AMReX.each_fab(mc) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                v = Vector{Float64}(undef, nn)
                for c in 1:nn; v[c] = arr[i, j, k, c]; end
                cmap[(i, j, k)] = v
            end
        end
        ul = Vector{Float64}(undef, nn); ur = Vector{Float64}(undef, nn)
        u00 = Vector{Float64}(undef, nn); u10 = Vector{Float64}(undef, nn)
        u01 = Vector{Float64}(undef, nn); u11 = Vector{Float64}(undef, nn)
        AMReX.each_fab(mf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                ic = fld(i, 2)
                jc = ND >= 2 ? fld(j, 2) : j
                uc = get(cmap, (ic, jc, k), nothing)
                uc === nothing && continue
                if ND == 1
                    prolongate_dg_1d!(ul, ur, uc, basis_f64)
                    src = iseven(i) ? ul : ur
                    for c in 1:nn; arr[i, j, k, c] = src[c]; end
                elseif ND == 2
                    prolongate_dg_2d!(u00, u10, u01, u11, uc, basis_f64)
                    cx = mod(i, 2); cy = mod(j, 2)
                    src = cx == 0 ? (cy == 0 ? u00 : u01) : (cy == 0 ? u10 : u11)
                    for c in 1:nn; arr[i, j, k, c] = src[c]; end
                end
            end
        end
    end

    # 2. Prolongate Vlasov distribution f
    coarse_lookup = Dict{NTuple{6, Int32}, Tuple{PhasePatch{ND, FT}, Int}}()
    for pc in values(ps_coarse.patches)
        c = pc.block_coords
        @inbounds for b in 1:pc.n_active
            coarse_lookup[(c[1, b], c[2, b], c[3, b], c[4, b], c[5, b], c[6, b])] = (pc, b)
        end
    end

    uc = Vector{FT}(undef, nn)
    ul = Vector{FT}(undef, nn); ur = Vector{FT}(undef, nn)
    u00 = Vector{FT}(undef, nn); u10 = Vector{FT}(undef, nn)
    u01 = Vector{FT}(undef, nn); u11 = Vector{FT}(undef, nn)

    for pf in values(ps_fine.patches)
        c = pf.block_coords
        @inbounds for b in 1:pf.n_active
            fi, fj, fk = Int(c[1, b]), Int(c[2, b]), Int(c[3, b])
            ivx, ivy, ivz = c[4, b], c[5, b], c[6, b]
            ic = fld(fi, 2)
            jc = ND >= 2 ? fld(fj, 2) : fj
            entry = get(coarse_lookup, (Int32(ic), Int32(jc), Int32(fk), ivx, ivy, ivz), nothing)
            entry === nothing && continue
            pc, bc = entry
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                for sp in 1:nn
                    uc[sp] = pc.f[β, γ, δ, sp, bc]
                end
                if ND == 1
                    prolongate_dg_1d!(ul, ur, uc, basis_ft)
                    src = iseven(fi) ? ul : ur
                else
                    prolongate_dg_2d!(u00, u10, u01, u11, uc, basis_ft)
                    cx = mod(fi, 2); cy = mod(fj, 2)
                    src = cx == 0 ? (cy == 0 ? u00 : u01) : (cy == 0 ? u10 : u11)
                end
                for sp in 1:nn
                    pf.f[β, γ, δ, sp, b] = src[sp]
                    pf.f0[β, γ, δ, sp, b] = src[sp]
                end
            end
        end
    end
    return nothing
end

"""
    regrid_simulation!(sim, tag_fn)

Dynamically regrid `sim.grid.amr` using the user callback `tag_fn(lev, tags, time)`
registered via `AMReX.on_error_est!`, then rebuild fine-level `MultiFab`s and
`PhaseSpaceLevel`s conservatively from the coarse level.
"""
function regrid_simulation!(sim, tag_fn::Function)
    grid = sim.grid
    grid.max_level >= 1 || throw(ArgumentError("regrid_simulation! requires max_level >= 1"))
    # First synchronize existing fine levels down to level 0
    for lev in (n_levels(grid) - 1):-1:1
        for fv in (sim.fields.Bx, sim.fields.By, sim.fields.Bz, sim.fields.psi,
                   sim.fields.Ex, sim.fields.Ey, sim.fields.Ez,
                   sim.fields.n, sim.fields.ux, sim.fields.uy, sim.fields.uz, sim.fields.Pe)
            average_down_dg_fields!(fv[lev], fv[lev + 1], sim.basis_f64, grid, lev - 1)
        end
        average_down_dg_vlasov!(sim.phase[lev], sim.phase[lev + 1], sim.basis_x, grid)
    end

    # Trigger AMReX regrid from level 0
    AMReX.clear_refine_boxes!(grid.amr)
    AMReX.on_error_est!(tag_fn, grid.amr)
    AMReX.regrid_levels!(grid.amr, 0, sim.t)
    AMReX.on_error_est!(nothing, grid.amr)

    # Rebuild fine levels > 0
    nlev = n_levels(grid)
    resize!(sim.phase, nlev)
    for fv in (sim.fields.Bx, sim.fields.By, sim.fields.Bz, sim.fields.psi,
               sim.fields.Ex, sim.fields.Ey, sim.fields.Ez,
               sim.fields.n, sim.fields.ux, sim.fields.uy, sim.fields.uz, sim.fields.Pe,
               sim.fields.Jx, sim.fields.Jy, sim.fields.Jz,
               sim.fields.d1, sim.fields.d2, sim.fields.d3,
               sim.fields.Bx0, sim.fields.By0, sim.fields.Bz0, sim.fields.psi0,
               sim.fields.rhs_Bx, sim.fields.rhs_By, sim.fields.rhs_Bz, sim.fields.rhs_psi)
        resize!(fv, nlev)
    end

    FT = eltype(sim.basis_x.ξ)
    for lev in 1:(nlev - 1)
        L = lev + 1
        nn = sim.fields.n_nodes
        for fv in (sim.fields.Bx, sim.fields.By, sim.fields.Bz, sim.fields.psi,
                   sim.fields.Ex, sim.fields.Ey, sim.fields.Ez,
                   sim.fields.n, sim.fields.ux, sim.fields.uy, sim.fields.uz, sim.fields.Pe,
                   sim.fields.Jx, sim.fields.Jy, sim.fields.Jz,
                   sim.fields.d1, sim.fields.d2, sim.fields.d3,
                   sim.fields.Bx0, sim.fields.By0, sim.fields.Bz0, sim.fields.psi0,
                   sim.fields.rhs_Bx, sim.fields.rhs_By, sim.fields.rhs_Bz, sim.fields.rhs_psi)
            fv[L] = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
        end
        sim.phase[L] = PhaseSpaceLevel(
            FT, grid, lev;
            sparse = sim.sparse,
            low_storage = (sim.stepper === :lowstorage_rk2),
            chunk_v = sim.chunk_v,
        )
        prolongate_level_from_coarse!(
            sim.phase[L], sim.phase[L - 1], sim.fields,
            sim.basis_f64, sim.basis_x, grid, lev,
        )
    end
    return sim
end
