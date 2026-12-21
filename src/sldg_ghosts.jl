# ==============================================================================
# Axis-Scoped 1-Element Spatial Ghost Exchange, Domain BCs & AMR for SLDG
# ==============================================================================
# Keeps full-element `(Pv, Pv, Pv, P^ND, n_face_cells, nv_tot)` ghost buffers
# completely separate from `phase_space.jl`'s face-trace `f_bc` buffers so
# non-SLDG steppers incur zero memory overhead.

struct SLDGAxisMPISend{FT <: AbstractFloat, A6 <: AbstractArray{FT, 6}}
    src_gid::Int
    peer_rank::Cint
    ax::Int
    src_side::Int         # 1 = lo edge (copy cell s_lo), 2 = hi edge (copy cell s_hi)
    tag::Cint
    full_face::Bool
    fc_to_slot::Vector{Int}
    n_cells::Int
    buf::A6               # (Pv, Pv, Pv, P^ND, n_cells, nv_tot)
end

struct SLDGAxisMPIRecv{FT <: AbstractFloat, A6 <: AbstractArray{FT, 6}}
    dst_gid::Int
    peer_rank::Cint
    ax::Int
    dst_side::Int         # 1 = lo ghost (2*ax-1), 2 = hi ghost (2*ax)
    tag::Cint
    direct::Bool
    dst_fc::Vector{Int}
    buf::A6               # empty when direct, else (Pv, Pv, Pv, P^ND, n_ov, nv_tot)
end

struct SLDGAxisPlan{FT <: AbstractFloat, A6 <: AbstractArray{FT, 6}}
    sends::Vector{SLDGAxisMPISend{FT, A6}}
    recvs::Vector{SLDGAxisMPIRecv{FT, A6}}
    reqs::AMReX.MPIRequestBuffer
end

"""
    SLDGLevelWorkspace{ND, FT, A6}

Lazily allocated per-level workspace for `stepper = :sldg`, holding 1-element
axis-scoped full-polynomial ghost buffers, per-axis MPI exchange plans, and
reusable scratch arrays for velocity `E_rem` sweeps.
"""
mutable struct SLDGLevelWorkspace{ND, FT <: AbstractFloat, A6 <: AbstractArray{FT, 6}}
    const f_ghost::Dict{Int, Vector{A6}}
    const axis_plans::Vector{Union{Nothing, SLDGAxisPlan{FT, A6}}}
    const bidx_cache::Dict{Int, Array{Int32, 6}}
    vbuf_a::Vector{Array{FT, 6}}
    vbuf_b::Vector{Array{FT, 6}}
end

function _allocate_sldg_ghost_bufs(
        ::Type{FT}, ::Val{ND}, P::Int, Pv::Int,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        Nv::NTuple{3, Int},
    ) where {ND, FT <: AbstractFloat}
    nn = P^ND
    nv_tot = prod(Nv)
    nx, ny, nz = length(rx), length(ry), length(rz)
    bufs = Array{FT, 6}[]
    # x lo/hi
    push!(bufs, zeros(FT, Pv, Pv, Pv, nn, ny * nz, nv_tot))
    push!(bufs, zeros(FT, Pv, Pv, Pv, nn, ny * nz, nv_tot))
    if ND >= 2
        push!(bufs, zeros(FT, Pv, Pv, Pv, nn, nx * nz, nv_tot))
        push!(bufs, zeros(FT, Pv, Pv, Pv, nn, nx * nz, nv_tot))
    end
    if ND >= 3
        push!(bufs, zeros(FT, Pv, Pv, Pv, nn, nx * ny, nv_tot))
        push!(bufs, zeros(FT, Pv, Pv, Pv, nn, nx * ny, nv_tot))
    end
    return bufs
end

function _build_sldg_axis_plan(
        ::Type{FT},
        grid::DGGrid{ND},
        lev::Int,
        ba::AMReX.JlBoxArray,
        dm::AMReX.JlDistributionMapping,
        ax::Int,
    ) where {ND, FT <: AbstractFloat}
    nprocs = Int(AMReX.parallel_nprocs())
    nprocs <= 1 && return nothing

    myproc = Int(AMReX.parallel_myproc())
    n_boxes = Int(AMReX.size(ba))
    nn = grid.P^ND
    Pv = grid.Pv
    nv_tot = prod(grid.Nv)

    geom = AMReX.geometry(grid, lev)
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dom_lo = (first(drx), first(dry), first(drz))
    dom_hi = (last(drx), last(dry), last(drz))

    boxes = Vector{NTuple{3, UnitRange{Int}}}(undef, n_boxes)
    ranks = Vector{Int}(undef, n_boxes)
    for g in 0:(n_boxes - 1)
        bx = AMReX.get_box(ba, Int64(g))
        boxes[g + 1] = AMReX.bounds(bx)
        ranks[g + 1] = Int(AMReX.get_rank(dm, Int64(g)))
    end

    sends = SLDGAxisMPISend{FT, Array{FT, 6}}[]
    recvs = SLDGAxisMPIRecv{FT, Array{FT, 6}}[]

    dlo = dom_lo[ax]
    dhi = dom_hi[ax]
    is_per = grid.is_periodic[ax]
    for src_side in 1:2
        dst_side = 3 - src_side
        for sg in 0:(n_boxes - 1)
            sr = ranks[sg + 1]
            srx, sry, srz = boxes[sg + 1]
            s_lo = ax == 1 ? first(srx) : (ax == 2 ? first(sry) : first(srz))
            s_hi = ax == 1 ? last(srx) : (ax == 2 ? last(sry) : last(srz))

            if src_side == 1
                (s_lo == dlo && !is_per) && continue
                target_ax = (s_lo == dlo && is_per) ? dhi : (s_lo - 1)
            else
                (s_hi == dhi && !is_per) && continue
                target_ax = (s_hi == dhi && is_per) ? dlo : (s_hi + 1)
            end

            for dg in 0:(n_boxes - 1)
                dr = ranks[dg + 1]
                sr == dr && continue
                (sr != myproc && dr != myproc) && continue

                drx_b, dry_b, drz_b = boxes[dg + 1]
                if src_side == 1
                    d_hi = ax == 1 ? last(drx_b) : (ax == 2 ? last(dry_b) : last(drz_b))
                    d_hi == target_ax || continue
                else
                    d_lo = ax == 1 ? first(drx_b) : (ax == 2 ? first(dry_b) : first(drz_b))
                    d_lo == target_ax || continue
                end

                ov_x = ax == 1 ? (target_ax:target_ax) : Base.intersect(srx, drx_b)
                ov_y = ax == 2 ? (target_ax:target_ax) : Base.intersect(sry, dry_b)
                ov_z = ax == 3 ? (target_ax:target_ax) : Base.intersect(srz, drz_b)
                (isempty(ov_x) || isempty(ov_y) || isempty(ov_z)) && continue

                n_ov = length(ov_x) * length(ov_y) * length(ov_z)
                tag = Cint(((sg * max(n_boxes, 1) + dg) * 6 + (2 * (ax - 1) + src_side)) % 32760 + 1)

                if sr == myproc
                    n_src_fc = ax == 1 ? (length(sry) * length(srz)) :
                        ax == 2 ? (length(srx) * length(srz)) :
                        (length(srx) * length(sry))
                    fc_to_slot = zeros(Int, n_src_fc)
                    slot = 0
                    for k in ov_z, j in ov_y, i in ov_x
                        slot += 1
                        fc = ax == 1 ? _face_cell_index_x(j, k, sry, srz) :
                            ax == 2 ? _face_cell_index_y(i, k, srx, srz) :
                            _face_cell_index_z(i, j, srx, sry)
                        fc_to_slot[fc] = slot
                    end
                    full = (n_ov == n_src_fc) && all(idx -> fc_to_slot[idx] == idx, 1:n_src_fc)
                    buf = zeros(FT, Pv, Pv, Pv, nn, n_ov, nv_tot)
                    push!(sends, SLDGAxisMPISend{FT, Array{FT, 6}}(sg, Cint(dr), ax, src_side, tag, full, fc_to_slot, n_ov, buf))
                else
                    n_dst_fc = ax == 1 ? (length(dry_b) * length(drz_b)) :
                        ax == 2 ? (length(drx_b) * length(drz_b)) :
                        (length(drx_b) * length(dry_b))
                    dst_fc = Vector{Int}(undef, n_ov)
                    slot = 0
                    for k in ov_z, j in ov_y, i in ov_x
                        slot += 1
                        dst_fc[slot] = ax == 1 ? _face_cell_index_x(j, k, dry_b, drz_b) :
                            ax == 2 ? _face_cell_index_y(i, k, drx_b, drz_b) :
                            _face_cell_index_z(i, j, drx_b, dry_b)
                    end
                    direct = (n_ov == n_dst_fc) && all(idx -> dst_fc[idx] == idx, 1:n_dst_fc)
                    buf = direct ? zeros(FT, 0, 0, 0, 0, 0, 0) : zeros(FT, Pv, Pv, Pv, nn, n_ov, nv_tot)
                    push!(recvs, SLDGAxisMPIRecv{FT, Array{FT, 6}}(dg, Cint(sr), ax, dst_side, tag, direct, dst_fc, buf))
                end
            end
        end
    end

    reqs = AMReX.MPIRequestBuffer(length(sends) + length(recvs))
    return SLDGAxisPlan{FT, Array{FT, 6}}(sends, recvs, reqs)
end

function create_sldg_level_workspace(
        ps::PhaseSpaceLevel{ND, FT},
        grid::DGGrid{ND},
    )::SLDGLevelWorkspace{ND, FT, Array{FT, 6}} where {ND, FT}
    f_ghost = Dict{Int, Vector{Array{FT, 6}}}()
    for p in ps.patch_list
        f_ghost[p.gid] = _allocate_sldg_ghost_bufs(FT, Val(ND), grid.P, grid.Pv, p.rx, p.ry, p.rz, grid.Nv)
    end
    ba = AMReX.box_array(grid, ps.lev)
    dm = AMReX.dist_map(grid, ps.lev)
    axis_plans = Union{Nothing, SLDGAxisPlan{FT, Array{FT, 6}}}[
        _build_sldg_axis_plan(FT, grid, ps.lev, ba, dm, ax) for ax in 1:ND
    ]
    return SLDGLevelWorkspace{ND, FT, Array{FT, 6}}(
        f_ghost, axis_plans, Dict{Int, Array{Int32, 6}}(), Array{FT, 6}[], Array{FT, 6}[],
    )
end

function _ensure_sldg_vel_buffers!(
        ws::SLDGLevelWorkspace{ND, FT}, Pv::Int, nvx::Int, nvy::Int, nvz::Int,
    ) where {ND, FT}
    nt = Threads.maxthreadid()
    target_sz = (Pv, Pv, Pv, nvx, nvy, nvz)
    if length(ws.vbuf_a) < nt || isempty(ws.vbuf_a) || size(ws.vbuf_a[1]) != target_sz
        resize!(ws.vbuf_a, nt)
        resize!(ws.vbuf_b, nt)
        for t in 1:nt
            ws.vbuf_a[t] = zeros(FT, target_sz...)
            ws.vbuf_b[t] = zeros(FT, target_sz...)
        end
    end
    return ws.vbuf_a, ws.vbuf_b
end

function _ensure_sldg_bidx!(
        ws::SLDGLevelWorkspace, gid::Int, nvx::Int, nvy::Int, nvz::Int, nx::Int, ny::Int, nz::Int,
    )::Array{Int32, 6}
    target_sz = (nvx, nvy, nvz, nx, ny, nz)
    arr = get(ws.bidx_cache, gid, nothing)
    if arr === nothing || size(arr) != target_sz
        arr = zeros(Int32, target_sz...)
        ws.bidx_cache[gid] = arr
    end
    return arr
end

# ------------------------------------------------------------------------------
# Full-Element Axis-Scoped Copy & Non-Blocking MPI Exchange
# ------------------------------------------------------------------------------

@inline function _sldg_copy_elem_direct_item!(
        idx::Int, dst_g, f, coords, blist, Nv, rx, ry, rz, vax::Val{AX}, nn::Int, Pv::Int,
    ) where {AX}
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b])
        cj = Int(coords[2, b])
        ck = Int(coords[3, b])
        iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
        fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
        for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            dst_g[β, γ, δ, sp, fc, iv] = f[β, γ, δ, sp, b]
        end
    end
    return nothing
end

function _sldg_copy_elem_direct!(
        dst_g::Array{FT, 6},
        f::Array{FT, 5},
        coords::Matrix{Int32},
        blist::Vector{Int},
        Nv::NTuple{3, Int},
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        vax::Val{AX},
        nn::Int,
        Pv::Int,
    ) where {AX, FT}
    n_b = length(blist)
    if n_b >= _MIN_FACE_BATCH
        @_cpu_batch for idx in 1:n_b
            _sldg_copy_elem_direct_item!(idx, dst_g, f, coords, blist, Nv, rx, ry, rz, vax, nn, Pv)
        end
    else
        @inbounds for idx in 1:n_b
            _sldg_copy_elem_direct_item!(idx, dst_g, f, coords, blist, Nv, rx, ry, rz, vax, nn, Pv)
        end
    end
    return nothing
end

@inline function _sldg_copy_elem_outflow_item!(
        idx::Int, dst_g, f, coords, blist, Nv, rx, ry, rz,
        vnd::Val{ND}, vax::Val{AX}, face_a::Int, P::Int, Pv::Int, nf::Int,
    ) where {ND, AX}
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b])
        cj = Int(coords[2, b])
        ck = Int(coords[3, b])
        iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
        fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
        for s in 1:nf
            sp_src = _vol_node_from_face(vnd, vax, face_a, s, P)
            for a in 1:P
                sp_dst = _vol_node_from_face(vnd, vax, a, s, P)
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    dst_g[β, γ, δ, sp_dst, fc, iv] = f[β, γ, δ, sp_src, b]
                end
            end
        end
    end
    return nothing
end

function _sldg_copy_elem_outflow!(
        dst_g::Array{FT, 6},
        f::Array{FT, 5},
        coords::Matrix{Int32},
        blist::Vector{Int},
        Nv::NTuple{3, Int},
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        vnd::Val{ND},
        vax::Val{AX},
        face_a::Int,
        P::Int,
        Pv::Int,
        nf::Int,
    ) where {ND, AX, FT}
    n_b = length(blist)
    if n_b >= _MIN_FACE_BATCH
        @_cpu_batch for idx in 1:n_b
            _sldg_copy_elem_outflow_item!(idx, dst_g, f, coords, blist, Nv, rx, ry, rz, vnd, vax, face_a, P, Pv, nf)
        end
    else
        @inbounds for idx in 1:n_b
            _sldg_copy_elem_outflow_item!(idx, dst_g, f, coords, blist, Nv, rx, ry, rz, vnd, vax, face_a, P, Pv, nf)
        end
    end
    return nothing
end

@inline function _sldg_copy_elem_multipatch_item!(
        idx::Int, patch_list, f_ghost, f, coords, blist, Nv, target_ax::Int, dst_idx::Int,
        vax::Val{AX}, nn::Int, Pv::Int,
    ) where {AX}
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b])
        cj = Int(coords[2, b])
        ck = Int(coords[3, b])
        ti = AX == 1 ? target_ax : ci
        tj = AX == 2 ? target_ax : cj
        tk = AX == 3 ? target_ax : ck
        dst = _find_local_patch(patch_list, ti, tj, tk)
        dst === nothing && return nothing
        dst_g = f_ghost[dst.gid][dst_idx]
        iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
        fc = _face_cell_for_axis(vax, ti, tj, tk, dst.rx, dst.ry, dst.rz)
        for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            dst_g[β, γ, δ, sp, fc, iv] = f[β, γ, δ, sp, b]
        end
    end
    return nothing
end

function _sldg_copy_elem_multipatch!(
        patch_list, f_ghost, f, coords, blist, Nv, target_ax::Int, dst_idx::Int,
        vax::Val{AX}, nn::Int, Pv::Int,
    ) where {AX}
    n_b = length(blist)
    if n_b >= _MIN_FACE_BATCH
        @_cpu_batch for idx in 1:n_b
            _sldg_copy_elem_multipatch_item!(idx, patch_list, f_ghost, f, coords, blist, Nv, target_ax, dst_idx, vax, nn, Pv)
        end
    else
        for idx in 1:n_b
            _sldg_copy_elem_multipatch_item!(idx, patch_list, f_ghost, f, coords, blist, Nv, target_ax, dst_idx, vax, nn, Pv)
        end
    end
    return nothing
end

function _sldg_pack_mpi_send!(
        sf::SLDGAxisMPISend{FT},
        src::PhasePatch{ND, FT},
        vax::Val{AX},
        nn::Int,
        Pv::Int,
    ) where {ND, FT, AX}
    face_idx = 2 * (AX - 1) + sf.src_side
    blist = src.boundary_blocks[face_idx]
    n_b = length(blist)
    n_b == 0 && return nothing
    coords = src.block_coords
    f = src.f
    Nv = src.Nv
    rx, ry, rz = src.rx, src.ry, src.rz
    buf = sf.buf
    full = sf.full_face
    fc_to_slot = sf.fc_to_slot
    @inbounds for idx in 1:n_b
        b = blist[idx]
        ci = Int(coords[1, b])
        cj = Int(coords[2, b])
        ck = Int(coords[3, b])
        fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
        slot = full ? fc : fc_to_slot[fc]
        slot == 0 && continue
        iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
        for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            buf[β, γ, δ, sp, slot, iv] = f[β, γ, δ, sp, b]
        end
    end
    return nothing
end

function _sldg_unpack_mpi_recv!(
        dst_g::Array{FT, 6},
        buf::Array{FT, 6},
        dst_fc::Vector{Int},
        nn::Int,
        Pv::Int,
    ) where {FT}
    n_ov = length(dst_fc)
    nv_tot = size(buf, 6)
    @inbounds for iv in 1:nv_tot, slot in 1:n_ov
        fc = dst_fc[slot]
        for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            dst_g[β, γ, δ, sp, fc, iv] = buf[β, γ, δ, sp, slot, iv]
        end
    end
    return nothing
end

function _exchange_sldg_axis_local!(
        ps::PhaseSpaceLevel{ND, FT},
        ws::SLDGLevelWorkspace{ND, FT},
        grid::DGGrid{ND},
        vax::Val{AX},
        dlo::Int,
        dhi::Int,
        bc_type::Symbol,
        single_rank::Bool,
    ) where {ND, FT, AX}
    patch_list = ps.patch_list
    P, Pv = grid.P, grid.Pv
    nn = P^ND
    nf = ND == 1 ? 1 : P^(ND - 1)
    is_per = grid.is_periodic[AX]
    g_lo_idx = 2 * AX - 1
    g_hi_idx = 2 * AX
    single_patch = single_rank && (length(patch_list) == 1)

    for src in patch_list
        src_lo = AX == 1 ? first(src.rx) : (AX == 2 ? first(src.ry) : first(src.rz))
        src_hi = AX == 1 ? last(src.rx) : (AX == 2 ? last(src.ry) : last(src.rz))
        coords = src.block_coords
        f = src.f
        Nv = src.Nv
        sgbufs = ws.f_ghost[src.gid]

        # 1. Source lo edge -> neighbor's +AX ghost (g_hi_idx), or own outflow -AX ghost (g_lo_idx)
        blist_lo = src.boundary_blocks[g_lo_idx]
        if !isempty(blist_lo)
            if src_lo == dlo && !is_per
                if bc_type === :outflow
                    _sldg_copy_elem_outflow!(
                        sgbufs[g_lo_idx], f, coords, blist_lo, Nv,
                        src.rx, src.ry, src.rz, Val(ND), vax, 1, P, Pv, nf,
                    )
                end
            else
                target_ax = (src_lo == dlo && is_per) ? dhi : (src_lo - 1)
                if single_patch
                    _sldg_copy_elem_direct!(sgbufs[g_hi_idx], f, coords, blist_lo, Nv, src.rx, src.ry, src.rz, vax, nn, Pv)
                else
                    dst = _find_covering_patch(patch_list, src, target_ax, vax)
                    if dst !== nothing
                        _sldg_copy_elem_direct!(
                            ws.f_ghost[dst.gid][g_hi_idx], f, coords, blist_lo, Nv,
                            dst.rx, dst.ry, dst.rz, vax, nn, Pv,
                        )
                    else
                        _sldg_copy_elem_multipatch!(
                            patch_list, ws.f_ghost, f, coords, blist_lo, Nv, target_ax, g_hi_idx, vax, nn, Pv,
                        )
                    end
                end
            end
        end

        # 2. Source hi edge -> neighbor's -AX ghost (g_lo_idx), or own outflow +AX ghost (g_hi_idx)
        blist_hi = src.boundary_blocks[g_hi_idx]
        if !isempty(blist_hi)
            if src_hi == dhi && !is_per
                if bc_type === :outflow
                    _sldg_copy_elem_outflow!(
                        sgbufs[g_hi_idx], f, coords, blist_hi, Nv,
                        src.rx, src.ry, src.rz, Val(ND), vax, P, P, Pv, nf,
                    )
                end
            else
                target_ax = (src_hi == dhi && is_per) ? dlo : (src_hi + 1)
                if single_patch
                    _sldg_copy_elem_direct!(sgbufs[g_lo_idx], f, coords, blist_hi, Nv, src.rx, src.ry, src.rz, vax, nn, Pv)
                else
                    dst = _find_covering_patch(patch_list, src, target_ax, vax)
                    if dst !== nothing
                        _sldg_copy_elem_direct!(
                            ws.f_ghost[dst.gid][g_lo_idx], f, coords, blist_hi, Nv,
                            dst.rx, dst.ry, dst.rz, vax, nn, Pv,
                        )
                    else
                        _sldg_copy_elem_multipatch!(
                            patch_list, ws.f_ghost, f, coords, blist_hi, Nv, target_ax, g_lo_idx, vax, nn, Pv,
                        )
                    end
                end
            end
        end
    end
    return nothing
end

"""
    exchange_sldg_axis_ghosts!(ps, ws, geom, grid, ax; bc_type=:outflow)

Exchange full 1-element upstream neighbor polynomials along spatial axis `ax ∈ 1:ND`
into `ws.f_ghost` across patches, periodic wraps, and MPI ranks.
"""
function exchange_sldg_axis_ghosts!(
        ps::PhaseSpaceLevel{ND, FT},
        ws::SLDGLevelWorkspace{ND, FT},
        geom::AMReX.JlGeometry,
        grid::DGGrid{ND},
        ax::Int;
        bc_type::Symbol = :outflow,
    ) where {ND, FT}
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dlo = ax == 1 ? first(drx) : (ax == 2 ? first(dry) : first(drz))
    dhi = ax == 1 ? last(drx) : (ax == 2 ? last(dry) : last(drz))
    vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))

    g_lo_idx = 2 * ax - 1
    g_hi_idx = 2 * ax
    any_sparse = any(p -> p.sparse, ps.patch_list)
    if any_sparse || (!grid.is_periodic[ax] && bc_type !== :outflow)
        for p in ps.patch_list
            gbufs = ws.f_ghost[p.gid]
            fill!(gbufs[g_lo_idx], zero(FT))
            fill!(gbufs[g_hi_idx], zero(FT))
        end
    end

    plan = ws.axis_plans[ax]
    if plan === nothing || (isempty(plan.sends) && isempty(plan.recvs))
        _exchange_sldg_axis_local!(ps, ws, grid, vax, dlo, dhi, bc_type, true)
        return nothing
    end

    nn = grid.P^ND
    Pv = grid.Pv
    sends = plan.sends
    recvs = plan.recvs
    reqs = AMReX.ensure_requests!(plan.reqs, length(recvs) + length(sends))
    patches = ps.patches
    patch_list = ps.patch_list
    f_ghost = ws.f_ghost

    GC.@preserve sends recvs reqs patch_list f_ghost begin
        req_idx = 0
        for rf in recvs
            req_idx += 1
            g_idx = 2 * (rf.ax - 1) + rf.dst_side
            rbuf = rf.direct ? f_ghost[rf.dst_gid][g_idx] : rf.buf
            AMReX.parallel_irecv!(rbuf, rf.peer_rank, rf.tag, reqs, req_idx)
        end
        for sf in sends
            req_idx += 1
            src_patch = patches[sf.src_gid]
            src_patch.sparse && fill!(sf.buf, zero(FT))
            _sldg_pack_mpi_send!(sf, src_patch, vax, nn, Pv)
            AMReX.parallel_isend!(sf.buf, sf.peer_rank, sf.tag, reqs, req_idx)
        end
        _exchange_sldg_axis_local!(ps, ws, grid, vax, dlo, dhi, bc_type, false)
        AMReX.parallel_waitall!(reqs, req_idx)
    end

    for rf in recvs
        rf.direct && continue
        g_idx = 2 * (rf.ax - 1) + rf.dst_side
        _sldg_unpack_mpi_recv!(f_ghost[rf.dst_gid][g_idx], rf.buf, rf.dst_fc, nn, Pv)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Domain Boundary Conditions on Full 1-Element Ghost Buffers
# ------------------------------------------------------------------------------

"""
    apply_sldg_domain_bcs_axis!(ps, ws, geom, basis_v, grid, bcs::DomainBoundaries, ax)

Populate physical domain boundary 1-element ghost buffers in `ws.f_ghost` along axis `ax`
for `:inflow` (shifted Maxwellian), `:outflow` (constant boundary-face trace extrapolation),
and `:reflecting` / `:conducting_wall` (specular reflection in both `x_ax` and `v_ax`).
"""
function apply_sldg_domain_bcs_axis!(
        ps::PhaseSpaceLevel{ND, FT},
        ws::SLDGLevelWorkspace{ND, FT},
        geom::AMReX.JlGeometry,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        bcs::DomainBoundaries,
        ax::Int,
    ) where {ND, FT, Pv}
    P = grid.P
    Nv = grid.Nv
    nn = P^ND
    nf = ND == 1 ? 1 : P^(ND - 1)
    ξv = basis_v.ξ
    wv = basis_v.w
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx), last(dry), last(drz))
    vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))

    for patch in ps.patch_list
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        coords = patch.block_coords
        f = patch.f
        gbufs = ws.f_ghost[patch.gid]

        for (face_idx, dom_edge, face_a) in (
                (2 * ax - 1, dlo[ax], 1),
                (2 * ax, dhi[ax], P),
            )
            bc = bcs.faces[face_idx]
            bc.kind === :periodic && continue
            (ax == 1 && !(dom_edge in rx)) && continue
            (ax == 2 && !(dom_edge in ry)) && continue
            (ax == 3 && !(dom_edge in rz)) && continue

            gbuf = gbufs[face_idx]
            if bc.kind === :inflow
                inv_2v2 = 1.0 / (2.0 * bc.vth_sw^2)
                qx = _discrete_maxwellian_q1d(bc.u_sw[1], inv_2v2, grid.vmin[1], grid.dv[1], Nv[1], ξv, wv)
                qy = _discrete_maxwellian_q1d(bc.u_sw[2], inv_2v2, grid.vmin[2], grid.dv[2], Nv[2], ξv, wv)
                qz = _discrete_maxwellian_q1d(bc.u_sw[3], inv_2v2, grid.vmin[3], grid.dv[3], Nv[3], ξv, wv)
                norm_c = bc.n_sw / max(1.0e-30, qx * qy * qz)
                ir = ax == 1 ? (dom_edge:dom_edge) : rx
                jr = ax == 2 ? (dom_edge:dom_edge) : ry
                kr = ax == 3 ? (dom_edge:dom_edge) : rz
                @inbounds for k in kr, j in jr, i in ir
                    fc = _face_cell_for_axis(vax, i, j, k, rx, ry, rz)
                    for ivz in 1:Nv[3], ivy in 1:Nv[2], ivx in 1:Nv[1]
                        iv = _v_linear(ivx, ivy, ivz, Nv)
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                            d2 = (vx - bc.u_sw[1])^2 + (vy - bc.u_sw[2])^2 + (vz - bc.u_sw[3])^2
                            val = FT(norm_c * exp(-d2 * inv_2v2))
                            for sp in 1:nn
                                gbuf[β, γ, δ, sp, fc, iv] = val
                            end
                        end
                    end
                end
            elseif bc.kind === :outflow
                _sldg_copy_elem_outflow!(
                    gbuf, f, coords, patch.boundary_blocks[face_idx], Nv,
                    rx, ry, rz, Val(ND), vax, face_a, P, Pv, nf,
                )
            elseif bc.kind === :reflecting || bc.kind === :conducting_wall
                fill!(gbuf, zero(FT))
                @inbounds for b in patch.boundary_blocks[face_idx]
                    ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
                    (ax == 1 && ci != dom_edge) && continue
                    (ax == 2 && cj != dom_edge) && continue
                    (ax == 3 && ck != dom_edge) && continue
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
                    m_ivx = ax == 1 ? (Nv[1] + 1 - ivx) : ivx
                    m_ivy = ax == 2 ? (Nv[2] + 1 - ivy) : ivy
                    m_ivz = ax == 3 ? (Nv[3] + 1 - ivz) : ivz
                    m_iv = _v_linear(m_ivx, m_ivy, m_ivz, Nv)
                    for s in 1:nf, a in 1:P
                        sp_src = _vol_node_from_face(Val(ND), vax, a, s, P)
                        sp_dst = _vol_node_from_face(Val(ND), vax, P + 1 - a, s, P)
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            mβ = ax == 1 ? (Pv + 1 - β) : β
                            mγ = ax == 2 ? (Pv + 1 - γ) : γ
                            mδ = ax == 3 ? (Pv + 1 - δ) : δ
                            gbuf[mβ, mγ, mδ, sp_dst, fc, m_iv] = f[β, γ, δ, sp_src, b]
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# AMR Coarse-Fine 1-Element Ghost Prolongation & Swept-Slab Refluxing
# ------------------------------------------------------------------------------

function _extract_coarse_elem!(
        dst::Array{FT, 6}, slot::Int, iv::Int,
        pc::PhasePatch{ND, FT}, bc::Int, nn::Int, Pv::Int,
    ) where {ND, FT}
    f = pc.f
    @inbounds for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        dst[β, γ, δ, sp, slot, iv] = f[β, γ, δ, sp, bc]
    end
    return nothing
end

function _prolongate_coarse_elem_to_ghost!(
        gbuf::Array{FT, 6}, fc::Int, iv::Int,
        src_elem::Array{FT, 6}, slot::Int,
        ax::Int, side::Int, c1::Int, c2::Int,
        basis_x::GLLBasis{P, FT}, Pv::Int, ::Val{ND},
    ) where {ND, P, FT}
    # side == 1 (fine lo face meets coarse +ax face) => adjacent half-child is 1
    # side == 2 (fine hi face meets coarse -ax face) => adjacent half-child is 0
    c_ax = side == 1 ? 1 : 0
    cx, cy, cz = if ax == 1
        (c_ax, c1, c2)
    elseif ax == 2
        (c1, c_ax, c2)
    else
        (c1, c2, c_ax)
    end
    nn = P^ND
    u_c = MVector{nn, FT}(undef)
    u_ch = MVector{nn, FT}(undef)
    @inbounds for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        for sp in 1:nn
            u_c[sp] = src_elem[β, γ, δ, sp, slot, iv]
        end
        prolongate_dg_child!(u_ch, u_c, cx, cy, cz, basis_x, Val(ND))
        for sp in 1:nn
            gbuf[β, γ, δ, sp, fc, iv] = u_ch[sp]
        end
    end
    return nothing
end

"""
    fill_sldg_coarse_fine_ghosts_axis!(ps_fine, ps_coarse, ws_fine, basis_x, grid, ax; plan=nothing)

Fill 1-element coarse-fine ghost elements in `ws_fine.f_ghost` along axis `ax` by exact
tensor-product Lagrange prolongation (`prolongate_dg_child!`) from adjacent coarse elements.
Fully MPI-safe across arbitrary BoxArrays and DistributionMappings.
"""
function fill_sldg_coarse_fine_ghosts_axis!(
        ps_fine::PhaseSpaceLevel{ND, FT},
        ps_coarse::PhaseSpaceLevel{ND, FT},
        ws_fine::SLDGLevelWorkspace{ND, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND},
        ax::Int;
        plan::Union{Nothing, AMRMortarPlan} = nothing,
    ) where {ND, FT, P}
    mortar_plan = plan === nothing ? build_amr_mortar_plan(grid, ps_fine.lev) : plan
    Pv = grid.Pv
    nn = P^ND
    nv_tot = prod(grid.Nv)

    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    for ent in mortar_plan.c2f_local
        ent.ax == ax || continue
        pc = ps_coarse.patches[ent.cg]
        cmap = cmaps[ent.cg]
        tmp_elem = zeros(FT, Pv, Pv, Pv, nn, length(ent.unique_c), nv_tot)
        for iv in 1:nv_tot, (slot, (ic, jc, kc)) in enumerate(ent.unique_c)
            bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
            bc == 0 && continue
            _extract_coarse_elem!(tmp_elem, slot, iv, pc, bc, nn, Pv)
        end
        gbuf = ws_fine.f_ghost[ent.fg][ent.bc_idx]
        for iv in 1:nv_tot, (fc, c1, c2, slot) in ent.fine_cells
            _prolongate_coarse_elem_to_ghost!(
                gbuf, fc, iv, tmp_elem, slot, ent.ax, ent.side, c1, c2, basis_x, Pv, Val(ND),
            )
        end
    end

    sends = [ent for ent in mortar_plan.c2f_sends if ent.ax == ax]
    recvs = [ent for ent in mortar_plan.c2f_recvs if ent.ax == ax]
    if !isempty(sends) || !isempty(recvs)
        send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
        recv_items = Tuple{C2FMortarEntry, Array{FT, 6}}[]
        for ent in sends
            pc = ps_coarse.patches[ent.cg]
            cmap = cmaps[ent.cg]
            sbuf = zeros(FT, Pv, Pv, Pv, nn, length(ent.unique_c), nv_tot)
            for iv in 1:nv_tot, (slot, (ic, jc, kc)) in enumerate(ent.unique_c)
                bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
                bc == 0 && continue
                _extract_coarse_elem!(sbuf, slot, iv, pc, bc, nn, Pv)
            end
            push!(send_bufs, (ent.fr, ent.tag, sbuf))
        end
        for ent in recvs
            rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nn, length(ent.unique_c), nv_tot)
            push!(recv_items, (ent, rbuf))
        end
        reqs = AMReX.ensure_requests!(mortar_plan.reqs, length(send_bufs) + length(recv_items))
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
            gbuf = ws_fine.f_ghost[ent.fg][ent.bc_idx]
            for iv in 1:nv_tot, (fc, c1, c2, slot) in ent.fine_cells
                _prolongate_coarse_elem_to_ghost!(
                    gbuf, fc, iv, rbuf, slot, ent.ax, ent.side, c1, c2, basis_x, Pv, Val(ND),
                )
            end
        end
    end
    return nothing
end

# Exact swept-slab mass refluxing across coarse-fine AMR faces along axis `ax`
# (called BEFORE swapping `f` and `rhs`, with `average_down_dg_vlasov!` after).
function _sldg_swept_slab_flux_val(
        m::Int8,
        qL::SVector{P, FT},
        qR::SVector{P, FT},
        u_self::SVector{P, FT},
        u_nbr::SVector{P, FT},
        side::Int,
        half_ds::FT,
        w_gll::SVector{P, FT},
    )::FT where {P, FT}
    # side == 1: face is at +ax of coarse (or -ax of fine); flux signed positive in +ax.
    # For fine side == 1 (left face of fine cell `u_self` meeting ghost `u_nbr`):
    #   m == 0 (v >= 0): mass entering fine from ghost = +half_ds * dot(qL, u_nbr)
    #   m == -1 (v < 0): mass leaving fine to ghost   = -half_ds * dot(qR, u_self)
    #   m == 1 (nu == 1): SL=0, SR=I -> +half_ds * dot(w_gll, u_nbr)
    # For fine side == 2 (right face of fine cell `u_self` meeting ghost `u_nbr`):
    #   m == 0 (v >= 0): mass leaving fine to ghost   = +half_ds * dot(qL, u_self)
    #   m == -1 (v < 0): mass entering fine from ghost = -half_ds * dot(qR, u_nbr)
    #   m == 1 (nu == 1): SL=0, SR=I -> +half_ds * dot(w_gll, u_self)
    if side == 1
        if m == Int8(0)
            return half_ds * dot(qL, u_nbr)
        elseif m == Int8(-1)
            return -half_ds * dot(qR, u_self)
        elseif m == Int8(1)
            return half_ds * dot(w_gll, u_nbr)
        end
    else
        if m == Int8(0)
            return half_ds * dot(qL, u_self)
        elseif m == Int8(-1)
            return -half_ds * dot(qR, u_nbr)
        elseif m == Int8(1)
            return half_ds * dot(w_gll, u_self)
        end
    end
    return zero(FT)
end

function _apply_sldg_reflux_axis!(
        ps_coarse::PhaseSpaceLevel{ND, FT},
        ps_fine::PhaseSpaceLevel{ND, FT},
        ws_coarse::SLDGLevelWorkspace{ND, FT},
        ws_fine::SLDGLevelWorkspace{ND, FT},
        tbl_c,
        tbl_f,
        sl_bx::SLDGBasis{P, FT},
        basis_x::GLLBasis{P, FT},
        grid::DGGrid{ND},
        ax::Int,
        dx_c::Float64,
        dx_f::Float64,
        mortar_plan::AMRMortarPlan,
    ) where {ND, FT, P}
    Pv = grid.Pv
    nf = ND == 1 ? 1 : P^(ND - 1)
    Nv = grid.Nv
    nvx, nvy, nvz = Nv
    nv_tot = prod(Nv)
    w_gll = sl_bx.w_gll
    half_dx_c = FT(0.5 * dx_c)
    half_dx_f = FT(0.5 * dx_f)
    inv_dx_c = FT(1.0 / dx_c)
    vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
    vnd = Val(ND)
    vp = Val(P)

    # Precompute swept-slab weight vectors qL = (w_gll' * SL), qR = (w_gll' * SR)
    nv_ax = Nv[ax]
    qL_c = Matrix{SVector{P, FT}}(undef, Pv, nv_ax)
    qR_c = Matrix{SVector{P, FT}}(undef, Pv, nv_ax)
    qL_f = Matrix{SVector{P, FT}}(undef, Pv, nv_ax)
    qR_f = Matrix{SVector{P, FT}}(undef, Pv, nv_ax)
    @inbounds for iv in 1:nv_ax, a_v in 1:Pv
        _, SLc, SRc = tbl_c[a_v, iv]
        _, SLf, SRf = tbl_f[a_v, iv]
        qL_c[a_v, iv] = SLc' * w_gll
        qR_c[a_v, iv] = SRc' * w_gll
        qL_f[a_v, iv] = SLf' * w_gll
        qR_f[a_v, iv] = SRf' * w_gll
    end

    fmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pf) in ps_fine.patches
        fmaps[g] = pf.sparse ? _build_sparse_block_map(pf) : nothing
    end
    cmaps = Dict{Int, Union{Nothing, Dict{NTuple{4, Int32}, Int}}}()
    for (g, pc) in ps_coarse.patches
        cmaps[g] = pc.sparse ? _build_sparse_block_map(pc) : nothing
    end

    n_cf = length(mortar_plan.coarse_faces)
    unified_bufs = [
        cf.ax == ax ? zeros(FT, Pv, Pv, Pv, nf, length(cf.unique_c), nv_tot) : zeros(FT, 0, 0, 0, 0, 0, 0)
            for cf in mortar_plan.coarse_faces
    ]
    f_ch_buf = zeros(FT, Pv, Pv, Pv, nf)

    function _pack_fine_slab!(ent::F2CRefluxEntry)
        pf = ps_fine.patches[ent.fg]
        fmap = fmaps[ent.fg]
        g_f = ws_fine.f_ghost[ent.fg][ent.bc_idx]
        mbuf = zeros(FT, Pv, Pv, Pv, nf, length(ent.unique_c_sub), nv_tot)
        @inbounds for (fi, fj, fk, fc, ch_id, sub_slot) in ent.child_entries
            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                iv = _v_linear(ivx, ivy, ivz, Nv)
                iv_ax = ax == 1 ? ivx : (ax == 2 ? ivy : ivz)
                bf = _lookup_block(pf, fmap, fi, fj, fk, iv)
                fill!(f_ch_buf, zero(FT))
                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    a_v = ax == 1 ? β : (ax == 2 ? γ : δ)
                    mf, _, _ = tbl_f[a_v, iv_ax]
                    u_self = bf > 0 ?
                        _sldg_extract_spatial_fiber(pf.f, bf, β, γ, δ, s, vnd, vax, vp) :
                        zero(SVector{P, FT})
                    u_nbr = _sldg_extract_ghost_fiber(g_f, fc, iv, β, γ, δ, s, vnd, vax, vp)
                    f_ch_buf[β, γ, δ, s] = _sldg_swept_slab_flux_val(
                        mf, qL_f[a_v, iv_ax], qR_f[a_v, iv_ax], u_self, u_nbr, ent.side, half_dx_f, w_gll,
                    )
                end
                _face_flux_add_child!(mbuf, sub_slot, iv, ch_id, f_ch_buf, basis_x, Pv, vnd)
            end
        end
        return mbuf
    end

    for ent in mortar_plan.f2c_local
        ent.ax == ax || continue
        mbuf = _pack_fine_slab!(ent)
        ubuf = unified_bufs[ent.face_idx]
        @inbounds for (sub_slot, cslot) in enumerate(ent.coarse_slots)
            @view(ubuf[:, :, :, :, cslot, :]) .+= @view(mbuf[:, :, :, :, sub_slot, :])
        end
    end

    sends = [ent for ent in mortar_plan.f2c_sends if ent.ax == ax]
    recvs = [ent for ent in mortar_plan.f2c_recvs if ent.ax == ax]
    if !isempty(sends) || !isempty(recvs)
        send_bufs = Tuple{Int, Cint, Array{FT, 6}}[]
        recv_items = Tuple{F2CRefluxEntry, Array{FT, 6}}[]
        for ent in sends
            push!(send_bufs, (ent.cr, ent.tag, _pack_fine_slab!(ent)))
        end
        for ent in recvs
            rbuf = Array{FT, 6}(undef, Pv, Pv, Pv, nf, length(ent.unique_c_sub), nv_tot)
            push!(recv_items, (ent, rbuf))
        end
        reqs = AMReX.ensure_requests!(mortar_plan.reqs, length(send_bufs) + length(recv_items))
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

    # Apply mismatch correction into coarse patch.rhs (before swap!)
    # side == 1 (fine lo face meets coarse +ax face): coarse loses Q_c, fine gains Q_f => add +(Q_c - Q_f)/dx_c
    # side == 2 (fine hi face meets coarse -ax face): fine loses Q_f, coarse gains Q_c => add +(Q_f - Q_c)/dx_c
    for face_idx in 1:n_cf
        cf = mortar_plan.coarse_faces[face_idx]
        cf.ax == ax || continue
        pc = ps_coarse.patches[cf.cg]
        cmap = cmaps[cf.cg]
        ubuf = unified_bufs[face_idx]
        c_nbr_idx = cf.side == 1 ? (2 * ax - 1) : (2 * ax)
        c_ghost_idx = cf.side == 1 ? (2 * ax) : (2 * ax - 1)
        c_gbuf = ws_coarse.f_ghost[cf.cg][c_ghost_idx]
        c_side = cf.side == 1 ? 2 : 1  # coarse cell face opposite to fine face
        sgn = cf.side == 1 ? one(FT) : -one(FT)

        @inbounds for (cslot, (ic, jc, kc)) in enumerate(cf.unique_c)
            fc = _face_cell_for_axis(vax, ic, jc, kc, pc.rx, pc.ry, pc.rz)
            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                iv = _v_linear(ivx, ivy, ivz, Nv)
                iv_ax = ax == 1 ? ivx : (ax == 2 ? ivy : ivz)
                bc = _lookup_block(pc, cmap, ic, jc, kc, iv)
                bc == 0 && continue
                nbr = Int(pc.neighbors[c_nbr_idx, bc])
                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    a_v = ax == 1 ? β : (ax == 2 ? γ : δ)
                    mc, _, _ = tbl_c[a_v, iv_ax]
                    u_self = _sldg_extract_spatial_fiber(pc.f, bc, β, γ, δ, s, vnd, vax, vp)
                    u_nbr = _sldg_fetch_nbr_fiber(nbr, pc.f, c_gbuf, fc, iv, β, γ, δ, s, vnd, vax, vp)
                    Qc = _sldg_swept_slab_flux_val(
                        mc, qL_c[a_v, iv_ax], qR_c[a_v, iv_ax], u_self, u_nbr, c_side, half_dx_c, w_gll,
                    )
                    Qf = ubuf[β, γ, δ, s, cslot, iv]
                    delta = sgn * (Qc - Qf) * inv_dx_c
                    for a in 1:P
                        sp = _vol_node_from_face(vnd, vax, a, s, P)
                        pc.rhs[β, γ, δ, sp, bc] += delta
                    end
                end
            end
        end
    end
    return nothing
end
