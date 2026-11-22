# ==============================================================================
# Per-Patch Contiguous Phase-Space Storage & AMReX Face-Trace Halo Exchange
# ==============================================================================

"""
    PhasePatch{ND, FT}

Contiguous phase-space storage owned by a single local AMReX FAB (patch).
Spatial elements in the patch have 0-based AMReX box bounds `(rx, ry, rz)`.
Each active phase-space element `b ∈ 1:n_active` stores `(Pv, Pv, Pv, P^ND)`
nodal values in `f[:, :, :, :, b]` with velocity index `β` (`vx`) stride-1 for
SIMD vectorization.

Interior spatial neighbors are indexed directly in `neighbors[1:(2*ND), b]`.
When a neighbor lies outside the local patch (`neighbors[dir, b] == 0`), the
Vlasov kernel reads the exterior face trace from `f_bc[dir]`, which is populated
by `exchange_vlasov_ghosts!` via AMReX `fill_boundary!`.
"""
mutable struct PhasePatch{ND, FT <: AbstractFloat}
    gid::Int
    rx::UnitRange{Int}
    ry::UnitRange{Int}
    rz::UnitRange{Int}
    P::Int
    Pv::Int
    Nv::NTuple{3, Int}
    sparse::Bool
    n_active::Int
    max_blocks::Int
    f::Array{FT, 5}              # (Pv, Pv, Pv, P^ND, max_blocks)
    f0::Array{FT, 5}             # (Pv, Pv, Pv, P^ND, max_blocks)
    rhs::Array{FT, 5}            # (Pv, Pv, Pv, P^ND, max_blocks) or empty if low_storage
    block_coords::Matrix{Int32}  # (6, max_blocks): (i, j, k, ivx, ivy, ivz)
    neighbors::Matrix{Int32}     # (2*(ND+3), max_blocks): (±x[,±y[,±z]], ±vx, ±vy, ±vz)
    # Exterior face trace buffers for patch boundaries:
    # 1D: (xm, xp), 2D: (xm, xp, ym, yp), 3D: (xm, xp, ym, yp, zm, zp)
    # Shape: (Pv, Pv, Pv, P^(ND-1), n_face_spatial_cells, Nvx*Nvy*Nvz)
    f_bc::Vector{Array{FT, 6}}
    # Cached lists of active block indices touching lo/hi faces along each spatial axis:
    # boundary_blocks[2*ax - 1] => blocks at plo, boundary_blocks[2*ax] => blocks at phi
    boundary_blocks::Vector{Vector{Int}}
end

@inline function _v_linear(ivx::Integer, ivy::Integer, ivz::Integer, Nv::NTuple{3, Int})::Int
    return Int(ivx) + Nv[1] * ((Int(ivy) - 1) + Nv[2] * (Int(ivz) - 1))
end

@inline function _face_cell_index_x(j::Int, k::Int, ry::UnitRange{Int}, rz::UnitRange{Int})::Int
    return (j - first(ry) + 1) + length(ry) * (k - first(rz))
end

@inline function _face_cell_index_y(i::Int, k::Int, rx::UnitRange{Int}, rz::UnitRange{Int})::Int
    return (i - first(rx) + 1) + length(rx) * (k - first(rz))
end

@inline function _face_cell_index_z(i::Int, j::Int, rx::UnitRange{Int}, ry::UnitRange{Int})::Int
    return (i - first(rx) + 1) + length(rx) * (j - first(ry))
end

function _build_patch_neighbors!(
        patch::PhasePatch{ND, FT},
        periodic_v::Bool,
    ) where {ND, FT}
    n_act = patch.n_active
    n_act == 0 && return nothing
    coords = patch.block_coords
    nbrs = patch.neighbors
    fill!(nbrs, Int32(0))

    nvx, nvy, nvz = patch.Nv
    cmap = Dict{NTuple{6, Int32}, Int32}()
    sizehint!(cmap, n_act)
    @inbounds for b in 1:n_act
        cmap[(coords[1, b], coords[2, b], coords[3, b], coords[4, b], coords[5, b], coords[6, b])] = Int32(b)
    end

    @inbounds for b in 1:n_act
        i = coords[1, b]
        j = coords[2, b]
        k = coords[3, b]
        ivx = coords[4, b]
        ivy = coords[5, b]
        ivz = coords[6, b]

        # Spatial neighbors INSIDE the local patch only (0 => patch boundary => use f_bc)
        # 1: +x, 2: -x
        nbrs[1, b] = get(cmap, (i + Int32(1), j, k, ivx, ivy, ivz), Int32(0))
        nbrs[2, b] = get(cmap, (i - Int32(1), j, k, ivx, ivy, ivz), Int32(0))

        v_off = 2
        if ND >= 2
            # 3: +y, 4: -y
            nbrs[3, b] = get(cmap, (i, j + Int32(1), k, ivx, ivy, ivz), Int32(0))
            nbrs[4, b] = get(cmap, (i, j - Int32(1), k, ivx, ivy, ivz), Int32(0))
            v_off = 4
        end
        if ND >= 3
            # 5: +z, 6: -z
            nbrs[5, b] = get(cmap, (i, j, k + Int32(1), ivx, ivy, ivz), Int32(0))
            nbrs[6, b] = get(cmap, (i, j, k - Int32(1), ivx, ivy, ivz), Int32(0))
            v_off = 6
        end

        # Velocity neighbors ±vx, ±vy, ±vz
        ivx_p = ivx < nvx ? ivx + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivx_m = ivx > 1   ? ivx - Int32(1) : (periodic_v ? Int32(nvx) : Int32(0))
        ivx_p > 0 && (nbrs[v_off + 1, b] = get(cmap, (i, j, k, ivx_p, ivy, ivz), Int32(0)))
        ivx_m > 0 && (nbrs[v_off + 2, b] = get(cmap, (i, j, k, ivx_m, ivy, ivz), Int32(0)))

        ivy_p = ivy < nvy ? ivy + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivy_m = ivy > 1   ? ivy - Int32(1) : (periodic_v ? Int32(nvy) : Int32(0))
        ivy_p > 0 && (nbrs[v_off + 3, b] = get(cmap, (i, j, k, ivx, ivy_p, ivz), Int32(0)))
        ivy_m > 0 && (nbrs[v_off + 4, b] = get(cmap, (i, j, k, ivx, ivy_m, ivz), Int32(0)))

        ivz_p = ivz < nvz ? ivz + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivz_m = ivz > 1   ? ivz - Int32(1) : (periodic_v ? Int32(nvz) : Int32(0))
        ivz_p > 0 && (nbrs[v_off + 5, b] = get(cmap, (i, j, k, ivx, ivy, ivz_p), Int32(0)))
        ivz_m > 0 && (nbrs[v_off + 6, b] = get(cmap, (i, j, k, ivx, ivy, ivz_m), Int32(0)))
    end

    # Rebuild cached boundary block lists (O(surface) ghost packing)
    for lst in patch.boundary_blocks
        empty!(lst)
    end
    ilo, ihi = first(patch.rx), last(patch.rx)
    jlo, jhi = first(patch.ry), last(patch.ry)
    klo, khi = first(patch.rz), last(patch.rz)
    @inbounds for b in 1:n_act
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ci == ilo && push!(patch.boundary_blocks[1], b)
        ci == ihi && push!(patch.boundary_blocks[2], b)
        if ND >= 2
            cj == jlo && push!(patch.boundary_blocks[3], b)
            cj == jhi && push!(patch.boundary_blocks[4], b)
        end
        if ND >= 3
            ck == klo && push!(patch.boundary_blocks[5], b)
            ck == khi && push!(patch.boundary_blocks[6], b)
        end
    end
    return nothing
end

function _allocate_f_bc(::Type{FT}, ::Val{ND}, P::Int, Pv::Int, rx, ry, rz, Nv::NTuple{3, Int}) where {ND, FT}
    nf = P^(ND - 1)
    nv_tot = Nv[1] * Nv[2] * Nv[3]
    nx, ny, nz = length(rx), length(ry), length(rz)
    bufs = Array{FT, 6}[]
    # ±x faces (each has ny * nz spatial face cells)
    push!(bufs, zeros(FT, Pv, Pv, Pv, nf, ny * nz, nv_tot))
    push!(bufs, zeros(FT, Pv, Pv, Pv, nf, ny * nz, nv_tot))
    if ND >= 2
        push!(bufs, zeros(FT, Pv, Pv, Pv, nf, nx * nz, nv_tot))
        push!(bufs, zeros(FT, Pv, Pv, Pv, nf, nx * nz, nv_tot))
    end
    if ND >= 3
        push!(bufs, zeros(FT, Pv, Pv, Pv, nf, nx * ny, nv_tot))
        push!(bufs, zeros(FT, Pv, Pv, Pv, nf, nx * ny, nv_tot))
    end
    return bufs
end

function create_phase_patch(
        ::Type{FT},
        gid::Int,
        vbx::AMReX.JlBox,
        grid::DGGrid{ND};
        sparse::Bool = false,
        max_blocks::Int = 0,
        low_storage::Bool = false,
    ) where {ND, FT <: AbstractFloat}
    rx, ry, rz = AMReX.bounds(vbx)
    P, Pv = grid.P, grid.Pv
    nvx, nvy, nvz = grid.Nv
    nx, ny, nz = length(rx), length(ry), length(rz)
    n_dense = nx * ny * nz * nvx * nvy * nvz
    cap = sparse ? (max_blocks > 0 ? max_blocks : n_dense) : n_dense

    n_sp_nodes = P^ND
    f = zeros(FT, Pv, Pv, Pv, n_sp_nodes, cap)
    f0 = zeros(FT, Pv, Pv, Pv, n_sp_nodes, cap)
    rhs = low_storage ? zeros(FT, 0, 0, 0, 0, 0) : zeros(FT, Pv, Pv, Pv, n_sp_nodes, cap)
    coords = zeros(Int32, 6, cap)
    nbrs = zeros(Int32, 2 * (ND + 3), cap)
    f_bc = _allocate_f_bc(FT, Val(ND), P, Pv, rx, ry, rz, grid.Nv)

    n_act = sparse ? 0 : n_dense
    if !sparse
        b = 0
        @inbounds for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx, k in rz, j in ry, i in rx
            b += 1
            coords[1, b] = Int32(i)
            coords[2, b] = Int32(j)
            coords[3, b] = Int32(k)
            coords[4, b] = Int32(ivx)
            coords[5, b] = Int32(ivy)
            coords[6, b] = Int32(ivz)
        end
    end

    bblocks = [Int[] for _ in 1:(2 * ND)]
    patch = PhasePatch{ND, FT}(
        gid, rx, ry, rz, P, Pv, grid.Nv, sparse, n_act, cap,
        f, f0, rhs, coords, nbrs, f_bc, bblocks,
    )
    if !sparse
        _build_patch_neighbors!(patch, grid.periodic_v)
    end
    return patch
end

"""
    PhaseSpaceLevel{ND, FT}

Holds all local `PhasePatch`es on one AMR level (keyed by AMReX `grid_index`),
along with a reusable velocity-chunked AMReX trace `MultiFab` (`nghost = 1`)
that performs inter-patch, periodic, and cross-rank MPI face-trace exchanges
using `AMReX.fill_boundary!`.
"""
mutable struct PhaseSpaceLevel{ND, FT <: AbstractFloat}
    lev::Int
    patches::Dict{Int, PhasePatch{ND, FT}}
    chunk_v::Int
    trace_mf::AMReX.JlMultiFabAllocated
end

function PhaseSpaceLevel(
        ::Type{FT},
        grid::DGGrid{ND},
        lev::Int;
        sparse::Bool = false,
        max_blocks_per_cell::Int = 0,
        low_storage::Bool = false,
        chunk_v::Int = 8,
    ) where {ND, FT <: AbstractFloat}
    ba = AMReX.box_array(grid, lev)
    dm = AMReX.dist_map(grid, lev)
    P, Pv = grid.P, grid.Pv
    nv_tot = prod(grid.Nv)
    cv = max(1, min(chunk_v, nv_tot))

    # Each velocity block in the chunk carries 2 faces (lo=1, hi=P), each with Pv^3 * P^(ND-1) DOFs
    n_face_dofs = Pv^3 * P^(ND - 1)
    ncomp_trace = 2 * cv * n_face_dofs
    trace_mf = AMReX.MultiFab(ba, dm, ncomp_trace, spatial_nghost(grid, 1))
    AMReX.set_val!(trace_mf, 0.0)

    patches = Dict{Int, PhasePatch{ND, FT}}()
    AMReX.each_fab(trace_mf) do mfi, vbx, _
        gid = Int(AMReX.index(mfi))
        rx, ry, rz = AMReX.bounds(vbx)
        ncells = length(rx) * length(ry) * length(rz)
        cap = max_blocks_per_cell > 0 ? ncells * max_blocks_per_cell : 0
        patches[gid] = create_phase_patch(
            FT, gid, vbx, grid;
            sparse = sparse, max_blocks = cap, low_storage = low_storage,
        )
    end

    return PhaseSpaceLevel{ND, FT}(lev, patches, cv, trace_mf)
end

# Extract face node index (1..P^ND) given spatial axis (1=x, 2=y, 3=z), face_a ∈ {1, P},
# and transverse node index s ∈ 1:P^(ND-1).
@inline _vol_node_from_face(::Val{1}, ::Val{1}, face_a::Int, s::Int, P::Int) = face_a
@inline _vol_node_from_face(::Val{2}, ::Val{1}, face_a::Int, s::Int, P::Int) = node_index_2d(face_a, s, P)
@inline _vol_node_from_face(::Val{2}, ::Val{2}, face_a::Int, s::Int, P::Int) = node_index_2d(s, face_a, P)
@inline function _vol_node_from_face(::Val{3}, ::Val{1}, face_a::Int, s::Int, P::Int)
    ay = (s - 1) % P + 1
    az = (s - 1) ÷ P + 1
    return node_index_3d(face_a, ay, az, P)
end
@inline function _vol_node_from_face(::Val{3}, ::Val{2}, face_a::Int, s::Int, P::Int)
    ax = (s - 1) % P + 1
    az = (s - 1) ÷ P + 1
    return node_index_3d(ax, face_a, az, P)
end
@inline function _vol_node_from_face(::Val{3}, ::Val{3}, face_a::Int, s::Int, P::Int)
    ax = (s - 1) % P + 1
    ay = (s - 1) ÷ P + 1
    return node_index_3d(ax, ay, face_a, P)
end

"""
    exchange_vlasov_ghosts!(ps_level, geom, grid; bc_type=:outflow)

Exchange exterior boundary face traces of `f` across all AMReX patches, periodic
boundaries, and MPI ranks using `AMReX.fill_boundary!` on the velocity-chunked
scratch `trace_mf`.
"""
function exchange_vlasov_ghosts!(
        ps::PhaseSpaceLevel{ND, FT},
        geom::AMReX.JlGeometry,
        grid::DGGrid{ND};
        bc_type::Symbol = :outflow,
    ) where {ND, FT}
    P, Pv = grid.P, grid.Pv
    nvx, nvy, nvz = grid.Nv
    nv_tot = nvx * nvy * nvz
    nf = P^(ND - 1)

    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dom_lo = (first(drx), first(dry), first(drz))
    dom_hi = (last(drx), last(dry), last(drz))

    # Fast zero-overhead direct PhasePatch-to-PhasePatch face copy on single MPI rank
    if Int(AMReX.parallel_nprocs()) == 1
        _exchange_vlasov_ghosts_local!(ps, grid, Val(ND), P, Pv, nf, dom_lo, dom_hi, bc_type)
        return nothing
    end

    cv = ps.chunk_v
    n_face_dofs = Pv * Pv * Pv * nf
    hi_offset = cv * n_face_dofs

    # Zero f_bc buffers before filling
    for patch in values(ps.patches)
        for buf in patch.f_bc
            fill!(buf, zero(FT))
        end
    end

    for ax in 1:ND
        _exchange_axis_traces!(
            ps, geom, grid, Val(ND), Val(ax),
            P, Pv, nf, n_face_dofs, hi_offset, cv, nv_tot,
            dom_lo[ax], dom_hi[ax], grid.is_periodic[ax], bc_type,
        )
    end
    return nothing
end

@inline function _find_local_patch(
        patches::Vector{PhasePatch{ND, FT}},
        i::Int, j::Int, k::Int,
    ) where {ND, FT}
    length(patches) == 1 && return patches[1]
    @inbounds for p in patches
        if (i in p.rx) && (j in p.ry) && (k in p.rz)
            return p
        end
    end
    return nothing
end

@inline function _face_cell_for_axis(::Val{1}, ci::Int, cj::Int, ck::Int, rx, ry, rz)
    return _face_cell_index_x(cj, ck, ry, rz)
end
@inline function _face_cell_for_axis(::Val{2}, ci::Int, cj::Int, ck::Int, rx, ry, rz)
    return _face_cell_index_y(ci, ck, rx, rz)
end
@inline function _face_cell_for_axis(::Val{3}, ci::Int, cj::Int, ck::Int, rx, ry, rz)
    return _face_cell_index_z(ci, cj, rx, ry)
end

function _exchange_vlasov_ghosts_local!(
        ps::PhaseSpaceLevel{ND, FT},
        grid::DGGrid{ND},
        vnd::Val{ND},
        P::Int,
        Pv::Int,
        nf::Int,
        dom_lo::NTuple{3, Int},
        dom_hi::NTuple{3, Int},
        bc_type::Symbol,
    ) where {ND, FT}
    patch_list = collect(values(ps.patches))
    any_sparse = any(p -> p.sparse, patch_list)
    all_per = grid.is_periodic[1] && (ND < 2 || grid.is_periodic[2]) && (ND < 3 || grid.is_periodic[3])
    if any_sparse || (!all_per && bc_type !== :outflow)
        for p in patch_list
            for buf in p.f_bc
                fill!(buf, zero(FT))
            end
        end
    end

    for ax in 1:ND
        _exchange_axis_local!(
            patch_list, vnd, Val(ax), P, Pv, nf,
            dom_lo[ax], dom_hi[ax], grid.is_periodic[ax], bc_type,
        )
    end
    return nothing
end

function _exchange_axis_local!(
        patch_list::Vector{PhasePatch{ND, FT}},
        vnd::Val{ND},
        vax::Val{AX},
        P::Int,
        Pv::Int,
        nf::Int,
        dlo::Int,
        dhi::Int,
        is_per::Bool,
        bc_type::Symbol,
    ) where {ND, AX, FT}
    bc_lo_idx = 2 * AX - 1
    bc_hi_idx = 2 * AX
    single_patch = length(patch_list) == 1

    for src in patch_list
        src_lo = AX == 1 ? first(src.rx) : (AX == 2 ? first(src.ry) : first(src.rz))
        src_hi = AX == 1 ? last(src.rx)  : (AX == 2 ? last(src.ry)  : last(src.rz))
        coords = src.block_coords
        f = src.f
        Nv = src.Nv

        # 1. Source lo-face (face_a = 1) -> neighbor's +AX exterior trace (f_bc[bc_hi_idx]),
        #    or own outflow -AX trace if at non-periodic domain lo boundary.
        blist_lo = src.boundary_blocks[bc_lo_idx]
        n_lo = length(blist_lo)
        if n_lo > 0
            if src_lo == dlo && !is_per
                if bc_type === :outflow
                    dst_bc = src.f_bc[bc_lo_idx]
                    rx, ry, rz = src.rx, src.ry, src.rz
                    for idx in 1:n_lo
                        @inbounds begin
                            b = blist_lo[idx]
                            ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
                            iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
                            fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
                            for s in 1:nf
                                sp = _vol_node_from_face(vnd, vax, 1, s, P)
                                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
                                end
                            end
                        end
                    end
                end
            else
                target_ax = (src_lo == dlo && is_per) ? dhi : (src_lo - 1)
                if single_patch
                    dst_bc = src.f_bc[bc_hi_idx]
                    rx, ry, rz = src.rx, src.ry, src.rz
                    for idx in 1:n_lo
                        @inbounds begin
                            b = blist_lo[idx]
                            ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
                            iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
                            fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
                            for s in 1:nf
                                sp = _vol_node_from_face(vnd, vax, 1, s, P)
                                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
                                end
                            end
                        end
                    end
                else
                    for idx in 1:n_lo
                        @inbounds begin
                            b = blist_lo[idx]
                            ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
                            ti = AX == 1 ? target_ax : ci
                            tj = AX == 2 ? target_ax : cj
                            tk = AX == 3 ? target_ax : ck
                            dst = _find_local_patch(patch_list, ti, tj, tk)
                            dst === nothing && continue
                            dst_bc = dst.f_bc[bc_hi_idx]
                            iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
                            fc = _face_cell_for_axis(vax, ti, tj, tk, dst.rx, dst.ry, dst.rz)
                            for s in 1:nf
                                sp = _vol_node_from_face(vnd, vax, 1, s, P)
                                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
                                end
                            end
                        end
                    end
                end
            end
        end

        # 2. Source hi-face (face_a = P) -> neighbor's -AX exterior trace (f_bc[bc_lo_idx]),
        #    or own outflow +AX trace if at non-periodic domain hi boundary.
        blist_hi = src.boundary_blocks[bc_hi_idx]
        n_hi = length(blist_hi)
        if n_hi > 0
            if src_hi == dhi && !is_per
                if bc_type === :outflow
                    dst_bc = src.f_bc[bc_hi_idx]
                    rx, ry, rz = src.rx, src.ry, src.rz
                    for idx in 1:n_hi
                        @inbounds begin
                            b = blist_hi[idx]
                            ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
                            iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
                            fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
                            for s in 1:nf
                                sp = _vol_node_from_face(vnd, vax, P, s, P)
                                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
                                end
                            end
                        end
                    end
                end
            else
                target_ax = (src_hi == dhi && is_per) ? dlo : (src_hi + 1)
                if single_patch
                    dst_bc = src.f_bc[bc_lo_idx]
                    rx, ry, rz = src.rx, src.ry, src.rz
                    for idx in 1:n_hi
                        @inbounds begin
                            b = blist_hi[idx]
                            ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
                            iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
                            fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
                            for s in 1:nf
                                sp = _vol_node_from_face(vnd, vax, P, s, P)
                                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
                                end
                            end
                        end
                    end
                else
                    for idx in 1:n_hi
                        @inbounds begin
                            b = blist_hi[idx]
                            ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
                            ti = AX == 1 ? target_ax : ci
                            tj = AX == 2 ? target_ax : cj
                            tk = AX == 3 ? target_ax : ck
                            dst = _find_local_patch(patch_list, ti, tj, tk)
                            dst === nothing && continue
                            dst_bc = dst.f_bc[bc_lo_idx]
                            iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
                            fc = _face_cell_for_axis(vax, ti, tj, tk, dst.rx, dst.ry, dst.rz)
                            for s in 1:nf
                                sp = _vol_node_from_face(vnd, vax, P, s, P)
                                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _exchange_axis_traces!(
        ps::PhaseSpaceLevel{ND, FT},
        geom::AMReX.JlGeometry,
        grid::DGGrid{ND},
        vnd::Val{ND},
        vax::Val{AX},
        P::Int,
        Pv::Int,
        nf::Int,
        n_face_dofs::Int,
        hi_offset::Int,
        cv::Int,
        nv_tot::Int,
        dlo::Int,
        dhi::Int,
        is_per::Bool,
        bc_type::Symbol,
    ) where {ND, AX, FT}
    tmf = ps.trace_mf
    bc_lo_idx = 2 * AX - 1  # -ax exterior trace
    bc_hi_idx = 2 * AX      # +ax exterior trace
    any_sparse = any(p -> p.sparse, values(ps.patches))

    for v_start in 1:cv:nv_tot
        v_end = min(nv_tot, v_start + cv - 1)

        # Zero trace_mf only when sparse (dense patches overwrite every boundary slot)
        if any_sparse
            AMReX.set_val!(tmf, 0.0)
        end

        # 1. Pack only patch-boundary elements along axis AX using cached boundary_blocks
        AMReX.each_fab(tmf) do mfi, vbx, arr
            gid = Int(AMReX.index(mfi))
            patch = ps.patches[gid]
            coords = patch.block_coords
            f = patch.f
            @inbounds for b in patch.boundary_blocks[bc_lo_idx]
                iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], patch.Nv)
                (v_start <= iv <= v_end) || continue
                ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
                c = (iv - v_start) * n_face_dofs
                for s in 1:nf
                    sp = _vol_node_from_face(vnd, vax, 1, s, P)
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        c += 1
                        arr[ci, cj, ck, c] = Float64(f[β, γ, δ, sp, b])
                    end
                end
            end
            @inbounds for b in patch.boundary_blocks[bc_hi_idx]
                iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], patch.Nv)
                (v_start <= iv <= v_end) || continue
                ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
                c = hi_offset + (iv - v_start) * n_face_dofs
                for s in 1:nf
                    sp = _vol_node_from_face(vnd, vax, P, s, P)
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        c += 1
                        arr[ci, cj, ck, c] = Float64(f[β, γ, δ, sp, b])
                    end
                end
            end
        end

        # 2. AMReX C++ MPI + periodic + multi-patch halo exchange
        AMReX.fill_boundary!(tmf, geom)

        # 3. Unpack ghost cells into each patch's f_bc_lo and f_bc_hi
        AMReX.each_fab(tmf) do mfi, vbx, arr
            gid = Int(AMReX.index(mfi))
            patch = ps.patches[gid]
            rx, ry, rz = patch.rx, patch.ry, patch.rz
            bc_lo = patch.f_bc[bc_lo_idx]
            bc_hi = patch.f_bc[bc_hi_idx]

            @inbounds if AX == 1
                ilo, ihi = first(rx), last(rx)
                need_lo_phys = !is_per && ilo == dlo
                need_hi_phys = !is_per && ihi == dhi
                for k in rz, j in ry
                    fc = _face_cell_index_x(j, k, ry, rz)
                    for iv in v_start:v_end
                        base = (iv - v_start) * n_face_dofs
                        # -x exterior trace comes from ghost cell ilo - 1's hi-face (or physical BC)
                        if need_lo_phys
                            if bc_type === :outflow
                                c = base
                                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    c += 1
                                    bc_lo[β, γ, δ, s, fc, iv] = FT(arr[ilo, j, k, c])
                                end
                            end
                        else
                            c = hi_offset + base
                            for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                c += 1
                                bc_lo[β, γ, δ, s, fc, iv] = FT(arr[ilo - 1, j, k, c])
                            end
                        end
                        # +x exterior trace comes from ghost cell ihi + 1's lo-face (or physical BC)
                        if need_hi_phys
                            if bc_type === :outflow
                                c = hi_offset + base
                                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    c += 1
                                    bc_hi[β, γ, δ, s, fc, iv] = FT(arr[ihi, j, k, c])
                                end
                            end
                        else
                            c = base
                            for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                c += 1
                                bc_hi[β, γ, δ, s, fc, iv] = FT(arr[ihi + 1, j, k, c])
                            end
                        end
                    end
                end
            elseif AX == 2
                jlo, jhi = first(ry), last(ry)
                need_lo_phys = !is_per && jlo == dlo
                need_hi_phys = !is_per && jhi == dhi
                for k in rz, i in rx
                    fc = _face_cell_index_y(i, k, rx, rz)
                    for iv in v_start:v_end
                        base = (iv - v_start) * n_face_dofs
                        if need_lo_phys
                            if bc_type === :outflow
                                c = base
                                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    c += 1
                                    bc_lo[β, γ, δ, s, fc, iv] = FT(arr[i, jlo, k, c])
                                end
                            end
                        else
                            c = hi_offset + base
                            for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                c += 1
                                bc_lo[β, γ, δ, s, fc, iv] = FT(arr[i, jlo - 1, k, c])
                            end
                        end
                        if need_hi_phys
                            if bc_type === :outflow
                                c = hi_offset + base
                                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    c += 1
                                    bc_hi[β, γ, δ, s, fc, iv] = FT(arr[i, jhi, k, c])
                                end
                            end
                        else
                            c = base
                            for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                c += 1
                                bc_hi[β, γ, δ, s, fc, iv] = FT(arr[i, jhi + 1, k, c])
                            end
                        end
                    end
                end
            else # AX == 3
                klo, khi = first(rz), last(rz)
                need_lo_phys = !is_per && klo == dlo
                need_hi_phys = !is_per && khi == dhi
                for j in ry, i in rx
                    fc = _face_cell_index_z(i, j, rx, ry)
                    for iv in v_start:v_end
                        base = (iv - v_start) * n_face_dofs
                        if need_lo_phys
                            if bc_type === :outflow
                                c = base
                                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    c += 1
                                    bc_lo[β, γ, δ, s, fc, iv] = FT(arr[i, j, klo, c])
                                end
                            end
                        else
                            c = hi_offset + base
                            for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                c += 1
                                bc_lo[β, γ, δ, s, fc, iv] = FT(arr[i, j, klo - 1, c])
                            end
                        end
                        if need_hi_phys
                            if bc_type === :outflow
                                c = hi_offset + base
                                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                    c += 1
                                    bc_hi[β, γ, δ, s, fc, iv] = FT(arr[i, j, khi, c])
                                end
                            end
                        else
                            c = base
                            for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                c += 1
                                bc_hi[β, γ, δ, s, fc, iv] = FT(arr[i, j, khi + 1, c])
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# ==============================================================================
# Per-Patch Block-Sparse Velocity Space Management
# ==============================================================================

"""
    active_block_ratio(ps::PhaseSpaceLevel, grid::DGGrid) -> Float64

Global fraction of active phase-space blocks relative to a full dense grid on `ps.lev`.
"""
function active_block_ratio(ps::PhaseSpaceLevel{ND}, grid::DGGrid{ND})::Float64 where {ND}
    loc_act = Int64(0)
    for p in values(ps.patches)
        loc_act += Int64(p.n_active)
    end
    glob_act = Int64(AMReX.parallel_reduce_sum_long(loc_act))
    total_dense = total_spatial_cells(grid, ps.lev) * prod(grid.Nv)
    return glob_act / total_dense
end

function _compact_patch!(patch::PhasePatch{ND, FT}, keep::Vector{Int}, periodic_v::Bool) where {ND, FT}
    n_new = length(keep)
    if n_new == 0
        patch.n_active = 0
        return nothing
    end
    if keep != collect(1:n_new)
        f_new = zeros(FT, size(patch.f)...)
        f0_new = zeros(FT, size(patch.f0)...)
        c_new = zeros(Int32, 6, patch.max_blocks)
        @inbounds for (dst, src) in enumerate(keep)
            f_new[:, :, :, :, dst] .= @view patch.f[:, :, :, :, src]
            f0_new[:, :, :, :, dst] .= @view patch.f0[:, :, :, :, src]
            c_new[:, dst] .= @view patch.block_coords[:, src]
        end
        copyto!(patch.f, f_new)
        copyto!(patch.f0, f0_new)
        copyto!(patch.block_coords, c_new)
    end
    patch.n_active = n_new
    _build_patch_neighbors!(patch, periodic_v)
    return nothing
end

"""
    activate_halo_blocks!(ps::PhaseSpaceLevel, grid::DGGrid; f_spawn=1e-7) -> Int

Inspect velocity-face traces of active blocks in every local patch and activate
adjacent velocity blocks whenever any face value exceeds `f_spawn`.
"""
function activate_halo_blocks!(
        ps::PhaseSpaceLevel{ND, FT},
        grid::DGGrid{ND};
        f_spawn::Real = 1.0e-7,
    )::Int where {ND, FT}
    nvx, nvy, nvz = grid.Nv
    Pv = grid.Pv
    thresh = FT(f_spawn)
    total_spawned = 0

    for patch in values(ps.patches)
        patch.sparse || continue
        n_act = patch.n_active
        n_act == 0 && continue
        coords = patch.block_coords
        nbrs = patch.neighbors
        f = patch.f
        v_off = 2 * ND

        active_set = Set{NTuple{6, Int32}}()
        sizehint!(active_set, n_act)
        @inbounds for b in 1:n_act
            push!(active_set, (coords[1, b], coords[2, b], coords[3, b], coords[4, b], coords[5, b], coords[6, b]))
        end

        reqs = Set{NTuple{6, Int32}}()
        @inbounds for b in 1:n_act
            ci, cj, ck = coords[1, b], coords[2, b], coords[3, b]
            ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]

            if nbrs[v_off + 1, b] == 0 && ivx < nvx && maximum(@view f[Pv, :, :, :, b]) > thresh
                t = (ci, cj, ck, ivx + Int32(1), ivy, ivz)
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs[v_off + 2, b] == 0 && ivx > 1 && maximum(@view f[1, :, :, :, b]) > thresh
                t = (ci, cj, ck, ivx - Int32(1), ivy, ivz)
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs[v_off + 3, b] == 0 && ivy < nvy && maximum(@view f[:, Pv, :, :, b]) > thresh
                t = (ci, cj, ck, ivx, ivy + Int32(1), ivz)
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs[v_off + 4, b] == 0 && ivy > 1 && maximum(@view f[:, 1, :, :, b]) > thresh
                t = (ci, cj, ck, ivx, ivy - Int32(1), ivz)
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs[v_off + 5, b] == 0 && ivz < nvz && maximum(@view f[:, :, Pv, :, b]) > thresh
                t = (ci, cj, ck, ivx, ivy, ivz + Int32(1))
                t ∉ active_set && push!(reqs, t)
            end
            if nbrs[v_off + 6, b] == 0 && ivz > 1 && maximum(@view f[:, :, 1, :, b]) > thresh
                t = (ci, cj, ck, ivx, ivy, ivz - Int32(1))
                t ∉ active_set && push!(reqs, t)
            end
        end

        isempty(reqs) && continue
        avail = patch.max_blocks - n_act
        avail <= 0 && continue
        added = 0
        for t in reqs
            added >= avail && break
            added += 1
            bn = n_act + added
            for d in 1:6
                coords[d, bn] = t[d]
            end
            fill!(@view(f[:, :, :, :, bn]), zero(FT))
            fill!(@view(patch.f0[:, :, :, :, bn]), zero(FT))
        end
        patch.n_active = n_act + added
        _build_patch_neighbors!(patch, grid.periodic_v)
        total_spawned += added
    end
    return total_spawned
end

"""
    prune_empty_blocks!(ps::PhaseSpaceLevel, grid::DGGrid; f_prune=1e-9) -> Int

Remove blocks in sparse patches whose peak and all active neighbor peaks are below `f_prune`.
"""
function prune_empty_blocks!(
        ps::PhaseSpaceLevel{ND, FT},
        grid::DGGrid{ND};
        f_prune::Real = 1.0e-9,
    )::Int where {ND, FT}
    thresh = FT(f_prune)
    total_pruned = 0
    ndirs = 2 * (ND + 3)

    for patch in values(ps.patches)
        patch.sparse || continue
        n_act = patch.n_active
        n_act == 0 && continue
        peaks = Vector{FT}(undef, n_act)
        @inbounds for b in 1:n_act
            peaks[b] = maximum(@view patch.f[:, :, :, :, b])
        end
        keep = Int[]
        sizehint!(keep, n_act)
        @inbounds for b in 1:n_act
            if peaks[b] >= thresh
                push!(keep, b)
            else
                has_hot_nbr = false
                for d in 1:ndirs
                    nb = Int(patch.neighbors[d, b])
                    if nb > 0 && peaks[nb] >= thresh
                        has_hot_nbr = true
                        break
                    end
                end
                has_hot_nbr && push!(keep, b)
            end
        end
        n_pruned = n_act - length(keep)
        if n_pruned > 0
            _compact_patch!(patch, keep, grid.periodic_v)
            total_pruned += n_pruned
        end
    end
    return total_pruned
end
