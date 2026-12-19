# ==============================================================================
# Per-Patch Contiguous Phase-Space Storage & AMReX Face-Trace Halo Exchange
# ==============================================================================

@inline _is_gpu_backend(::KernelAbstractions.CPU)::Bool = false
@inline _is_gpu_backend(::KernelAbstractions.Backend)::Bool = true
@inline _is_gpu_backend(::Any)::Bool = false

"""
    PhasePatch{ND, FT, B, A5, A6, M32, VI}

Contiguous phase-space storage owned by a single local AMReX FAB (patch).
Spatial elements in the patch have 0-based AMReX box bounds `(rx, ry, rz)`.
Each active phase-space element `b ∈ 1:n_active` stores `(Pv, Pv, Pv, P^ND)`
nodal values in `f[:, :, :, :, b]` with velocity index `β` (`vx`) stride-1 for
coalesced vector/GPU access.

Interior spatial neighbors are indexed directly in `neighbors[1:(2*ND), b]`.
When a neighbor lies outside the local patch (`neighbors[dir, b] == 0`), the
Vlasov kernel reads the exterior face trace from `f_bc[dir]`, which is populated
by `exchange_vlasov_ghosts!` via AMReX `fill_boundary!`.
"""
mutable struct PhasePatch{
        ND,
        FT <: AbstractFloat,
        B <: KernelAbstractions.Backend,
        A5 <: AbstractArray{FT, 5},
        A6 <: AbstractArray{FT, 6},
        M32 <: AbstractMatrix{Int32},
        VI <: AbstractVector{Int},
    }
    const gid::Int
    const rx::UnitRange{Int}
    const ry::UnitRange{Int}
    const rz::UnitRange{Int}
    const P::Int
    const Pv::Int
    const Nv::NTuple{3, Int}
    const sparse::Bool
    n_active::Int
    max_blocks::Int
    const growth_factor::Float64
    f::A5              # (Pv, Pv, Pv, P^ND, max_blocks)
    f0::A5             # (Pv, Pv, Pv, P^ND, max_blocks)
    rhs::A5            # (Pv, Pv, Pv, P^ND, max_blocks) or empty if low_storage
    block_coords::M32  # (6, max_blocks): (i, j, k, ivx, ivy, ivz)
    neighbors::M32     # (2*(ND+3), max_blocks): (±x[,±y[,±z]], ±vx, ±vy, ±vz)
    # Exterior face trace buffers for patch boundaries:
    # 1D: (xm, xp), 2D: (xm, xp, ym, yp), 3D: (xm, xp, ym, yp, zm, zp)
    # Shape: (Pv, Pv, Pv, P^(ND-1), n_face_spatial_cells, Nvx*Nvy*Nvz)
    const f_bc::Vector{A6}
    # Cached lists of active block indices touching lo/hi faces along each spatial axis:
    # boundary_blocks[2*ax - 1] => blocks at plo, boundary_blocks[2*ax] => blocks at phi
    const boundary_blocks::Vector{VI}
    # Cached per-cell CSR index over active blocks (1-based cell index -> slice in cell_blocks)
    const cell_offsets::VI
    cell_blocks::VI
    const backend::B
end

function PhasePatch{ND, FT}(
        gid::Int,
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        P::Int,
        Pv::Int,
        Nv::NTuple{3, Int},
        sparse::Bool,
        n_active::Int,
        max_blocks::Int,
        growth_factor::Float64,
        f::Array{FT, 5},
        f0::Array{FT, 5},
        rhs::Array{FT, 5},
        block_coords::Matrix{Int32},
        neighbors::Matrix{Int32},
        f_bc::Vector{Array{FT, 6}},
        boundary_blocks::Vector{Vector{Int}},
        cell_offsets::Vector{Int},
        cell_blocks::Vector{Int},
    ) where {ND, FT <: AbstractFloat}
    return PhasePatch{ND, FT, KernelAbstractions.CPU, Array{FT, 5}, Array{FT, 6}, Matrix{Int32}, Vector{Int}}(
        gid, rx, ry, rz, P, Pv, Nv, sparse, n_active, max_blocks, growth_factor,
        f, f0, rhs, block_coords, neighbors, f_bc, boundary_blocks, cell_offsets, cell_blocks,
        KernelAbstractions.CPU(),
    )
end

@inline _is_gpu_patch(p::PhasePatch)::Bool = _is_gpu_backend(p.backend)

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

"""
    rebuild_csr!(patch::PhasePatch)

Rebuild the per-cell CSR index `(cell_offsets, cell_blocks)` over `1:patch.n_active`
in O(`n_active` + `n_cells`) time with zero dictionary allocations.
"""
function _rebuild_csr_host!(
        offsets::Vector{Int},
        blocks::Vector{Int},
        coords::AbstractMatrix{Int32},
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        n_act::Int,
    )
    nx = length(rx)
    ny = length(ry)
    ilo = first(rx)
    jlo = first(ry)
    klo = first(rz)
    n_cells = nx * ny * length(rz)

    @inbounds for c in 1:(n_cells + 1)
        offsets[c] = 0
    end
    if n_act == 0
        @inbounds for c in 1:(n_cells + 1)
            offsets[c] = 1
        end
        empty!(blocks)
        return nothing
    end

    @inbounds for b in 1:n_act
        ic = (Int(coords[1, b]) - ilo) + nx * ((Int(coords[2, b]) - jlo) + ny * (Int(coords[3, b]) - klo)) + 1
        offsets[ic + 1] += 1
    end
    offsets[1] = 1
    @inbounds for c in 1:n_cells
        offsets[c + 1] += offsets[c]
    end
    resize!(blocks, n_act)
    @inbounds for b in 1:n_act
        ic = (Int(coords[1, b]) - ilo) + nx * ((Int(coords[2, b]) - jlo) + ny * (Int(coords[3, b]) - klo)) + 1
        pos = offsets[ic]
        blocks[pos] = b
        offsets[ic] = pos + 1
    end
    @inbounds for c in n_cells:-1:2
        offsets[c] = offsets[c - 1]
    end
    offsets[1] = 1
    return nothing
end

function rebuild_csr!(patch::PhasePatch)
    if !_is_gpu_patch(patch)
        _rebuild_csr_host!(
            patch.cell_offsets, patch.cell_blocks, patch.block_coords,
            patch.rx, patch.ry, patch.rz, patch.n_active,
        )
        return nothing
    end
    n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
    offsets_h = Vector{Int}(undef, n_cells + 1)
    blocks_h = Int[]
    coords_h = patch.n_active > 0 ? Array(@view(patch.block_coords[:, 1:patch.n_active])) : zeros(Int32, 6, 0)
    _rebuild_csr_host!(offsets_h, blocks_h, coords_h, patch.rx, patch.ry, patch.rz, patch.n_active)
    copyto!(patch.cell_offsets, offsets_h)
    patch.cell_blocks = Adapt.adapt(patch.backend, blocks_h)
    return nothing
end

"""
    ensure_patch_capacity!(patch::PhasePatch, required::Int; growth_factor=patch.growth_factor) -> PhasePatch

Grow `patch`'s block capacity in place when `required > patch.max_blocks`, preserving all
`1:patch.n_active` block data and coordinates. Handles `low_storage = true` (empty `rhs`).
"""
function ensure_patch_capacity!(
        patch::PhasePatch{ND, FT},
        required::Int;
        growth_factor::Float64 = patch.growth_factor,
    ) where {ND, FT}
    required <= patch.max_blocks && return patch
    n_dense = length(patch.rx) * length(patch.ry) * length(patch.rz) * prod(patch.Nv)
    required <= n_dense || throw(
        ArgumentError(
            "Requested phase block capacity $required exceeds dense patch block count $n_dense",
        )
    )
    new_cap = min(n_dense, max(required, ceil(Int, max(patch.max_blocks, 1) * growth_factor)))
    n_act = patch.n_active
    n_sp_nodes = patch.P^ND
    Pv = patch.Pv
    b = patch.backend
    is_gpu = _is_gpu_patch(patch)

    f_new = is_gpu ? KernelAbstractions.zeros(b, FT, Pv, Pv, Pv, n_sp_nodes, new_cap) : zeros(FT, Pv, Pv, Pv, n_sp_nodes, new_cap)
    f0_new = is_gpu ? KernelAbstractions.zeros(b, FT, Pv, Pv, Pv, n_sp_nodes, new_cap) : zeros(FT, Pv, Pv, Pv, n_sp_nodes, new_cap)
    c_new = is_gpu ? KernelAbstractions.zeros(b, Int32, 6, new_cap) : zeros(Int32, 6, new_cap)
    nbrs_new = is_gpu ? KernelAbstractions.zeros(b, Int32, 2 * (ND + 3), new_cap) : zeros(Int32, 2 * (ND + 3), new_cap)

    if n_act > 0
        copyto!(@view(f_new[:, :, :, :, 1:n_act]), @view(patch.f[:, :, :, :, 1:n_act]))
        copyto!(@view(f0_new[:, :, :, :, 1:n_act]), @view(patch.f0[:, :, :, :, 1:n_act]))
        copyto!(@view(c_new[:, 1:n_act]), @view(patch.block_coords[:, 1:n_act]))
        copyto!(@view(nbrs_new[:, 1:n_act]), @view(patch.neighbors[:, 1:n_act]))
    end
    if !isempty(patch.rhs)
        rhs_new = is_gpu ? KernelAbstractions.zeros(b, FT, Pv, Pv, Pv, n_sp_nodes, new_cap) : zeros(FT, Pv, Pv, Pv, n_sp_nodes, new_cap)
        n_act > 0 && copyto!(@view(rhs_new[:, :, :, :, 1:n_act]), @view(patch.rhs[:, :, :, :, 1:n_act]))
        patch.rhs = rhs_new
    end

    patch.f = f_new
    patch.f0 = f0_new
    patch.block_coords = c_new
    patch.neighbors = nbrs_new
    patch.max_blocks = new_cap
    return patch
end

function _build_neighbors_host!(
        ::Val{ND},
        coords::AbstractMatrix{Int32},
        nbrs::AbstractMatrix{Int32},
        bblocks::Vector{Vector{Int}},
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        Nv::NTuple{3, Int},
        n_act::Int,
        periodic_v::Bool,
    ) where {ND}
    for lst in bblocks
        empty!(lst)
    end
    if n_act == 0
        return nothing
    end
    fill!(nbrs, Int32(0))

    nvx, nvy, nvz = Nv
    ilo = Int32(first(rx)); ihi = Int32(last(rx))
    jlo = Int32(first(ry)); jhi = Int32(last(ry))
    klo = Int32(first(rz)); khi = Int32(last(rz))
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

        nbrs[1, b] = i == ihi ? Int32(-1) : get(cmap, (i + Int32(1), j, k, ivx, ivy, ivz), Int32(0))
        nbrs[2, b] = i == ilo ? Int32(-1) : get(cmap, (i - Int32(1), j, k, ivx, ivy, ivz), Int32(0))

        v_off = 2
        if ND >= 2
            nbrs[3, b] = j == jhi ? Int32(-1) : get(cmap, (i, j + Int32(1), k, ivx, ivy, ivz), Int32(0))
            nbrs[4, b] = j == jlo ? Int32(-1) : get(cmap, (i, j - Int32(1), k, ivx, ivy, ivz), Int32(0))
            v_off = 4
        end
        if ND >= 3
            nbrs[5, b] = k == khi ? Int32(-1) : get(cmap, (i, j, k + Int32(1), ivx, ivy, ivz), Int32(0))
            nbrs[6, b] = k == klo ? Int32(-1) : get(cmap, (i, j, k - Int32(1), ivx, ivy, ivz), Int32(0))
            v_off = 6
        end

        ivx_p = ivx < nvx ? ivx + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivx_m = ivx > 1 ? ivx - Int32(1) : (periodic_v ? Int32(nvx) : Int32(0))
        ivx_p > 0 && (nbrs[v_off + 1, b] = get(cmap, (i, j, k, ivx_p, ivy, ivz), Int32(0)))
        ivx_m > 0 && (nbrs[v_off + 2, b] = get(cmap, (i, j, k, ivx_m, ivy, ivz), Int32(0)))

        ivy_p = ivy < nvy ? ivy + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivy_m = ivy > 1 ? ivy - Int32(1) : (periodic_v ? Int32(nvy) : Int32(0))
        ivy_p > 0 && (nbrs[v_off + 3, b] = get(cmap, (i, j, k, ivx, ivy_p, ivz), Int32(0)))
        ivy_m > 0 && (nbrs[v_off + 4, b] = get(cmap, (i, j, k, ivx, ivy_m, ivz), Int32(0)))

        ivz_p = ivz < nvz ? ivz + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivz_m = ivz > 1 ? ivz - Int32(1) : (periodic_v ? Int32(nvz) : Int32(0))
        ivz_p > 0 && (nbrs[v_off + 5, b] = get(cmap, (i, j, k, ivx, ivy, ivz_p), Int32(0)))
        ivz_m > 0 && (nbrs[v_off + 6, b] = get(cmap, (i, j, k, ivx, ivy, ivz_m), Int32(0)))
    end

    @inbounds for b in 1:n_act
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ci == Int(ilo) && push!(bblocks[1], b)
        ci == Int(ihi) && push!(bblocks[2], b)
        if ND >= 2
            cj == Int(jlo) && push!(bblocks[3], b)
            cj == Int(jhi) && push!(bblocks[4], b)
        end
        if ND >= 3
            ck == Int(klo) && push!(bblocks[5], b)
            ck == Int(khi) && push!(bblocks[6], b)
        end
    end
    return nothing
end

function _build_patch_neighbors!(
        patch::PhasePatch{ND, FT},
        periodic_v::Bool,
    ) where {ND, FT}
    n_act = patch.n_active
    if !_is_gpu_patch(patch)
        _build_neighbors_host!(
            Val(ND), patch.block_coords, patch.neighbors, patch.boundary_blocks,
            patch.rx, patch.ry, patch.rz, patch.Nv, n_act, periodic_v,
        )
        rebuild_csr!(patch)
        return nothing
    end
    b = patch.backend
    n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
    coords_h = n_act > 0 ? Array(@view(patch.block_coords[:, 1:n_act])) : zeros(Int32, 6, 0)
    nbrs_h = zeros(Int32, 2 * (ND + 3), n_act)
    bblocks_h = [Int[] for _ in 1:(2 * ND)]
    _build_neighbors_host!(
        Val(ND), coords_h, nbrs_h, bblocks_h,
        patch.rx, patch.ry, patch.rz, patch.Nv, n_act, periodic_v,
    )
    if n_act > 0
        copyto!(@view(patch.neighbors[:, 1:n_act]), Adapt.adapt(b, nbrs_h))
    end
    for d in 1:(2 * ND)
        patch.boundary_blocks[d] = Adapt.adapt(b, bblocks_h[d])
    end
    offsets_h = Vector{Int}(undef, n_cells + 1)
    blocks_h = Int[]
    _rebuild_csr_host!(offsets_h, blocks_h, coords_h, patch.rx, patch.ry, patch.rz, n_act)
    copyto!(patch.cell_offsets, offsets_h)
    patch.cell_blocks = Adapt.adapt(b, blocks_h)
    return nothing
end

function _allocate_f_bc(::Type{FT}, ::Val{ND}, P::Int, Pv::Int, rx, ry, rz, Nv::NTuple{3, Int}; backend::KernelAbstractions.Backend = KernelAbstractions.CPU()) where {ND, FT}
    nf = P^(ND - 1)
    nv_tot = Nv[1] * Nv[2] * Nv[3]
    nx, ny, nz = length(rx), length(ry), length(rz)
    is_gpu = _is_gpu_backend(backend)
    mk(a, b, c, d, e, f) = is_gpu ? KernelAbstractions.zeros(backend, FT, a, b, c, d, e, f) : zeros(FT, a, b, c, d, e, f)
    f1 = mk(Pv, Pv, Pv, nf, ny * nz, nv_tot)
    f2 = mk(Pv, Pv, Pv, nf, ny * nz, nv_tot)
    bufs = typeof(f1)[f1, f2]
    if ND >= 2
        push!(bufs, mk(Pv, Pv, Pv, nf, nx * nz, nv_tot))
        push!(bufs, mk(Pv, Pv, Pv, nf, nx * nz, nv_tot))
    end
    if ND >= 3
        push!(bufs, mk(Pv, Pv, Pv, nf, nx * ny, nv_tot))
        push!(bufs, mk(Pv, Pv, Pv, nf, nx * ny, nv_tot))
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
        sparse_growth_factor::Real = 1.5,
        backend::B = KernelAbstractions.CPU(),
    ) where {ND, FT <: AbstractFloat, B <: KernelAbstractions.Backend}
    gf = Float64(sparse_growth_factor)
    gf > 1.0 || throw(ArgumentError("sparse_growth_factor must be > 1.0, got $sparse_growth_factor"))
    rx, ry, rz = AMReX.bounds(vbx)
    P, Pv = grid.P, grid.Pv
    nvx, nvy, nvz = grid.Nv
    nx, ny, nz = length(rx), length(ry), length(rz)
    n_dense = nx * ny * nz * nvx * nvy * nvz
    cap = sparse ? (max_blocks > 0 ? min(max_blocks, n_dense) : n_dense) : n_dense
    is_gpu = _is_gpu_backend(backend)

    n_sp_nodes = P^ND
    f = is_gpu ? KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, n_sp_nodes, cap) : zeros(FT, Pv, Pv, Pv, n_sp_nodes, cap)
    f0 = is_gpu ? KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, n_sp_nodes, cap) : zeros(FT, Pv, Pv, Pv, n_sp_nodes, cap)
    rhs = low_storage ?
        (is_gpu ? KernelAbstractions.zeros(backend, FT, 0, 0, 0, 0, 0) : zeros(FT, 0, 0, 0, 0, 0)) :
        (is_gpu ? KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, n_sp_nodes, cap) : zeros(FT, Pv, Pv, Pv, n_sp_nodes, cap))
    coords_h = zeros(Int32, 6, cap)
    f_bc = _allocate_f_bc(FT, Val(ND), P, Pv, rx, ry, rz, grid.Nv; backend = backend)

    n_act = sparse ? 0 : n_dense
    if !sparse
        b = 0
        @inbounds for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx, k in rz, j in ry, i in rx
            b += 1
            coords_h[1, b] = Int32(i)
            coords_h[2, b] = Int32(j)
            coords_h[3, b] = Int32(k)
            coords_h[4, b] = Int32(ivx)
            coords_h[5, b] = Int32(ivy)
            coords_h[6, b] = Int32(ivz)
        end
    end

    coords = is_gpu ? Adapt.adapt(backend, coords_h) : coords_h
    nbrs = is_gpu ? KernelAbstractions.zeros(backend, Int32, 2 * (ND + 3), cap) : zeros(Int32, 2 * (ND + 3), cap)
    b0 = is_gpu ? Adapt.adapt(backend, Int[]) : Int[]
    bblocks = typeof(b0)[is_gpu ? Adapt.adapt(backend, Int[]) : Int[] for _ in 1:(2 * ND)]
    offsets_h = ones(Int, nx * ny * nz + 1)
    cell_offsets = is_gpu ? Adapt.adapt(backend, offsets_h) : offsets_h
    cell_blocks = b0

    patch = PhasePatch{ND, FT, B, typeof(f), typeof(f_bc[1]), typeof(coords), typeof(cell_offsets)}(
        gid, rx, ry, rz, P, Pv, grid.Nv, sparse, n_act, cap, gf,
        f, f0, rhs, coords, nbrs, f_bc, bblocks, cell_offsets, cell_blocks, backend,
    )
    if !sparse
        _build_patch_neighbors!(patch, grid.periodic_v)
    end
    return patch
end

struct MPISendFace{FT <: AbstractFloat, A6 <: AbstractArray{FT, 6}}
    src_gid::Int
    peer_rank::Cint
    ax::Int
    src_side::Int         # 1 = lo face (face_a=1), 2 = hi face (face_a=P)
    tag::Cint
    full_face::Bool       # true => fc_to_slot[fc] == fc for all face cells
    fc_to_slot::Vector{Int}
    n_cells::Int
    buf::A6               # (Pv, Pv, Pv, nf, n_cells, nv_tot)
end

struct MPIRecvFace{FT <: AbstractFloat, A6 <: AbstractArray{FT, 6}}
    dst_gid::Int
    peer_rank::Cint
    ax::Int
    dst_side::Int         # 1 = bc_lo (2*ax-1), 2 = bc_hi (2*ax)
    tag::Cint
    direct::Bool          # true => MPI_Irecv writes directly into dst_patch.f_bc[bc_idx]
    dst_fc::Vector{Int}   # face-cell indices in dst_patch.f_bc[bc_idx] when !direct
    buf::A6               # empty when direct, else (Pv, Pv, Pv, nf, length(dst_fc), nv_tot)
end

struct MPIGhostPlan{FT <: AbstractFloat, A6 <: AbstractArray{FT, 6}}
    sends::Vector{MPISendFace{FT, A6}}
    recvs::Vector{MPIRecvFace{FT, A6}}
    reqs::AMReX.MPIRequestBuffer
end

"""
    PhaseSpaceLevel{ND, FT, PP, MP}

Holds all local `PhasePatch`es on one AMR level (keyed by AMReX `grid_index`),
along with a precomputed `MPIGhostPlan` for direct face-only non-blocking MPI
exchanges (`MPI_Irecv`/`MPI_Isend`/`MPI_Waitall`) overlapped with multi-threaded /
GPU intra-rank face copies.
"""
struct PhaseSpaceLevel{ND, FT <: AbstractFloat, PP <: PhasePatch{ND, FT}, MP}
    lev::Int
    patches::Dict{Int, PP}
    patch_list::Vector{PP}
    chunk_v::Int
    mpi_plan::MP
end

function _build_mpi_ghost_plan(
        ::Type{FT},
        grid::DGGrid{ND},
        lev::Int,
        ba::AMReX.JlBoxArray,
        dm::AMReX.JlDistributionMapping,
        patches::Dict{Int, PP},
        ::Type{A6} = Array{FT, 6},
    ) where {ND, FT <: AbstractFloat, PP <: PhasePatch{ND, FT}, A6 <: AbstractArray{FT, 6}}
    nprocs = Int(AMReX.parallel_nprocs())
    nprocs <= 1 && return nothing

    myproc = Int(AMReX.parallel_myproc())
    n_boxes = Int(AMReX.size(ba))
    P, Pv = grid.P, grid.Pv
    nf = ND == 1 ? 1 : P^(ND - 1)
    nv_tot = prod(grid.Nv)

    geom = AMReX.geometry(grid, lev)
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dom_lo = (first(drx), first(dry), first(drz))
    dom_hi = (last(drx), last(dry), last(drz))

    # Cache all global box bounds and owning MPI ranks (0-based gid)
    boxes = Vector{NTuple{3, UnitRange{Int}}}(undef, n_boxes)
    ranks = Vector{Int}(undef, n_boxes)
    for g in 0:(n_boxes - 1)
        bx = AMReX.get_box(ba, Int64(g))
        boxes[g + 1] = AMReX.bounds(bx)
        ranks[g + 1] = Int(AMReX.get_rank(dm, Int64(g)))
    end

    sends = MPISendFace{FT, Array{FT, 6}}[]
    recvs = MPIRecvFace{FT, Array{FT, 6}}[]

    for ax in 1:ND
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
                        buf = zeros(FT, Pv, Pv, Pv, nf, n_ov, nv_tot)
                        push!(sends, MPISendFace{FT, Array{FT, 6}}(sg, Cint(dr), ax, src_side, tag, full, fc_to_slot, n_ov, buf))
                    else
                        # dr == myproc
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
                        buf = direct ? zeros(FT, 0, 0, 0, 0, 0, 0) : zeros(FT, Pv, Pv, Pv, nf, n_ov, nv_tot)
                        push!(recvs, MPIRecvFace{FT, Array{FT, 6}}(dg, Cint(sr), ax, dst_side, tag, direct, dst_fc, buf))
                    end
                end
            end
        end
    end

    reqs = AMReX.MPIRequestBuffer(length(sends) + length(recvs))
    return MPIGhostPlan{FT, Array{FT, 6}}(sends, recvs, reqs)
end

function PhaseSpaceLevel(
        ::Type{FT},
        grid::DGGrid{ND},
        lev::Int;
        sparse::Bool = false,
        max_blocks_per_cell::Int = 0,
        sparse_growth_factor::Real = 1.5,
        low_storage::Bool = false,
        chunk_v::Int = 8,
        backend::KernelAbstractions.Backend = KernelAbstractions.CPU(),
    ) where {ND, FT <: AbstractFloat}
    ba = AMReX.box_array(grid, lev)
    dm = AMReX.dist_map(grid, lev)
    nv_tot = prod(grid.Nv)
    cv = max(1, min(chunk_v, nv_tot))

    myproc = Int(AMReX.parallel_myproc())
    n_boxes = Int(AMReX.size(ba))
    patch_pairs = Pair{Int, PhasePatch{ND, FT}}[]
    first_patch = nothing
    for g in 0:(n_boxes - 1)
        Int(AMReX.get_rank(dm, Int64(g))) == myproc || continue
        vbx = AMReX.get_box(ba, Int64(g))
        rx, ry, rz = AMReX.bounds(vbx)
        ncells = length(rx) * length(ry) * length(rz)
        cap = max_blocks_per_cell > 0 ? min(ncells * max_blocks_per_cell, ncells * nv_tot) : 0
        p = create_phase_patch(
            FT, g, vbx, grid;
            sparse = sparse, max_blocks = cap, low_storage = low_storage,
            sparse_growth_factor = sparse_growth_factor, backend = backend,
        )
        if first_patch === nothing
            first_patch = p
        end
        push!(patch_pairs, g => p)
    end

    PP = if first_patch !== nothing
        typeof(first_patch)
    else
        sample_box = AMReX.get_box(ba, Int64(0))
        typeof(
            create_phase_patch(
                FT, 0, sample_box, grid;
                sparse = true, max_blocks = 0, low_storage = low_storage,
                sparse_growth_factor = sparse_growth_factor, backend = backend,
            )
        )
    end
    patches = Dict{Int, PP}()
    patch_list = PP[]
    sizehint!(patches, length(patch_pairs))
    sizehint!(patch_list, length(patch_pairs))
    for (g, p) in patch_pairs
        pt = p::PP
        patches[g] = pt
        push!(patch_list, pt)
    end

    mpi_plan = _build_mpi_ghost_plan(FT, grid, lev, ba, dm, patches)
    return PhaseSpaceLevel{ND, FT, PP, typeof(mpi_plan)}(lev, patches, patch_list, cv, mpi_plan)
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
boundaries, and MPI ranks using multi-threaded intra-rank face copies overlapped
with direct face-only non-blocking MPI (`MPI_Irecv`/`MPI_Isend`/`MPI_Waitall`).
"""
function exchange_vlasov_ghosts!(
        ps::PhaseSpaceLevel{ND, FT},
        geom::AMReX.JlGeometry,
        grid::DGGrid{ND};
        bc_type::Symbol = :outflow,
    ) where {ND, FT}
    if _is_gpu_ps(ps)
        return _gpu_exchange_vlasov_ghosts!(ps, geom, grid; bc_type = bc_type)
    end
    P, Pv = grid.P, grid.Pv
    nf = ND == 1 ? 1 : P^(ND - 1)

    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dom_lo = (first(drx), first(dry), first(drz))
    dom_hi = (last(drx), last(dry), last(drz))

    plan = ps.mpi_plan
    if plan === nothing || (isempty(plan.sends) && isempty(plan.recvs))
        _exchange_vlasov_ghosts_local!(ps, grid, Val(ND), P, Pv, nf, dom_lo, dom_hi, bc_type, true)
        return nothing
    end

    # Multi-rank MPI path:
    # 1. Post non-blocking MPI_Irecv for all incoming remote faces (zero-copy into f_bc when direct)
    # 2. Pack remote send buffers in parallel and post non-blocking MPI_Isend
    # 3. Overlap intra-rank local + periodic + outflow face copies while MPI messages are in flight
    # 4. MPI_Waitall + unpack any partial-face recvs
    reqs = AMReX.ensure_requests!(plan.reqs, length(plan.recvs) + length(plan.sends))
    sends = plan.sends
    recvs = plan.recvs
    patches = ps.patches
    patch_list = ps.patch_list

    # Zero f_bc buffers on sparse patches (and non-periodic non-outflow boundaries) before receiving
    any_sparse = any(p -> p.sparse, patch_list)
    all_per = grid.is_periodic[1] && (ND < 2 || grid.is_periodic[2]) && (ND < 3 || grid.is_periodic[3])
    if any_sparse || (!all_per && bc_type !== :outflow)
        for p in patch_list
            for buf in p.f_bc
                fill!(buf, zero(FT))
            end
        end
    end

    GC.@preserve sends recvs reqs patch_list begin
        req_idx = 0
        # 1. Post all non-blocking receives
        for rf in recvs
            req_idx += 1
            dst_patch = patches[rf.dst_gid]
            bc_idx = 2 * (rf.ax - 1) + rf.dst_side
            rbuf = rf.direct ? dst_patch.f_bc[bc_idx] : rf.buf
            AMReX.parallel_irecv!(rbuf, rf.peer_rank, rf.tag, reqs, req_idx)
        end

        # 2. Pack each send face in parallel and post non-blocking sends
        for sf in sends
            req_idx += 1
            src_patch = patches[sf.src_gid]
            if src_patch.sparse
                fill!(sf.buf, zero(FT))
            end
            _pack_mpi_send_face!(sf, src_patch, Val(ND), P, Pv, nf)
            AMReX.parallel_isend!(sf.buf, sf.peer_rank, sf.tag, reqs, req_idx)
        end

        # 3. Overlap intra-rank local copies while MPI transfers are in flight
        _exchange_vlasov_ghosts_local!(ps, grid, Val(ND), P, Pv, nf, dom_lo, dom_hi, bc_type, false)

        # 4. Complete all MPI transfers
        AMReX.parallel_waitall!(reqs, req_idx)
    end

    # 5. Unpack any non-direct (partial face overlap) recvs
    for rf in recvs
        rf.direct && continue
        dst_patch = patches[rf.dst_gid]
        bc_idx = 2 * (rf.ax - 1) + rf.dst_side
        _unpack_mpi_recv_face!(dst_patch.f_bc[bc_idx], rf.buf, rf.dst_fc, Pv, nf)
    end
    return nothing
end

function _pack_mpi_send_face!(
        sf::MPISendFace{FT},
        src::PhasePatch{ND, FT},
        vnd::Val{ND},
        P::Int,
        Pv::Int,
        nf::Int,
    ) where {ND, FT}
    ax = sf.ax
    if ax == 1
        _pack_mpi_send_face_ax!(sf, src, vnd, Val(1), P, Pv, nf)
    elseif ax == 2
        _pack_mpi_send_face_ax!(sf, src, vnd, Val(2), P, Pv, nf)
    else
        _pack_mpi_send_face_ax!(sf, src, vnd, Val(3), P, Pv, nf)
    end
    return nothing
end

const _MIN_FACE_BATCH = 128

@inline function _pack_mpi_send_face_item!(
        idx::Int, buf, f, coords, blist, fc_to_slot, full::Bool,
        rx, ry, rz, Nv, vnd::Val{ND}, vax::Val{AX}, face_a::Int, P::Int, Pv::Int, nf::Int,
    ) where {ND, AX}
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
        slot = full ? fc : fc_to_slot[fc]
        slot == 0 && return nothing
        iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
        for s in 1:nf
            sp = _vol_node_from_face(vnd, vax, face_a, s, P)
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                buf[β, γ, δ, s, slot, iv] = f[β, γ, δ, sp, b]
            end
        end
    end
    return nothing
end

function _pack_mpi_send_face_ax!(
        sf::MPISendFace{FT},
        src::PhasePatch{ND, FT},
        vnd::Val{ND},
        vax::Val{AX},
        P::Int,
        Pv::Int,
        nf::Int,
    ) where {ND, AX, FT}
    face_idx = 2 * (AX - 1) + sf.src_side
    face_a = sf.src_side == 1 ? 1 : P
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

    if n_b >= _MIN_FACE_BATCH
        @_cpu_batch for idx in 1:n_b
            _pack_mpi_send_face_item!(idx, buf, f, coords, blist, fc_to_slot, full, rx, ry, rz, Nv, vnd, vax, face_a, P, Pv, nf)
        end
    else
        @inbounds for idx in 1:n_b
            _pack_mpi_send_face_item!(idx, buf, f, coords, blist, fc_to_slot, full, rx, ry, rz, Nv, vnd, vax, face_a, P, Pv, nf)
        end
    end
    return nothing
end

function _unpack_mpi_recv_face!(
        dst_bc::Array{FT, 6},
        buf::Array{FT, 6},
        dst_fc::Vector{Int},
        Pv::Int,
        nf::Int,
    ) where {FT}
    n_ov = length(dst_fc)
    nv_tot = size(buf, 6)
    if nv_tot * n_ov >= _MIN_FACE_BATCH
        @_cpu_batch for iv in 1:nv_tot
            @inbounds for slot in 1:n_ov
                fc = dst_fc[slot]
                for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    dst_bc[β, γ, δ, s, fc, iv] = buf[β, γ, δ, s, slot, iv]
                end
            end
        end
    else
        @inbounds for iv in 1:nv_tot, slot in 1:n_ov
            fc = dst_fc[slot]
            for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                dst_bc[β, γ, δ, s, fc, iv] = buf[β, γ, δ, s, slot, iv]
            end
        end
    end
    return nothing
end

@inline function _find_local_patch(
        patches::Vector{PP},
        i::Int, j::Int, k::Int,
    ) where {ND, FT, PP <: PhasePatch{ND, FT}}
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
        single_rank::Bool,
    ) where {ND, FT}
    patch_list = ps.patch_list
    if single_rank
        any_sparse = any(p -> p.sparse, patch_list)
        all_per = grid.is_periodic[1] && (ND < 2 || grid.is_periodic[2]) && (ND < 3 || grid.is_periodic[3])
        if any_sparse || (!all_per && bc_type !== :outflow)
            for p in patch_list
                for buf in p.f_bc
                    fill!(buf, zero(FT))
                end
            end
        end
    end

    _exchange_axis_local!(
        patch_list, vnd, Val(1), P, Pv, nf,
        dom_lo[1], dom_hi[1], grid.is_periodic[1], bc_type, single_rank,
    )
    if ND >= 2
        _exchange_axis_local!(
            patch_list, vnd, Val(2), P, Pv, nf,
            dom_lo[2], dom_hi[2], grid.is_periodic[2], bc_type, single_rank,
        )
    end
    if ND >= 3
        _exchange_axis_local!(
            patch_list, vnd, Val(3), P, Pv, nf,
            dom_lo[3], dom_hi[3], grid.is_periodic[3], bc_type, single_rank,
        )
    end
    return nothing
end

@inline function _copy_face_direct_item!(
        idx::Int, dst_bc, f, coords, blist, Nv, rx, ry, rz, vnd::Val{ND}, vax::Val{AX}, face_a::Int, P::Int, Pv::Int, nf::Int,
    ) where {ND, AX}
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
        fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)
        for s in 1:nf
            sp = _vol_node_from_face(vnd, vax, face_a, s, P)
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
            end
        end
    end
    return nothing
end

function _copy_face_direct!(
        dst_bc::Array{FT, 6},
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
            _copy_face_direct_item!(idx, dst_bc, f, coords, blist, Nv, rx, ry, rz, vnd, vax, face_a, P, Pv, nf)
        end
    else
        @inbounds for idx in 1:n_b
            _copy_face_direct_item!(idx, dst_bc, f, coords, blist, Nv, rx, ry, rz, vnd, vax, face_a, P, Pv, nf)
        end
    end
    return nothing
end

@inline function _copy_face_multipatch_item!(
        idx::Int,
        patch_list,
        f,
        coords,
        blist,
        Nv::NTuple{3, Int},
        target_ax::Int,
        dst_bc_idx::Int,
        vnd::Val{ND},
        vax::Val{AX},
        face_a::Int,
        P::Int,
        Pv::Int,
        nf::Int,
    ) where {ND, AX}
    @inbounds begin
        b = blist[idx]
        ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
        ti = AX == 1 ? target_ax : ci
        tj = AX == 2 ? target_ax : cj
        tk = AX == 3 ? target_ax : ck
        dst = _find_local_patch(patch_list, ti, tj, tk)
        dst === nothing && return nothing
        dst_bc = dst.f_bc[dst_bc_idx]
        iv = _v_linear(coords[4, b], coords[5, b], coords[6, b], Nv)
        fc = _face_cell_for_axis(vax, ti, tj, tk, dst.rx, dst.ry, dst.rz)
        for s in 1:nf
            sp = _vol_node_from_face(vnd, vax, face_a, s, P)
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                dst_bc[β, γ, δ, s, fc, iv] = f[β, γ, δ, sp, b]
            end
        end
    end
    return nothing
end

function _copy_face_multipatch!(
        patch_list::Vector{PP},
        f::Array{FT, 5},
        coords::Matrix{Int32},
        blist::Vector{Int},
        Nv::NTuple{3, Int},
        target_ax::Int,
        dst_bc_idx::Int,
        vnd::Val{ND},
        vax::Val{AX},
        face_a::Int,
        P::Int,
        Pv::Int,
        nf::Int,
    ) where {ND, AX, FT, PP <: PhasePatch{ND, FT}}
    n_b = length(blist)
    if n_b >= _MIN_FACE_BATCH
        @_cpu_batch for idx in 1:n_b
            _copy_face_multipatch_item!(idx, patch_list, f, coords, blist, Nv, target_ax, dst_bc_idx, vnd, vax, face_a, P, Pv, nf)
        end
    else
        for idx in 1:n_b
            _copy_face_multipatch_item!(idx, patch_list, f, coords, blist, Nv, target_ax, dst_bc_idx, vnd, vax, face_a, P, Pv, nf)
        end
    end
    return nothing
end

@inline function _find_covering_patch(
        patch_list::Vector{PP},
        src::PP,
        target_ax::Int,
        ::Val{AX},
    ) where {ND, FT, PP <: PhasePatch{ND, FT}, AX}
    @inbounds for p in patch_list
        if AX == 1
            if (target_ax in p.rx) && (first(src.ry) >= first(p.ry)) && (last(src.ry) <= last(p.ry)) &&
                    (first(src.rz) >= first(p.rz)) && (last(src.rz) <= last(p.rz))
                return p
            end
        elseif AX == 2
            if (target_ax in p.ry) && (first(src.rx) >= first(p.rx)) && (last(src.rx) <= last(p.rx)) &&
                    (first(src.rz) >= first(p.rz)) && (last(src.rz) <= last(p.rz))
                return p
            end
        else
            if (target_ax in p.rz) && (first(src.rx) >= first(p.rx)) && (last(src.rx) <= last(p.rx)) &&
                    (first(src.ry) >= first(p.ry)) && (last(src.ry) <= last(p.ry))
                return p
            end
        end
    end
    return nothing
end

function _exchange_axis_local!(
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

        # 1. Source lo-face (face_a = 1) -> neighbor's +AX exterior trace (f_bc[bc_hi_idx]),
        #    or own outflow -AX trace if at non-periodic domain lo boundary.
        blist_lo = src.boundary_blocks[bc_lo_idx]
        if !isempty(blist_lo)
            if src_lo == dlo && !is_per
                if bc_type === :outflow
                    _copy_face_direct!(src.f_bc[bc_lo_idx], f, coords, blist_lo, Nv, src.rx, src.ry, src.rz, vnd, vax, 1, P, Pv, nf)
                end
            else
                target_ax = (src_lo == dlo && is_per) ? dhi : (src_lo - 1)
                if single_patch
                    _copy_face_direct!(src.f_bc[bc_hi_idx], f, coords, blist_lo, Nv, src.rx, src.ry, src.rz, vnd, vax, 1, P, Pv, nf)
                else
                    dst = _find_covering_patch(patch_list, src, target_ax, vax)
                    if dst !== nothing
                        _copy_face_direct!(dst.f_bc[bc_hi_idx], f, coords, blist_lo, Nv, dst.rx, dst.ry, dst.rz, vnd, vax, 1, P, Pv, nf)
                    else
                        _copy_face_multipatch!(patch_list, f, coords, blist_lo, Nv, target_ax, bc_hi_idx, vnd, vax, 1, P, Pv, nf)
                    end
                end
            end
        end

        # 2. Source hi-face (face_a = P) -> neighbor's -AX exterior trace (f_bc[bc_lo_idx]),
        #    or own outflow +AX trace if at non-periodic domain hi boundary.
        blist_hi = src.boundary_blocks[bc_hi_idx]
        if !isempty(blist_hi)
            if src_hi == dhi && !is_per
                if bc_type === :outflow
                    _copy_face_direct!(src.f_bc[bc_hi_idx], f, coords, blist_hi, Nv, src.rx, src.ry, src.rz, vnd, vax, P, P, Pv, nf)
                end
            else
                target_ax = (src_hi == dhi && is_per) ? dlo : (src_hi + 1)
                if single_patch
                    _copy_face_direct!(src.f_bc[bc_lo_idx], f, coords, blist_hi, Nv, src.rx, src.ry, src.rz, vnd, vax, P, P, Pv, nf)
                else
                    dst = _find_covering_patch(patch_list, src, target_ax, vax)
                    if dst !== nothing
                        _copy_face_direct!(dst.f_bc[bc_lo_idx], f, coords, blist_hi, Nv, dst.rx, dst.ry, dst.rz, vnd, vax, P, P, Pv, nf)
                    else
                        _copy_face_multipatch!(patch_list, f, coords, blist_hi, Nv, target_ax, bc_lo_idx, vnd, vax, P, P, Pv, nf)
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
    if _is_gpu_patch(patch)
        return _gpu_compact_patch!(patch, keep, periodic_v)
    end
    n_new = length(keep)
    if n_new == 0
        patch.n_active = 0
        _build_patch_neighbors!(patch, periodic_v)
        return nothing
    end
    # `keep` is ascending (`dst <= src`), so in-place compaction preserves data without full copies
    f = patch.f
    f0 = patch.f0
    coords = patch.block_coords
    @inbounds for (dst, src) in enumerate(keep)
        if dst != src
            f[:, :, :, :, dst] .= @view f[:, :, :, :, src]
            f0[:, :, :, :, dst] .= @view f0[:, :, :, :, src]
            coords[:, dst] .= @view coords[:, src]
        end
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
    if _is_gpu_ps(ps)
        return _gpu_activate_halo_blocks!(ps, grid; f_spawn = f_spawn)
    end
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
        ensure_patch_capacity!(patch, n_act + length(reqs))
        coords = patch.block_coords
        f = patch.f
        added = 0
        for t in reqs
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
    if _is_gpu_ps(ps)
        return _gpu_prune_empty_blocks!(ps, grid; f_prune = f_prune)
    end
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

"""
    set_cells_maxwellian!(
        ps::PhaseSpaceLevel, basis_x, basis_v, grid::DGGrid,
        n_mf, ux_mf, uy_mf, uz_mf, vth_mf,
        cell_status_mf, pred_fn; f_thresh=1e-7
    )

Seed or overwrite cells satisfying `pred_fn(cell_status)` with the shifted isotropic
Maxwellian computed from nodal GLL arrays `(n_mf, ux_mf, uy_mf, uz_mf, vth_mf)`.
On `sparse = true` patches, activates any missing `(i, j, k, ivx, ivy, ivz)` blocks
above `f_thresh` (plus a 1-block velocity halo) and rebuilds patch neighbor connectivity.
"""
function set_cells_maxwellian!(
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
    if _is_gpu_ps(ps) || grid.is_gpu
        return _gpu_set_cells_maxwellian!(
            ps, basis_x, basis_v, grid, n_mf, ux_mf, uy_mf, uz_mf, vth_mf,
            cell_status_mf, pred_fn; f_thresh = f_thresh,
        )
    end
    _ = basis_x
    ξv = basis_v.ξ
    nvx, nvy, nvz = grid.Nv
    vmin = grid.vmin
    dv = grid.dv
    nn = P^ND
    thresh = Float64(f_thresh)

    AMReX.each_fab(n_mf) do mfi, vbx, n_arr
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        ux_arr = AMReX.array4(ux_mf, mfi)
        uy_arr = AMReX.array4(uy_mf, mfi)
        uz_arr = AMReX.array4(uz_mf, mfi)
        vth_arr = AMReX.array4(vth_mf, mfi)
        cs_arr = AMReX.iarray4(cell_status_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        coords = patch.block_coords
        f = patch.f
        f0 = patch.f0

        if !patch.sparse
            @inbounds for b in 1:patch.n_active
                ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
                pred_fn(cs_arr[ci, cj, ck, 1]) || continue
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for sp in 1:nn
                    nv = max(0.0, Float64(n_arr[ci, cj, ck, sp]))
                    ux = Float64(ux_arr[ci, cj, ck, sp])
                    uy = Float64(uy_arr[ci, cj, ck, sp])
                    uz = Float64(uz_arr[ci, cj, ck, sp])
                    vt = max(1.0e-12, Float64(vth_arr[ci, cj, ck, sp]))
                    norm_c = nv / ((2.0 * pi * vt * vt)^1.5)
                    inv_2vt2 = inv(2.0 * vt * vt)
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        vx = vmin[1] + dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                        vy = vmin[2] + dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                        vz = vmin[3] + dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                        val = FT(norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vt2))
                        f[β, γ, δ, sp, b] = val
                        f0[β, γ, δ, sp, b] = val
                    end
                end
            end
        else
            # Build block index map of existing active blocks and ensure target cells have hot blocks active
            bmap = Dict{NTuple{6, Int32}, Int}()
            sizehint!(bmap, patch.n_active)
            @inbounds for b in 1:patch.n_active
                bmap[(coords[1, b], coords[2, b], coords[3, b], coords[4, b], coords[5, b], coords[6, b])] = b
            end
            added = false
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
                    b = get(bmap, key, 0)
                    if b == 0
                        ensure_patch_capacity!(patch, patch.n_active + 1)
                        coords = patch.block_coords
                        f = patch.f
                        f0 = patch.f0
                        patch.n_active += 1
                        b = patch.n_active
                        @inbounds begin
                            coords[1, b] = key[1]; coords[2, b] = key[2]; coords[3, b] = key[3]
                            coords[4, b] = key[4]; coords[5, b] = key[5]; coords[6, b] = key[6]
                        end
                        bmap[key] = b
                        added = true
                    end
                    @inbounds for sp in 1:nn
                        nv = max(0.0, Float64(n_arr[i, j, k, sp]))
                        ux = Float64(ux_arr[i, j, k, sp])
                        uy = Float64(uy_arr[i, j, k, sp])
                        uz = Float64(uz_arr[i, j, k, sp])
                        vt = max(1.0e-12, Float64(vth_arr[i, j, k, sp]))
                        norm_c = nv / ((2.0 * pi * vt * vt)^1.5)
                        inv_2vt2 = inv(2.0 * vt * vt)
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            vx = vmin[1] + dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                            vy = vmin[2] + dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                            vz = vmin[3] + dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                            val = FT(norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vt2))
                            f[β, γ, δ, sp, b] = val
                            f0[β, γ, δ, sp, b] = val
                        end
                    end
                end
            end
            added && _build_patch_neighbors!(patch, grid.periodic_v)
        end
    end
    return nothing
end
