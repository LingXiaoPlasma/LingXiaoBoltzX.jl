# ==============================================================================
# AMReX MultiFab-Backed DG Hybrid Electromagnetic Fields & Moments
# ==============================================================================

"Persistent per-level scratch `MultiFab` cache for electron pressure (`:pe`, `:cgl`), `:inertial` CG, and `:insulating` obstacle Laplace solves."
struct ElectronClosureWorkspace
    slots::Dict{Int, Vector{AMReX.JlMultiFabAllocated}}
    dot_buf::Base.RefValue{Float64}
    obstacle_laplace::Dict{Int, Any}
end
ElectronClosureWorkspace() = ElectronClosureWorkspace(
    Dict{Int, Vector{AMReX.JlMultiFabAllocated}}(),
    Ref(0.0),
    Dict{Int, Any}(),
)

"""
    DGHybridFields{ND}

Macroscopic electromagnetic fields (`Bx, By, Bz, psi, Ex, Ey, Ez, Phi`), optional
static background field (`B0x, B0y, B0z`), and fluid moments (`n, ux, uy, uz, Pe,
Pe_par, Pe_perp`) stored in AMReX `MultiFab`s across AMR levels `0:finest_level`.
"""
mutable struct DGHybridFields{ND}
    const P::Int
    const n_nodes::Int
    has_B0::Bool
    const has_cgl::Bool
    const Bx::Vector{AMReX.JlMultiFabAllocated}
    const By::Vector{AMReX.JlMultiFabAllocated}
    const Bz::Vector{AMReX.JlMultiFabAllocated}
    const psi::Vector{AMReX.JlMultiFabAllocated}
    const Ex::Vector{AMReX.JlMultiFabAllocated}
    const Ey::Vector{AMReX.JlMultiFabAllocated}
    const Ez::Vector{AMReX.JlMultiFabAllocated}
    const Phi::Vector{AMReX.JlMultiFabAllocated}
    const n::Vector{AMReX.JlMultiFabAllocated}
    const ux::Vector{AMReX.JlMultiFabAllocated}
    const uy::Vector{AMReX.JlMultiFabAllocated}
    const uz::Vector{AMReX.JlMultiFabAllocated}
    const Pe::Vector{AMReX.JlMultiFabAllocated}
    const Pe_par::Vector{AMReX.JlMultiFabAllocated}
    const Pe_perp::Vector{AMReX.JlMultiFabAllocated}
    const B0x::Vector{AMReX.JlMultiFabAllocated}
    const B0y::Vector{AMReX.JlMultiFabAllocated}
    const B0z::Vector{AMReX.JlMultiFabAllocated}
    # Reusable scratch MultiFabs per level
    const Jx::Vector{AMReX.JlMultiFabAllocated}
    const Jy::Vector{AMReX.JlMultiFabAllocated}
    const Jz::Vector{AMReX.JlMultiFabAllocated}
    const d1::Vector{AMReX.JlMultiFabAllocated}
    const d2::Vector{AMReX.JlMultiFabAllocated}
    const d3::Vector{AMReX.JlMultiFabAllocated}
    const Bx0::Vector{AMReX.JlMultiFabAllocated}
    const By0::Vector{AMReX.JlMultiFabAllocated}
    const Bz0::Vector{AMReX.JlMultiFabAllocated}
    const psi0::Vector{AMReX.JlMultiFabAllocated}
    const rhs_Bx::Vector{AMReX.JlMultiFabAllocated}
    const rhs_By::Vector{AMReX.JlMultiFabAllocated}
    const rhs_Bz::Vector{AMReX.JlMultiFabAllocated}
    const rhs_psi::Vector{AMReX.JlMultiFabAllocated}
    const closure_ws::ElectronClosureWorkspace
end

function _get_closure_scratch!(fields::DGHybridFields{ND}, grid::DGGrid{ND}, lev::Int, n_slots::Int)::Vector{AMReX.JlMultiFabAllocated} where {ND}
    slots = get!(fields.closure_ws.slots, lev) do
        AMReX.JlMultiFabAllocated[]
    end
    nn = fields.n_nodes
    while length(slots) < n_slots
        push!(slots, allocate_field_mf(grid, lev, nn, 1; init_val = 0.0))
    end
    return slots
end

function DGHybridFields(grid::DGGrid{ND}; has_B0::Bool = false, has_cgl::Bool = false) where {ND}
    P = grid.P
    nn = P^ND
    nlev = n_levels(grid)
    alloc_vec(init = 0.0) = [allocate_field_mf(grid, l - 1, nn, 1; init_val = init) for l in 1:nlev]
    return DGHybridFields{ND}(
        P, nn, has_B0, has_cgl,
        alloc_vec(ND == 1 ? grid.Bx0 : 0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(1.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        alloc_vec(0.0),
        ElectronClosureWorkspace(),
    )
end

function _cpu_fill_field_ghosts!(
        mf::AMReX.JlMultiFab,
        geom::AMReX.JlGeometry,
        P::Int,
        ::Val{ND};
        is_periodic::NTuple{3, Bool} = (true, true, true),
        bc_type::Symbol = :outflow,
    ) where {ND}
    AMReX.fill_boundary!(mf, geom)

    all_per = is_periodic[1] && (ND < 2 || is_periodic[2]) && (ND < 3 || is_periodic[3])
    all_per && return nothing

    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    xlo, xhi = first(drx), last(drx)
    ylo, yhi = first(dry), last(dry)
    zlo, zhi = first(drz), last(drz)
    sign_bc = bc_type === :reflect_odd ? -1.0 : 1.0

    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds begin
            if !is_periodic[1]
                if first(rx) == xlo
                    for k in rz, j in ry
                        _fill_face_ghost_x!(arr, xlo - 1, xlo, j, k, P, Val(ND), true, sign_bc)
                    end
                end
                if last(rx) == xhi
                    for k in rz, j in ry
                        _fill_face_ghost_x!(arr, xhi + 1, xhi, j, k, P, Val(ND), false, sign_bc)
                    end
                end
            end
            if ND >= 2 && !is_periodic[2]
                if first(ry) == ylo
                    for k in rz, i in rx
                        _fill_face_ghost_y!(arr, i, ylo - 1, ylo, k, P, Val(ND), true, sign_bc)
                    end
                end
                if last(ry) == yhi
                    for k in rz, i in rx
                        _fill_face_ghost_y!(arr, i, yhi + 1, yhi, k, P, Val(ND), false, sign_bc)
                    end
                end
            end
            if ND >= 3 && !is_periodic[3]
                if first(rz) == zlo
                    for j in ry, i in rx
                        _fill_face_ghost_z!(arr, i, j, zlo - 1, zlo, P, true, sign_bc)
                    end
                end
                if last(rz) == zhi
                    for j in ry, i in rx
                        _fill_face_ghost_z!(arr, i, j, zhi + 1, zhi, P, false, sign_bc)
                    end
                end
            end
        end
    end
    return nothing
end

@inline function _fill_field_ghosts!(
        mf::AMReX.JlMultiFab,
        geom::AMReX.JlGeometry,
        P::Int,
        ::Val{ND},
        ::Val{GPU};
        is_periodic::NTuple{3, Bool} = (true, true, true),
        bc_type::Symbol = :outflow,
    ) where {ND, GPU}
    if GPU
        return _gpu_fill_field_ghosts!(mf, geom, P, Val(ND); is_periodic = is_periodic, bc_type = bc_type)
    end
    return _cpu_fill_field_ghosts!(mf, geom, P, Val(ND); is_periodic = is_periodic, bc_type = bc_type)
end

"""
    fill_field_ghosts!(mf, geom, P, ::Val{ND}; is_periodic=(true,true,true), bc_type=:outflow)

Exchange inter-patch, periodic, and MPI guard elements of a DG `MultiFab` via
`AMReX.fill_boundary!`, then fill non-periodic physical domain guard elements.
"""
function fill_field_ghosts!(
        mf::AMReX.JlMultiFab,
        geom::AMReX.JlGeometry,
        P::Int,
        ::Val{ND};
        is_periodic::NTuple{3, Bool} = (true, true, true),
        bc_type::Symbol = :outflow,
    ) where {ND}
    if _is_gpu_mf(mf)
        return _gpu_fill_field_ghosts!(mf, geom, P, Val(ND); is_periodic = is_periodic, bc_type = bc_type)
    end
    return _cpu_fill_field_ghosts!(mf, geom, P, Val(ND); is_periodic = is_periodic, bc_type = bc_type)
end

@inline function _fill_face_ghost_x!(arr, ig, ii, j, k, P, ::Val{1}, is_lo::Bool, sgn::Float64)
    src_a = is_lo ? 1 : P
    dst_a = is_lo ? P : 1
    @inbounds arr[ig, j, k, dst_a] = sgn * arr[ii, j, k, src_a]
    return nothing
end

@inline function _fill_face_ghost_x!(arr, ig, ii, j, k, P, ::Val{2}, is_lo::Bool, sgn::Float64)
    src_a = is_lo ? 1 : P
    dst_a = is_lo ? P : 1
    @inbounds for ay in 1:P
        arr[ig, j, k, node_index_2d(dst_a, ay, P)] = sgn * arr[ii, j, k, node_index_2d(src_a, ay, P)]
    end
    return nothing
end

@inline function _fill_face_ghost_x!(arr, ig, ii, j, k, P, ::Val{3}, is_lo::Bool, sgn::Float64)
    src_a = is_lo ? 1 : P
    dst_a = is_lo ? P : 1
    @inbounds for az in 1:P, ay in 1:P
        arr[ig, j, k, node_index_3d(dst_a, ay, az, P)] = sgn * arr[ii, j, k, node_index_3d(src_a, ay, az, P)]
    end
    return nothing
end

@inline function _fill_face_ghost_y!(arr, i, jg, ji, k, P, ::Val{2}, is_lo::Bool, sgn::Float64)
    src_a = is_lo ? 1 : P
    dst_a = is_lo ? P : 1
    @inbounds for ax in 1:P
        arr[i, jg, k, node_index_2d(ax, dst_a, P)] = sgn * arr[i, ji, k, node_index_2d(ax, src_a, P)]
    end
    return nothing
end

@inline function _fill_face_ghost_y!(arr, i, jg, ji, k, P, ::Val{3}, is_lo::Bool, sgn::Float64)
    src_a = is_lo ? 1 : P
    dst_a = is_lo ? P : 1
    @inbounds for az in 1:P, ax in 1:P
        arr[i, jg, k, node_index_3d(ax, dst_a, az, P)] = sgn * arr[i, ji, k, node_index_3d(ax, src_a, az, P)]
    end
    return nothing
end

@inline function _fill_face_ghost_z!(arr, i, j, kg, ki, P, is_lo::Bool, sgn::Float64)
    src_a = is_lo ? 1 : P
    dst_a = is_lo ? P : 1
    @inbounds for ay in 1:P, ax in 1:P
        arr[i, j, kg, node_index_3d(ax, ay, dst_a, P)] = sgn * arr[i, j, ki, node_index_3d(ax, ay, src_a, P)]
    end
    return nothing
end
