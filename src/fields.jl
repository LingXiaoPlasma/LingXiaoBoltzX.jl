# ==============================================================================
# AMReX MultiFab-Backed DG Hybrid Electromagnetic Fields & Moments
# ==============================================================================

# Linear GLL node index within a spatial element (1-based for MultiFab component)
"1D linear GLL node index within a spatial element."
@inline node_index_1d(ax::Int) = ax
"2D column-major linear GLL node index `ax + P * (ay - 1)` within a spatial element."
@inline node_index_2d(ax::Int, ay::Int, P::Int) = ax + P * (ay - 1)
"3D column-major linear GLL node index `ax + P * ((ay - 1) + P * (az - 1))` within a spatial element."
@inline node_index_3d(ax::Int, ay::Int, az::Int, P::Int) = ax + P * ((ay - 1) + P * (az - 1))

"""
    DGHybridFields{ND}

Macroscopic electromagnetic fields (`Bx, By, Bz, psi, Ex, Ey, Ez, Phi`), optional
static background field (`B0x, B0y, B0z`), and fluid moments (`n, ux, uy, uz, Pe,
Pe_par, Pe_perp`) stored in AMReX `MultiFab`s across AMR levels `0:finest_level`.
"""
mutable struct DGHybridFields{ND}
    P::Int
    n_nodes::Int
    has_B0::Bool
    has_cgl::Bool
    Bx::Vector{AMReX.JlMultiFabAllocated}
    By::Vector{AMReX.JlMultiFabAllocated}
    Bz::Vector{AMReX.JlMultiFabAllocated}
    psi::Vector{AMReX.JlMultiFabAllocated}
    Ex::Vector{AMReX.JlMultiFabAllocated}
    Ey::Vector{AMReX.JlMultiFabAllocated}
    Ez::Vector{AMReX.JlMultiFabAllocated}
    Phi::Vector{AMReX.JlMultiFabAllocated}
    n::Vector{AMReX.JlMultiFabAllocated}
    ux::Vector{AMReX.JlMultiFabAllocated}
    uy::Vector{AMReX.JlMultiFabAllocated}
    uz::Vector{AMReX.JlMultiFabAllocated}
    Pe::Vector{AMReX.JlMultiFabAllocated}
    Pe_par::Vector{AMReX.JlMultiFabAllocated}
    Pe_perp::Vector{AMReX.JlMultiFabAllocated}
    B0x::Vector{AMReX.JlMultiFabAllocated}
    B0y::Vector{AMReX.JlMultiFabAllocated}
    B0z::Vector{AMReX.JlMultiFabAllocated}
    # Reusable scratch MultiFabs per level
    Jx::Vector{AMReX.JlMultiFabAllocated}
    Jy::Vector{AMReX.JlMultiFabAllocated}
    Jz::Vector{AMReX.JlMultiFabAllocated}
    d1::Vector{AMReX.JlMultiFabAllocated}
    d2::Vector{AMReX.JlMultiFabAllocated}
    d3::Vector{AMReX.JlMultiFabAllocated}
    Bx0::Vector{AMReX.JlMultiFabAllocated}
    By0::Vector{AMReX.JlMultiFabAllocated}
    Bz0::Vector{AMReX.JlMultiFabAllocated}
    psi0::Vector{AMReX.JlMultiFabAllocated}
    rhs_Bx::Vector{AMReX.JlMultiFabAllocated}
    rhs_By::Vector{AMReX.JlMultiFabAllocated}
    rhs_Bz::Vector{AMReX.JlMultiFabAllocated}
    rhs_psi::Vector{AMReX.JlMultiFabAllocated}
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
    )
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
