# ==============================================================================
# DGGrid wrapping AMReX.AmrCore for 1D3V, 2D3V, and 3D3V Phase Space
# ==============================================================================

"""
    DGGrid{ND}

Spatial + velocity grid descriptor for an `ND`-dimensional (`ND ∈ {1, 2, 3}`)
nodal GLL DG hybrid Vlasov solver backed by `AMReX.JlAmrCoreAllocated`.

In AMReX (compiled with `SPACEDIM = 3`):
- `ND == 1`: spatial cells `(Nx, 1, 1)`, active axis `x`
- `ND == 2`: spatial cells `(Nx, Ny, 1)`, active axes `x, y`
- `ND == 3`: spatial cells `(Nx, Ny, Nz)`, active axes `x, y, z`

Each AMReX cell `(i, j, k)` represents one DG spectral element containing `P^ND`
spatial GLL nodes.
"""
struct DGGrid{ND, GPU} <: AbstractAMReXGrid{ND}
    amr::AMReX.JlAmrCoreAllocated
    geoms::Vector{AMReX.JlGeometryAllocated}
    P::Int
    Pv::Int
    n_cells::NTuple{3, Int}
    prob_lo::NTuple{3, Float64}
    prob_hi::NTuple{3, Float64}
    is_periodic::NTuple{3, Bool}
    max_level::Int
    max_grid_size::NTuple{3, Int}
    Nv::NTuple{3, Int}
    vmin::SVector{3, Float64}
    vmax::SVector{3, Float64}
    dv::SVector{3, Float64}
    dv_inv::SVector{3, Float64}
    periodic_v::Bool
    qm::Float64
    Bx0::Float64     # Guide field for 1D3V (constant Bx)
    ch::Float64      # Dedner GLM wave speed (2D3V/3D3V)
    cp::Float64      # Dedner GLM parabolic damping parameter
    di_scale::Float64
    is_gpu::Bool
end

@inline function Base.getproperty(g::DGGrid{ND, GPU}, s::Symbol) where {ND, GPU}
    s === :is_gpu && return GPU::Bool
    return getfield(g, s)
end

function _construct_dggrid(
        ::Val{ND}, amr, geoms, P, Pv, n_cells, plo, phi, per3, max_level, mgs,
        Nv, vmin, vmax, dv, dv_inv, periodic_v, qm, Bx0, ch, cp, di_scale,
    ) where {ND}
    if AMReX.is_gpu_build()
        return DGGrid{ND, true}(
            amr, geoms, P, Pv, n_cells, plo, phi, per3, max_level, mgs,
            Nv, vmin, vmax, dv, dv_inv, periodic_v,
            Float64(qm), Float64(Bx0), Float64(ch), Float64(cp), Float64(di_scale),
            true,
        )
    else
        return DGGrid{ND, false}(
            amr, geoms, P, Pv, n_cells, plo, phi, per3, max_level, mgs,
            Nv, vmin, vmax, dv, dv_inv, periodic_v,
            Float64(qm), Float64(Bx0), Float64(ch), Float64(cp), Float64(di_scale),
            false,
        )
    end
end

function DGGrid{ND}(
        n_spatial::NTuple{ND, Int},
        x_bounds::NTuple{ND, Tuple{Real, Real}},
        Nv::NTuple{3, Int},
        v_bounds::NTuple{3, Tuple{Real, Real}};
        P::Int = 4,
        Pv::Int = P,
        is_periodic::NTuple{ND, Bool} = ntuple(_ -> true, Val(ND)),
        periodic_v::Bool = false,
        max_level::Int = 0,
        max_grid_size::Union{Int, NTuple{3, Int}} = 16,
        qm::Real = 1.0,
        Bx0::Real = (ND == 1 ? 1.0 : 0.0),
        ch::Real = (ND >= 2 ? 1.0 : 0.0),
        cp::Real = (ND >= 2 ? 0.1 : 0.0),
        di_scale::Real = 1.0,
        refine_boxes::Vector{NTuple{6, Float64}} = NTuple{6, Float64}[],
    ) where {ND}
    1 <= ND <= 3 || throw(ArgumentError("Spatial dimension ND must be 1, 2, or 3, got $ND"))
    P >= 2 || throw(ArgumentError("P must be >= 2, got $P"))
    Pv >= 2 || throw(ArgumentError("Pv must be >= 2, got $Pv"))
    if !haskey(ENV, "OMP_NUM_THREADS")
        ENV["OMP_NUM_THREADS"] = "1"
    end
    ensure_amrex_init()

    n_cells = (
        n_spatial[1],
        ND >= 2 ? n_spatial[2] : 1,
        ND >= 3 ? n_spatial[3] : 1,
    )
    plo = (
        Float64(x_bounds[1][1]),
        ND >= 2 ? Float64(x_bounds[2][1]) : 0.0,
        ND >= 3 ? Float64(x_bounds[3][1]) : 0.0,
    )
    phi = (
        Float64(x_bounds[1][2]),
        ND >= 2 ? Float64(x_bounds[2][2]) : 1.0,
        ND >= 3 ? Float64(x_bounds[3][2]) : 1.0,
    )
    per3 = (
        is_periodic[1],
        ND >= 2 ? is_periodic[2] : true,
        ND >= 3 ? is_periodic[3] : true,
    )

    mgs = if max_grid_size isa Int
        (
            max_grid_size,
            ND >= 2 ? max_grid_size : 1,
            ND >= 3 ? max_grid_size : 1,
        )
    else
        (
            max_grid_size[1],
            ND >= 2 ? max_grid_size[2] : 1,
            ND >= 3 ? max_grid_size[3] : 1,
        )
    end

    amr = build_amrcore(
        n_cells, plo, phi;
        max_level = max_level,
        coord = 0,
        is_periodic = per3,
        max_grid_size = mgs,
        blocking_factor = 4,
        refine_boxes = refine_boxes,
        init = true,
    )

    vmin = SVector{3, Float64}(Float64(v_bounds[1][1]), Float64(v_bounds[2][1]), Float64(v_bounds[3][1]))
    vmax = SVector{3, Float64}(Float64(v_bounds[1][2]), Float64(v_bounds[2][2]), Float64(v_bounds[3][2]))
    dv = SVector{3, Float64}(
        (vmax[1] - vmin[1]) / Nv[1],
        (vmax[2] - vmin[2]) / Nv[2],
        (vmax[3] - vmin[3]) / Nv[3],
    )
    dv_inv = inv.(dv)

    geoms = cache_level_geometries(amr)
    return _construct_dggrid(
        Val(ND), amr, geoms, P, Pv, n_cells, plo, phi, per3, max_level, mgs,
        Nv, vmin, vmax, dv, dv_inv, periodic_v, qm, Bx0, ch, cp, di_scale,
    )
end

"""
    DGGrid{ND}(amr::AMReX.JlAmrCoreAllocated, Nv, v_bounds; ...)

Construct a `DGGrid{ND}` wrapping an externally managed shared `AMReX.AmrCore`
(for coupled multi-solver hierarchies such as `LingXiaoCoupling`).
"""
function DGGrid{ND}(
        amr::AMReX.JlAmrCoreAllocated,
        Nv::NTuple{3, Int},
        v_bounds::NTuple{3, Tuple{Real, Real}};
        P::Int = 4,
        Pv::Int = P,
        periodic_v::Bool = false,
        max_grid_size::Union{Int, NTuple{3, Int}} = 16,
        qm::Real = 1.0,
        Bx0::Real = (ND == 1 ? 1.0 : 0.0),
        ch::Real = (ND >= 2 ? 1.0 : 0.0),
        cp::Real = (ND >= 2 ? 0.1 : 0.0),
        di_scale::Real = 1.0,
    ) where {ND}
    1 <= ND <= 3 || throw(ArgumentError("Spatial dimension ND must be 1, 2, or 3, got $ND"))
    P >= 2 || throw(ArgumentError("P must be >= 2, got $P"))
    Pv >= 2 || throw(ArgumentError("Pv must be >= 2, got $Pv"))

    geoms = cache_level_geometries(amr)
    g0 = geoms[1]
    dom = AMReX.bounds(AMReX.domain(g0))
    n_cells = (length(dom[1]), length(dom[2]), length(dom[3]))
    plo = AMReX.prob_lo_tuple(g0)
    phi = AMReX.prob_hi_tuple(g0)
    per3 = (
        Bool(AMReX.is_periodic(g0, Int32(0))),
        ND >= 2 ? Bool(AMReX.is_periodic(g0, Int32(1))) : true,
        ND >= 3 ? Bool(AMReX.is_periodic(g0, Int32(2))) : true,
    )
    max_level = Int(AMReX.max_level(amr))
    mgs = max_grid_size isa Int ?
        (max_grid_size, ND >= 2 ? max_grid_size : 1, ND >= 3 ? max_grid_size : 1) :
        (max_grid_size[1], ND >= 2 ? max_grid_size[2] : 1, ND >= 3 ? max_grid_size[3] : 1)

    vmin = SVector{3, Float64}(Float64(v_bounds[1][1]), Float64(v_bounds[2][1]), Float64(v_bounds[3][1]))
    vmax = SVector{3, Float64}(Float64(v_bounds[1][2]), Float64(v_bounds[2][2]), Float64(v_bounds[3][2]))
    dv = SVector{3, Float64}(
        (vmax[1] - vmin[1]) / Nv[1],
        (vmax[2] - vmin[2]) / Nv[2],
        (vmax[3] - vmin[3]) / Nv[3],
    )
    dv_inv = inv.(dv)

    return _construct_dggrid(
        Val(ND), amr, geoms, P, Pv, n_cells, plo, phi, per3, max_level, mgs,
        Nv, vmin, vmax, dv, dv_inv, periodic_v, qm, Bx0, ch, cp, di_scale,
    )
end

@inline function spatial_nghost(::DGGrid{ND}, ng::Int = 1)::NTuple{3, Int} where {ND}
    return (ng, ng, ng)
end

function allocate_field_mf(
        g::DGGrid{ND}, lev::Int, ncomp::Int, ng::Int = 1; init_val::Float64 = 0.0
    )::AMReX.JlMultiFabAllocated where {ND}
    mf = AMReX.MultiFab(AMReX.box_array(g, lev), AMReX.dist_map(g, lev), ncomp, spatial_nghost(g, ng))
    AMReX.set_val!(mf, init_val)
    return mf
end
