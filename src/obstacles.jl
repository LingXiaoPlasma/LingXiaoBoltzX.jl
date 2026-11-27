# ==============================================================================
# Immersed Obstacles with AMReX iMultiFab Cut-Cell Masks & FV Switching
# ==============================================================================

const _VALID_OBS_FIELD_BC = (:conducting, :superconducting, :dielectric, :insulating)
const _VALID_OBS_PARTICLE_BC = (:absorbing, :specular, :thermal)

"Spherical immersed obstacle with configurable particle (`:absorbing`, `:specular`, `:thermal`) and field BCs."
struct SphericalObstacle <: AbstractObstacle
    shape::SphereShape{Float64}
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::Float64
    surface_temp::Float64
    penalization_rate::Float64
end

@inline function Base.getproperty(o::SphericalObstacle, s::Symbol)
    s === :center && return getfield(o, :shape).center
    s === :radius && return getfield(o, :shape).radius
    return getfield(o, s)
end

Base.propertynames(::SphericalObstacle) = (
    :center, :radius, :shape, :particle_bc, :field_bc,
    :core_resistivity, :surface_temp, :penalization_rate,
)

function SphericalObstacle(;
        center = (0.0, 0.0, 0.0),
        radius::Real = 1.0,
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
    )
    field_bc in _VALID_OBS_FIELD_BC || throw(ArgumentError("Invalid field_bc :$field_bc"))
    particle_bc in _VALID_OBS_PARTICLE_BC || throw(ArgumentError("Invalid particle_bc :$particle_bc"))
    shape = SphereShape(Float64(center[1]), Float64(center[2]), Float64(center[3]), Float64(radius))
    return SphericalObstacle(
        shape, particle_bc, field_bc,
        Float64(core_resistivity), Float64(surface_temp), Float64(penalization_rate),
    )
end

"Infinite-axis cylindrical immersed obstacle aligned with `axis ∈ (:x, :y, :z)`."
struct CylindricalObstacle <: AbstractObstacle
    shape::CylinderShape{Float64}
    axis::Symbol
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::Float64
    surface_temp::Float64
    penalization_rate::Float64
end

@inline function Base.getproperty(o::CylindricalObstacle, s::Symbol)
    s === :center && return getfield(o, :shape).center
    s === :radius && return getfield(o, :shape).radius
    return getfield(o, s)
end

Base.propertynames(::CylindricalObstacle) = (
    :center, :radius, :axis, :shape, :particle_bc, :field_bc,
    :core_resistivity, :surface_temp, :penalization_rate,
)

function CylindricalObstacle(;
        center = (0.0, 0.0, 0.0),
        radius::Real = 1.0,
        axis::Symbol = :z,
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
    )
    axis in (:x, :y, :z) || throw(ArgumentError("Invalid axis :$axis"))
    field_bc in _VALID_OBS_FIELD_BC || throw(ArgumentError("Invalid field_bc :$field_bc"))
    particle_bc in _VALID_OBS_PARTICLE_BC || throw(ArgumentError("Invalid particle_bc :$particle_bc"))
    shape = CylinderShape(
        (Float64(center[1]), Float64(center[2]), Float64(center[3])),
        Float64(radius), Inf; axis = axis,
    )
    return CylindricalObstacle(
        shape, axis, particle_bc, field_bc,
        Float64(core_resistivity), Float64(surface_temp), Float64(penalization_rate),
    )
end

"Tri-axial ellipsoidal immersed obstacle with semi-axes `radii = (rx, ry, rz)`."
struct EllipsoidalObstacle <: AbstractObstacle
    shape::EllipsoidShape{Float64}
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::Float64
    surface_temp::Float64
    penalization_rate::Float64
end

@inline function Base.getproperty(o::EllipsoidalObstacle, s::Symbol)
    s === :center && return getfield(o, :shape).center
    s === :radii && return getfield(o, :shape).radii
    return getfield(o, s)
end

Base.propertynames(::EllipsoidalObstacle) = (
    :center, :radii, :shape, :particle_bc, :field_bc,
    :core_resistivity, :surface_temp, :penalization_rate,
)

function EllipsoidalObstacle(;
        center = (0.0, 0.0, 0.0),
        radii = (1.0, 1.0, 1.0),
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
    )
    field_bc in _VALID_OBS_FIELD_BC || throw(ArgumentError("Invalid field_bc :$field_bc"))
    particle_bc in _VALID_OBS_PARTICLE_BC || throw(ArgumentError("Invalid particle_bc :$particle_bc"))
    shape = EllipsoidShape(
        (Float64(center[1]), Float64(center[2]), Float64(center[3])),
        (Float64(radii[1]), Float64(radii[2]), Float64(radii[3]));
        FT = Float64,
    )
    return EllipsoidalObstacle(
        shape, particle_bc, field_bc,
        Float64(core_resistivity), Float64(surface_temp), Float64(penalization_rate),
    )
end

@inline LingXiaoBase.geo_shape(o::Union{SphericalObstacle, CylindricalObstacle, EllipsoidalObstacle}) =
    getfield(o, :shape)

"Signed distance from `(x, y, z)` to the surface of obstacle `o` (negative inside)."
@inline obstacle_distance(o::AbstractObstacle, x::Real, y::Real, z::Real = 0.0)::Float64 =
    Float64(signed_distance(geo_shape(o), x, y, z))

"Return `true` if `(x, y, z)` lies inside or on the boundary of obstacle `o`."
@inline is_inside_obstacle(o::AbstractObstacle, x::Real, y::Real, z::Real = 0.0)::Bool =
    contains_point(geo_shape(o), x, y, z)

"Outward unit surface normal of obstacle `o` at `(x, y, z)`."
@inline obstacle_normal(o::AbstractObstacle, x::Real, y::Real, z::Real = 0.0)::SVector{3, Float64} =
    SVector{3, Float64}(surface_normal(geo_shape(o), x, y, z))

"""
    build_obstacle_masks(obstacle::AbstractObstacle, basis, grid) -> Vector{AMReX.JliMultiFabAllocated}

Classify every spatial element across all AMR levels into an AMReX `iMultiFab`:
- `0`: pure fluid element (all GLL nodes outside obstacle)
- `1`: cut element (straddles obstacle boundary — uses conservative sub-cell upwind FV)
- `2`: pure solid element (all GLL nodes inside obstacle)
"""
function build_obstacle_masks(
        obstacle::AbstractObstacle,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
    )::Vector{AMReX.JliMultiFabAllocated} where {ND, P}
    nn = P^ND
    ξx = basis.ξ
    nlev = n_levels(grid)
    masks = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    for lev in 0:(nlev - 1)
        imf = AMReX.iMultiFab(AMReX.box_array(grid, lev), AMReX.dist_map(grid, lev), 1, 1)
        AMReX.set_val!(imf, Int32(0))
        geom = AMReX.geometry(grid, lev)
        plo = AMReX.prob_lo_tuple(geom)
        dx = AMReX.cell_sizes(geom)
        AMReX.each_fab(imf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                n_in = 0
                for sp in 1:nn
                    x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                    is_inside_obstacle(obstacle, x, y, z) && (n_in += 1)
                end
                arr[i, j, k, 1] = n_in == 0 ? Int32(0) : (n_in == nn ? Int32(2) : Int32(1))
            end
        end
        AMReX.fill_boundary!(imf, geom)
        masks[lev + 1] = imf
    end
    return masks
end

"""
    apply_obstacle_fields!(fields, obstacle, mask_imf, basis, grid, lev=0)

Enforce immersed obstacle electromagnetic boundary conditions inside `obstacle`.
"""
function apply_obstacle_fields!(
        fields::DGHybridFields{ND},
        obstacle::AbstractObstacle,
        mask_imf::AMReX.JliMultiFab,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0,
    ) where {ND, P}
    L = lev + 1
    nn = P^ND
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis.ξ
    damp = clamp(1.0 - obstacle.penalization_rate, 0.0, 1.0)

    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_a
        ey_a = AMReX.array4(fields.Ey[L], mfi)
        ez_a = AMReX.array4(fields.Ez[L], mfi)
        bx_a = AMReX.array4(fields.Bx[L], mfi)
        by_a = AMReX.array4(fields.By[L], mfi)
        bz_a = AMReX.array4(fields.Bz[L], mfi)
        ct_a = AMReX.iarray4(mask_imf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            ct_a[i, j, k, 1] == Int32(0) && continue
            for sp in 1:nn
                x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                is_inside_obstacle(obstacle, x, y, z) || continue
                if obstacle.field_bc === :conducting || obstacle.field_bc === :superconducting
                    ex_a[i, j, k, sp] = 0.0
                    ey_a[i, j, k, sp] = 0.0
                    ez_a[i, j, k, sp] = 0.0
                    if obstacle.field_bc === :superconducting
                        bx_a[i, j, k, sp] *= damp
                        by_a[i, j, k, sp] *= damp
                        bz_a[i, j, k, sp] *= damp
                    end
                elseif obstacle.field_bc === :insulating
                    ex_a[i, j, k, sp] *= damp
                    ey_a[i, j, k, sp] *= damp
                    ez_a[i, j, k, sp] *= damp
                end
            end
        end
    end
    return nothing
end

"""
    apply_obstacle_particles!(ps, obstacle, mask_imf, basis_x, basis_v, grid, lev=0)

Enforce immersed obstacle particle boundary condition (`:absorbing`, `:specular`,
or `:thermal`) on phase-space nodes lying inside `obstacle`.
"""
function apply_obstacle_particles!(
        ps::PhaseSpaceLevel{ND, FT},
        obstacle::AbstractObstacle,
        mask_imf::AMReX.JliMultiFab,
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        lev::Int = 0,
    ) where {ND, FT, P, Pv}
    nn = P^ND
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis_x.ξ
    ξv = basis_v.ξ
    vth_s = sqrt(max(obstacle.surface_temp, 1.0e-6))
    norm_th = FT(1.0e-3 / ((2π * vth_s^2)^1.5))
    inv_2v2 = FT(1.0 / (2.0 * vth_s^2))

    AMReX.each_fab(mask_imf) do mfi, vbx, ct_a
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
            ct_a[ci, cj, ck, 1] == Int32(0) && continue
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for sp in 1:nn
                x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(ND))
                is_inside_obstacle(obstacle, x, y, z) || continue
                if obstacle.particle_bc === :absorbing
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        f[β, γ, δ, sp, b] = zero(FT)
                    end
                elseif obstacle.particle_bc === :thermal
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        vx = FT(grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5))
                        vy = FT(grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5))
                        vz = FT(grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5))
                        f[β, γ, δ, sp, b] = norm_th * exp(-(vx * vx + vy * vy + vz * vz) * inv_2v2)
                    end
                else # :specular — damp inward-pointing velocity nodes
                    n_hat = obstacle_normal(obstacle, x, y, z)
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                        vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                        if vx * n_hat[1] + vy * n_hat[2] + vz * n_hat[3] < 0.0
                            f[β, γ, δ, sp, b] = zero(FT)
                        end
                    end
                end
            end
        end
    end
    return nothing
end
