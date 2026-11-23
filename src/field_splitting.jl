# ==============================================================================
# Static Background Magnetic Field Splitting (B_total = B0 + B1)
# ==============================================================================

"""
    AbstractBackgroundField

Abstract supertype for static, curl-free background magnetic fields `B0(x, y, z)`.
When attached to a `Simulation`, `B0` is added to `B` in Generalized Ohm's Law and
the ion Lorentz force while Faraday's Law evolves only the perturbation `B1`.
"""
abstract type AbstractBackgroundField end

"Uniform static background magnetic field `B0 = (Bx, By, Bz)`."
struct UniformBackgroundField <: AbstractBackgroundField
    B0::SVector{3, Float64}
end
UniformBackgroundField(Bx::Real, By::Real, Bz::Real) =
    UniformBackgroundField(SVector{3, Float64}(Float64(Bx), Float64(By), Float64(Bz)))

"3D planetary magnetic dipole background field with core softening radius `core_radius`."
struct DipoleField <: AbstractBackgroundField
    center::SVector{3, Float64}
    moment::SVector{3, Float64}
    core_radius::Float64
end
function DipoleField(;
        center = (0.0, 0.0, 0.0),
        moment = (0.0, 0.0, -1.0),
        core_radius::Real = 1.0,
    )
    return DipoleField(
        SVector{3, Float64}(Float64(center[1]), Float64(center[2]), Float64(center[3])),
        SVector{3, Float64}(Float64(moment[1]), Float64(moment[2]), Float64(moment[3])),
        Float64(core_radius),
    )
end

"2D in-plane magnetic line-dipole background field with core softening radius `core_radius`."
struct LineDipole2D <: AbstractBackgroundField
    center::SVector{2, Float64}
    moment::Float64
    core_radius::Float64
end
function LineDipole2D(;
        center = (0.0, 0.0),
        moment::Real = 1.0,
        core_radius::Real = 0.5,
    )
    return LineDipole2D(
        SVector{2, Float64}(Float64(center[1]), Float64(center[2])),
        Float64(moment),
        Float64(core_radius),
    )
end

"""
    evaluate_background_field(bg::AbstractBackgroundField, x, y=0.0, z=0.0) -> SVector{3, Float64}

Evaluate the static background magnetic field `B0(x, y, z)`.
"""
@inline evaluate_background_field(f::UniformBackgroundField, x::Real, y::Real = 0.0, z::Real = 0.0) = f.B0

@inline function evaluate_background_field(f::DipoleField, x::Real, y::Real = 0.0, z::Real = 0.0)
    rx = Float64(x) - f.center[1]
    ry = Float64(y) - f.center[2]
    rz = Float64(z) - f.center[3]
    r = max(sqrt(rx * rx + ry * ry + rz * rz), f.core_radius)
    r3 = r * r * r
    r5 = r3 * r * r
    m = f.moment
    mdr = m[1] * rx + m[2] * ry + m[3] * rz
    return SVector{3, Float64}(
        (3.0 * mdr * rx) / r5 - m[1] / r3,
        (3.0 * mdr * ry) / r5 - m[2] / r3,
        (3.0 * mdr * rz) / r5 - m[3] / r3,
    )
end

@inline function evaluate_background_field(f::LineDipole2D, x::Real, y::Real = 0.0, z::Real = 0.0)
    rx = Float64(x) - f.center[1]
    ry = Float64(y) - f.center[2]
    r = max(hypot(rx, ry), f.core_radius)
    r4 = r^4
    return SVector{3, Float64}(
        -2.0 * f.moment * rx * ry / r4,
        f.moment * (rx * rx - ry * ry) / r4,
        0.0,
    )
end

"""
    fill_background_field!(fields, bg::AbstractBackgroundField, basis, grid)

Populate `fields.B0x`, `fields.B0y`, `fields.B0z` across all AMR levels from `bg`.
"""
function fill_background_field!(
        fields,
        bg::AbstractBackgroundField,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
    ) where {ND, P}
    nn = P^ND
    ξx = basis.ξ
    for lev in 0:finest_level(grid)
        L = lev + 1
        geom = AMReX.geometry(grid, lev)
        plo = AMReX.prob_lo_tuple(geom)
        dx = AMReX.cell_sizes(geom)
        AMReX.each_fab(fields.B0x[L]) do mfi, vbx, b0x
            b0y = AMReX.array4(fields.B0y[L], mfi)
            b0z = AMReX.array4(fields.B0z[L], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                for sp in 1:nn
                    x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                    b0 = evaluate_background_field(bg, x, y, z)
                    b0x[i, j, k, sp] = b0[1]
                    b0y[i, j, k, sp] = b0[2]
                    b0z[i, j, k, sp] = b0[3]
                end
            end
        end
    end
    fields.has_B0 = true
    return fields
end
