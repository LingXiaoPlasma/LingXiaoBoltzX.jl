# ==============================================================================
# Immersed Obstacles with AMReX iMultiFab Cut-Cell Masks & FV Switching
# ==============================================================================

const _VALID_OBS_FIELD_BC = (:conducting, :superconducting, :dielectric, :insulating)
const _VALID_OBS_PARTICLE_BC = (:absorbing, :specular, :thermal, :reservoir)

"Spherical immersed obstacle with configurable particle (`:absorbing`, `:specular`, `:thermal`, `:reservoir`) and field BCs."
struct SphericalObstacle <: AbstractObstacle
    shape::SphereShape{Float64}
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::Float64
    surface_temp::Float64
    penalization_rate::Float64
    reservoir_n::Float64
    reservoir_T::Float64
    reservoir_r_max::Float64
    reservoir_taper::Float64
    line_tied_B1::Bool
end

@inline function Base.getproperty(o::SphericalObstacle, s::Symbol)
    s === :center && return getfield(o, :shape).center
    s === :radius && return getfield(o, :shape).radius
    return getfield(o, s)
end

Base.propertynames(::SphericalObstacle) = (
    :center, :radius, :shape, :particle_bc, :field_bc,
    :core_resistivity, :surface_temp, :penalization_rate,
    :reservoir_n, :reservoir_T, :reservoir_r_max, :reservoir_taper, :line_tied_B1,
)

function SphericalObstacle(;
        center = (0.0, 0.0, 0.0),
        radius::Real = 1.0,
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
        reservoir_n::Real = 0.35,
        reservoir_T::Real = surface_temp,
        reservoir_r_max::Real = 0.0,
        reservoir_taper::Real = 0.0,
        line_tied_B1::Bool = false,
    )
    field_bc in _VALID_OBS_FIELD_BC || throw(ArgumentError("Invalid field_bc :$field_bc"))
    particle_bc in _VALID_OBS_PARTICLE_BC || throw(ArgumentError("Invalid particle_bc :$particle_bc"))
    shape = SphereShape(Float64(center[1]), Float64(center[2]), Float64(center[3]), Float64(radius))
    return SphericalObstacle(
        shape, particle_bc, field_bc,
        Float64(core_resistivity), Float64(surface_temp), Float64(penalization_rate),
        Float64(reservoir_n), Float64(reservoir_T), Float64(reservoir_r_max),
        Float64(reservoir_taper), line_tied_B1,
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
    reservoir_n::Float64
    reservoir_T::Float64
    reservoir_r_max::Float64
    reservoir_taper::Float64
    line_tied_B1::Bool
end

@inline function Base.getproperty(o::CylindricalObstacle, s::Symbol)
    s === :center && return getfield(o, :shape).center
    s === :radius && return getfield(o, :shape).radius
    return getfield(o, s)
end

Base.propertynames(::CylindricalObstacle) = (
    :center, :radius, :axis, :shape, :particle_bc, :field_bc,
    :core_resistivity, :surface_temp, :penalization_rate,
    :reservoir_n, :reservoir_T, :reservoir_r_max, :reservoir_taper, :line_tied_B1,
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
        reservoir_n::Real = 0.35,
        reservoir_T::Real = surface_temp,
        reservoir_r_max::Real = 0.0,
        reservoir_taper::Real = 0.0,
        line_tied_B1::Bool = false,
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
        Float64(reservoir_n), Float64(reservoir_T), Float64(reservoir_r_max),
        Float64(reservoir_taper), line_tied_B1,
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

@inline _characteristic_length(o::SphericalObstacle) = o.radius
@inline _characteristic_length(o::CylindricalObstacle) = o.radius
@inline _characteristic_length(o::EllipsoidalObstacle) = minimum(o.radii)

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
    grid.is_gpu && return _gpu_build_obstacle_masks(obstacle, basis, grid)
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
    apply_obstacle_fields!(fields, obstacle, mask_imf, basis, grid, lev=0; rtol=nothing, maxiter=500)

Enforce immersed obstacle electromagnetic boundary conditions inside `obstacle`:
- `:conducting` / `:superconducting`: Smooth Brinkman Volume Penalization (`C¹` interior
  mollifier `χ` damping `E` & `ψ` smoothly to `0`, and damping `B₁` by `exp(-penalization_rate * χ)`).
- `:dielectric`: Frozen-flux core smoothing `E` & `ψ` to `0` while leaving `B₁` un-damped.
- `:insulating`: Ideal-insulator core (`∇²E = 0`) solved with matrix-free continuous GLL
  Jacobi-PCG (cached in `fields.closure_ws.obstacle_laplace[lev]`), leaving `B₁` & `ψ` untouched.
"""
function apply_obstacle_fields!(
        fields::DGHybridFields{ND},
        obstacle::AbstractObstacle,
        mask_imf::IM,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0;
        rtol::Union{Nothing, Real} = nothing,
        maxiter::Int = 500,
    ) where {ND, P, IM <: AMReX.JliMultiFab}
    if grid.is_gpu
        if obstacle.field_bc === :insulating
            return _gpu_insulating_build_and_solve!(fields, obstacle, mask_imf, basis, grid, lev, rtol, maxiter)
        end
        return _gpu_apply_brinkman_fields!(fields, obstacle, mask_imf, basis, grid, lev)
    end
    if obstacle.field_bc === :insulating
        return _apply_insulating_obstacle_fields!(fields, obstacle, mask_imf, basis, grid, lev, rtol, maxiter)
    end
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    max_dx = ND == 1 ? dx[1] : ND == 2 ? max(dx[1], dx[2]) : max(dx[1], dx[2], dx[3])
    delta = min(_characteristic_length(obstacle), 1.5 * max_dx)
    is_conducting = (obstacle.field_bc === :conducting || obstacle.field_bc === :superconducting)
    decay_rate = obstacle.penalization_rate
    line_tied = hasproperty(obstacle, :line_tied_B1) ? obstacle.line_tied_B1 : false
    _apply_brinkman_fields_mf!(
        fields.Ex[L], fields.Ey[L], fields.Ez[L], fields.psi[L],
        fields.Bx[L], fields.By[L], fields.Bz[L], mask_imf,
        obstacle, basis.ξ, plo, dx, delta, is_conducting, decay_rate, line_tied,
        Val(ND), Val(P),
    )
    return nothing
end

function _apply_brinkman_fields_mf!(
        ex_mf::MF, ey_mf::MF, ez_mf::MF, psi_mf::MF,
        bx_mf::MF, by_mf::MF, bz_mf::MF, mask_imf::IM,
        obstacle::O, ξx, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        delta::Float64, is_conducting::Bool, decay_rate::Float64, line_tied::Bool,
        ::Val{ND}, ::Val{P},
    ) where {ND, P, O <: AbstractObstacle, MF <: AMReX.JlMultiFab, IM <: AMReX.JliMultiFab}
    nn = P^ND
    inv_delta = delta > 0.0 ? inv(delta) : 0.0
    AMReX.each_fab(ex_mf) do mfi, vbx, ex_a
        ey_a = AMReX.array4(ey_mf, mfi)
        ez_a = AMReX.array4(ez_mf, mfi)
        psi_a = AMReX.array4(psi_mf, mfi)
        bx_a = AMReX.array4(bx_mf, mfi)
        by_a = AMReX.array4(by_mf, mfi)
        bz_a = AMReX.array4(bz_mf, mfi)
        ct_a = AMReX.iarray4(mask_imf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            ct_a[i, j, k, 1] == Int32(0) && continue
            for sp in 1:nn
                x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                d = obstacle_distance(obstacle, x, y, z)
                d < 0.0 || continue
                depth = -d
                chi = (depth >= delta || delta <= 0.0) ? 1.0 :
                    0.5 * (1.0 + cos(pi * ((delta - depth) * inv_delta)))
                w = 1.0 - chi
                ex_a[i, j, k, sp] *= w
                ey_a[i, j, k, sp] *= w
                ez_a[i, j, k, sp] *= w
                psi_a[i, j, k, sp] *= w
                if is_conducting
                    b_decay = line_tied ? w : exp(-decay_rate * chi)
                    bx_a[i, j, k, sp] *= b_decay
                    by_a[i, j, k, sp] *= b_decay
                    bz_a[i, j, k, sp] *= b_decay
                end
            end
        end
    end
    return nothing
end

# ==============================================================================
# Insulating Obstacle BC (∇²E = 0 inside obstacle via Matrix-Free GLL CG + PCG)
# ==============================================================================

struct InsulatingObstacleCache{ND, P, L, Obs}
    obs::Obs
    plo::NTuple{3, Float64}
    dx::NTuple{3, Float64}
    box_min::NTuple{3, Int}
    box_max::NTuple{3, Int}
    n_inside::Int
    K1D::SMatrix{P, P, Float64, L}
    inv_half_h::NTuple{3, Float64}
    Mx::Vector{Float64}
    My::Vector{Float64}
    Mz::Vector{Float64}
    inside::Array{Bool, ND}
    inv_cnt::Array{Float64, ND}
    diag_buf::Array{Float64, ND}
    u_vec::Vector{Float64}
    u::Array{Float64, ND}
    r::Array{Float64, ND}
    z::Array{Float64, ND}
    p::Array{Float64, ND}
    Ap::Array{Float64, ND}
    u_prev::NTuple{3, Array{Float64, ND}}
end

function _build_1d_mass_and_kdiag(
        n_box::Int, h::Float64, basis::GLLBasis{P, Float64}, K1D::SMatrix{P, P, Float64},
    ) where {P}
    q = P - 1
    N_cg = q * n_box + 1
    M = zeros(Float64, N_cg)
    Kdiag = zeros(Float64, N_cg)
    half_h = 0.5 * h
    inv_half_h = 2.0 / h
    @inbounds for g in 1:N_cg
        m = (g - 1) % q
        if m != 0
            a = m + 1
            M[g] = half_h * basis.w[a]
            Kdiag[g] = inv_half_h * K1D[a, a]
        else
            m_val = 0.0
            k_val = 0.0
            if g > 1
                m_val += half_h * basis.w[P]
                k_val += inv_half_h * K1D[P, P]
            end
            if g < N_cg
                m_val += half_h * basis.w[1]
                k_val += inv_half_h * K1D[1, 1]
            end
            M[g] = m_val
            Kdiag[g] = k_val
        end
    end
    return M, Kdiag
end

@inline function _cg_coord(g::Int, i_min::Int, plo_d::Float64, dx_d::Float64, ξ, q::Int)::Float64
    e0 = (g - 1) ÷ q
    m = (g - 1) % q
    if m == 0
        return plo_d + dx_d * (i_min + e0)
    end
    return plo_d + dx_d * ((i_min + e0) + (Float64(ξ[m + 1]) + 1.0) * 0.5)
end

function _scan_obstacle_bbox(mask_imf::IM, ::Val{ND}) where {ND, IM <: AMReX.JliMultiFab}
    big = typemax(Int)
    small = typemin(Int)
    bx_lo = Base.RefValue{NTuple{6, Int}}((big, small, big, small, big, small))
    AMReX.each_fab(mask_imf) do _, vbx, ct_a
        rx, ry, rz = AMReX.bounds(vbx)
        ix0, ix1, iy0, iy1, iz0, iz1 = bx_lo[]
        @inbounds for k in rz, j in ry, i in rx
            ct_a[i, j, k, 1] == Int32(0) && continue
            i < ix0 && (ix0 = i); i > ix1 && (ix1 = i)
            j < iy0 && (iy0 = j); j > iy1 && (iy1 = j)
            k < iz0 && (iz0 = k); k > iz1 && (iz1 = k)
        end
        bx_lo[] = (ix0, ix1, iy0, iy1, iz0, iz1)
    end
    ix0, ix1, iy0, iy1, iz0, iz1 = bx_lo[]
    if AMReX.parallel_nprocs() > 1
        ix0 = round(Int, AMReX.parallel_reduce_min_real(Float64(ix0)))
        ix1 = round(Int, AMReX.parallel_reduce_max_real(Float64(ix1)))
        if ND >= 2
            iy0 = round(Int, AMReX.parallel_reduce_min_real(Float64(iy0)))
            iy1 = round(Int, AMReX.parallel_reduce_max_real(Float64(iy1)))
        end
        if ND == 3
            iz0 = round(Int, AMReX.parallel_reduce_min_real(Float64(iz0)))
            iz1 = round(Int, AMReX.parallel_reduce_max_real(Float64(iz1)))
        end
    end
    if ix1 < ix0
        return ((1, 0, 0), (0, 0, 0), false)
    end
    box_min = (ix0, ND >= 2 ? iy0 : 0, ND == 3 ? iz0 : 0)
    box_max = (ix1, ND >= 2 ? iy1 : 0, ND == 3 ? iz1 : 0)
    return (box_min, box_max, true)
end

function _count_cg_multiplicity!(
        cnt::Array{Float64, ND},
        mask_imf::IM,
        box_min::NTuple{3, Int},
        box_max::NTuple{3, Int},
        ::Val{ND}, ::Val{P},
    ) where {ND, P, IM <: AMReX.JliMultiFab}
    q = P - 1
    fill!(cnt, 0.0)
    AMReX.each_fab(mask_imf) do _, vbx, _
        rx, ry, rz = AMReX.bounds(vbx)
        ir = max(first(rx), box_min[1]):min(last(rx), box_max[1])
        isempty(ir) && return
        jr = max(first(ry), box_min[2]):min(last(ry), box_max[2])
        isempty(jr) && return
        kr = max(first(rz), box_min[3]):min(last(rz), box_max[3])
        isempty(kr) && return
        @inbounds if ND == 1
            for i in ir, ax in 1:P
                gx = (i - box_min[1]) * q + ax
                cnt[gx] += 1.0
            end
        elseif ND == 2
            for j in jr, i in ir, ay in 1:P, ax in 1:P
                gx = (i - box_min[1]) * q + ax
                gy = (j - box_min[2]) * q + ay
                cnt[gx, gy] += 1.0
            end
        else
            for k in kr, j in jr, i in ir, az in 1:P, ay in 1:P, ax in 1:P
                gx = (i - box_min[1]) * q + ax
                gy = (j - box_min[2]) * q + ay
                gz = (k - box_min[3]) * q + az
                cnt[gx, gy, gz] += 1.0
            end
        end
    end
    if AMReX.parallel_nprocs() > 1
        AMReX.parallel_reduce_sum_real_vec!(vec(cnt))
    end
    return nothing
end

function _build_insulating_cache(
        obstacle::Obs,
        mask_imf::IM,
        basis::GLLBasis{P, Float64},
        plo::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        ::Val{ND},
    ) where {ND, P, Obs <: AbstractObstacle, IM <: AMReX.JliMultiFab}
    K_mat = zeros(Float64, P, P)
    @inbounds for j in 1:P, i in 1:P
        s = 0.0
        for k in 1:P
            s += Float64(basis.D[k, i]) * Float64(basis.w[k]) * Float64(basis.D[k, j])
        end
        K_mat[i, j] = s
    end
    K1D = SMatrix{P, P, Float64, P * P}(K_mat)
    inv_half_h = (2.0 / dx[1], 2.0 / dx[2], 2.0 / dx[3])

    box_min, box_max, non_empty = _scan_obstacle_bbox(mask_imf, Val(ND))
    if !non_empty
        eshape = ntuple(_ -> 1, Val(ND))
        ebuf() = zeros(Float64, eshape)
        uv = zeros(Float64, 1)
        return InsulatingObstacleCache{ND, P, P * P, Obs}(
            obstacle, plo, dx, box_min, box_max, 0, K1D, inv_half_h,
            zeros(Float64, 1), zeros(Float64, 1), zeros(Float64, 1),
            fill(false, eshape), ebuf(), ebuf(), uv, reshape(uv, eshape),
            ebuf(), ebuf(), ebuf(), ebuf(), (ebuf(), ebuf(), ebuf()),
        )
    end

    q = P - 1
    nx_box = box_max[1] - box_min[1] + 1
    ny_box = ND >= 2 ? (box_max[2] - box_min[2] + 1) : 1
    nz_box = ND == 3 ? (box_max[3] - box_min[3] + 1) : 1

    Mx, Kdx = _build_1d_mass_and_kdiag(nx_box, dx[1], basis, K1D)
    My, Kdy = ND >= 2 ? _build_1d_mass_and_kdiag(ny_box, dx[2], basis, K1D) : (ones(Float64, 1), zeros(Float64, 1))
    Mz, Kdz = ND == 3 ? _build_1d_mass_and_kdiag(nz_box, dx[3], basis, K1D) : (ones(Float64, 1), zeros(Float64, 1))

    Nx_cg = length(Mx)
    Ny_cg = ND >= 2 ? length(My) : 1
    Nz_cg = ND == 3 ? length(Mz) : 1
    cg_shape = ND == 1 ? (Nx_cg,) : ND == 2 ? (Nx_cg, Ny_cg) : (Nx_cg, Ny_cg, Nz_cg)

    cnt = zeros(Float64, cg_shape)
    _count_cg_multiplicity!(cnt, mask_imf, box_min, box_max, Val(ND), Val(P))

    inside = fill(false, cg_shape)
    inv_cnt = zeros(Float64, cg_shape)
    diag_buf = zeros(Float64, cg_shape)
    n_inside = 0
    ξ = basis.ξ

    @inbounds if ND == 1
        for gx in 1:Nx_cg
            x = _cg_coord(gx, box_min[1], plo[1], dx[1], ξ, q)
            cval = cnt[gx]
            inv_cnt[gx] = cval > 0.0 ? inv(cval) : 0.0
            full_mult = ((gx - 1) % q == 0 && 1 < gx < Nx_cg) ? 2.0 : 1.0
            is_in = (gx != 1 && gx != Nx_cg) && (cval >= full_mult - 0.5) &&
                (obstacle_distance(obstacle, x, 0.0, 0.0) < 0.0)
            inside[gx] = is_in
            d_val = Kdx[gx]
            if is_in
                n_inside += 1
                diag_buf[gx] = inv(d_val)
            else
                diag_buf[gx] = d_val
            end
        end
    elseif ND == 2
        for gy in 1:Ny_cg
            y = _cg_coord(gy, box_min[2], plo[2], dx[2], ξ, q)
            my = My[gy]; kdy = Kdy[gy]
            my_full = ((gy - 1) % q == 0 && 1 < gy < Ny_cg) ? 2.0 : 1.0
            on_y_bnd = (gy == 1 || gy == Ny_cg)
            for gx in 1:Nx_cg
                x = _cg_coord(gx, box_min[1], plo[1], dx[1], ξ, q)
                cval = cnt[gx, gy]
                inv_cnt[gx, gy] = cval > 0.0 ? inv(cval) : 0.0
                full_mult = my_full * (((gx - 1) % q == 0 && 1 < gx < Nx_cg) ? 2.0 : 1.0)
                is_in = !(gx == 1 || gx == Nx_cg || on_y_bnd) && (cval >= full_mult - 0.5) &&
                    (obstacle_distance(obstacle, x, y, 0.0) < 0.0)
                inside[gx, gy] = is_in
                d_val = my * Kdx[gx] + Mx[gx] * kdy
                if is_in
                    n_inside += 1
                    diag_buf[gx, gy] = inv(d_val)
                else
                    diag_buf[gx, gy] = d_val
                end
            end
        end
    else
        for gz in 1:Nz_cg
            z = _cg_coord(gz, box_min[3], plo[3], dx[3], ξ, q)
            mz = Mz[gz]; kdz = Kdz[gz]
            mz_full = ((gz - 1) % q == 0 && 1 < gz < Nz_cg) ? 2.0 : 1.0
            on_z_bnd = (gz == 1 || gz == Nz_cg)
            for gy in 1:Ny_cg
                y = _cg_coord(gy, box_min[2], plo[2], dx[2], ξ, q)
                my = My[gy]; kdy = Kdy[gy]
                myz_full = mz_full * (((gy - 1) % q == 0 && 1 < gy < Ny_cg) ? 2.0 : 1.0)
                on_yz_bnd = on_z_bnd || (gy == 1 || gy == Ny_cg)
                for gx in 1:Nx_cg
                    x = _cg_coord(gx, box_min[1], plo[1], dx[1], ξ, q)
                    cval = cnt[gx, gy, gz]
                    inv_cnt[gx, gy, gz] = cval > 0.0 ? inv(cval) : 0.0
                    full_mult = myz_full * (((gx - 1) % q == 0 && 1 < gx < Nx_cg) ? 2.0 : 1.0)
                    is_in = !(gx == 1 || gx == Nx_cg || on_yz_bnd) && (cval >= full_mult - 0.5) &&
                        (obstacle_distance(obstacle, x, y, z) < 0.0)
                    inside[gx, gy, gz] = is_in
                    d_val = my * mz * Kdx[gx] + Mx[gx] * mz * kdy + Mx[gx] * my * kdz
                    if is_in
                        n_inside += 1
                        diag_buf[gx, gy, gz] = inv(d_val)
                    else
                        diag_buf[gx, gy, gz] = d_val
                    end
                end
            end
        end
    end

    u_vec = zeros(Float64, prod(cg_shape))
    u = reshape(u_vec, cg_shape)
    zbuf() = zeros(Float64, cg_shape)
    return InsulatingObstacleCache{ND, P, P * P, Obs}(
        obstacle, plo, dx, box_min, box_max, n_inside, K1D, inv_half_h,
        Mx, My, Mz, inside, inv_cnt, diag_buf, u_vec, u,
        zbuf(), zbuf(), zbuf(), zbuf(), (zbuf(), zbuf(), zbuf()),
    )
end

@inline function _k1d_x_1d(u::Array{Float64, 1}, K1D::SMatrix{P, P, Float64}, inv_hx::Float64, gx::Int, Nx_cg::Int) where {P}
    q = P - 1
    m = (gx - 1) % q
    s = 0.0
    @inbounds if m != 0
        a = m + 1
        g0 = gx - a
        for k in 1:P
            s += K1D[a, k] * u[g0 + k]
        end
    else
        if gx > 1
            g0 = gx - P
            for k in 1:P
                s += K1D[P, k] * u[g0 + k]
            end
        end
        if gx < Nx_cg
            g0 = gx - 1
            for k in 1:P
                s += K1D[1, k] * u[g0 + k]
            end
        end
    end
    return inv_hx * s
end

@inline function _k1d_x_2d(u::Array{Float64, 2}, K1D::SMatrix{P, P, Float64}, inv_hx::Float64, gx::Int, gy::Int, Nx_cg::Int) where {P}
    q = P - 1
    m = (gx - 1) % q
    s = 0.0
    @inbounds if m != 0
        a = m + 1
        g0 = gx - a
        for k in 1:P
            s += K1D[a, k] * u[g0 + k, gy]
        end
    else
        if gx > 1
            g0 = gx - P
            for k in 1:P
                s += K1D[P, k] * u[g0 + k, gy]
            end
        end
        if gx < Nx_cg
            g0 = gx - 1
            for k in 1:P
                s += K1D[1, k] * u[g0 + k, gy]
            end
        end
    end
    return inv_hx * s
end

@inline function _k1d_y_2d(u::Array{Float64, 2}, K1D::SMatrix{P, P, Float64}, inv_hy::Float64, gx::Int, gy::Int, Ny_cg::Int) where {P}
    q = P - 1
    m = (gy - 1) % q
    s = 0.0
    @inbounds if m != 0
        a = m + 1
        g0 = gy - a
        for k in 1:P
            s += K1D[a, k] * u[gx, g0 + k]
        end
    else
        if gy > 1
            g0 = gy - P
            for k in 1:P
                s += K1D[P, k] * u[gx, g0 + k]
            end
        end
        if gy < Ny_cg
            g0 = gy - 1
            for k in 1:P
                s += K1D[1, k] * u[gx, g0 + k]
            end
        end
    end
    return inv_hy * s
end

@inline function _k1d_x_3d(u::Array{Float64, 3}, K1D::SMatrix{P, P, Float64}, inv_hx::Float64, gx::Int, gy::Int, gz::Int, Nx_cg::Int) where {P}
    q = P - 1
    m = (gx - 1) % q
    s = 0.0
    @inbounds if m != 0
        a = m + 1
        g0 = gx - a
        for k in 1:P
            s += K1D[a, k] * u[g0 + k, gy, gz]
        end
    else
        if gx > 1
            g0 = gx - P
            for k in 1:P
                s += K1D[P, k] * u[g0 + k, gy, gz]
            end
        end
        if gx < Nx_cg
            g0 = gx - 1
            for k in 1:P
                s += K1D[1, k] * u[g0 + k, gy, gz]
            end
        end
    end
    return inv_hx * s
end

@inline function _k1d_y_3d(u::Array{Float64, 3}, K1D::SMatrix{P, P, Float64}, inv_hy::Float64, gx::Int, gy::Int, gz::Int, Ny_cg::Int) where {P}
    q = P - 1
    m = (gy - 1) % q
    s = 0.0
    @inbounds if m != 0
        a = m + 1
        g0 = gy - a
        for k in 1:P
            s += K1D[a, k] * u[gx, g0 + k, gz]
        end
    else
        if gy > 1
            g0 = gy - P
            for k in 1:P
                s += K1D[P, k] * u[gx, g0 + k, gz]
            end
        end
        if gy < Ny_cg
            g0 = gy - 1
            for k in 1:P
                s += K1D[1, k] * u[gx, g0 + k, gz]
            end
        end
    end
    return inv_hy * s
end

@inline function _k1d_z_3d(u::Array{Float64, 3}, K1D::SMatrix{P, P, Float64}, inv_hz::Float64, gx::Int, gy::Int, gz::Int, Nz_cg::Int) where {P}
    q = P - 1
    m = (gz - 1) % q
    s = 0.0
    @inbounds if m != 0
        a = m + 1
        g0 = gz - a
        for k in 1:P
            s += K1D[a, k] * u[gx, gy, g0 + k]
        end
    else
        if gz > 1
            g0 = gz - P
            for k in 1:P
                s += K1D[P, k] * u[gx, gy, g0 + k]
            end
        end
        if gz < Nz_cg
            g0 = gz - 1
            for k in 1:P
                s += K1D[1, k] * u[gx, gy, g0 + k]
            end
        end
    end
    return inv_hz * s
end

function _apply_stiffness_cg!(y::Array{Float64, 1}, x::Array{Float64, 1}, c::InsulatingObstacleCache{1, P}, sign_scale::Float64) where {P}
    K1D = c.K1D; inv_hx = c.inv_half_h[1]; inside = c.inside
    Nx_cg = length(x)
    @inbounds for gx in 1:Nx_cg
        y[gx] = inside[gx] ? sign_scale * _k1d_x_1d(x, K1D, inv_hx, gx, Nx_cg) : 0.0
    end
    return nothing
end

function _apply_stiffness_cg!(y::Array{Float64, 2}, x::Array{Float64, 2}, c::InsulatingObstacleCache{2, P}, sign_scale::Float64) where {P}
    K1D = c.K1D; inv_h = c.inv_half_h; Mx = c.Mx; My = c.My; inside = c.inside
    Nx_cg, Ny_cg = size(x)
    @inbounds for gy in 1:Ny_cg, gx in 1:Nx_cg
        if inside[gx, gy]
            val = My[gy] * _k1d_x_2d(x, K1D, inv_h[1], gx, gy, Nx_cg) +
                Mx[gx] * _k1d_y_2d(x, K1D, inv_h[2], gx, gy, Ny_cg)
            y[gx, gy] = sign_scale * val
        else
            y[gx, gy] = 0.0
        end
    end
    return nothing
end

function _apply_stiffness_cg!(y::Array{Float64, 3}, x::Array{Float64, 3}, c::InsulatingObstacleCache{3, P}, sign_scale::Float64) where {P}
    K1D = c.K1D; inv_h = c.inv_half_h; Mx = c.Mx; My = c.My; Mz = c.Mz; inside = c.inside
    Nx_cg, Ny_cg, Nz_cg = size(x)
    @inbounds for gz in 1:Nz_cg, gy in 1:Ny_cg, gx in 1:Nx_cg
        if inside[gx, gy, gz]
            val = My[gy] * Mz[gz] * _k1d_x_3d(x, K1D, inv_h[1], gx, gy, gz, Nx_cg) +
                Mx[gx] * Mz[gz] * _k1d_y_3d(x, K1D, inv_h[2], gx, gy, gz, Ny_cg) +
                Mx[gx] * My[gy] * _k1d_z_3d(x, K1D, inv_h[3], gx, gy, gz, Nz_cg)
            y[gx, gy, gz] = sign_scale * val
        else
            y[gx, gy, gz] = 0.0
        end
    end
    return nothing
end

function _gather_insulating_mf!(
        u::Array{Float64, ND},
        u_vec::Vector{Float64},
        u_prev_c::Array{Float64, ND},
        inside::Array{Bool, ND},
        inv_cnt::Array{Float64, ND},
        E_mf::MF,
        box_min::NTuple{3, Int},
        box_max::NTuple{3, Int},
        ::Val{ND}, ::Val{P},
    ) where {ND, P, MF <: AMReX.JlMultiFab}
    q = P - 1
    fill!(u_vec, 0.0)
    AMReX.each_fab(E_mf) do _, vbx, e_a
        rx, ry, rz = AMReX.bounds(vbx)
        ir = max(first(rx), box_min[1]):min(last(rx), box_max[1])
        isempty(ir) && return
        jr = max(first(ry), box_min[2]):min(last(ry), box_max[2])
        isempty(jr) && return
        kr = max(first(rz), box_min[3]):min(last(rz), box_max[3])
        isempty(kr) && return
        @inbounds if ND == 1
            for i in ir, ax in 1:P
                gx = (i - box_min[1]) * q + ax
                inside[gx] || (u[gx] += Float64(e_a[i, 0, 0, ax]))
            end
        elseif ND == 2
            for j in jr, i in ir, ay in 1:P, ax in 1:P
                sp = node_index_2d(ax, ay, P)
                gx = (i - box_min[1]) * q + ax
                gy = (j - box_min[2]) * q + ay
                inside[gx, gy] || (u[gx, gy] += Float64(e_a[i, j, 0, sp]))
            end
        else
            for k in kr, j in jr, i in ir, az in 1:P, ay in 1:P, ax in 1:P
                sp = node_index_3d(ax, ay, az, P)
                gx = (i - box_min[1]) * q + ax
                gy = (j - box_min[2]) * q + ay
                gz = (k - box_min[3]) * q + az
                inside[gx, gy, gz] || (u[gx, gy, gz] += Float64(e_a[i, j, k, sp]))
            end
        end
    end
    if AMReX.parallel_nprocs() > 1
        AMReX.parallel_reduce_sum_real_vec!(u_vec)
    end
    @inbounds for idx in eachindex(u)
        u[idx] = inside[idx] ? u_prev_c[idx] : u[idx] * inv_cnt[idx]
    end
    return nothing
end

function _scatter_insulating_mf!(
        E_mf::MF,
        u::Array{Float64, ND},
        u_prev_c::Array{Float64, ND},
        inside::Array{Bool, ND},
        box_min::NTuple{3, Int},
        box_max::NTuple{3, Int},
        ::Val{ND}, ::Val{P},
    ) where {ND, P, MF <: AMReX.JlMultiFab}
    q = P - 1
    copyto!(u_prev_c, u)
    AMReX.each_fab(E_mf) do _, vbx, e_a
        rx, ry, rz = AMReX.bounds(vbx)
        ir = max(first(rx), box_min[1]):min(last(rx), box_max[1])
        isempty(ir) && return
        jr = max(first(ry), box_min[2]):min(last(ry), box_max[2])
        isempty(jr) && return
        kr = max(first(rz), box_min[3]):min(last(rz), box_max[3])
        isempty(kr) && return
        @inbounds if ND == 1
            for i in ir, ax in 1:P
                gx = (i - box_min[1]) * q + ax
                inside[gx] && (e_a[i, 0, 0, ax] = u[gx])
            end
        elseif ND == 2
            for j in jr, i in ir, ay in 1:P, ax in 1:P
                sp = node_index_2d(ax, ay, P)
                gx = (i - box_min[1]) * q + ax
                gy = (j - box_min[2]) * q + ay
                inside[gx, gy] && (e_a[i, j, 0, sp] = u[gx, gy])
            end
        else
            for k in kr, j in jr, i in ir, az in 1:P, ay in 1:P, ax in 1:P
                sp = node_index_3d(ax, ay, az, P)
                gx = (i - box_min[1]) * q + ax
                gy = (j - box_min[2]) * q + ay
                gz = (k - box_min[3]) * q + az
                inside[gx, gy, gz] && (e_a[i, j, k, sp] = u[gx, gy, gz])
            end
        end
    end
    return nothing
end

function _solve_insulating_component_mf!(
        E_mf::MF, u_prev_c::Array{Float64, ND}, c::InsulatingObstacleCache{ND, P},
        rtol::Float64, maxiter::Int,
    ) where {ND, P, MF <: AMReX.JlMultiFab}
    u, u_vec, r, z, p, Ap = c.u, c.u_vec, c.r, c.z, c.p, c.Ap
    inside, diag_buf = c.inside, c.diag_buf
    n_tot = length(u)

    _gather_insulating_mf!(u, u_vec, u_prev_c, inside, c.inv_cnt, E_mf, c.box_min, c.box_max, Val(ND), Val(P))

    u_in_max = 0.0
    u_bnd_max = 0.0
    @inbounds for i in 1:n_tot
        ui = u[i]
        aui = abs(ui)
        if inside[i]
            z[i] = 0.0
            (aui > u_in_max || !isfinite(aui)) && (u_in_max = aui)
        else
            z[i] = diag_buf[i] * ui
            (aui > u_bnd_max || !isfinite(aui)) && (u_bnd_max = aui)
        end
    end
    b_scale = norm(z)

    if b_scale == 0.0
        @inbounds for i in 1:n_tot
            inside[i] && (u[i] = 0.0)
        end
        _scatter_insulating_mf!(E_mf, u, u_prev_c, inside, c.box_min, c.box_max, Val(ND), Val(P))
        return nothing
    end

    _apply_stiffness_cg!(r, u, c, -1.0)
    r_norm = norm(r)
    tol_abs = rtol * b_scale

    if r_norm > tol_abs || !isfinite(r_norm) || !isfinite(u_in_max)
        if r_norm > 2.0 * b_scale || u_in_max > 2.0 * u_bnd_max ||
                tol_abs <= 16.0 * eps(Float64) * r_norm || !isfinite(r_norm) || !isfinite(u_in_max)
            @inbounds for i in 1:n_tot
                inside[i] && (u[i] = 0.0)
            end
            _apply_stiffness_cg!(r, u, c, -1.0)
            r_norm = norm(r)
        end

        if r_norm > tol_abs
            s = max(r_norm, floatmin(Float64))
            inv_s = inv(s)
            tol_rel = tol_abs * inv_s
            @inbounds for i in 1:n_tot
                if inside[i]
                    ri = inv_s * r[i]
                    r[i] = ri
                    zi = diag_buf[i] * ri
                    z[i] = zi
                    p[i] = zi
                else
                    z[i] = 0.0
                    p[i] = 0.0
                end
            end
            rz = dot(r, z)
            if rz > floatmin(Float64) && isfinite(rz)
                for _ in 1:maxiter
                    _apply_stiffness_cg!(Ap, p, c, 1.0)
                    pAp = dot(p, Ap)
                    (!(pAp > floatmin(Float64)) || !isfinite(pAp)) && break
                    alpha = rz / pAp
                    u_step = alpha * s
                    @inbounds for i in 1:n_tot
                        if inside[i]
                            u[i] += u_step * p[i]
                            ri = r[i] - alpha * Ap[i]
                            r[i] = ri
                            z[i] = diag_buf[i] * ri
                        end
                    end
                    norm(r) <= tol_rel && break
                    rz_new = dot(r, z)
                    (!(rz_new > floatmin(Float64)) || !isfinite(rz_new)) && break
                    beta = rz_new / rz
                    @inbounds for i in 1:n_tot
                        inside[i] && (p[i] = z[i] + beta * p[i])
                    end
                    rz = rz_new
                end
            end
        end
    end

    _scatter_insulating_mf!(E_mf, u, u_prev_c, inside, c.box_min, c.box_max, Val(ND), Val(P))
    return nothing
end

function _apply_insulating_with_cache!(
        Ex_mf::MF, Ey_mf::MF, Ez_mf::MF, c::InsulatingObstacleCache{ND, P},
        rtol_val::Float64, maxiter::Int,
    ) where {ND, P, MF <: AMReX.JlMultiFab}
    c.n_inside == 0 && return nothing
    _solve_insulating_component_mf!(Ex_mf, c.u_prev[1], c, rtol_val, maxiter)
    _solve_insulating_component_mf!(Ey_mf, c.u_prev[2], c, rtol_val, maxiter)
    _solve_insulating_component_mf!(Ez_mf, c.u_prev[3], c, rtol_val, maxiter)
    return nothing
end

function _apply_insulating_obstacle_fields!(
        fields::DGHybridFields{ND},
        obstacle::Obs,
        mask_imf::IM,
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int,
        rtol::Union{Nothing, Real},
        maxiter::Int,
    ) where {ND, P, Obs <: AbstractObstacle, IM <: AMReX.JliMultiFab}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    rtol_val = rtol === nothing ? 1.0e-11 : Float64(rtol)
    lap_dict = fields.closure_ws.obstacle_laplace
    raw = get(lap_dict, lev, nothing)
    CacheT = InsulatingObstacleCache{ND, P, P * P, Obs}
    cache = if raw isa CacheT && raw.obs == obstacle && raw.plo == plo && raw.dx == dx
        raw::CacheT
    else
        c_new = _build_insulating_cache(obstacle, mask_imf, basis, plo, dx, Val(ND))
        lap_dict[lev] = c_new
        c_new
    end
    _apply_insulating_with_cache!(fields.Ex[L], fields.Ey[L], fields.Ez[L], cache, rtol_val, maxiter)
    AMReX.fill_boundary!(fields.Ex[L], geom)
    AMReX.fill_boundary!(fields.Ey[L], geom)
    AMReX.fill_boundary!(fields.Ez[L], geom)
    return nothing
end

@inline function _obs_interp_3d(
        f4::AbstractArray{Float64, 4}, k::Int,
        wx::SVector{Pv, Float64}, wy::SVector{Pv, Float64}, wz::SVector{Pv, Float64},
    )::Float64 where {Pv}
    val = 0.0
    @inbounds for δ in 1:Pv
        wz_d = wz[δ]
        for γ in 1:Pv
            wyz = wy[γ] * wz_d
            for β in 1:Pv
                val += wx[β] * wyz * f4[β, γ, δ, k]
            end
        end
    end
    return val
end

@inline function _obs_lagrange_1d(ξ::SVector{Pv, Float64}, x::Float64) where {Pv}
    return SVector{Pv, Float64}(
        ntuple(Val(Pv)) do k
            wk = 1.0
            @inbounds for j in 1:Pv
                j == k && continue
                wk *= (x - ξ[j]) / (ξ[k] - ξ[j])
            end
            wk
        end
    )
end

function _apply_obstacle_particles_reflect_patch!(
        f::Array{FT, 5}, coords::Matrix{Int32},
        offsets::Vector{Int}, blocks::Vector{Int},
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ct_a, obstacle::AbstractObstacle,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, delta_p::Float64,
        ξx, ::Val{ND}, ::Val{P}, ::Val{Pv},
        vmin::NTuple{3, Float64}, dv::NTuple{3, Float64}, Nv::NTuple{3, Int},
        vx_tbl::Matrix{Float64}, vy_tbl::Matrix{Float64}, vz_tbl::Matrix{Float64},
        ξv::SVector{Pv, Float64}, wv::SVector{Pv, Float64}, Jv::Float64,
        v_to_b::Array{Int, 3},
        f_snap_buf::Vector{Float64}, f_delta_buf::Vector{Float64},
    ) where {ND, FT, P, Pv}
    ilo, jlo, klo = first(rx), first(ry), first(rz)
    nx, ny = length(rx), length(ry)
    nn = P^ND
    nvx, nvy, nvz = Nv[1], Nv[2], Nv[3]
    is_specular = (obstacle.particle_bc === :specular)
    inv_dv1, inv_dv2, inv_dv3 = 1.0 / dv[1], 1.0 / dv[2], 1.0 / dv[3]
    T_eff = max(obstacle.surface_temp, 0.15 * (min(dv[1], dv[2], dv[3]) / Pv)^2)
    inv_2T = 0.5 / T_eff
    v_node_stride = Pv * Pv * Pv

    @inbounds for ck in rz, cj in ry, ci in rx
        ct_a[ci, cj, ck, 1] == Int32(0) && continue
        ic = (ci - ilo) + nx * ((cj - jlo) + ny * (ck - klo)) + 1
        r0 = offsets[ic]; r1 = offsets[ic + 1] - 1
        r0 > r1 && continue
        n_cell = r1 - r0 + 1

        req_len = v_node_stride * n_cell
        if length(f_snap_buf) < req_len
            resize!(f_snap_buf, req_len)
            resize!(f_delta_buf, req_len)
        end
        f_snap = Base.ReshapedArray(f_snap_buf, (Pv, Pv, Pv, n_cell), ())
        f_delta = Base.ReshapedArray(f_delta_buf, (Pv, Pv, Pv, n_cell), ())

        if is_specular
            for k in 1:n_cell
                b = blocks[r0 + k - 1]
                v_to_b[Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])] = k
            end
        end

        for sp in 1:nn
            x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(ND))
            d = obstacle_distance(obstacle, x, y, z)
            d > 0.0 && continue
            if d < -delta_p
                for idx_b in r0:r1
                    b = blocks[idx_b]
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        f[β, γ, δ, sp, b] = zero(FT)
                    end
                end
                continue
            end

            n_hat = obstacle_normal(obstacle, x, y, z)
            nx_h, ny_h, nz_h = Float64(n_hat[1]), Float64(n_hat[2]), Float64(n_hat[3])

            if is_specular
                n_in = 0.0
                for k in 1:n_cell
                    b = blocks[r0 + k - 1]
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv
                        vz = vz_tbl[δ, ivz]; wz = wv[δ]
                        for γ in 1:Pv
                            vy = vy_tbl[γ, ivy]; wyz = wv[γ] * wz
                            for β in 1:Pv
                                val = Float64(f[β, γ, δ, sp, b])
                                f_snap[β, γ, δ, k] = val
                                vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                if vn < 0.0 && val > 0.0
                                    n_in += (wv[β] * wyz) * val
                                end
                            end
                        end
                    end
                end

                if n_in <= 1.0e-30
                    for k in 1:n_cell
                        b = blocks[r0 + k - 1]
                        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                        for δ in 1:Pv
                            vz = vz_tbl[δ, ivz]
                            for γ in 1:Pv
                                vy = vy_tbl[γ, ivy]
                                for β in 1:Pv
                                    vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                    vn <= 0.0 && (f[β, γ, δ, sp, b] = zero(FT))
                                end
                            end
                        end
                    end
                else
                    n_ref = 0.0
                    for k in 1:n_cell
                        b = blocks[r0 + k - 1]
                        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                        for δ in 1:Pv
                            vz = vz_tbl[δ, ivz]; wz = wv[δ]
                            for γ in 1:Pv
                                vy = vy_tbl[γ, ivy]; wyz = wv[γ] * wz
                                for β in 1:Pv
                                    vx = vx_tbl[β, ivx]
                                    vn = vx * nx_h + vy * ny_h + vz * nz_h
                                    if vn > 0.0
                                        v_rx = vx - 2.0 * vn * nx_h
                                        v_ry = vy - 2.0 * vn * ny_h
                                        v_rz = vz - 2.0 * vn * nz_h
                                        sx = (v_rx - vmin[1]) * inv_dv1
                                        sy = (v_ry - vmin[2]) * inv_dv2
                                        sz = (v_rz - vmin[3]) * inv_dv3
                                        val_r = 0.0
                                        if 0.0 <= sx <= nvx && 0.0 <= sy <= nvy && 0.0 <= sz <= nvz
                                            ix_r = clamp(floor(Int, sx) + 1, 1, nvx)
                                            iy_r = clamp(floor(Int, sy) + 1, 1, nvy)
                                            iz_r = clamp(floor(Int, sz) + 1, 1, nvz)
                                            kr = v_to_b[ix_r, iy_r, iz_r]
                                            if kr > 0
                                                ξ1 = clamp(2.0 * (sx - (ix_r - 1)) - 1.0, -1.0, 1.0)
                                                ξ2 = clamp(2.0 * (sy - (iy_r - 1)) - 1.0, -1.0, 1.0)
                                                ξ3 = clamp(2.0 * (sz - (iz_r - 1)) - 1.0, -1.0, 1.0)
                                                wx_r = _obs_lagrange_1d(ξv, ξ1)
                                                wy_r = _obs_lagrange_1d(ξv, ξ2)
                                                wz_r = _obs_lagrange_1d(ξv, ξ3)
                                                val_r = max(0.0, _obs_interp_3d(f_snap, kr, wx_r, wy_r, wz_r))
                                            end
                                        end
                                        f_delta[β, γ, δ, k] = val_r
                                        n_ref += (wv[β] * wyz) * val_r
                                    end
                                end
                            end
                        end
                    end
                    n_ref *= Jv
                    n_in_phys = n_in * Jv
                    scale = n_ref > 1.0e-30 ? (n_in_phys / n_ref) : 0.0
                    for k in 1:n_cell
                        b = blocks[r0 + k - 1]
                        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                        for δ in 1:Pv
                            vz = vz_tbl[δ, ivz]
                            for γ in 1:Pv
                                vy = vy_tbl[γ, ivy]
                                for β in 1:Pv
                                    vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                    if vn > 0.0
                                        f[β, γ, δ, sp, b] += FT(scale * f_delta[β, γ, δ, k])
                                    else
                                        f[β, γ, δ, sp, b] = zero(FT)
                                    end
                                end
                            end
                        end
                    end
                end
            else # :thermal
                n_in = 0.0
                for k in 1:n_cell
                    b = blocks[r0 + k - 1]
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv
                        vz = vz_tbl[δ, ivz]; wz = wv[δ]
                        for γ in 1:Pv
                            vy = vy_tbl[γ, ivy]; wyz = wv[γ] * wz
                            for β in 1:Pv
                                vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                if vn < 0.0
                                    val = Float64(f[β, γ, δ, sp, b])
                                    val > 0.0 && (n_in += (wv[β] * wyz) * val)
                                end
                            end
                        end
                    end
                end
                n_in *= Jv
                if n_in <= 1.0e-30
                    for k in 1:n_cell
                        b = blocks[r0 + k - 1]
                        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                        for δ in 1:Pv
                            vz = vz_tbl[δ, ivz]
                            for γ in 1:Pv
                                vy = vy_tbl[γ, ivy]
                                for β in 1:Pv
                                    vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                    vn <= 0.0 && (f[β, γ, δ, sp, b] = zero(FT))
                                end
                            end
                        end
                    end
                else
                    N_g = 0.0
                    for k in 1:n_cell
                        b = blocks[r0 + k - 1]
                        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                        for δ in 1:Pv
                            vz = vz_tbl[δ, ivz]; wz = wv[δ]; vz2 = vz * vz
                            for γ in 1:Pv
                                vy = vy_tbl[γ, ivy]; wyz = wv[γ] * wz; vyz2 = vy * vy + vz2
                                for β in 1:Pv
                                    vx = vx_tbl[β, ivx]
                                    vn = vx * nx_h + vy * ny_h + vz * nz_h
                                    if vn > 0.0
                                        g_v = vn * exp(-(vx * vx + vyz2) * inv_2T)
                                        f_delta[β, γ, δ, k] = g_v
                                        N_g += (wv[β] * wyz) * g_v
                                    end
                                end
                            end
                        end
                    end
                    N_g *= Jv
                    alpha = N_g > 1.0e-30 ? (n_in / N_g) : 0.0
                    for k in 1:n_cell
                        b = blocks[r0 + k - 1]
                        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                        for δ in 1:Pv
                            vz = vz_tbl[δ, ivz]
                            for γ in 1:Pv
                                vy = vy_tbl[γ, ivy]
                                for β in 1:Pv
                                    vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                    if vn > 0.0
                                        f[β, γ, δ, sp, b] += FT(alpha * f_delta[β, γ, δ, k])
                                    else
                                        f[β, γ, δ, sp, b] = zero(FT)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end

        if is_specular
            for k in 1:n_cell
                b = blocks[r0 + k - 1]
                v_to_b[Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])] = 0
            end
        end
    end
    return nothing
end

"""
    apply_obstacle_particles!(ps, obstacle, mask_imf, basis_x, basis_v, grid, lev=0)

Enforce immersed obstacle particle boundary condition (`:absorbing`, `:specular`,
or `:thermal`) on phase-space nodes lying inside `obstacle`:
- `:absorbing`: zero `f` everywhere inside `obstacle`.
- `:specular`: inside deep core (`d < -δ_p`), zero `f`; inside surface layer (`-δ_p ≤ d ≤ 0`),
  reflect inward phase-space density (`v · n̂ < 0`) conservatively via 3D GLL interpolation
  into outgoing velocity nodes (`v · n̂ > 0`) and clear inward nodes (`v · n̂ ≤ 0`).
- `:thermal`: inside deep core (`d < -δ_p`), zero `f`; inside surface layer (`-δ_p ≤ d ≤ 0`),
  re-emit absorbed inward density into a flux-weighted half-Maxwellian (`v · n̂ > 0`) at
  `obstacle.surface_temp` and clear inward nodes (`v · n̂ ≤ 0`).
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
    _is_gpu_ps(ps) && return _gpu_apply_obstacle_particles!(ps, obstacle, mask_imf, basis_x, basis_v, grid, lev)
    nn = P^ND
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis_x.ξ

    if obstacle.particle_bc === :absorbing
        AMReX.each_fab(mask_imf) do mfi, _, ct_a
            gid = Int(AMReX.index(mfi))
            patch = ps.patches[gid]
            coords = patch.block_coords
            f = patch.f
            @inbounds for b in 1:patch.n_active
                ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
                ct_a[ci, cj, ck, 1] == Int32(0) && continue
                for sp in 1:nn
                    x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(ND))
                    is_inside_obstacle(obstacle, x, y, z) || continue
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        f[β, γ, δ, sp, b] = zero(FT)
                    end
                end
            end
        end
        return nothing
    elseif obstacle.particle_bc === :reservoir
        return _apply_obstacle_reservoir_cpu!(ps, obstacle, mask_imf, basis_x, basis_v, grid, lev)
    end

    max_dx = ND == 1 ? dx[1] : ND == 2 ? max(dx[1], dx[2]) : max(dx[1], dx[2], dx[3])
    delta_p = min(_characteristic_length(obstacle), 1.5 * max_dx)
    Nv = grid.Nv
    vmin = (Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3]))
    dv = (Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3]))
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    wv = SVector{Pv, Float64}(basis_v.w)
    Jv = (0.5 * dv[1]) * (0.5 * dv[2]) * (0.5 * dv[3])

    vx_tbl = Matrix{Float64}(undef, Pv, Nv[1])
    vy_tbl = Matrix{Float64}(undef, Pv, Nv[2])
    vz_tbl = Matrix{Float64}(undef, Pv, Nv[3])
    @inbounds for ivx in 1:Nv[1], β in 1:Pv
        vx_tbl[β, ivx] = vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5)
    end
    @inbounds for ivy in 1:Nv[2], γ in 1:Pv
        vy_tbl[γ, ivy] = vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
    end
    @inbounds for ivz in 1:Nv[3], δ in 1:Pv
        vz_tbl[δ, ivz] = vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
    end

    v_to_b = zeros(Int, Nv[1], Nv[2], Nv[3])
    n_init = Pv * Pv * Pv * max(1, Nv[1] * Nv[2] * Nv[3] ÷ 4)
    f_snap_buf = Vector{Float64}(undef, n_init)
    f_delta_buf = Vector{Float64}(undef, n_init)

    AMReX.each_fab(mask_imf) do mfi, _, ct_a
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        patch.n_active == 0 && return
        _apply_obstacle_particles_reflect_patch!(
            patch.f, patch.block_coords, patch.cell_offsets, patch.cell_blocks,
            patch.rx, patch.ry, patch.rz, ct_a, obstacle, plo, dx, delta_p,
            ξx, Val(ND), Val(P), Val(Pv), vmin, dv, Nv,
            vx_tbl, vy_tbl, vz_tbl, ξv, wv, Jv, v_to_b, f_snap_buf, f_delta_buf,
        )
    end
    return nothing
end

function _apply_obstacle_reservoir_cpu!(
        ps::PhaseSpaceLevel{ND, FT},
        obstacle::AbstractObstacle,
        mask_imf::AMReX.JliMultiFab,
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        lev::Int,
    ) where {ND, FT, P, Pv}
    nn = P^ND
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis_x.ξ
    Nv = grid.Nv
    vmin = (Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3]))
    dv = (Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3]))
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    wv = SVector{Pv, Float64}(basis_v.w)
    Jv = (0.5 * dv[1]) * (0.5 * dv[2]) * (0.5 * dv[3])

    n_res = max(0.0, obstacle.reservoir_n)
    T_res = max(1.0e-8, obstacle.reservoir_T)
    inv_2T = 0.5 / T_res
    r_max = obstacle.reservoir_r_max > _characteristic_length(obstacle) ? obstacle.reservoir_r_max : _characteristic_length(obstacle)
    collar_w = max(0.0, r_max - _characteristic_length(obstacle))

    mx1 = Matrix{Float64}(undef, Pv, Nv[1])
    mx2 = Matrix{Float64}(undef, Pv, Nv[2])
    mx3 = Matrix{Float64}(undef, Pv, Nv[3])
    s1 = 0.0; s2 = 0.0; s3 = 0.0
    @inbounds for ivx in 1:Nv[1], β in 1:Pv
        v = vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5)
        e = exp(-(v * v) * inv_2T)
        mx1[β, ivx] = e
        s1 += wv[β] * (0.5 * dv[1]) * e
    end
    @inbounds for ivy in 1:Nv[2], γ in 1:Pv
        v = vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
        e = exp(-(v * v) * inv_2T)
        mx2[γ, ivy] = e
        s2 += wv[γ] * (0.5 * dv[2]) * e
    end
    @inbounds for ivz in 1:Nv[3], δ in 1:Pv
        v = vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
        e = exp(-(v * v) * inv_2T)
        mx3[δ, ivz] = e
        s3 += wv[δ] * (0.5 * dv[3]) * e
    end
    norm_q = 1.0 / max(1.0e-30, s1 * s2 * s3)

    AMReX.each_fab(mask_imf) do mfi, _, _
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        patch.n_active == 0 && return
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        coords = patch.block_coords
        offs = patch.cell_offsets
        cblks = patch.cell_blocks
        f = patch.f
        nx_p = length(rx); ny_p = length(ry)
        ix0 = first(rx); iy0 = first(ry); iz0 = first(rz)
        @inbounds for k in rz, j in ry, i in rx
            c_idx = (k - iz0) * nx_p * ny_p + (j - iy0) * nx_p + (i - ix0) + 1
            r0 = offs[c_idx]; r1 = offs[c_idx + 1] - 1
            r0 > r1 && continue
            for sp in 1:nn
                x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                d = obstacle_distance(obstacle, x, y, z)
                if d <= 0.0
                    for idx in r0:r1
                        b = cblks[idx]
                        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                        for δ in 1:Pv, γ in 1:Pv
                            m23 = n_res * norm_q * mx2[γ, ivy] * mx3[δ, ivz]
                            for β in 1:Pv
                                f[β, γ, δ, sp, b] = FT(m23 * mx1[β, ivx])
                            end
                        end
                    end
                elseif collar_w > 0.0 && d < collar_w
                    n_target = n_res * 0.5 * (1.0 + cos(pi * (d / collar_w)))
                    n_loc = 0.0
                    for idx in r0:r1
                        b = cblks[idx]
                        for δ in 1:Pv, γ in 1:Pv
                            w23 = wv[γ] * wv[δ]
                            for β in 1:Pv
                                n_loc += wv[β] * w23 * Float64(f[β, γ, δ, sp, b])
                            end
                        end
                    end
                    n_loc *= Jv
                    if n_loc < n_target
                        dn = (n_target - n_loc) * norm_q
                        for idx in r0:r1
                            b = cblks[idx]
                            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                            for δ in 1:Pv, γ in 1:Pv
                                m23 = dn * mx2[γ, ivy] * mx3[δ, ivz]
                                for β in 1:Pv
                                    f[β, γ, δ, sp, b] += FT(m23 * mx1[β, ivx])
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
