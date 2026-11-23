# ==============================================================================
# Kinetic Collisions (BGK, Dougherty, Cross-Species Coulomb) & Ion-Neutral Sources
# ==============================================================================

"Abstract supertype for kinetic ion collision operators."
abstract type AbstractCollisionOperator end

# ------------------------------------------------------------------------------
# 1. Fixed-Neutral BGK Collision Operator (Exact Stiff-Safe Exponential Update)
# ------------------------------------------------------------------------------

"Fixed-neutral BGK collision operator with collision rate `nu`, neutral temperature `Tn`, and bulk velocity `un`."
struct BGKCollisionOperator <: AbstractCollisionOperator
    nu::Float64
    Tn::Float64
    un::NTuple{3, Float64}
end
BGKCollisionOperator(; nu::Real = 1.0, Tn::Real = 1.0, un::NTuple{3, Real} = (0.0, 0.0, 0.0)) =
    BGKCollisionOperator(Float64(nu), Float64(Tn), (Float64(un[1]), Float64(un[2]), Float64(un[3])))

"""
    bgk_collision_step!(ps, op::BGKCollisionOperator, basis_v, grid, dt)

Exact exponential relaxation `f <- exp(-ν dt) f + (1 - exp(-ν dt)) n_i M_n(v)`
with `M_n` normalized by the discrete GLL velocity quadrature so local ion density
is conserved to machine precision.
"""
function bgk_collision_step!(
        ps::PhaseSpaceLevel{ND, FT},
        op::BGKCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
    ) where {ND, FT, Pv}
    (op.nu <= 0.0 || dt <= 0.0) && return nothing
    decay = FT(exp(-op.nu * Float64(dt)))
    one_m_decay = FT(-expm1(-op.nu * Float64(dt)))
    inv_2Tn = 1.0 / (2.0 * op.Tn)
    unx, uny, unz = op.un
    ξv = basis_v.ξ
    wv = basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    nn = grid.P^ND

    # Precompute 1D Gaussian factors along vx, vy, vz and discrete normalization
    nvx, nvy, nvz = grid.Nv
    gx = [exp(-((grid.vmin[1] + grid.dv[1] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - unx)^2) * inv_2Tn) for a in 1:Pv, iv in 1:nvx]
    gy = [exp(-((grid.vmin[2] + grid.dv[2] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - uny)^2) * inv_2Tn) for a in 1:Pv, iv in 1:nvy]
    gz = [exp(-((grid.vmin[3] + grid.dv[3] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - unz)^2) * inv_2Tn) for a in 1:Pv, iv in 1:nvz]

    for patch in values(ps.patches)
        patch.n_active == 0 && continue
        coords = patch.block_coords
        f = patch.f
        # Group blocks by spatial cell (ci, cj, ck)
        cell_map = Dict{NTuple{3, Int32}, Vector{Int}}()
        for b in 1:patch.n_active
            key = (coords[1, b], coords[2, b], coords[3, b])
            push!(get!(cell_map, key, Int[]), b)
        end
        for blist in values(cell_map)
            # Compute discrete norm of M_n over active velocity blocks of this cell
            norm_M = 0.0
            @inbounds for b in blist
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    norm_M += gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz] * Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                end
            end
            inv_norm = norm_M > 1.0e-30 ? inv(norm_M) : 0.0
            for sp in 1:nn
                n_loc = 0.0
                @inbounds for b in blist
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        n_loc += Float64(f[β, γ, δ, sp, b]) * Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                    end
                end
                pref = FT(n_loc * inv_norm) * one_m_decay
                @inbounds for b in blist
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        f[β, γ, δ, sp, b] = decay * f[β, γ, δ, sp, b] + pref * FT(gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz])
                    end
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 2. Conservative Dougherty (Lenard-Bernstein) Self-Collision Operator
# ------------------------------------------------------------------------------

"Conservative Dougherty (Lenard–Bernstein) self-collision operator preserving discrete mass, momentum, and energy."
Base.@kwdef struct DoughertyCollisionOperator <: AbstractCollisionOperator
    nu::Float64 = 0.01
    floor::Float64 = 1.0e-6
    vth_floor::Float64 = 1.0e-4
end

"""
    dougherty_collision_step!(ps, op::DoughertyCollisionOperator, basis_v, grid, dt)

Conservative BGK/Dougherty self-collision relaxation toward the local discrete
Maxwellian `M_eq(n, u, T)` fitted with exact discrete mass, momentum, and energy
conservation (`∫ [1, v, v²] (f_new - f_old) d³v = 0`).
"""
function dougherty_collision_step!(
        ps::PhaseSpaceLevel{ND, FT},
        op::DoughertyCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
    ) where {ND, FT, Pv}
    (op.nu <= 0.0 || dt <= 0.0) && return nothing
    decay = exp(-op.nu * Float64(dt))
    one_m_decay = -expm1(-op.nu * Float64(dt))
    ξv = basis_v.ξ
    wv = basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    nn = grid.P^ND

    for patch in values(ps.patches)
        patch.n_active == 0 && continue
        coords = patch.block_coords
        f = patch.f
        cell_map = Dict{NTuple{3, Int32}, Vector{Int}}()
        for b in 1:patch.n_active
            push!(get!(cell_map, (coords[1, b], coords[2, b], coords[3, b]), Int[]), b)
        end

        for blist in values(cell_map)
            for sp in 1:nn
                # 1. Measure exact discrete moments (n, u, T)
                n0 = 0.0; mx = 0.0; my = 0.0; mz = 0.0; e2 = 0.0
                @inbounds for b in blist
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                        vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                        wt = Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                        fv = Float64(f[β, γ, δ, sp, b]) * wt
                        n0 += fv; mx += fv * vx; my += fv * vy; mz += fv * vz
                        e2 += fv * (vx * vx + vy * vy + vz * vz)
                    end
                end
                n0 <= op.floor && continue
                ux = mx / n0; uy = my / n0; uz = mz / n0
                T_loc = max((e2 / n0 - (ux * ux + uy * uy + uz * uz)) / 3.0, op.vth_floor^2)

                # 2. Construct discrete Maxwellian + 5x5 conservative moment projection
                inv_2T = 1.0 / (2.0 * T_loc)
                M_sum = 0.0
                @inbounds for b in blist
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                        vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                        wt = Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                        M_sum += exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2T) * wt
                    end
                end
                M_sum <= 1.0e-30 && continue
                scale_M = n0 / M_sum

                # Compute discrepancy ΔM = M_target - M_raw and 5x5 Gram matrix G_ij = ∫ ψ_i ψ_j M_raw d³v
                G = zeros(5, 5)
                rhs5 = zeros(5)
                @inbounds for b in blist
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                        vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                        wt = Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                        mv = scale_M * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2T)
                        fv = Float64(f[β, γ, δ, sp, b])
                        ψ = SVector{5, Float64}(1.0, vx, vy, vz, vx * vx + vy * vy + vz * vz)
                        mw = mv * wt
                        diff_w = (fv - mv) * wt
                        for j in 1:5
                            rhs5[j] += diff_w * ψ[j]
                            for i in 1:5
                                G[i, j] += mw * ψ[i] * ψ[j]
                            end
                        end
                    end
                end
                λ = (G + 1.0e-14 * I) \ rhs5

                @inbounds for b in blist
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                        vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                        mv = scale_M * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2T)
                        corr = λ[1] + λ[2] * vx + λ[3] * vy + λ[4] * vz + λ[5] * (vx * vx + vy * vy + vz * vz)
                        f_eq = mv * (1.0 + corr)
                        f[β, γ, δ, sp, b] = FT(decay * Float64(f[β, γ, δ, sp, b]) + one_m_decay * f_eq)
                    end
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 3. Cross-Species Coulomb Collision Operator
# ------------------------------------------------------------------------------

"Cross-species Coulomb relaxation operator driving multi-species ions toward a common drift and temperature."
Base.@kwdef struct CoulombCollisionOperator <: AbstractCollisionOperator
    nu_0::Float64 = 0.01
    floor::Float64 = 1.0e-6
    vth_floor::Float64 = 1.0e-4
end

"""
    coulomb_collision_step!(ms_state, op::CoulombCollisionOperator, basis_v, grid, dt, lev=0)

Cross-species momentum & temperature relaxation for multi-species plasmas conserving
total mass per species, total momentum `∑ m_s n_s u_s`, and total kinetic energy.
"""
function coulomb_collision_step!(
        ms_state,
        op::CoulombCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
        lev::Int = 0,
    ) where {ND, FT, Pv}
    (op.nu_0 <= 0.0 || dt <= 0.0) && return nothing
    ns = length(ms_state.species)
    ns < 2 && return nothing
    L = lev + 1
    ξv = basis_v.ξ
    wv = basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    nn = grid.P^ND

    # Build per-species (n, u, T) and relax toward common mass-weighted equilibrium (u*, T*)
    decay = exp(-op.nu_0 * Float64(dt))
    one_m_decay = -expm1(-op.nu_0 * Float64(dt))

    gids = collect(keys(ms_state.phases[1][L].patches))
    for gid in gids
        p1 = ms_state.phases[1][L].patches[gid]
        p1.n_active == 0 && continue
        # Map cells per species
        cmaps = [Dict{NTuple{3, Int32}, Vector{Int}}() for _ in 1:ns]
        for s in 1:ns
            ps_patch = ms_state.phases[s][L].patches[gid]
            for b in 1:ps_patch.n_active
                key = (ps_patch.block_coords[1, b], ps_patch.block_coords[2, b], ps_patch.block_coords[3, b])
                push!(get!(cmaps[s], key, Int[]), b)
            end
        end

        for cell_key in keys(cmaps[1])
            for sp in 1:nn
                n_vec = zeros(ns); ux_v = zeros(ns); uy_v = zeros(ns); uz_v = zeros(ns); T_v = zeros(ns)
                for s in 1:ns
                    blist = get(cmaps[s], cell_key, Int[])
                    isempty(blist) && continue
                    p = ms_state.phases[s][L].patches[gid]
                    n0 = 0.0; mx = 0.0; my = 0.0; mz = 0.0; e2 = 0.0
                    @inbounds for b in blist
                        ivx, ivy, ivz = Int(p.block_coords[4, b]), Int(p.block_coords[5, b]), Int(p.block_coords[6, b])
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                            fv = Float64(p.f[β, γ, δ, sp, b]) * Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                            n0 += fv; mx += fv * vx; my += fv * vy; mz += fv * vz
                            e2 += fv * (vx * vx + vy * vy + vz * vz)
                        end
                    end
                    n_vec[s] = n0
                    if n0 > op.floor
                        ux_v[s] = mx / n0; uy_v[s] = my / n0; uz_v[s] = mz / n0
                        m_s = ms_state.species[s].mass
                        T_v[s] = max(m_s * (e2 / n0 - (ux_v[s]^2 + uy_v[s]^2 + uz_v[s]^2)) / 3.0, op.vth_floor^2)
                    end
                end

                # Mass-weighted common drift u* and energy-conserving common temperature T*
                rho_tot = sum(ms_state.species[s].mass * n_vec[s] for s in 1:ns)
                n_tot = sum(n_vec)
                (rho_tot <= op.floor || n_tot <= op.floor) && continue
                ux_eq = sum(ms_state.species[s].mass * n_vec[s] * ux_v[s] for s in 1:ns) / rho_tot
                uy_eq = sum(ms_state.species[s].mass * n_vec[s] * uy_v[s] for s in 1:ns) / rho_tot
                uz_eq = sum(ms_state.species[s].mass * n_vec[s] * uz_v[s] for s in 1:ns) / rho_tot
                E_tot = sum(
                    0.5 * ms_state.species[s].mass * n_vec[s] * (ux_v[s]^2 + uy_v[s]^2 + uz_v[s]^2) +
                    1.5 * n_vec[s] * T_v[s] for s in 1:ns
                )
                E_drift = 0.5 * rho_tot * (ux_eq^2 + uy_eq^2 + uz_eq^2)
                T_eq = max((2.0 / 3.0) * (E_tot - E_drift) / n_tot, op.vth_floor^2)

                for s in 1:ns
                    n_vec[s] <= op.floor && continue
                    blist = get(cmaps[s], cell_key, Int[])
                    p = ms_state.phases[s][L].patches[gid]
                    m_s = ms_state.species[s].mass
                    inv_2v2 = m_s / (2.0 * T_eq)
                    M_sum = 0.0
                    @inbounds for b in blist
                        ivx, ivy, ivz = Int(p.block_coords[4, b]), Int(p.block_coords[5, b]), Int(p.block_coords[6, b])
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                            M_sum += exp(-((vx - ux_eq)^2 + (vy - uy_eq)^2 + (vz - uz_eq)^2) * inv_2v2) * Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                        end
                    end
                    M_sum <= 1.0e-30 && continue
                    sc = n_vec[s] / M_sum
                    @inbounds for b in blist
                        ivx, ivy, ivz = Int(p.block_coords[4, b]), Int(p.block_coords[5, b]), Int(p.block_coords[6, b])
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                            mv = sc * exp(-((vx - ux_eq)^2 + (vy - uy_eq)^2 + (vz - uz_eq)^2) * inv_2v2)
                            p.f[β, γ, δ, sp, b] = FT(decay * Float64(p.f[β, γ, δ, sp, b]) + one_m_decay * mv)
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 4. Ion-Neutral Photoionization & Charge-Exchange Sources + ExosphereProfile
# ------------------------------------------------------------------------------

"Callable radial neutral exosphere density profile supporting exponential scale height `H` and power-law falloff."
struct ExosphereProfile
    n0::Float64
    r0::Float64
    inv_H::Float64
    center::NTuple{3, Float64}
    power::Float64
end

"Construct an `ExosphereProfile` with base density `n0` at `r0`, scale height `H`, `center`, and radial `power`."
function exosphere_profile(; n0::Real = 1.0, r0::Real = 1.0, H::Real = 0.5, center::NTuple{3, Real} = (0.0, 0.0, 0.0), power::Real = 0.0)
    return ExosphereProfile(Float64(n0), Float64(r0), isinf(H) ? 0.0 : inv(Float64(H)), (Float64(center[1]), Float64(center[2]), Float64(center[3])), Float64(power))
end

@inline function _eval_exo(p::ExosphereProfile, r::Float64)
    v = p.n0
    p.power > 0.0 && r > p.r0 && (v *= (p.r0 / r)^p.power)
    p.inv_H > 0.0 && r > p.r0 && (v *= exp(-(r - p.r0) * p.inv_H))
    return v
end
@inline (p::ExosphereProfile)(x::Real) = _eval_exo(p, abs(Float64(x) - p.center[1]))
@inline (p::ExosphereProfile)(x::Real, y::Real) = _eval_exo(p, hypot(Float64(x) - p.center[1], Float64(y) - p.center[2]))
@inline (p::ExosphereProfile)(x::Real, y::Real, z::Real) = _eval_exo(p, hypot(Float64(x) - p.center[1], Float64(y) - p.center[2], Float64(z) - p.center[3]))

"Ion-neutral photoionization and charge-exchange source specification with neutral temperature `Tn` and velocity `un`."
struct IonNeutralSource{QF, CXF}
    photoionization_rate::QF
    charge_exchange_rate::CXF
    Tn::Float64
    un::NTuple{3, Float64}
end
IonNeutralSource(; photoionization_rate = 0.0, charge_exchange_rate = 0.0, Tn::Real = 0.1, un::NTuple{3, Real} = (0.0, 0.0, 0.0)) =
    IonNeutralSource(photoionization_rate isa Real ? Float64(photoionization_rate) : photoionization_rate,
                     charge_exchange_rate isa Real ? Float64(charge_exchange_rate) : charge_exchange_rate,
                     Float64(Tn), (Float64(un[1]), Float64(un[2]), Float64(un[3])))

@inline function _eval_rate(r, x, y, z, ::Val{ND})::Float64 where {ND}
    r isa Real && return Float64(r)
    ND == 1 && return Float64(r(x))
    ND == 2 && return Float64(r(x, y))
    return Float64(r(x, y, z))
end

"""
    ion_source_step!(ps, src::IonNeutralSource, basis_x, basis_v, grid, dt)

Apply exact exponential charge exchange + photoionization source:
`∂f/∂t = q(x) M_n(v) - ν_cx(x) (f - n_i M_n(v))`.
"""
function ion_source_step!(
        ps::PhaseSpaceLevel{ND, FT},
        src::IonNeutralSource,
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
    ) where {ND, FT, P, Pv}
    dt_f = Float64(dt)
    dt_f <= 0.0 && return nothing
    geom = AMReX.geometry(grid, ps.lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis_x.ξ; ξv = basis_v.ξ; wv = basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    inv_2Tn = 1.0 / (2.0 * src.Tn)
    unx, uny, unz = src.un
    nvx, nvy, nvz = grid.Nv
    nn = P^ND

    gx = [exp(-((grid.vmin[1] + grid.dv[1] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - unx)^2) * inv_2Tn) for a in 1:Pv, iv in 1:nvx]
    gy = [exp(-((grid.vmin[2] + grid.dv[2] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - uny)^2) * inv_2Tn) for a in 1:Pv, iv in 1:nvy]
    gz = [exp(-((grid.vmin[3] + grid.dv[3] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - unz)^2) * inv_2Tn) for a in 1:Pv, iv in 1:nvz]

    for patch in values(ps.patches)
        patch.n_active == 0 && continue
        coords = patch.block_coords; f = patch.f
        cell_map = Dict{NTuple{3, Int32}, Vector{Int}}()
        for b in 1:patch.n_active
            push!(get!(cell_map, (coords[1, b], coords[2, b], coords[3, b]), Int[]), b)
        end
        for (ckey, blist) in cell_map
            ci, cj, ck = Int(ckey[1]), Int(ckey[2]), Int(ckey[3])
            norm_M = 0.0
            @inbounds for b in blist
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    norm_M += gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz] * Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                end
            end
            inv_norm = norm_M > 1.0e-30 ? inv(norm_M) : 0.0
            for sp in 1:nn
                x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(ND))
                q_rate = _eval_rate(src.photoionization_rate, x, y, z, Val(ND))
                cx_rate = _eval_rate(src.charge_exchange_rate, x, y, z, Val(ND))
                (q_rate == 0.0 && cx_rate == 0.0) && continue
                n_loc = 0.0
                if cx_rate > 0.0
                    @inbounds for b in blist, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        n_loc += Float64(f[β, γ, δ, sp, b]) * Float64(wv[β] * wv[γ] * wv[δ]) * vol_v
                    end
                end
                dec = cx_rate > 0.0 ? exp(-cx_rate * dt_f) : 1.0
                omd = cx_rate > 0.0 ? -expm1(-cx_rate * dt_f) : 0.0
                add_pref = FT((q_rate * dt_f + omd * n_loc) * inv_norm)
                dec_ft = FT(dec)
                @inbounds for b in blist
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        f[β, γ, δ, sp, b] = dec_ft * f[β, γ, δ, sp, b] + add_pref * FT(gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz])
                    end
                end
            end
        end
    end
    return nothing
end
