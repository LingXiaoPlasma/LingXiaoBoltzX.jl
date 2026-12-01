# ==============================================================================
# Kinetic Collisions (BGK + ETD2RK, Dougherty, Cross-Species Coulomb) & Sources
# ==============================================================================

"Abstract supertype for kinetic ion collision operators."
abstract type AbstractCollisionOperator end

@inline function _patch_field(patch::PhasePatch{ND, FT}, sym::Symbol) where {ND, FT}
    sym === :f && return patch.f
    sym === :f0 && return patch.f0
    sym === :rhs && return patch.rhs
    throw(ArgumentError("Unknown PhasePatch field :$sym (expected :f, :f0, or :rhs)"))
end

@inline function _vel_coord(vmin_d::FT, dv_d::FT, iv::Integer, ξ_m::FT)::FT where {FT}
    return vmin_d + dv_d * (FT(iv - 1) + (ξ_m + one(FT)) * FT(0.5))
end

# ------------------------------------------------------------------------------
# 1. Fixed-Neutral BGK Collision Operator (Exact Exponential & Cox-Matthews ETD2RK)
# ------------------------------------------------------------------------------

"Fixed-neutral BGK collision operator with collision rate `nu`, neutral temperature `Tn`, and bulk velocity `un`."
struct BGKCollisionOperator <: AbstractCollisionOperator
    nu::Float64
    Tn::Float64
    un::NTuple{3, Float64}
end
BGKCollisionOperator(; nu::Real = 1.0, Tn::Real = 1.0, un::NTuple{3, Real} = (0.0, 0.0, 0.0)) =
    BGKCollisionOperator(Float64(nu), Float64(Tn), (Float64(un[1]), Float64(un[2]), Float64(un[3])))

function _bgk_gaussian_factors(Tn::Real, un::NTuple{3, Real}, basis_v::GLLBasis{Pv, FT}, grid::DGGrid) where {Pv, FT}
    inv_2Tn = 1.0 / (2.0 * Float64(Tn))
    unx, uny, unz = Float64(un[1]), Float64(un[2]), Float64(un[3])
    ξv = basis_v.ξ
    nvx, nvy, nvz = grid.Nv
    gx = [FT(exp(-((Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - unx)^2) * inv_2Tn)) for a in 1:Pv, iv in 1:nvx]
    gy = [FT(exp(-((Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - uny)^2) * inv_2Tn)) for a in 1:Pv, iv in 1:nvy]
    gz = [FT(exp(-((Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) - unz)^2) * inv_2Tn)) for a in 1:Pv, iv in 1:nvz]
    return gx, gy, gz
end

@inline function _etd2rk_coefs(::Type{FT}, z_in::Real) where {FT}
    z = max(Float64(z_in), 0.0)
    z == 0.0 && return one(FT), one(FT), FT(0.5), zero(FT), zero(FT), zero(FT)
    ez = exp(-z)
    one_m_ez = -expm1(-z)
    if z < 1.0e-2
        one_m_phi1 = z * (0.5 - z * (1.0 / 6.0 - z * (1.0 / 24.0 - z * (1.0 / 120.0 - z * (1.0 / 720.0 - z / 5040.0)))))
        phi1 = 1.0 - one_m_phi1
        half_m_phi2 = z * (1.0 / 6.0 - z * (1.0 / 24.0 - z * (1.0 / 120.0 - z * (1.0 / 720.0 - z * (1.0 / 5040.0 - z / 40320.0)))))
        phi2 = 0.5 - half_m_phi2
    else
        phi1 = one_m_ez / z
        one_m_phi1 = 1.0 - phi1
        phi2 = one_m_phi1 / z
        half_m_phi2 = 0.5 - phi2
    end
    return FT(ez), FT(phi1), FT(phi2), FT(one_m_ez), FT(one_m_phi1), FT(half_m_phi2)
end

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
    _is_gpu_ps(ps) && return _gpu_bgk_collision_step!(ps, op, basis_v, grid, dt)
    decay = FT(exp(-op.nu * Float64(dt)))
    one_m_decay = FT(-expm1(-op.nu * Float64(dt)))
    wv = basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    nn = grid.P^ND
    gx, gy, gz = _bgk_gaussian_factors(op.Tn, op.un, basis_v, grid)

    for patch in values(ps.patches)
        patch.n_active == 0 && continue
        coords = patch.block_coords
        f = patch.f
        offsets = patch.cell_offsets
        cblocks = patch.cell_blocks
        n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)

        for ic in 1:n_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            b_start > b_end && continue

            norm_M = 0.0
            @inbounds for ptr in b_start:b_end
                b = cblocks[ptr]
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv
                    w_yz = Float64(gy[γ, ivy]) * Float64(gz[δ, ivz]) * Float64(wv[γ] * wv[δ]) * vol_v
                    for β in 1:Pv
                        norm_M += Float64(gx[β, ivx]) * Float64(wv[β]) * w_yz
                    end
                end
            end
            inv_norm = norm_M > 1.0e-30 ? inv(norm_M) : 0.0

            for sp in 1:nn
                n_loc = 0.0
                @inbounds for ptr in b_start:b_end
                    b = cblocks[ptr]
                    for δ in 1:Pv, γ in 1:Pv
                        w_yz = Float64(wv[γ] * wv[δ]) * vol_v
                        for β in 1:Pv
                            n_loc += Float64(f[β, γ, δ, sp, b]) * Float64(wv[β]) * w_yz
                        end
                    end
                end
                pref = FT(n_loc * inv_norm) * one_m_decay
                @inbounds for ptr in b_start:b_end
                    b = cblocks[ptr]
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv, γ in 1:Pv
                        pref_yz = pref * gy[γ, ivy] * gz[δ, ivz]
                        for β in 1:Pv
                            f[β, γ, δ, sp, b] = decay * f[β, γ, δ, sp, b] + pref_yz * gx[β, ivx]
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _bgk_etd2rk_patch_stage1!(
        f_out::Array{FT, 5},
        f_base::Array{FT, 5},
        f_euler1::Array{FT, 5},
        patch::PhasePatch{ND, FT},
        gx::Matrix{FT},
        gy::Matrix{FT},
        gz::Matrix{FT},
        wv::AbstractVector{FT},
        vol_v::FT,
        nn::Int,
        z::Float64,
        ::Val{Pv},
    ) where {ND, FT, Pv}
    n_act = patch.n_active
    n_act == 0 && return nothing
    if z <= 0.0
        stride = length(f_out) ÷ size(f_out, 5)
        n_tot = stride * n_act
        @inbounds @muladd for idx in 1:n_tot
            fe = f_euler1[idx]
            fn = f_base[idx]
            f_out[idx] = fe
            f_base[idx] = FT(0.5) * (fn + fe)
        end
        return nothing
    end

    c1, c2, c3, c4, c5, c6 = _etd2rk_coefs(FT, z)
    coords = patch.block_coords
    offsets = patch.cell_offsets
    cblocks = patch.cell_blocks
    n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)

    for ic in 1:n_cells
        b_start = offsets[ic]
        b_end = offsets[ic + 1] - 1
        b_start > b_end && continue

        norm_M = 0.0
        @inbounds for ptr in b_start:b_end
            b = cblocks[ptr]
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for δ in 1:Pv, γ in 1:Pv
                w_yz = Float64(gy[γ, ivy]) * Float64(gz[δ, ivz]) * Float64(wv[γ] * wv[δ]) * Float64(vol_v)
                for β in 1:Pv
                    norm_M += Float64(gx[β, ivx]) * Float64(wv[β]) * w_yz
                end
            end
        end
        inv_Z = norm_M > 1.0e-30 ? FT(inv(norm_M)) : zero(FT)

        for sp in 1:nn
            s0 = zero(FT)
            sd1 = zero(FT)
            @inbounds @muladd for ptr in b_start:b_end
                b = cblocks[ptr]
                for δ in 1:Pv, γ in 1:Pv
                    w_yz = wv[γ] * wv[δ]
                    for β in 1:Pv
                        wt = wv[β] * w_yz
                        fn_val = f_base[β, γ, δ, sp, b]
                        d1_val = f_euler1[β, γ, δ, sp, b] - fn_val
                        s0 = s0 + wt * fn_val
                        sd1 = sd1 + wt * d1_val
                    end
                end
            end
            n0 = s0 * vol_v
            dn1 = sd1 * vol_v
            m1 = (c4 * n0 + c5 * dn1) * inv_Z
            m2_delta = c6 * dn1 * inv_Z
            @inbounds @muladd for ptr in b_start:b_end
                b = cblocks[ptr]
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv
                    gyz = gy[γ, ivy] * gz[δ, ivz]
                    for β in 1:Pv
                        fn_val = f_base[β, γ, δ, sp, b]
                        d1_val = f_euler1[β, γ, δ, sp, b] - fn_val
                        g_val = gyz * gx[β, ivx]
                        f1_val = c1 * fn_val + c2 * d1_val + m1 * g_val
                        f_out[β, γ, δ, sp, b] = f1_val
                        f_base[β, γ, δ, sp, b] = f1_val - c3 * d1_val - m2_delta * g_val
                    end
                end
            end
        end
    end
    return nothing
end

function _bgk_etd2rk_patch_stage2!(
        f1::Array{FT, 5},
        f_base::Array{FT, 5},
        f_euler2::Array{FT, 5},
        patch::PhasePatch{ND, FT},
        gx::Matrix{FT},
        gy::Matrix{FT},
        gz::Matrix{FT},
        wv::AbstractVector{FT},
        vol_v::FT,
        nn::Int,
        z::Float64,
        ::Val{Pv},
    ) where {ND, FT, Pv}
    n_act = patch.n_active
    n_act == 0 && return nothing
    if z <= 0.0
        stride = length(f1) ÷ size(f1, 5)
        n_tot = stride * n_act
        @inbounds @muladd for idx in 1:n_tot
            d2 = f_euler2[idx] - f1[idx]
            f1[idx] = f_base[idx] + FT(0.5) * d2
        end
        return nothing
    end

    _, _, phi2, _, _, half_m_phi2 = _etd2rk_coefs(FT, z)
    coords = patch.block_coords
    offsets = patch.cell_offsets
    cblocks = patch.cell_blocks
    n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)

    for ic in 1:n_cells
        b_start = offsets[ic]
        b_end = offsets[ic + 1] - 1
        b_start > b_end && continue

        norm_M = 0.0
        @inbounds for ptr in b_start:b_end
            b = cblocks[ptr]
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for δ in 1:Pv, γ in 1:Pv
                w_yz = Float64(gy[γ, ivy]) * Float64(gz[δ, ivz]) * Float64(wv[γ] * wv[δ]) * Float64(vol_v)
                for β in 1:Pv
                    norm_M += Float64(gx[β, ivx]) * Float64(wv[β]) * w_yz
                end
            end
        end
        inv_Z = norm_M > 1.0e-30 ? FT(inv(norm_M)) : zero(FT)

        for sp in 1:nn
            sd2 = zero(FT)
            @inbounds @muladd for ptr in b_start:b_end
                b = cblocks[ptr]
                for δ in 1:Pv, γ in 1:Pv
                    w_yz = wv[γ] * wv[δ]
                    for β in 1:Pv
                        d2_val = f_euler2[β, γ, δ, sp, b] - f1[β, γ, δ, sp, b]
                        sd2 = sd2 + (wv[β] * w_yz) * d2_val
                    end
                end
            end
            m_d2 = half_m_phi2 * (sd2 * vol_v) * inv_Z
            @inbounds @muladd for ptr in b_start:b_end
                b = cblocks[ptr]
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv
                    gyz = gy[γ, ivy] * gz[δ, ivz]
                    for β in 1:Pv
                        d2_val = f_euler2[β, γ, δ, sp, b] - f1[β, γ, δ, sp, b]
                        g_val = gyz * gx[β, ivx]
                        f1[β, γ, δ, sp, b] = f_base[β, γ, δ, sp, b] + phi2 * d2_val + m_d2 * g_val
                    end
                end
            end
        end
    end
    return nothing
end

"""
    bgk_etd2rk_stage1!(ps, op::BGKCollisionOperator, basis_v, grid, dt)

Execute Stage 1 of Cox–Matthews ETD2RK on `ps`, reading `f^n` from `patch.f0` and
`f^n + dt N(f^n)` from `patch.rhs`, writing `f^{(1)}` to `patch.f` and preparing
`f_{\\mathrm{base}}^{(2)}` in `patch.f0`.
"""
function bgk_etd2rk_stage1!(
        ps::PhaseSpaceLevel{ND, FT},
        op::BGKCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
    ) where {ND, FT, Pv}
    z = op.nu * Float64(dt)
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nn = grid.P^ND
    gx, gy, gz = _bgk_gaussian_factors(op.Tn, op.un, basis_v, grid)
    if _is_gpu_ps(ps)
        wv = SVector{Pv, FT}(basis_v.w)
        _with_gpu_stream(grid; sync_on_exit = false) do
            for patch in ps.patch_list
                _gpu_bgk_etd2rk_stage1!(patch.f, patch.f0, patch.rhs, patch, gx, gy, gz, wv, vol_v, nn, z)
            end
        end
        return nothing
    end
    for patch in values(ps.patches)
        _bgk_etd2rk_patch_stage1!(patch.f, patch.f0, patch.rhs, patch, gx, gy, gz, basis_v.w, vol_v, nn, z, Val(Pv))
    end
    return nothing
end

function bgk_etd2rk_stage1!(
        f_out::AbstractArray{FT, 5},
        f_base::AbstractArray{FT, 5},
        f_euler1::AbstractArray{FT, 5},
        patch::PhasePatch{ND, FT},
        op::BGKCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        z::Real,
    ) where {ND, FT, Pv}
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nn = grid.P^ND
    gx, gy, gz = _bgk_gaussian_factors(op.Tn, op.un, basis_v, grid)
    if _is_gpu_patch(patch)
        return _gpu_bgk_etd2rk_stage1!(f_out, f_base, f_euler1, patch, gx, gy, gz, SVector{Pv, FT}(basis_v.w), vol_v, nn, Float64(z))
    end
    return _bgk_etd2rk_patch_stage1!(f_out, f_base, f_euler1, patch, gx, gy, gz, basis_v.w, vol_v, nn, Float64(z), Val(Pv))
end

"""
    bgk_etd2rk_stage2!(ps, op::BGKCollisionOperator, basis_v, grid, dt)

Execute Stage 2 of Cox–Matthews ETD2RK on `ps`, reading `f^{(1)}` from `patch.f`,
`f_{\\mathrm{base}}^{(2)}` from `patch.f0`, and `f^{(1)} + dt N(f^{(1)})` from `patch.rhs`,
writing `f^{n+1}` to `patch.f`.
"""
function bgk_etd2rk_stage2!(
        ps::PhaseSpaceLevel{ND, FT},
        op::BGKCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
    ) where {ND, FT, Pv}
    z = op.nu * Float64(dt)
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nn = grid.P^ND
    gx, gy, gz = _bgk_gaussian_factors(op.Tn, op.un, basis_v, grid)
    if _is_gpu_ps(ps)
        wv = SVector{Pv, FT}(basis_v.w)
        _with_gpu_stream(grid; sync_on_exit = false) do
            for patch in ps.patch_list
                _gpu_bgk_etd2rk_stage2!(patch.f, patch.f0, patch.rhs, patch, gx, gy, gz, wv, vol_v, nn, z)
            end
        end
        return nothing
    end
    for patch in values(ps.patches)
        _bgk_etd2rk_patch_stage2!(patch.f, patch.f0, patch.rhs, patch, gx, gy, gz, basis_v.w, vol_v, nn, z, Val(Pv))
    end
    return nothing
end

function bgk_etd2rk_stage2!(
        f1::AbstractArray{FT, 5},
        f_base::AbstractArray{FT, 5},
        f_euler2::AbstractArray{FT, 5},
        patch::PhasePatch{ND, FT},
        op::BGKCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        z::Real,
    ) where {ND, FT, Pv}
    vol_v = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nn = grid.P^ND
    gx, gy, gz = _bgk_gaussian_factors(op.Tn, op.un, basis_v, grid)
    if _is_gpu_patch(patch)
        return _gpu_bgk_etd2rk_stage2!(f1, f_base, f_euler2, patch, gx, gy, gz, SVector{Pv, FT}(basis_v.w), vol_v, nn, Float64(z))
    end
    return _bgk_etd2rk_patch_stage2!(f1, f_base, f_euler2, patch, gx, gy, gz, basis_v.w, vol_v, nn, Float64(z), Val(Pv))
end

# ------------------------------------------------------------------------------
# 2. Fokker–Planck Dougherty (Lenard–Bernstein) Self-Collision Operator
# ------------------------------------------------------------------------------

"""
    DoughertyCollisionOperator(; nu=0.01, sigma=8.0, floor=1e-6, vth_floor=1e-4, conservative=true)

Differential Fokker–Planck Dougherty (Lenard–Bernstein) self-collision operator:
`∂f/∂t = ν ∑_j ∂/∂v_j [ (v_j - u_j) f + v_th^2 ∂f/∂v_j ]`
with symmetric interior jump penalty `sigma` across velocity element faces and an optional
5×5 weighted L2 Lagrange-multiplier projection enforcing exact discrete conservation of
mass, momentum, and energy.
"""
Base.@kwdef struct DoughertyCollisionOperator <: AbstractCollisionOperator
    nu::Float64 = 0.01
    sigma::Float64 = 8.0
    floor::Float64 = 1.0e-6
    vth_floor::Float64 = 1.0e-4
    conservative::Bool = true
end

function _dougherty_patch!(
        R_raw::Array{FT, 5},
        f_arr::Array{FT, 5},
        patch::PhasePatch{ND, FT},
        D::AbstractMatrix{FT},
        Dw::AbstractMatrix{FT},
        w::AbstractVector{FT},
        ξ::AbstractVector{FT},
        winv::AbstractVector{FT},
        grid::DGGrid{ND},
        vol_factor::FT,
        nu::FT,
        sigma::FT,
        dens_floor::FT,
        vth_floor_sq::FT,
        cond_est::Float64,
        conservative::Bool,
        accumulate::Bool,
        ::Val{Pv},
    ) where {ND, FT, Pv}
    patch.n_active == 0 && return Float64(vth_floor_sq)
    coords = patch.block_coords
    neigh = patch.neighbors
    offsets = patch.cell_offsets
    cblocks = patch.cell_blocks
    n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
    nn = size(f_arr, 4)
    v_off = 2 * ND

    vmin = (FT(grid.vmin[1]), FT(grid.vmin[2]), FT(grid.vmin[3]))
    dv = (FT(grid.dv[1]), FT(grid.dv[2]), FT(grid.dv[3]))
    dv_inv = (FT(grid.dv_inv[1]), FT(grid.dv_inv[2]), FT(grid.dv_inv[3]))
    dscale = (FT(2) * dv_inv[1], FT(2) * dv_inv[2], FT(2) * dv_inv[3])
    half = FT(0.5)
    vth2_max = Float64(vth_floor_sq)

    @inbounds for ic in 1:n_cells
        b_start = offsets[ic]
        b_end = offsets[ic + 1] - 1
        b_start > b_end && continue

        for sp in 1:nn
            n_val = zero(FT)
            Px = zero(FT); Py = zero(FT); Pz = zero(FT); E2 = zero(FT)
            for ptr in b_start:b_end
                b = cblocks[ptr]
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                for δ in 1:Pv
                    vz = _vel_coord(vmin[3], dv[3], ivz, ξ[δ])
                    for γ in 1:Pv
                        vy = _vel_coord(vmin[2], dv[2], ivy, ξ[γ])
                        w_yz = w[γ] * w[δ] * vol_factor
                        for β in 1:Pv
                            vx = _vel_coord(vmin[1], dv[1], ivx, ξ[β])
                            v2 = vx * vx + vy * vy + vz * vz
                            wf = (w[β] * w_yz) * f_arr[β, γ, δ, sp, b]
                            n_val += wf
                            @muladd begin
                                Px = Px + wf * vx
                                Py = Py + wf * vy
                                Pz = Pz + wf * vz
                                E2 = E2 + wf * v2
                            end
                        end
                    end
                end
            end

            if n_val < dens_floor
                if !accumulate
                    for ptr in b_start:b_end
                        b = cblocks[ptr]
                        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                            R_raw[β, γ, δ, sp, b] = zero(FT)
                        end
                    end
                end
                continue
            end

            ux = Px / n_val
            uy = Py / n_val
            uz = Pz / n_val
            vth2 = max(vth_floor_sq, (E2 / n_val - (ux * ux + uy * uy + uz * uz)) / FT(3.0))
            vth2_max = max(vth2_max, Float64(vth2))

            if conservative
                b1 = zero(FT); b2 = zero(FT); b3 = zero(FT); b4 = zero(FT); b5 = zero(FT)
            end

            for ptr in b_start:b_end
                b = cblocks[ptr]
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                nb_px, nb_mx = Int(neigh[v_off + 1, b]), Int(neigh[v_off + 2, b])
                nb_py, nb_my = Int(neigh[v_off + 3, b]), Int(neigh[v_off + 4, b])
                nb_pz, nb_mz = Int(neigh[v_off + 5, b]), Int(neigh[v_off + 6, b])

                vxs = ntuple(m -> _vel_coord(vmin[1], dv[1], ivx, ξ[m]), Val(Pv))
                vys = ntuple(m -> _vel_coord(vmin[2], dv[2], ivy, ξ[m]), Val(Pv))
                vzs = ntuple(m -> _vel_coord(vmin[3], dv[3], ivz, ξ[m]), Val(Pv))

                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = vxs[β]; vy = vys[γ]; vz = vzs[δ]
                    val = f_arr[β, γ, δ, sp, b]
                    fx = ntuple(k -> f_arr[k, γ, δ, sp, b], Val(Pv))
                    fy = ntuple(k -> f_arr[β, k, δ, sp, b], Val(Pv))
                    fz = ntuple(k -> f_arr[β, γ, k, sp, b], Val(Pv))

                    sx = zero(FT); sy = zero(FT); sz = zero(FT)
                    FxR = zero(FT); FxL = zero(FT)
                    FyR = zero(FT); FyL = zero(FT)
                    FzR = zero(FT); FzL = zero(FT)

                    for m in 1:Pv
                        dfx_raw = D[m, 1] * fx[1]
                        dfy_raw = D[m, 1] * fy[1]
                        dfz_raw = D[m, 1] * fz[1]
                        @muladd for k in 2:Pv
                            dfx_raw = dfx_raw + D[m, k] * fx[k]
                            dfy_raw = dfy_raw + D[m, k] * fy[k]
                            dfz_raw = dfz_raw + D[m, k] * fz[k]
                        end

                        Fmx = (vxs[m] - ux) * fx[m] + vth2 * (dscale[1] * dfx_raw)
                        Fmy = (vys[m] - uy) * fy[m] + vth2 * (dscale[2] * dfy_raw)
                        Fmz = (vzs[m] - uz) * fz[m] + vth2 * (dscale[3] * dfz_raw)
                        @muladd begin
                            sx = sx + Dw[β, m] * Fmx
                            sy = sy + Dw[γ, m] * Fmy
                            sz = sz + Dw[δ, m] * Fmz
                        end
                        if m == Pv
                            FxR = Fmx; FyR = Fmy; FzR = Fmz
                        elseif m == 1
                            FxL = Fmx; FyL = Fmy; FzL = Fmz
                        end
                    end

                    acc = dscale[1] * sx + dscale[2] * sy + dscale[3] * sz

                    # Weak-DG symmetric interior face fluxes (no-flux Fhat = 0 on velocity boundaries)
                    if β == Pv && nb_px > 0
                        fnb = f_arr[1, γ, δ, sp, nb_px]
                        dfnb_raw = D[1, 1] * fnb
                        @muladd for k in 2:Pv
                            dfnb_raw = dfnb_raw + D[1, k] * f_arr[k, γ, δ, sp, nb_px]
                        end
                        Fnb = (vx - ux) * fnb + vth2 * (dscale[1] * dfnb_raw)
                        Fhat = half * (FxR + Fnb) + sigma * vth2 * dv_inv[1] * (fnb - val)
                        acc += dscale[1] * Fhat * winv[Pv]
                    elseif β == 1 && nb_mx > 0
                        fnb = f_arr[Pv, γ, δ, sp, nb_mx]
                        dfnb_raw = D[Pv, 1] * f_arr[1, γ, δ, sp, nb_mx]
                        @muladd for k in 2:Pv
                            dfnb_raw = dfnb_raw + D[Pv, k] * f_arr[k, γ, δ, sp, nb_mx]
                        end
                        Fnb = (vx - ux) * fnb + vth2 * (dscale[1] * dfnb_raw)
                        Fhat = half * (FxL + Fnb) - sigma * vth2 * dv_inv[1] * (fnb - val)
                        acc -= dscale[1] * Fhat * winv[1]
                    end

                    if γ == Pv && nb_py > 0
                        fnb = f_arr[β, 1, δ, sp, nb_py]
                        dfnb_raw = D[1, 1] * fnb
                        @muladd for k in 2:Pv
                            dfnb_raw = dfnb_raw + D[1, k] * f_arr[β, k, δ, sp, nb_py]
                        end
                        Fnb = (vy - uy) * fnb + vth2 * (dscale[2] * dfnb_raw)
                        Fhat = half * (FyR + Fnb) + sigma * vth2 * dv_inv[2] * (fnb - val)
                        acc += dscale[2] * Fhat * winv[Pv]
                    elseif γ == 1 && nb_my > 0
                        fnb = f_arr[β, Pv, δ, sp, nb_my]
                        dfnb_raw = D[Pv, 1] * f_arr[β, 1, δ, sp, nb_my]
                        @muladd for k in 2:Pv
                            dfnb_raw = dfnb_raw + D[Pv, k] * f_arr[β, k, δ, sp, nb_my]
                        end
                        Fnb = (vy - uy) * fnb + vth2 * (dscale[2] * dfnb_raw)
                        Fhat = half * (FyL + Fnb) - sigma * vth2 * dv_inv[2] * (fnb - val)
                        acc -= dscale[2] * Fhat * winv[1]
                    end

                    if δ == Pv && nb_pz > 0
                        fnb = f_arr[β, γ, 1, sp, nb_pz]
                        dfnb_raw = D[1, 1] * fnb
                        @muladd for k in 2:Pv
                            dfnb_raw = dfnb_raw + D[1, k] * f_arr[β, γ, k, sp, nb_pz]
                        end
                        Fnb = (vz - uz) * fnb + vth2 * (dscale[3] * dfnb_raw)
                        Fhat = half * (FzR + Fnb) + sigma * vth2 * dv_inv[3] * (fnb - val)
                        acc += dscale[3] * Fhat * winv[Pv]
                    elseif δ == 1 && nb_mz > 0
                        fnb = f_arr[β, γ, Pv, sp, nb_mz]
                        dfnb_raw = D[Pv, 1] * f_arr[β, γ, 1, sp, nb_mz]
                        @muladd for k in 2:Pv
                            dfnb_raw = dfnb_raw + D[Pv, k] * f_arr[β, γ, k, sp, nb_mz]
                        end
                        Fnb = (vz - uz) * fnb + vth2 * (dscale[3] * dfnb_raw)
                        Fhat = half * (FzL + Fnb) - sigma * vth2 * dv_inv[3] * (fnb - val)
                        acc -= dscale[3] * Fhat * winv[1]
                    end

                    r_val = nu * acc
                    if conservative
                        v2 = vx * vx + vy * vy + vz * vz
                        wr = (w[β] * w[γ] * w[δ] * vol_factor) * r_val
                        b1 += wr
                        @muladd begin
                            b2 = b2 + wr * vx
                            b3 = b3 + wr * vy
                            b4 = b4 + wr * vz
                            b5 = b5 + wr * v2
                        end
                    end
                    if accumulate
                        R_raw[β, γ, δ, sp, b] += r_val
                    else
                        R_raw[β, γ, δ, sp, b] = r_val
                    end
                end
            end

            if conservative
                b_vec = SVector{5, Float64}(Float64(b1), Float64(b2), Float64(b3), Float64(b4), Float64(b5))
                norm_M = Float64(n_val) / ((2π * Float64(vth2))^1.5)
                A_mat = zero(MMatrix{5, 5, Float64, 25})
                inv_2vth2 = 1.0 / (2.0 * Float64(vth2))

                for ptr in b_start:b_end
                    b = cblocks[ptr]
                    ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                    for δ in 1:Pv
                        vz = Float64(_vel_coord(vmin[3], dv[3], ivz, ξ[δ]))
                        dz2 = (vz - Float64(uz))^2
                        for γ in 1:Pv
                            vy = Float64(_vel_coord(vmin[2], dv[2], ivy, ξ[γ]))
                            dyz2 = (vy - Float64(uy))^2 + dz2
                            w_yz = Float64(w[γ] * w[δ] * vol_factor)
                            for β in 1:Pv
                                vx = Float64(_vel_coord(vmin[1], dv[1], ivx, ξ[β]))
                                v2 = vx * vx + vy * vy + vz * vz
                                dist2 = (vx - Float64(ux))^2 + dyz2
                                f_M = norm_M * exp(-dist2 * inv_2vth2)
                                wt = Float64(w[β]) * w_yz * f_M
                                phi = SVector{5, Float64}(1.0, vx, vy, vz, v2)
                                @muladd for j in 1:5, i in 1:5
                                    A_mat[i, j] = A_mat[i, j] + wt * phi[i] * phi[j]
                                end
                            end
                        end
                    end
                end

                for i in 1:5
                    A_mat[i, i] += cond_est
                end
                A_static = SMatrix{5, 5, Float64, 25}(A_mat)
                lambda_vec = A_static \ b_vec

                for ptr in b_start:b_end
                    b = cblocks[ptr]
                    ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                    for δ in 1:Pv
                        vz = Float64(_vel_coord(vmin[3], dv[3], ivz, ξ[δ]))
                        dz2 = (vz - Float64(uz))^2
                        for γ in 1:Pv
                            vy = Float64(_vel_coord(vmin[2], dv[2], ivy, ξ[γ]))
                            dyz2 = (vy - Float64(uy))^2 + dz2
                            for β in 1:Pv
                                vx = Float64(_vel_coord(vmin[1], dv[1], ivx, ξ[β]))
                                v2 = vx * vx + vy * vy + vz * vz
                                dist2 = (vx - Float64(ux))^2 + dyz2
                                f_M = norm_M * exp(-dist2 * inv_2vth2)
                                @muladd corr_dot = lambda_vec[1] + lambda_vec[2] * vx +
                                    lambda_vec[3] * vy + lambda_vec[4] * vz + lambda_vec[5] * v2
                                R_raw[β, γ, δ, sp, b] -= FT(corr_dot * f_M)
                            end
                        end
                    end
                end
            end
        end
    end
    return vth2_max
end

"""
    compute_dougherty_collisions!(ps, op::DoughertyCollisionOperator, basis_v, grid; src_field=:f, dest_field=:rhs, accumulate=false)

Evaluate the conservative Fokker–Planck Dougherty collision operator `C_D[f]` on `ps`.
"""
function compute_dougherty_collisions!(
        ps::PhaseSpaceLevel{ND, FT},
        op::DoughertyCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND};
        src_field::Symbol = :f,
        dest_field::Symbol = :rhs,
        accumulate::Bool = false,
    ) where {ND, FT, Pv}
    if op.nu <= 0.0
        if !accumulate
            for patch in ps.patch_list
                dst = _patch_field(patch, dest_field)
                isempty(dst) || fill!(dst, zero(FT))
            end
        end
        return nothing
    end
    _is_gpu_ps(ps) && return _gpu_compute_dougherty_collisions!(
        ps, op, basis_v, grid;
        src_field = src_field, dest_field = dest_field, accumulate = accumulate,
    )
    D = basis_v.D
    Dw = basis_v.D_weak
    vol_factor = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nu = FT(op.nu)
    sigma = FT(op.sigma)
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2
    cond_est = op.vth_floor * 1.0e-12
    for patch in values(ps.patches)
        patch.n_active == 0 && continue
        f_arr = _patch_field(patch, src_field)
        R_raw = _patch_field(patch, dest_field)
        _dougherty_patch!(
            R_raw, f_arr, patch, D, Dw, basis_v.w, basis_v.ξ, basis_v.w_inv,
            grid, vol_factor, nu, sigma, dens_floor, vth_floor_sq, cond_est,
            op.conservative, accumulate, Val(Pv),
        )
    end
    return nothing
end

function _dougherty_v_substeps(
        ps::PhaseSpaceLevel{ND, FT},
        op::DoughertyCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        D::AbstractMatrix{FT},
        D2::AbstractMatrix{FT},
        dt::Real,
    )::Int where {ND, FT, Pv}
    dt_f = Float64(dt)
    (op.nu <= 0.0 || dt_f <= 0.0) && return 1
    w = basis_v.w
    ξ = basis_v.ξ
    vol_factor = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    vmin = (FT(grid.vmin[1]), FT(grid.vmin[2]), FT(grid.vmin[3]))
    dv = (FT(grid.dv[1]), FT(grid.dv[2]), FT(grid.dv[3]))
    dens_floor = FT(op.floor)
    vth_floor_sq = op.vth_floor^2
    vth2_max = vth_floor_sq

    @inbounds for patch in values(ps.patches)
        patch.n_active == 0 && continue
        coords = patch.block_coords
        f_arr = patch.f
        offsets = patch.cell_offsets
        cblocks = patch.cell_blocks
        nn = size(f_arr, 4)
        n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
        for ic in 1:n_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            b_start > b_end && continue
            for sp in 1:nn
                n_val = zero(FT)
                Px = zero(FT); Py = zero(FT); Pz = zero(FT); E2 = zero(FT)
                for ptr in b_start:b_end
                    b = cblocks[ptr]
                    ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                    for δ in 1:Pv
                        vz = _vel_coord(vmin[3], dv[3], ivz, ξ[δ])
                        for γ in 1:Pv
                            vy = _vel_coord(vmin[2], dv[2], ivy, ξ[γ])
                            w_yz = w[γ] * w[δ] * vol_factor
                            for β in 1:Pv
                                vx = _vel_coord(vmin[1], dv[1], ivx, ξ[β])
                                v2 = vx * vx + vy * vy + vz * vz
                                wf = (w[β] * w_yz) * f_arr[β, γ, δ, sp, b]
                                n_val += wf
                                Px += wf * vx
                                Py += wf * vy
                                Pz += wf * vz
                                E2 += wf * v2
                            end
                        end
                    end
                end
                n_val < dens_floor && continue
                inv_n = inv(n_val)
                ux = Px * inv_n; uy = Py * inv_n; uz = Pz * inv_n
                vth2 = max(vth_floor_sq, Float64(E2 * inv_n - (ux * ux + uy * uy + uz * uz)) / 3.0)
                vth2 > vth2_max && (vth2_max = vth2)
            end
        end
    end

    d_norm = 0.0
    d2_norm = 0.0
    @inbounds for i in 1:Pv
        s1 = 0.0
        s2 = 0.0
        for j in 1:Pv
            s1 += abs(Float64(D[i, j]))
            s2 += abs(Float64(D2[i, j]))
        end
        s1 > d_norm && (d_norm = s1)
        s2 > d2_norm && (d2_norm = s2)
    end
    winv1 = Float64(max(basis_v.w_inv[1], basis_v.w_inv[Pv]))
    vmax_span = max(
        abs(Float64(grid.vmax[1]) - Float64(grid.vmin[1])),
        abs(Float64(grid.vmax[2]) - Float64(grid.vmin[2])),
        abs(Float64(grid.vmax[3]) - Float64(grid.vmin[3])),
    )
    rate_drag = 3.0 + vmax_span * (Float64(grid.dv_inv[1]) + Float64(grid.dv_inv[2]) + Float64(grid.dv_inv[3])) * 2.0 * d_norm
    rate_diff = 0.0
    for d in 1:3
        dv_inv_d = Float64(grid.dv_inv[d])
        rate_diff += (2.0 * dv_inv_d)^2 * d2_norm + op.sigma * dv_inv_d * winv1
    end
    total_rate = op.nu * (rate_drag + vth2_max * rate_diff)
    return max(1, ceil(Int, dt_f * total_rate / 0.8))
end

"""
    dougherty_collision_step!(ps, op::DoughertyCollisionOperator, basis_v, grid, dt; n_sub=0)

Advance `ps` under Fokker–Planck Dougherty collisions using SSP-RK2. When `n_sub <= 0`
(default), automatically determines the velocity-diffusive explicit substep count.
"""
function dougherty_collision_step!(
        ps::PhaseSpaceLevel{ND, FT},
        op::DoughertyCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real;
        n_sub::Int = 0,
    ) where {ND, FT, Pv}
    (op.nu <= 0.0 || dt <= 0.0) && return nothing
    if _is_gpu_ps(ps)
        return _gpu_dougherty_collision_step!(ps, op, basis_v, grid, dt; n_sub = n_sub)
    end
    D = basis_v.D
    Dw = basis_v.D_weak
    D2 = D * D
    n_steps = n_sub > 0 ? n_sub : _dougherty_v_substeps(ps, op, basis_v, grid, D, D2, dt)
    sub_dt = FT(Float64(dt) / n_steps)
    half = FT(0.5)

    vol_factor = FT(grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    nu = FT(op.nu)
    sigma = FT(op.sigma)
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2
    cond_est = op.vth_floor * 1.0e-12

    for patch in values(ps.patches)
        n_act = patch.n_active
        n_act == 0 && continue
        f = patch.f
        f0 = patch.f0
        k = length(patch.rhs) == length(f) ? patch.rhs : similar(f)
        stride = length(f) ÷ size(f, 5)
        n_tot = stride * n_act

        for _ in 1:n_steps
            _dougherty_patch!(
                k, f, patch, D, Dw, basis_v.w, basis_v.ξ, basis_v.w_inv,
                grid, vol_factor, nu, sigma, dens_floor, vth_floor_sq, cond_est,
                op.conservative, false, Val(Pv),
            )
            @inbounds @muladd for idx in 1:n_tot
                f_old = f[idx]
                f0[idx] = f_old
                f[idx] = f_old + sub_dt * k[idx]
            end
            _dougherty_patch!(
                k, f, patch, D, Dw, basis_v.w, basis_v.ξ, basis_v.w_inv,
                grid, vol_factor, nu, sigma, dens_floor, vth_floor_sq, cond_est,
                op.conservative, false, Val(Pv),
            )
            @inbounds @muladd for idx in 1:n_tot
                f[idx] = half * f0[idx] + half * (f[idx] + sub_dt * k[idx])
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 2b. Physical Diagnostics & H-Theorem Verification
# ------------------------------------------------------------------------------

@inline function _spatial_weight(sp::Int, basis_x::GLLBasis{P}, dx_half::Float64, ::Val{1})::Float64 where {P}
    return Float64(basis_x.w[sp]) * dx_half
end
@inline function _spatial_weight(sp::Int, basis_x::GLLBasis{P}, dx_half::Float64, ::Val{2})::Float64 where {P}
    j = (sp - 1) ÷ P + 1
    i = sp - (j - 1) * P
    return Float64(basis_x.w[i] * basis_x.w[j]) * dx_half
end
@inline function _spatial_weight(sp::Int, basis_x::GLLBasis{P}, dx_half::Float64, ::Val{3})::Float64 where {P}
    k = (sp - 1) ÷ (P * P) + 1
    rem = sp - (k - 1) * P * P
    j = (rem - 1) ÷ P + 1
    i = rem - (j - 1) * P
    return Float64(basis_x.w[i] * basis_x.w[j] * basis_x.w[k]) * dx_half
end

function _patch_entropy(
        f_arr::AbstractArray{FT, 5},
        n_act::Int,
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{ND},
        lev::Int;
        epsilon::Real = 1.0e-12,
    )::Float64 where {FT, P, Pv, ND}
    n_act == 0 && return 0.0
    geom = AMReX.geometry(grid, lev)
    dx = AMReX.cell_sizes(geom)
    dx_half = 1.0
    for d in 1:ND
        dx_half *= Float64(dx[d]) * 0.5
    end
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    wv = basis_v.w
    eps_val = Float64(epsilon)
    nn = P^ND
    S_loc = 0.0
    @inbounds for b in 1:n_act, sp in 1:nn
        wx = _spatial_weight(sp, basis_x, dx_half, Val(ND))
        for δ in 1:Pv, γ in 1:Pv
            wyz = wx * Float64(wv[γ] * wv[δ]) * vol_v
            for β in 1:Pv
                fv = Float64(f_arr[β, γ, δ, sp, b])
                if fv > 0.0
                    S_loc -= (Float64(wv[β]) * wyz) * fv * log(fv + eps_val)
                end
            end
        end
    end
    return S_loc
end

"""
    compute_entropy(ps, basis_x, basis_v, grid; field=:f, epsilon=1e-12) -> Float64

Compute the discrete kinetic entropy `S = -∫ f log(f + epsilon) dx dv` on `ps`.
"""
function compute_entropy(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{ND};
        field::Symbol = :f,
        epsilon::Real = 1.0e-12,
    )::Float64 where {ND, FT, P, Pv}
    S_loc = 0.0
    for patch in values(ps.patches)
        S_loc += _patch_entropy(_patch_field(patch, field), patch.n_active, basis_x, basis_v, grid, ps.lev; epsilon = epsilon)
    end
    return Float64(AMReX.parallel_reduce_sum_real(S_loc))
end

"""
    verify_h_theorem(S_init::Real, S_final::Real)
    verify_h_theorem(f_init_map, ps_final, basis_x, basis_v, grid; epsilon=1e-12)
    verify_h_theorem(f_init, f_final, n_active, basis_x, basis_v, grid, lev=0; epsilon=1e-12)
    verify_h_theorem(ps, basis_x, basis_v, grid; epsilon=1e-12)

Verify the discrete Boltzmann H-theorem `delta_S = S_final - S_init >= 0`.
Returns `(S_init, S_final, delta_S, is_monotonic)`.
"""
function verify_h_theorem(S_init::Real, S_final::Real)
    si = Float64(S_init)
    sf = Float64(S_final)
    dS = sf - si
    return (S_init = si, S_final = sf, delta_S = dS, is_monotonic = dS >= -1.0e-12)
end

function verify_h_theorem(
        f_init::AbstractDict{<:Integer, <:AbstractArray{FT, 5}},
        ps_final::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{ND};
        epsilon::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    S_i_loc = 0.0
    S_f_loc = 0.0
    for (gid, patch) in ps_final.patches
        S_f_loc += _patch_entropy(patch.f, patch.n_active, basis_x, basis_v, grid, ps_final.lev; epsilon = epsilon)
        if haskey(f_init, gid)
            S_i_loc += _patch_entropy(f_init[gid], patch.n_active, basis_x, basis_v, grid, ps_final.lev; epsilon = epsilon)
        end
    end
    return verify_h_theorem(
        AMReX.parallel_reduce_sum_real(S_i_loc),
        AMReX.parallel_reduce_sum_real(S_f_loc),
    )
end

function verify_h_theorem(
        f_init::AbstractArray{FT, 5},
        f_final::AbstractArray{FT, 5},
        n_active::Int,
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{ND},
        lev::Int = 0;
        epsilon::Real = 1.0e-12,
    ) where {FT, P, Pv, ND}
    si = _patch_entropy(f_init, n_active, basis_x, basis_v, grid, lev; epsilon = epsilon)
    sf = _patch_entropy(f_final, n_active, basis_x, basis_v, grid, lev; epsilon = epsilon)
    return verify_h_theorem(si, sf)
end

function verify_h_theorem(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{ND};
        epsilon::Real = 1.0e-12,
    ) where {ND, FT, P, Pv}
    si = compute_entropy(ps, basis_x, basis_v, grid; field = :f0, epsilon = epsilon)
    sf = compute_entropy(ps, basis_x, basis_v, grid; field = :f, epsilon = epsilon)
    return verify_h_theorem(si, sf)
end

"""
    measure_temperature_relaxation(ps, basis_x, basis_v, grid)

Measure directional temperatures `(Tx, Ty, Tz, T_iso)` averaged over `ps`
(MPI-reduced across ranks) for validating bi-Maxwellian isotropization.
"""
function measure_temperature_relaxation(
        ps::PhaseSpaceLevel{ND, FT},
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{ND},
    ) where {ND, FT, P, Pv}
    geom = AMReX.geometry(grid, ps.lev)
    dx = AMReX.cell_sizes(geom)
    dx_half = 1.0
    for d in 1:ND
        dx_half *= Float64(dx[d]) * 0.5
    end
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    wv = basis_v.w
    ξv = basis_v.ξ
    nn = P^ND

    m_loc = 0.0
    px_loc = 0.0; py_loc = 0.0; pz_loc = 0.0
    v2x_loc = 0.0; v2y_loc = 0.0; v2z_loc = 0.0

    @inbounds for patch in values(ps.patches)
        patch.n_active == 0 && continue
        coords = patch.block_coords
        f_arr = patch.f
        for b in 1:patch.n_active
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for sp in 1:nn
                wx = _spatial_weight(sp, basis_x, dx_half, Val(ND))
                for δ in 1:Pv
                    vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                    for γ in 1:Pv
                        vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                        wyz = wx * Float64(wv[γ] * wv[δ]) * vol_v
                        for β in 1:Pv
                            vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                            wt = Float64(wv[β]) * wyz * Float64(f_arr[β, γ, δ, sp, b])
                            m_loc += wt
                            px_loc += wt * vx; py_loc += wt * vy; pz_loc += wt * vz
                            v2x_loc += wt * vx * vx
                            v2y_loc += wt * vy * vy
                            v2z_loc += wt * vz * vz
                        end
                    end
                end
            end
        end
    end

    total_mass = Float64(AMReX.parallel_reduce_sum_real(m_loc))
    if total_mass <= 0.0
        return (Tx = 0.0, Ty = 0.0, Tz = 0.0, T_iso = 0.0)
    end
    Px = Float64(AMReX.parallel_reduce_sum_real(px_loc))
    Py = Float64(AMReX.parallel_reduce_sum_real(py_loc))
    Pz = Float64(AMReX.parallel_reduce_sum_real(pz_loc))
    v2x = Float64(AMReX.parallel_reduce_sum_real(v2x_loc))
    v2y = Float64(AMReX.parallel_reduce_sum_real(v2y_loc))
    v2z = Float64(AMReX.parallel_reduce_sum_real(v2z_loc))

    ux = Px / total_mass; uy = Py / total_mass; uz = Pz / total_mass
    Tx = v2x / total_mass - ux * ux
    Ty = v2y / total_mass - uy * uy
    Tz = v2z / total_mass - uz * uz
    T_iso = (Tx + Ty + Tz) / 3.0
    return (Tx = Tx, Ty = Ty, Tz = Tz, T_iso = T_iso)
end

# ------------------------------------------------------------------------------
# 3. Cross-Species Differential v^{-3} Coulomb Collision Operator
# ------------------------------------------------------------------------------

"""
    CoulombCollisionOperator(; species=nothing, lnΛ=10.0, nu_scale=1.0, nu_0=nothing, v_cutoff=0.0, n_sub=0, floor=1e-6, vth_floor=1e-4, sigma=8.0, conservative=true)

Cross-species differential Fokker–Planck Coulomb collision operator using velocity-dependent
collision frequency `ν_{αβ}(v) = nu_scale * n_β Z_α^2 Z_β^2 lnΛ / (m_α^2 (|v - u_β|^2 + v_cutoff^2 + v_{th,β}^2)^{3/2})`,
self-adjoint weak-DG velocity flux–divergence, and exact 4×4 Schur conservative projection
preserving per-species mass plus total momentum and total energy.
"""
struct CoulombCollisionOperator <: AbstractCollisionOperator
    species::Union{Nothing, Vector{Symbol}}
    lnΛ::Float64
    nu_scale::Float64
    v_cutoff::Float64
    n_sub::Int
    floor::Float64
    vth_floor::Float64
    sigma::Float64
    conservative::Bool
end

function CoulombCollisionOperator(;
        species::Union{Nothing, AbstractVector{Symbol}} = nothing,
        lnΛ::Real = 10.0,
        nu_scale::Union{Nothing, Real} = nothing,
        nu_0::Union{Nothing, Real} = nothing,
        v_cutoff::Real = 0.0,
        n_sub::Integer = 0,
        floor::Real = 1.0e-6,
        vth_floor::Real = 1.0e-4,
        sigma::Real = 8.0,
        conservative::Bool = true,
    )
    scale = nu_scale !== nothing ? Float64(nu_scale) : (nu_0 !== nothing ? Float64(nu_0) : 1.0)
    scale >= 0.0 || throw(ArgumentError("nu_scale must be non-negative"))
    Float64(lnΛ) >= 0.0 || throw(ArgumentError("lnΛ must be non-negative"))
    Float64(v_cutoff) >= 0.0 || throw(ArgumentError("v_cutoff must be non-negative"))
    Int(n_sub) >= 0 || throw(ArgumentError("n_sub must be >= 0"))
    return CoulombCollisionOperator(
        species === nothing ? nothing : collect(Symbol, species),
        Float64(lnΛ), scale, Float64(v_cutoff), Int(n_sub),
        Float64(floor), Float64(vth_floor), Float64(sigma), conservative,
    )
end

struct _CoulombScratch{FT <: AbstractFloat}
    charge::Vector{FT}
    mass::Vector{FT}
    active::Vector{Bool}
    n::Vector{FT}
    u::Matrix{FT}
    vth2::Vector{FT}
    M0::Vector{FT}
    M1::Matrix{FT}
    M2::Vector{FT}
    B0::Vector{FT}
    K::Matrix{FT}
end

function _CoulombScratch(::Type{FT}, species::AbstractVector, op::CoulombCollisionOperator) where {FT}
    S = length(species)
    charge = FT[FT(sp.charge) for sp in species]
    mass = FT[FT(sp.mass) for sp in species]
    active = Bool[op.species === nothing || sp.name in op.species for sp in species]
    return _CoulombScratch{FT}(
        charge, mass, active,
        zeros(FT, S), zeros(FT, 3, S), zeros(FT, S),
        zeros(FT, S), zeros(FT, 3, S), zeros(FT, S), zeros(FT, S),
        zeros(FT, 4, 4),
    )
end

function _coulomb_patch_gid!(
        f_all::Vector{Arr5},
        rhs_all::Vector{Arr5},
        patches::Vector{PatchT},
        sc::_CoulombScratch{FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        op::CoulombCollisionOperator,
        accumulate::Bool,
    )::Float64 where {ND, FT, Pv, Arr5 <: AbstractArray{FT, 5}, PatchT <: PhasePatch{ND, FT}}
    S = length(patches)
    p1 = patches[1]
    n_cells = length(p1.rx) * length(p1.ry) * length(p1.rz)
    nn = size(f_all[1], 4)
    v_off = 2 * ND

    Z = sc.charge
    mass = sc.mass
    active = sc.active
    mom_n = sc.n
    mom_u = sc.u
    mom_vth2 = sc.vth2
    K = sc.K
    B0 = sc.B0

    w = basis_v.w
    w_inv = basis_v.w_inv
    ξ = basis_v.ξ
    D = basis_v.D
    Dw = basis_v.D_weak
    vmin = (FT(grid.vmin[1]), FT(grid.vmin[2]), FT(grid.vmin[3]))
    dv = (FT(grid.dv[1]), FT(grid.dv[2]), FT(grid.dv[3]))
    dv_inv = (FT(grid.dv_inv[1]), FT(grid.dv_inv[2]), FT(grid.dv_inv[3]))
    dscale = (FT(2) * dv_inv[1], FT(2) * dv_inv[2], FT(2) * dv_inv[3])
    vol = FT(dv[1] * dv[2] * dv[3] * FT(0.125))
    half = FT(0.5)

    lu = FT(op.lnΛ)
    nu_scale = FT(op.nu_scale)
    vcut2 = FT(op.v_cutoff)^2
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2
    sigma = FT(op.sigma)
    max_diff_coef = 0.0

    @inbounds for ic in 1:n_cells
        any_blocks = false
        for s in 1:S
            offs = patches[s].cell_offsets
            if offs[ic] <= offs[ic + 1] - 1
                any_blocks = true
                break
            end
        end
        any_blocks || continue

        for sp in 1:nn
            # 1. Per-species moments at this spatial cell & node
            for s in 1:S
                ns = zero(FT); px = zero(FT); py = zero(FT); pz = zero(FT); e2 = zero(FT)
                ps_s = patches[s]
                b_s = ps_s.cell_offsets[ic]
                b_e = ps_s.cell_offsets[ic + 1] - 1
                if active[s] && b_s <= b_e
                    fs = f_all[s]
                    coords_s = ps_s.block_coords
                    cblocks_s = ps_s.cell_blocks
                    for ptr in b_s:b_e
                        b = cblocks_s[ptr]
                        ivx, ivy, ivz = coords_s[4, b], coords_s[5, b], coords_s[6, b]
                        for δ in 1:Pv
                            vz = _vel_coord(vmin[3], dv[3], ivz, ξ[δ])
                            for γ in 1:Pv
                                vy = _vel_coord(vmin[2], dv[2], ivy, ξ[γ])
                                wyz = w[γ] * w[δ] * vol
                                for β in 1:Pv
                                    vx = _vel_coord(vmin[1], dv[1], ivx, ξ[β])
                                    wtfv = (w[β] * wyz) * fs[β, γ, δ, sp, b]
                                    ns += wtfv
                                    @muladd begin
                                        px = px + wtfv * vx
                                        py = py + wtfv * vy
                                        pz = pz + wtfv * vz
                                        e2 = e2 + wtfv * (vx * vx + vy * vy + vz * vz)
                                    end
                                end
                            end
                        end
                    end
                end
                mom_n[s] = ns
                if ns >= dens_floor
                    ux = px / ns; uy = py / ns; uz = pz / ns
                    mom_u[1, s] = ux; mom_u[2, s] = uy; mom_u[3, s] = uz
                    mom_vth2[s] = max(vth_floor_sq, (e2 / ns - (ux * ux + uy * uy + uz * uz)) / FT(3))
                else
                    mom_u[1, s] = zero(FT); mom_u[2, s] = zero(FT); mom_u[3, s] = zero(FT)
                    mom_vth2[s] = vth_floor_sq
                end
            end

            any_active = false
            for s in 1:S
                any_active |= active[s] && mom_n[s] >= dens_floor
            end
            if !any_active
                if !accumulate
                    for s in 1:S
                        ps_s = patches[s]
                        b_s = ps_s.cell_offsets[ic]
                        b_e = ps_s.cell_offsets[ic + 1] - 1
                        R_s = rhs_all[s]
                        cblocks_s = ps_s.cell_blocks
                        for ptr in b_s:b_e
                            b = cblocks_s[ptr]
                            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                R_s[β, γ, δ, sp, b] = zero(FT)
                            end
                        end
                    end
                end
                continue
            end

            # 2. Raw weak-DG friction–diffusion RHS
            for α in 1:S
                ps_α = patches[α]
                b_s = ps_α.cell_offsets[ic]
                b_e = ps_α.cell_offsets[ic + 1] - 1
                b_s > b_e && continue
                Rα = rhs_all[α]
                cblocks_α = ps_α.cell_blocks
                if !(active[α] && mom_n[α] >= dens_floor)
                    if !accumulate
                        for ptr in b_s:b_e
                            b = cblocks_α[ptr]
                            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                Rα[β, γ, δ, sp, b] = zero(FT)
                            end
                        end
                    end
                    continue
                end

                fα = f_all[α]
                coords_α = ps_α.block_coords
                neigh_α = ps_α.neighbors
                mα = mass[α]

                for βs in 1:S
                    (βs != α && active[βs] && mom_n[βs] >= dens_floor) || continue
                    θβ = mom_vth2[βs]
                    s2_min = Float64(vcut2 + θβ)
                    nu_peak = Float64(nu_scale * mom_n[βs] * Z[α]^2 * Z[βs]^2 * lu / (mα * mα)) / (s2_min * sqrt(s2_min))
                    diff_peak = nu_peak * Float64(θβ * (mass[βs] / mα))
                    diff_peak > max_diff_coef && (max_diff_coef = diff_peak)
                    nu_peak > max_diff_coef && (max_diff_coef = nu_peak)
                end

                for ptr in b_s:b_e
                    b = cblocks_α[ptr]
                    ivx, ivy, ivz = coords_α[4, b], coords_α[5, b], coords_α[6, b]
                    nbp = Int(neigh_α[v_off + 1, b]); nbm = Int(neigh_α[v_off + 2, b])
                    nbp_y = Int(neigh_α[v_off + 3, b]); nbm_y = Int(neigh_α[v_off + 4, b])
                    nbp_z = Int(neigh_α[v_off + 5, b]); nbm_z = Int(neigh_α[v_off + 6, b])

                    vxs = ntuple(m -> _vel_coord(vmin[1], dv[1], ivx, ξ[m]), Val(Pv))
                    vys = ntuple(m -> _vel_coord(vmin[2], dv[2], ivy, ξ[m]), Val(Pv))
                    vzs = ntuple(m -> _vel_coord(vmin[3], dv[3], ivz, ξ[m]), Val(Pv))

                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        val = fα[β, γ, δ, sp, b]
                        fx = ntuple(k -> fα[k, γ, δ, sp, b], Val(Pv))
                        fy = ntuple(k -> fα[β, k, δ, sp, b], Val(Pv))
                        fz = ntuple(k -> fα[β, γ, k, sp, b], Val(Pv))

                        acc = zero(FT)
                        for βs in 1:S
                            (βs != α && active[βs] && mom_n[βs] >= dens_floor) || continue
                            uβx = mom_u[1, βs]; uβy = mom_u[2, βs]; uβz = mom_u[3, βs]
                            θβ = mom_vth2[βs]
                            diff = θβ * (mass[βs] / mα)
                            nu0 = nu_scale * mom_n[βs] * Z[α]^2 * Z[βs]^2 * lu / (mα * mα)

                            cx = vxs[β] - uβx
                            cy = vys[γ] - uβy
                            cz = vzs[δ] - uβz

                            sx = zero(FT); sy = zero(FT); sz = zero(FT)
                            FxR = zero(FT); FxL = zero(FT); νxR = zero(FT); νxL = zero(FT)
                            FyR = zero(FT); FyL = zero(FT); νyR = zero(FT); νyL = zero(FT)
                            FzR = zero(FT); FzL = zero(FT); νzR = zero(FT); νzL = zero(FT)
                            for m in 1:Pv
                                dfx_raw = D[m, 1] * fx[1]
                                dfy_raw = D[m, 1] * fy[1]
                                dfz_raw = D[m, 1] * fz[1]
                                @muladd for k in 2:Pv
                                    dfx_raw = dfx_raw + D[m, k] * fx[k]
                                    dfy_raw = dfy_raw + D[m, k] * fy[k]
                                    dfz_raw = dfz_raw + D[m, k] * fz[k]
                                end

                                cxm = vxs[m] - uβx
                                s2 = max(cxm * cxm + cy * cy + cz * cz, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (cxm * fx[m] + diff * (dscale[1] * dfx_raw))
                                @muladd sx = sx + Dw[β, m] * Fm
                                if m == Pv
                                    FxR = Fm; νxR = νm
                                elseif m == 1
                                    FxL = Fm; νxL = νm
                                end

                                cym = vys[m] - uβy
                                s2 = max(cx * cx + cym * cym + cz * cz, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (cym * fy[m] + diff * (dscale[2] * dfy_raw))
                                @muladd sy = sy + Dw[γ, m] * Fm
                                if m == Pv
                                    FyR = Fm; νyR = νm
                                elseif m == 1
                                    FyL = Fm; νyL = νm
                                end

                                czm = vzs[m] - uβz
                                s2 = max(cx * cx + cy * cy + czm * czm, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (czm * fz[m] + diff * (dscale[3] * dfz_raw))
                                @muladd sz = sz + Dw[δ, m] * Fm
                                if m == Pv
                                    FzR = Fm; νzR = νm
                                elseif m == 1
                                    FzL = Fm; νzL = νm
                                end
                            end

                            acc += dscale[1] * sx + dscale[2] * sy + dscale[3] * sz

                            if β == Pv && nbp > 0
                                fnb = fα[1, γ, δ, sp, nbp]
                                dfnb_raw = D[1, 1] * fnb
                                @muladd for k in 2:Pv
                                    dfnb_raw = dfnb_raw + D[1, k] * fα[k, γ, δ, sp, nbp]
                                end
                                Fhat = half * (FxR + νxR * (cx * fnb + diff * (dscale[1] * dfnb_raw))) +
                                    sigma * νxR * diff * dv_inv[1] * (fnb - val)
                                acc += dscale[1] * Fhat * w_inv[Pv]
                            elseif β == 1 && nbm > 0
                                fnb = fα[Pv, γ, δ, sp, nbm]
                                dfnb_raw = D[Pv, 1] * fα[1, γ, δ, sp, nbm]
                                @muladd for k in 2:Pv
                                    dfnb_raw = dfnb_raw + D[Pv, k] * fα[k, γ, δ, sp, nbm]
                                end
                                Fhat = half * (FxL + νxL * (cx * fnb + diff * (dscale[1] * dfnb_raw))) -
                                    sigma * νxL * diff * dv_inv[1] * (fnb - val)
                                acc -= dscale[1] * Fhat * w_inv[1]
                            end

                            if γ == Pv && nbp_y > 0
                                fnb = fα[β, 1, δ, sp, nbp_y]
                                dfnb_raw = D[1, 1] * fnb
                                @muladd for k in 2:Pv
                                    dfnb_raw = dfnb_raw + D[1, k] * fα[β, k, δ, sp, nbp_y]
                                end
                                Fhat = half * (FyR + νyR * (cy * fnb + diff * (dscale[2] * dfnb_raw))) +
                                    sigma * νyR * diff * dv_inv[2] * (fnb - val)
                                acc += dscale[2] * Fhat * w_inv[Pv]
                            elseif γ == 1 && nbm_y > 0
                                fnb = fα[β, Pv, δ, sp, nbm_y]
                                dfnb_raw = D[Pv, 1] * fα[β, 1, δ, sp, nbm_y]
                                @muladd for k in 2:Pv
                                    dfnb_raw = dfnb_raw + D[Pv, k] * fα[β, k, δ, sp, nbm_y]
                                end
                                Fhat = half * (FyL + νyL * (cy * fnb + diff * (dscale[2] * dfnb_raw))) -
                                    sigma * νyL * diff * dv_inv[2] * (fnb - val)
                                acc -= dscale[2] * Fhat * w_inv[1]
                            end

                            if δ == Pv && nbp_z > 0
                                fnb = fα[β, γ, 1, sp, nbp_z]
                                dfnb_raw = D[1, 1] * fnb
                                @muladd for k in 2:Pv
                                    dfnb_raw = dfnb_raw + D[1, k] * fα[β, γ, k, sp, nbp_z]
                                end
                                Fhat = half * (FzR + νzR * (cz * fnb + diff * (dscale[3] * dfnb_raw))) +
                                    sigma * νzR * diff * dv_inv[3] * (fnb - val)
                                acc += dscale[3] * Fhat * w_inv[Pv]
                            elseif δ == 1 && nbm_z > 0
                                fnb = fα[β, γ, Pv, sp, nbm_z]
                                dfnb_raw = D[Pv, 1] * fα[β, γ, 1, sp, nbm_z]
                                @muladd for k in 2:Pv
                                    dfnb_raw = dfnb_raw + D[Pv, k] * fα[β, γ, k, sp, nbm_z]
                                end
                                Fhat = half * (FzL + νzL * (cz * fnb + diff * (dscale[3] * dfnb_raw))) -
                                    sigma * νzL * diff * dv_inv[3] * (fnb - val)
                                acc -= dscale[3] * Fhat * w_inv[1]
                            end
                        end

                        if accumulate
                            Rα[β, γ, δ, sp, b] += acc
                        else
                            Rα[β, γ, δ, sp, b] = acc
                        end
                    end
                end
            end

            # 3. Exact 4×4 Schur conservative projection
            op.conservative || continue

            bmom = (zero(FT), zero(FT), zero(FT))
            ben = zero(FT)
            fill!(B0, zero(FT))
            for α in 1:S
                (active[α] && mom_n[α] >= dens_floor) || continue
                ps_α = patches[α]
                b_s = ps_α.cell_offsets[ic]
                b_e = ps_α.cell_offsets[ic + 1] - 1
                mα = mass[α]
                Rα = rhs_all[α]
                coords_α = ps_α.block_coords
                cblocks_α = ps_α.cell_blocks
                b0 = zero(FT)
                for ptr in b_s:b_e
                    b = cblocks_α[ptr]
                    ivx, ivy, ivz = coords_α[4, b], coords_α[5, b], coords_α[6, b]
                    for δ in 1:Pv
                        vz = _vel_coord(vmin[3], dv[3], ivz, ξ[δ])
                        for γ in 1:Pv
                            vy = _vel_coord(vmin[2], dv[2], ivy, ξ[γ])
                            wyz = w[γ] * w[δ] * vol
                            for β in 1:Pv
                                vx = _vel_coord(vmin[1], dv[1], ivx, ξ[β])
                                wt = w[β] * wyz
                                rv = Rα[β, γ, δ, sp, b]
                                wtmr = (wt * mα) * rv
                                v2 = vx * vx + vy * vy + vz * vz
                                @muladd begin
                                    b0 = b0 + wt * rv
                                    bmom = (bmom[1] + wtmr * vx, bmom[2] + wtmr * vy, bmom[3] + wtmr * vz)
                                    ben = ben + half * wtmr * v2
                                end
                            end
                        end
                    end
                end
                B0[α] = b0
            end

            fill!(K, zero(FT))
            fill!(sc.M0, zero(FT))
            for α in 1:S
                (active[α] && mom_n[α] >= dens_floor) || continue
                ps_α = patches[α]
                b_s = ps_α.cell_offsets[ic]
                b_e = ps_α.cell_offsets[ic + 1] - 1
                b_s > b_e && continue
                coords_α = ps_α.block_coords
                cblocks_α = ps_α.cell_blocks
                mα = mass[α]
                nα = mom_n[α]
                uαx = mom_u[1, α]; uαy = mom_u[2, α]; uαz = mom_u[3, α]
                θα = mom_vth2[α]
                norm_M = nα / (FT(2π) * θα)^FT(1.5)
                inv_2θ = inv(FT(2) * θα)

                M0 = zero(FT)
                M1x = zero(FT); M1y = zero(FT); M1z = zero(FT); M2 = zero(FT)
                M11xx = zero(FT); M11xy = zero(FT); M11xz = zero(FT)
                M11yy = zero(FT); M11yz = zero(FT); M11zz = zero(FT)
                M12x = zero(FT); M12y = zero(FT); M12z = zero(FT); M22 = zero(FT)

                for ptr in b_s:b_e
                    b = cblocks_α[ptr]
                    ivx, ivy, ivz = coords_α[4, b], coords_α[5, b], coords_α[6, b]
                    for δ in 1:Pv
                        vz = _vel_coord(vmin[3], dv[3], ivz, ξ[δ])
                        dz2 = (vz - uαz)^2
                        for γ in 1:Pv
                            vy = _vel_coord(vmin[2], dv[2], ivy, ξ[γ])
                            dyz2 = (vy - uαy)^2 + dz2
                            wyz = w[γ] * w[δ] * vol
                            for β in 1:Pv
                                vx = _vel_coord(vmin[1], dv[1], ivx, ξ[β])
                                d2 = (vx - uαx)^2 + dyz2
                                g = w[β] * wyz * norm_M * exp(-d2 * inv_2θ)
                                v2 = vx * vx + vy * vy + vz * vz
                                M0 += g
                                M1x += g * vx; M1y += g * vy; M1z += g * vz; M2 += g * v2
                                M11xx += g * vx * vx; M11xy += g * vx * vy; M11xz += g * vx * vz
                                M11yy += g * vy * vy; M11yz += g * vy * vz; M11zz += g * vz * vz
                                M12x += g * vx * v2; M12y += g * vy * v2; M12z += g * vz * v2
                                M22 += g * v2 * v2
                            end
                        end
                    end
                end
                M0 > zero(FT) || continue

                sc.M0[α] = M0
                sc.M1[1, α] = M1x; sc.M1[2, α] = M1y; sc.M1[3, α] = M1z
                sc.M2[α] = M2

                K[1, 1] += mα * (M11xx - M1x * M1x / M0)
                K[1, 2] += mα * (M11xy - M1x * M1y / M0)
                K[1, 3] += mα * (M11xz - M1x * M1z / M0)
                K[2, 2] += mα * (M11yy - M1y * M1y / M0)
                K[2, 3] += mα * (M11yz - M1y * M1z / M0)
                K[3, 3] += mα * (M11zz - M1z * M1z / M0)
                K[1, 4] += mα * (M12x - M1x * M2 / M0)
                K[2, 4] += mα * (M12y - M1y * M2 / M0)
                K[3, 4] += mα * (M12z - M1z * M2 / M0)
                K[4, 4] += mα * (M22 - M2 * M2 / M0)
            end
            K[2, 1] = K[1, 2]; K[3, 1] = K[1, 3]; K[3, 2] = K[2, 3]
            K[4, 1] = K[1, 4]; K[4, 2] = K[2, 4]; K[4, 3] = K[3, 4]

            rmom1 = -bmom[1]; rmom2 = -bmom[2]; rmom3 = -bmom[3]
            ren = -FT(2) * ben
            for α in 1:S
                M0α = sc.M0[α]
                M0α > zero(FT) || continue
                b0 = B0[α] * mass[α] / M0α
                rmom1 += b0 * sc.M1[1, α]
                rmom2 += b0 * sc.M1[2, α]
                rmom3 += b0 * sc.M1[3, α]
                ren += b0 * sc.M2[α]
            end

            (K[1, 1] > zero(FT) && K[4, 4] > zero(FT)) || continue

            rhs4 = SVector{4, Float64}(Float64(rmom1), Float64(rmom2), Float64(rmom3), Float64(ren))
            Amat = SMatrix{4, 4, Float64}(
                Float64(K[1, 1]), Float64(K[2, 1]), Float64(K[3, 1]), Float64(K[4, 1]),
                Float64(K[1, 2]), Float64(K[2, 2]), Float64(K[3, 2]), Float64(K[4, 2]),
                Float64(K[1, 3]), Float64(K[2, 3]), Float64(K[3, 3]), Float64(K[4, 3]),
                Float64(K[1, 4]), Float64(K[2, 4]), Float64(K[3, 4]), Float64(K[4, 4]),
            )
            λ = Amat \ rhs4
            μx = FT(λ[1]); μy = FT(λ[2]); μz = FT(λ[3]); μ2 = FT(λ[4])

            for α in 1:S
                (active[α] && mom_n[α] >= dens_floor) || continue
                M0 = sc.M0[α]
                M0 > zero(FT) || continue
                λ0 = -(μx * sc.M1[1, α] + μy * sc.M1[2, α] + μz * sc.M1[3, α] + μ2 * sc.M2[α] + B0[α]) / M0

                uαx = mom_u[1, α]; uαy = mom_u[2, α]; uαz = mom_u[3, α]
                θα = mom_vth2[α]
                norm_M = mom_n[α] / (FT(2π) * θα)^FT(1.5)
                inv_2θ = inv(FT(2) * θα)
                Rα = rhs_all[α]
                ps_α = patches[α]
                b_s = ps_α.cell_offsets[ic]
                b_e = ps_α.cell_offsets[ic + 1] - 1
                coords_α = ps_α.block_coords
                cblocks_α = ps_α.cell_blocks

                for ptr in b_s:b_e
                    b = cblocks_α[ptr]
                    ivx, ivy, ivz = coords_α[4, b], coords_α[5, b], coords_α[6, b]
                    for δ in 1:Pv
                        vz = _vel_coord(vmin[3], dv[3], ivz, ξ[δ])
                        dz2 = (vz - uαz)^2
                        for γ in 1:Pv
                            vy = _vel_coord(vmin[2], dv[2], ivy, ξ[γ])
                            dyz2 = (vy - uαy)^2 + dz2
                            for β in 1:Pv
                                vx = _vel_coord(vmin[1], dv[1], ivx, ξ[β])
                                d2 = (vx - uαx)^2 + dyz2
                                fM = norm_M * exp(-d2 * inv_2θ)
                                corr = (λ0 + μx * vx + μy * vy + μz * vz + μ2 * (vx * vx + vy * vy + vz * vz)) * fM
                                Rα[β, γ, δ, sp, b] += corr
                            end
                        end
                    end
                end
            end
        end
    end
    return max_diff_coef
end

"""
    compute_coulomb_collisions!(ms_state, op::CoulombCollisionOperator, basis_v, grid, lev=0; src_field=:f, dest_field=:rhs, accumulate=false)

Evaluate the cross-species differential Coulomb collision RHS across all species in
`ms_state` at level `lev`.
"""
function compute_coulomb_collisions!(
        ms_state,
        op::CoulombCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        lev::Int = 0;
        src_field::Symbol = :f,
        dest_field::Symbol = :rhs,
        accumulate::Bool = false,
    ) where {ND, FT, Pv}
    L = lev + 1
    _is_gpu_ps(ms_state.phases[1][L]) && return _gpu_compute_coulomb_collisions!(
        ms_state, op, basis_v, grid, lev;
        src_field = src_field, dest_field = dest_field, accumulate = accumulate,
    )
    ns = length(ms_state.species)
    if op.nu_scale <= 0.0 || ns < 2
        if !accumulate
            for s in 1:ns, patch in values(ms_state.phases[s][L].patches)
                dst = _patch_field(patch, dest_field)
                isempty(dst) || fill!(dst, zero(FT))
            end
        end
        return 0.0
    end
    sc = _CoulombScratch(FT, ms_state.species, op)
    PatchT = eltype(ms_state.phases[1][L].patch_list)
    Arr5 = typeof(first(values(ms_state.phases[1][L].patches)).f)
    patches_gid = Vector{PatchT}(undef, ns)
    f_all = Vector{Arr5}(undef, ns)
    rhs_all = Vector{Array{FT, 5}}(undef, ns)
    max_coef = 0.0
    for gid in keys(ms_state.phases[1][L].patches)
        for s in 1:ns
            p_s = ms_state.phases[s][L].patches[gid]
            patches_gid[s] = p_s
            f_all[s] = _patch_field(p_s, src_field)
            rhs_all[s] = _patch_field(p_s, dest_field)
        end
        patches_gid[1].n_active == 0 && continue
        c_loc = _coulomb_patch_gid!(f_all, rhs_all, patches_gid, sc, basis_v, grid, op, accumulate)
        c_loc > max_coef && (max_coef = c_loc)
    end
    return max_coef
end

function _coulomb_substeps_from_rate(
        max_coef::Float64,
        op::CoulombCollisionOperator,
        basis_v::GLLBasis{Pv},
        grid::DGGrid,
        dt::Float64,
    )::Int where {Pv}
    (max_coef <= 0.0 || dt <= 0.0) && return 1
    D = basis_v.D
    D2 = D * D
    d_norm = 0.0
    d2_norm = 0.0
    @inbounds for i in 1:Pv
        s1 = 0.0; s2 = 0.0
        for j in 1:Pv
            s1 += abs(Float64(D[i, j]))
            s2 += abs(Float64(D2[i, j]))
        end
        s1 > d_norm && (d_norm = s1)
        s2 > d2_norm && (d2_norm = s2)
    end
    winv1 = Float64(max(basis_v.w_inv[1], basis_v.w_inv[Pv]))
    vmax_span = max(
        abs(Float64(grid.vmax[1]) - Float64(grid.vmin[1])),
        abs(Float64(grid.vmax[2]) - Float64(grid.vmin[2])),
        abs(Float64(grid.vmax[3]) - Float64(grid.vmin[3])),
    )
    geom_factor = 0.0
    for d in 1:3
        dv_inv_d = Float64(grid.dv_inv[d])
        geom_factor += (2.0 * dv_inv_d)^2 * d2_norm + op.sigma * dv_inv_d * winv1 +
            2.0 * vmax_span * dv_inv_d * d_norm
    end
    return max(1, ceil(Int, dt * max_coef * geom_factor / 0.8))
end

"""
    coulomb_collision_step!(ms_state, op::CoulombCollisionOperator, basis_v, grid, dt, lev=0; n_sub=op.n_sub)

Advance every species distribution at AMR level `lev` under cross-species differential
Coulomb collisions using SSP-RK2. When `n_sub <= 0`, automatically substeps to satisfy
velocity-space diffusive CFL stability.
"""
function coulomb_collision_step!(
        ms_state,
        op::CoulombCollisionOperator,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
        lev::Int = 0;
        n_sub::Int = op.n_sub,
    ) where {ND, FT, Pv}
    dt_f = Float64(dt)
    (op.nu_scale <= 0.0 || dt_f <= 0.0) && return nothing
    ns = length(ms_state.species)
    ns < 2 && return nothing
    L = lev + 1
    _is_gpu_ps(ms_state.phases[1][L]) && return _gpu_coulomb_collision_step!(ms_state, op, basis_v, grid, dt, lev)
    sc = _CoulombScratch(FT, ms_state.species, op)
    PatchT = eltype(ms_state.phases[1][L].patch_list)
    Arr5 = typeof(first(values(ms_state.phases[1][L].patches)).f)
    patches_gid = Vector{PatchT}(undef, ns)
    f_all = Vector{Arr5}(undef, ns)
    f0_all = Vector{Arr5}(undef, ns)
    rhs_all = Vector{Arr5}(undef, ns)
    half = FT(0.5)

    for gid in keys(ms_state.phases[1][L].patches)
        for s in 1:ns
            p_s = ms_state.phases[s][L].patches[gid]
            patches_gid[s] = p_s
            f_all[s] = p_s.f
            f0_all[s] = p_s.f0
            rhs_all[s] = length(p_s.rhs) == length(p_s.f) ? p_s.rhs : similar(p_s.f)
        end
        patches_gid[1].n_active == 0 && continue

        # Evaluate initial RHS on patch gid (serves both stage 1 and auto substep count!)
        max_coef = _coulomb_patch_gid!(f_all, rhs_all, patches_gid, sc, basis_v, grid, op, false)
        n_steps = n_sub > 0 ? n_sub : _coulomb_substeps_from_rate(max_coef, op, basis_v, grid, dt_f)
        sub_dt = FT(dt_f / n_steps)

        for step_idx in 1:n_steps
            if step_idx > 1
                _coulomb_patch_gid!(f_all, rhs_all, patches_gid, sc, basis_v, grid, op, false)
            end
            for s in 1:ns
                f = f_all[s]; f0 = f0_all[s]; k = rhs_all[s]
                stride = length(f) ÷ size(f, 5)
                n_tot = stride * patches_gid[s].n_active
                @inbounds @muladd for idx in 1:n_tot
                    f_old = f[idx]
                    f0[idx] = f_old
                    f[idx] = f_old + sub_dt * k[idx]
                end
            end
            _coulomb_patch_gid!(f_all, rhs_all, patches_gid, sc, basis_v, grid, op, false)
            for s in 1:ns
                f = f_all[s]; f0 = f0_all[s]; k = rhs_all[s]
                stride = length(f) ÷ size(f, 5)
                n_tot = stride * patches_gid[s].n_active
                @inbounds @muladd for idx in 1:n_tot
                    f[idx] = half * f0[idx] + half * (f[idx] + sub_dt * k[idx])
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 4. Ion-Neutral Photoionization & Charge-Exchange Sources
# ------------------------------------------------------------------------------

"Ion-neutral photoionization and charge-exchange source specification with neutral temperature `Tn` and velocity `un`."
struct IonNeutralSource{QF, CXF}
    photoionization_rate::QF
    charge_exchange_rate::CXF
    Tn::Float64
    un::NTuple{3, Float64}
end
IonNeutralSource(; photoionization_rate = 0.0, charge_exchange_rate = 0.0, Tn::Real = 0.1, un::NTuple{3, Real} = (0.0, 0.0, 0.0)) =
    IonNeutralSource(
    photoionization_rate isa Real ? Float64(photoionization_rate) : photoionization_rate,
    charge_exchange_rate isa Real ? Float64(charge_exchange_rate) : charge_exchange_rate,
    Float64(Tn), (Float64(un[1]), Float64(un[2]), Float64(un[3]))
)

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
    _is_gpu_ps(ps) && return _gpu_ion_source_step!(ps, src, basis_x, basis_v, grid, dt)
    geom = AMReX.geometry(grid, ps.lev)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis_x.ξ; wv = basis_v.w
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    nn = P^ND
    gx, gy, gz = _bgk_gaussian_factors(src.Tn, src.un, basis_v, grid)

    for patch in values(ps.patches)
        patch.n_active == 0 && continue
        coords = patch.block_coords
        f = patch.f
        offsets = patch.cell_offsets
        cblocks = patch.cell_blocks
        n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)

        for ic in 1:n_cells
            b_start = offsets[ic]
            b_end = offsets[ic + 1] - 1
            b_start > b_end && continue
            b0 = cblocks[b_start]
            ci, cj, ck = Int(coords[1, b0]), Int(coords[2, b0]), Int(coords[3, b0])

            norm_M = 0.0
            @inbounds for ptr in b_start:b_end
                b = cblocks[ptr]
                ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                for δ in 1:Pv, γ in 1:Pv
                    w_yz = Float64(gy[γ, ivy]) * Float64(gz[δ, ivz]) * Float64(wv[γ] * wv[δ]) * vol_v
                    for β in 1:Pv
                        norm_M += Float64(gx[β, ivx]) * Float64(wv[β]) * w_yz
                    end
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
                    @inbounds for ptr in b_start:b_end
                        b = cblocks[ptr]
                        for δ in 1:Pv, γ in 1:Pv
                            w_yz = Float64(wv[γ] * wv[δ]) * vol_v
                            for β in 1:Pv
                                n_loc += Float64(f[β, γ, δ, sp, b]) * Float64(wv[β]) * w_yz
                            end
                        end
                    end
                end
                dec = cx_rate > 0.0 ? exp(-cx_rate * dt_f) : 1.0
                omd = cx_rate > 0.0 ? -expm1(-cx_rate * dt_f) : 0.0
                add_pref = FT((q_rate * dt_f + omd * n_loc) * inv_norm)
                dec_ft = FT(dec)
                @inbounds for ptr in b_start:b_end
                    b = cblocks[ptr]
                    ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                    for δ in 1:Pv, γ in 1:Pv
                        add_yz = add_pref * gy[γ, ivy] * gz[δ, ivz]
                        for β in 1:Pv
                            f[β, γ, δ, sp, b] = dec_ft * f[β, γ, δ, sp, b] + add_yz * gx[β, ivx]
                        end
                    end
                end
            end
        end
    end
    return nothing
end
