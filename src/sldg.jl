# ==============================================================================
# Exact L²-Projected 1D Nodal GLL Semi-Lagrangian Discontinuous Galerkin (SLDG)
# ==============================================================================
# Implements the conservative, unconditionally L²-stable 1D SLDG shift operator
# (Rossmanith & Seal 2011; Qiu & Shu 2011) on `GLLBasis{P, FT}` with exact
# non-lumped mass matrix inversion `M⁻¹` and P-point Gauss-Legendre overlap
# quadrature, plus dimensionally split spatial and velocity-E sweep drivers.

"""
    SLDGBasis{P, FT <: AbstractFloat, M <: SMatrix{P, P, FT}}

Immutable, `isbits` precomputed algebra for exact `L²`-projected 1D Semi-Lagrangian
Discontinuous Galerkin (SLDG) shifts on a `P`-node (`P >= 2`) GLL reference element
`[-1, 1]`.

Fields:
- `ξ::SVector{P, FT}`: reference GLL nodes on `[-1, 1]`
- `w_gll::SVector{P, FT}`: GLL quadrature weights (`sum(w_gll) == 2`)
- `bw::SVector{P, FT}`: barycentric Lagrange interpolation weights
- `gl_ξ::SVector{P, FT}`: `P`-point Gauss-Legendre quadrature nodes on `[-1, 1]`
- `gl_w::SVector{P, FT}`: `P`-point Gauss-Legendre quadrature weights
- `M_inv::M`: inverse of the exact (non-lumped) GLL `L²` mass matrix
"""
struct SLDGBasis{P, FT <: AbstractFloat, M <: SMatrix{P, P, FT}}
    ξ::SVector{P, FT}
    w_gll::SVector{P, FT}
    bw::SVector{P, FT}
    gl_ξ::SVector{P, FT}
    gl_w::SVector{P, FT}
    M_inv::M
end

@inline function _legendre_val_deriv(N::Int, x::Float64)::Tuple{Float64, Float64}
    p0 = 1.0
    p1 = x
    for k in 2:N
        pk = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        p0, p1 = p1, pk
    end
    dp = N * (x * p1 - p0) / (x * x - 1.0)
    return p1, dp
end

@inline function _gauss_legendre_static(::Val{P}) where {P}
    ξ = MVector{P, Float64}(undef)
    w = MVector{P, Float64}(undef)
    half = (P + 1) >>> 1
    @inbounds for i in 1:half
        x = cos(pi * (i - 0.25) / (P + 0.5))
        for _ in 1:40
            pn, dpn = _legendre_val_deriv(P, x)
            dx = pn / dpn
            x -= dx
            abs(dx) <= 1.0e-15 && break
        end
        _, dpn = _legendre_val_deriv(P, x)
        wi = 2.0 / ((1.0 - x * x) * dpn * dpn)
        ξ[P + 1 - i] = x
        ξ[i] = -x
        w[P + 1 - i] = wi
        w[i] = wi
    end
    if isodd(P)
        mid = (P + 1) >>> 1
        @inbounds ξ[mid] = 0.0
        _, dpn = _legendre_val_deriv(P, 0.0)
        @inbounds w[mid] = 2.0 / (dpn * dpn)
    end
    return SVector(ξ), SVector(w)
end

@inline function _barycentric_weights_static(ξ::SVector{P, Float64}) where {P}
    bw = MVector{P, Float64}(undef)
    @inbounds for j in 1:P
        xj = ξ[j]
        prod_w = 1.0
        for k in 1:P
            k == j && continue
            prod_w *= (xj - ξ[k])
        end
        bw[j] = 1.0 / prod_w
    end
    return SVector(bw)
end

@inline function _lagrange_eval_vec(
        ξ::SVector{P, FT}, bw::SVector{P, FT}, x::FT,
    )::SVector{P, FT} where {P, FT <: AbstractFloat}
    tol = eps(FT) * FT(16)
    @inbounds for j in 1:P
        if abs(x - ξ[j]) <= tol
            return SVector{P, FT}(ntuple(k -> k == j ? one(FT) : zero(FT), Val(P)))
        end
    end
    vals = MVector{P, FT}(undef)
    s = zero(FT)
    @inbounds for j in 1:P
        t = bw[j] / (x - ξ[j])
        vals[j] = t
        s += t
    end
    inv_s = one(FT) / s
    @inbounds for j in 1:P
        vals[j] *= inv_s
    end
    return SVector(vals)
end

function _build_sldg_basis(::Val{P}, ::Type{FT}) where {P, FT <: AbstractFloat}
    P >= 2 || throw(ArgumentError("SLDGBasis requires P >= 2 nodes, got P = $P"))
    gb = gll_basis(Val(P), Float64)
    ξ64 = gb.ξ
    w64 = gb.w
    bw64 = _barycentric_weights_static(ξ64)
    gl_ξ64, gl_w64 = _gauss_legendre_static(Val(P))

    # Exact L² mass matrix M[i, q] = ∫_{-1}^{1} ℓ_i(ξ) ℓ_q(ξ) dξ (exact with P-pt GL)
    M = MMatrix{P, P, Float64}(undef)
    fill!(M, 0.0)
    @inbounds for r in 1:P
        wr = gl_w64[r]
        lv = _lagrange_eval_vec(ξ64, bw64, gl_ξ64[r])
        for q in 1:P
            wlvq = wr * lv[q]
            for i in 1:P
                M[i, q] += lv[i] * wlvq
            end
        end
    end
    M_inv64 = inv(SMatrix{P, P, Float64, P * P}(M))
    MType = SMatrix{P, P, FT, P * P}
    return SLDGBasis{P, FT, MType}(
        SVector{P, FT}(ξ64),
        SVector{P, FT}(w64),
        SVector{P, FT}(bw64),
        SVector{P, FT}(gl_ξ64),
        SVector{P, FT}(gl_w64),
        MType(M_inv64),
    )
end

const _SLDG_CACHE_F64 = (
    _build_sldg_basis(Val(2), Float64),
    _build_sldg_basis(Val(3), Float64),
    _build_sldg_basis(Val(4), Float64),
    _build_sldg_basis(Val(5), Float64),
    _build_sldg_basis(Val(6), Float64),
    _build_sldg_basis(Val(7), Float64),
    _build_sldg_basis(Val(8), Float64),
)

const _SLDG_CACHE_F32 = (
    _build_sldg_basis(Val(2), Float32),
    _build_sldg_basis(Val(3), Float32),
    _build_sldg_basis(Val(4), Float32),
    _build_sldg_basis(Val(5), Float32),
    _build_sldg_basis(Val(6), Float32),
    _build_sldg_basis(Val(7), Float32),
    _build_sldg_basis(Val(8), Float32),
)

"""
    sldg_basis(::Val{P}, ::Type{FT}=Float64) -> SLDGBasis{P, FT}
    sldg_basis(P::Integer, ::Type{FT}=Float64) -> SLDGBasis{P, FT}

Return a `P`-node (`P >= 2`) exact `L²` [`SLDGBasis`](@ref) in floating-point type `FT`.
For `P ∈ 2:8` and `FT ∈ (Float64, Float32)`, returns the cached `isbits` basis with zero
heap allocations.
"""
@inline function sldg_basis(::Val{P}, ::Type{FT} = Float64) where {P, FT <: AbstractFloat}
    P >= 2 || throw(ArgumentError("SLDGBasis requires P >= 2 nodes, got P = $P"))
    if FT === Float64 && 2 <= P <= 8
        return @inbounds _SLDG_CACHE_F64[P - 1]
    elseif FT === Float32 && 2 <= P <= 8
        return @inbounds _SLDG_CACHE_F32[P - 1]
    end
    return _build_sldg_basis(Val(P), FT)
end

function sldg_basis(P::Integer, ::Type{FT} = Float64) where {FT <: AbstractFloat}
    return sldg_basis(Val(Int(P)), FT)
end

"""
    _sldg_decompose_shift(nu::Float64) -> (Int, Float64)

Decompose a signed Courant number `nu = a * dt / ds` into `nu = m + alpha` with
`m = floor(Int, nu)` and `0.0 <= alpha < 1.0`.
"""
@inline function _sldg_decompose_shift(nu::Float64)::Tuple{Int, Float64}
    m = floor(Int, nu)
    alpha = nu - m
    if alpha < 0.0
        m -= 1
        alpha = nu - m
    elseif alpha >= 1.0
        m += 1
        alpha = nu - m
    end
    return m, clamp(alpha, 0.0, 1.0)
end

"""
    sldg_shift_matrices(sl::SLDGBasis{P, FT}, alpha::Real) -> (SL, SR)

Compute the exact `L²`-projected 1D SLDG shift matrices `(SL, SR)` for fractional Courant
number `alpha ∈ [0, 1]`, such that for `nu = m + alpha`:

    u_j^{n+1} = SL * u_{j - m - 1}^n + SR * u_{j - m}^n

Guarantees exact GLL mass conservation `w_gll' * (SL + SR) == w_gll'`, exact polynomial
reproduction up to degree `P - 1`, and unconditional `L²` contraction with zero heap
allocations.
"""
@inline function sldg_shift_matrices(
        sl::SLDGBasis{P, FT}, alpha_in::Real,
    ) where {P, FT <: AbstractFloat}
    alpha = FT(alpha_in)
    MType = SMatrix{P, P, FT, P * P}
    tol = FT(1.0e-14)
    if alpha <= tol
        return zero(MType), one(MType)
    elseif one(FT) - alpha <= tol
        return one(MType), zero(MType)
    end
    om = one(FT) - alpha
    ξ = sl.ξ
    bw = sl.bw
    gl_ξ = sl.gl_ξ
    gl_w = sl.gl_w

    BL = MMatrix{P, P, FT, P * P}(undef)
    BR = MMatrix{P, P, FT, P * P}(undef)
    fill!(BL, zero(FT))
    fill!(BR, zero(FT))

    @inbounds for r in 1:P
        ζ = gl_ξ[r]
        ω = gl_w[r]

        # Left overlap: ξ ∈ [-1, 2α - 1], donor η_L = ξ + 2(1 - α) = 1 + α(ζ - 1)
        ξL = -one(FT) + alpha * (ζ + one(FT))
        ηL = one(FT) + alpha * (ζ - one(FT))
        WL = alpha * ω
        l_ξL = _lagrange_eval_vec(ξ, bw, ξL)
        l_ηL = _lagrange_eval_vec(ξ, bw, ηL)

        # Right overlap: ξ ∈ [2α - 1, 1], donor η_R = ξ - 2α = -1 + (1 - α)(ζ + 1)
        ξR = one(FT) - om * (one(FT) - ζ)
        ηR = -one(FT) + om * (ζ + one(FT))
        WR = om * ω
        l_ξR = _lagrange_eval_vec(ξ, bw, ξR)
        l_ηR = _lagrange_eval_vec(ξ, bw, ηR)

        for q in 1:P
            wLq = WL * l_ηL[q]
            wRq = WR * l_ηR[q]
            for i in 1:P
                BL[i, q] += l_ξL[i] * wLq
                BR[i, q] += l_ξR[i] * wRq
            end
        end
    end

    return sl.M_inv * SMatrix(BL), sl.M_inv * SMatrix(BR)
end

# ------------------------------------------------------------------------------
# 1D Spatial SLDG Sweep Kernel (Axis-Aligned, Single-Element Ghost Halo)
# ------------------------------------------------------------------------------

@inline function _sldg_extract_spatial_fiber(
        f::AbstractArray{FT, 5}, b::Int, β::Int, γ::Int, δ::Int, s::Int,
        vnd::Val{ND}, vax::Val{AX}, ::Val{P},
    )::SVector{P, FT} where {ND, AX, FT, P}
    return SVector{P, FT}(
        ntuple(
            a -> begin
                sp = _vol_node_from_face(vnd, vax, a, s, P)
                @inbounds f[β, γ, δ, sp, b]
            end,
            Val(P),
        ),
    )
end

@inline function _sldg_extract_ghost_fiber(
        gbuf::AbstractArray{FT, 6}, fc::Int, iv::Int, β::Int, γ::Int, δ::Int, s::Int,
        vnd::Val{ND}, vax::Val{AX}, ::Val{P},
    )::SVector{P, FT} where {ND, AX, FT, P}
    return SVector{P, FT}(
        ntuple(
            a -> begin
                sp = _vol_node_from_face(vnd, vax, a, s, P)
                @inbounds gbuf[β, γ, δ, sp, fc, iv]
            end,
            Val(P),
        ),
    )
end

@inline function _sldg_fetch_nbr_fiber(
        nbr::Int, f::AbstractArray{FT, 5}, gbuf::AbstractArray{FT, 6}, fc::Int, iv::Int,
        β::Int, γ::Int, δ::Int, s::Int,
        vnd::Val{ND}, vax::Val{AX}, vp::Val{P},
    )::SVector{P, FT} where {ND, AX, FT, P}
    if nbr > 0
        return _sldg_extract_spatial_fiber(f, nbr, β, γ, δ, s, vnd, vax, vp)
    elseif nbr < 0
        return _sldg_extract_ghost_fiber(gbuf, fc, iv, β, γ, δ, s, vnd, vax, vp)
    else
        return zero(SVector{P, FT})
    end
end

@inline function _sldg_spatial_block_ax!(
        b::Int,
        rhs::AbstractArray{FT, 5},
        f::AbstractArray{FT, 5},
        coords::AbstractMatrix{Int32},
        nbrs::AbstractMatrix{Int32},
        gctx,
        p,
    ) where {FT}
    g_lo, g_hi, ct_a, tbl = gctx
    rx, ry, rz, Nv, vnd, vax, vp, vpv = p
    ND = _val_int(vnd)
    AX = _val_int(vax)
    P = _val_int(vp)
    Pv = _val_int(vpv)
    @inbounds begin
        ci = Int(coords[1, b])
        cj = Int(coords[2, b])
        ck = Int(coords[3, b])
        if ct_a !== nothing && ct_a[ci, cj, ck, 1] == Int32(2)
            nn = P^ND
            for sp in 1:nn, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                rhs[β, γ, δ, sp, b] = f[β, γ, δ, sp, b]
            end
            return nothing
        end

        ivx = Int(coords[4, b])
        ivy = Int(coords[5, b])
        ivz = Int(coords[6, b])
        iv = _v_linear(ivx, ivy, ivz, Nv)
        iv_ax = AX == 1 ? ivx : (AX == 2 ? ivy : ivz)
        fc = _face_cell_for_axis(vax, ci, cj, ck, rx, ry, rz)

        # Neighbor indexing convention in phase_space.jl:
        #   nbrs[2*AX - 1, b] is +AX (uses g_hi)
        #   nbrs[2*AX,     b] is -AX (uses g_lo)
        nbr_p = Int(nbrs[2 * AX - 1, b])
        nbr_m = Int(nbrs[2 * AX, b])
        nf = ND == 1 ? 1 : P^(ND - 1)

        for s in 1:nf
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                a_v = AX == 1 ? β : (AX == 2 ? γ : δ)
                m, SL, SR = tbl[a_v, iv_ax]
                if m == Int8(0)
                    # ν ∈ [0, 1): left donor = -AX (j-1), right donor = self (j)
                    uL = _sldg_fetch_nbr_fiber(nbr_m, f, g_lo, fc, iv, β, γ, δ, s, vnd, vax, vp)
                    uR = _sldg_extract_spatial_fiber(f, b, β, γ, δ, s, vnd, vax, vp)
                elseif m == Int8(-1)
                    # ν ∈ [-1, 0): left donor = self (j), right donor = +AX (j+1)
                    uL = _sldg_extract_spatial_fiber(f, b, β, γ, δ, s, vnd, vax, vp)
                    uR = _sldg_fetch_nbr_fiber(nbr_p, f, g_hi, fc, iv, β, γ, δ, s, vnd, vax, vp)
                elseif m == Int8(1)
                    # ν == 1.0 (α == 0): SL = 0, SR = I, right donor = -AX (j-1)
                    uL = zero(SVector{P, FT})
                    uR = _sldg_fetch_nbr_fiber(nbr_m, f, g_lo, fc, iv, β, γ, δ, s, vnd, vax, vp)
                else
                    uL = zero(SVector{P, FT})
                    uR = zero(SVector{P, FT})
                end
                unew = SL * uL + SR * uR
                for a in 1:P
                    sp = _vol_node_from_face(vnd, vax, a, s, P)
                    rhs[β, γ, δ, sp, b] = unew[a]
                end
            end
        end
    end
    return nothing
end

@inline _val_int(::Val{N}) where {N} = N

function _sldg_spatial_patch_ax!(
        patch::PhasePatch{ND, FT},
        g_lo::Array{FT, 6},
        g_hi::Array{FT, 6},
        ct_a,
        tbl,
        vnd::Val{ND},
        vax::Val{AX},
        vp::Val{P},
        vpv::Val{Pv},
    ) where {ND, AX, FT, P, Pv}
    n_act = patch.n_active
    n_act == 0 && return nothing
    rhs = patch.rhs
    f = patch.f
    coords = patch.block_coords
    nbrs = patch.neighbors
    gctx = (g_lo, g_hi, ct_a, tbl)
    p = (patch.rx, patch.ry, patch.rz, patch.Nv, vnd, vax, vp, vpv)
    if n_act >= 64
        @_cpu_batch for b in 1:n_act
            _sldg_spatial_block_ax!(b, rhs, f, coords, nbrs, gctx, p)
        end
    else
        for b in 1:n_act
            _sldg_spatial_block_ax!(b, rhs, f, coords, nbrs, gctx, p)
        end
    end
    return nothing
end

function _build_sldg_spatial_table(
        sl_bx::SLDGBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        vmin_ax::Float64,
        dv_ax::Float64,
        nv_ax::Int,
        dt_s::Float64,
        inv_dx_ax::Float64,
    ) where {P, Pv, FT}
    MType = SMatrix{P, P, FT, P * P}
    tbl = Matrix{Tuple{Int8, MType, MType}}(undef, Pv, nv_ax)
    ξv = basis_v.ξ
    @inbounds for iv in 1:nv_ax, a_v in 1:Pv
        v = vmin_ax + dv_ax * ((iv - 1) + 0.5 * (Float64(ξv[a_v]) + 1.0))
        nu = v * dt_s * inv_dx_ax
        m, alpha = _sldg_decompose_shift(nu)
        SL, SR = sldg_shift_matrices(sl_bx, FT(alpha))
        tbl[a_v, iv] = (Int8(m), SL, SR)
    end
    return tbl
end

"""
    sldg_spatial_sweep_axis!(ps, ws, sl_bx, basis_v, grid, ax, dt_sub; kwargs...)

Perform a conservative 1D exact-`L²` SLDG spatial advection sweep along axis `ax ∈ 1:ND`
on `PhaseSpaceLevel` `ps` over duration `dt_sub`. Automatically sub-steps when
`v_abs_max_ax * |dt_sub| / dx_ax > 1.0` so every sub-sweep uses strictly a single-element
spatial ghost halo.
"""
function sldg_spatial_sweep_axis!(
        ps::PhaseSpaceLevel{ND, FT},
        ws,
        sl_bx::SLDGBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        ax::Int,
        dt_sub::Real;
        geom = AMReX.geometry(grid, ps.lev),
        bc_type::Symbol = :outflow,
        bcs::Union{Nothing, DomainBoundaries} = nothing,
        cell_type_imf::Union{Nothing, AMReX.JliMultiFab} = nothing,
        ps_coarse::Union{Nothing, PhaseSpaceLevel{ND, FT}} = nothing,
        basis_x::Union{Nothing, GLLBasis{P, FT}} = nothing,
        mortar_plan::Union{Nothing, AMRMortarPlan} = nothing,
        n_sub_override::Int = 0,
    ) where {ND, FT, P, Pv}
    dt_f = Float64(dt_sub)
    dt_f == 0.0 && return nothing
    inv_dx_ax = AMReX.inv_cell_sizes(geom)[ax]
    v_abs_max_ax = max(abs(grid.vmin[ax]), abs(grid.vmax[ax]))
    n_sub = n_sub_override > 0 ? n_sub_override : max(1, ceil(Int, v_abs_max_ax * abs(dt_f) * inv_dx_ax))
    dt_s = dt_f / n_sub
    tbl = _build_sldg_spatial_table(sl_bx, basis_v, grid.vmin[ax], grid.dv[ax], grid.Nv[ax], dt_s, inv_dx_ax)
    vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))

    for _ in 1:n_sub
        exchange_sldg_axis_ghosts!(ps, ws, geom, grid, ax; bc_type = bc_type)
        if bcs !== nothing
            apply_sldg_domain_bcs_axis!(ps, ws, geom, basis_v, grid, bcs, ax)
        end
        if ps_coarse !== nothing && basis_x !== nothing
            fill_sldg_coarse_fine_ghosts_axis!(ps, ps_coarse, ws, basis_x, grid, ax; plan = mortar_plan)
        end
        _sldg_spatial_apply_tbl!(ps, ws, tbl, vax, Val(P), Val(Pv), cell_type_imf)
        _swap_patch_f_rhs!(ps)
    end
    return nothing
end

function _sldg_spatial_apply_tbl!(
        ps::PhaseSpaceLevel{ND, FT},
        ws,
        tbl,
        vax::Val{AX},
        vp::Val{P},
        vpv::Val{Pv},
        cell_type_imf::Union{Nothing, AMReX.JliMultiFab},
    ) where {ND, FT, AX, P, Pv}
    g_lo_idx = 2 * AX - 1
    g_hi_idx = 2 * AX
    if cell_type_imf !== nothing
        AMReX.each_fab(cell_type_imf) do mfi, _, ct_a
            gid = Int(AMReX.index(mfi))
            patch = ps.patches[gid]
            gbufs = ws.f_ghost[gid]
            _sldg_spatial_patch_ax!(patch, gbufs[g_lo_idx], gbufs[g_hi_idx], ct_a, tbl, Val(ND), vax, vp, vpv)
        end
    else
        for patch in ps.patch_list
            gbufs = ws.f_ghost[patch.gid]
            _sldg_spatial_patch_ax!(patch, gbufs[g_lo_idx], gbufs[g_hi_idx], nothing, tbl, Val(ND), vax, vp, vpv)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 1D Velocity E_rem SLDG Sweep Kernel (Arbitrary CFL_v,E, Per-Cell In-Cache)
# ------------------------------------------------------------------------------

@inline function _sldg_load_v_x(
        src::Array{FT, 6}, γ::Int, δ::Int, ivx::Int, ivy::Int, ivz::Int, ::Val{Pv},
    )::SVector{Pv, FT} where {FT, Pv}
    v = MVector{Pv, FT}(undef)
    @inbounds for q in 1:Pv
        v[q] = src[q, γ, δ, ivx, ivy, ivz]
    end
    return SVector(v)
end

@inline function _sldg_load_v_y(
        src::Array{FT, 6}, β::Int, δ::Int, ivx::Int, ivy::Int, ivz::Int, ::Val{Pv},
    )::SVector{Pv, FT} where {FT, Pv}
    v = MVector{Pv, FT}(undef)
    @inbounds for q in 1:Pv
        v[q] = src[β, q, δ, ivx, ivy, ivz]
    end
    return SVector(v)
end

@inline function _sldg_load_v_z(
        src::Array{FT, 6}, β::Int, γ::Int, ivx::Int, ivy::Int, ivz::Int, ::Val{Pv},
    )::SVector{Pv, FT} where {FT, Pv}
    v = MVector{Pv, FT}(undef)
    @inbounds for q in 1:Pv
        v[q] = src[β, γ, q, ivx, ivy, ivz]
    end
    return SVector(v)
end

@inline function _sldg_vel_shift_buf!(
        dst::Array{FT, 6},
        src::Array{FT, 6},
        m::Int,
        SL::SMatrix{Pv, Pv, FT, P2},
        SR::SMatrix{Pv, Pv, FT, P2},
        nvx::Int,
        nvy::Int,
        nvz::Int,
        periodic_v::Bool,
        ::Val{AX},
        vpv::Val{Pv},
    ) where {FT, Pv, P2, AX}
    @inbounds if AX == 1
        for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
            iL = ivx - m - 1
            iR = ivx - m
            if periodic_v
                iL = mod(iL - 1, nvx) + 1
                iR = mod(iR - 1, nvx) + 1
                inL = true
                inR = true
            else
                inL = 1 <= iL <= nvx
                inR = 1 <= iR <= nvx
            end
            for δ in 1:Pv, γ in 1:Pv
                uL = inL ? _sldg_load_v_x(src, γ, δ, iL, ivy, ivz, vpv) : zero(SVector{Pv, FT})
                uR = inR ? _sldg_load_v_x(src, γ, δ, iR, ivy, ivz, vpv) : zero(SVector{Pv, FT})
                unew = SL * uL + SR * uR
                for β in 1:Pv
                    dst[β, γ, δ, ivx, ivy, ivz] = unew[β]
                end
            end
        end
    elseif AX == 2
        for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
            jL = ivy - m - 1
            jR = ivy - m
            if periodic_v
                jL = mod(jL - 1, nvy) + 1
                jR = mod(jR - 1, nvy) + 1
                inL = true
                inR = true
            else
                inL = 1 <= jL <= nvy
                inR = 1 <= jR <= nvy
            end
            for δ in 1:Pv, β in 1:Pv
                uL = inL ? _sldg_load_v_y(src, β, δ, ivx, jL, ivz, vpv) : zero(SVector{Pv, FT})
                uR = inR ? _sldg_load_v_y(src, β, δ, ivx, jR, ivz, vpv) : zero(SVector{Pv, FT})
                unew = SL * uL + SR * uR
                for γ in 1:Pv
                    dst[β, γ, δ, ivx, ivy, ivz] = unew[γ]
                end
            end
        end
    else
        for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
            kL = ivz - m - 1
            kR = ivz - m
            if periodic_v
                kL = mod(kL - 1, nvz) + 1
                kR = mod(kR - 1, nvz) + 1
                inL = true
                inR = true
            else
                inL = 1 <= kL <= nvz
                inR = 1 <= kR <= nvz
            end
            for γ in 1:Pv, β in 1:Pv
                uL = inL ? _sldg_load_v_z(src, β, γ, ivx, ivy, kL, vpv) : zero(SVector{Pv, FT})
                uR = inR ? _sldg_load_v_z(src, β, γ, ivx, ivy, kR, vpv) : zero(SVector{Pv, FT})
                unew = SL * uL + SR * uR
                for δ in 1:Pv
                    dst[β, γ, δ, ivx, ivy, ivz] = unew[δ]
                end
            end
        end
    end
    return nothing
end

function _sldg_activate_shifted_vblocks!(
        patch::PhasePatch{ND, FT},
        bx_a, by_a, bz_a, b0x, b0y, b0z, has_B0::Bool,
        ex_a, ey_a, ez_a, ct_a,
        use_exb::Bool, vE_cap::Float64,
        dv_inv::SVector{3, Float64}, qm_dt::Float64,
        Nv::NTuple{3, Int}, periodic_v::Bool, f_spawn::FT,
    ) where {ND, FT}
    patch.sparse || return 0
    n_act = patch.n_active
    n_act == 0 && return 0
    nvx, nvy, nvz = Nv
    nn = patch.P^ND
    coords = patch.block_coords
    f = patch.f

    # Compute per-cell maximum integer velocity shift bounds from E_rem
    cell_shift = Dict{NTuple{3, Int32}, NTuple{3, Tuple{Int, Int}}}()
    rx, ry, rz = patch.rx, patch.ry, patch.rz
    @inbounds for ck in rz, cj in ry, ci in rx
        ct_a !== nothing && ct_a[ci, cj, ck, 1] == Int32(2) && continue
        lox, hix = 0, 0
        loy, hiy = 0, 0
        loz, hiz = 0, 0
        for sp in 1:nn
            E = SVector{3, Float64}(
                Float64(ex_a[ci, cj, ck, sp]),
                Float64(ey_a[ci, cj, ck, sp]),
                Float64(ez_a[ci, cj, ck, sp]),
            )
            E_eff = if use_exb
                B = SVector{3, Float64}(
                    Float64(bx_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0x[ci, cj, ck, sp]) : 0.0),
                    Float64(by_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0y[ci, cj, ck, sp]) : 0.0),
                    Float64(bz_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0z[ci, cj, ck, sp]) : 0.0),
                )
                _exb_drift(E, B, vE_cap)[2]
            else
                E
            end
            nux = qm_dt * E_eff[1] * dv_inv[1]
            nuy = qm_dt * E_eff[2] * dv_inv[2]
            nuz = qm_dt * E_eff[3] * dv_inv[3]
            mx_lo = floor(Int, nux); mx_hi = ceil(Int, nux)
            my_lo = floor(Int, nuy); my_hi = ceil(Int, nuy)
            mz_lo = floor(Int, nuz); mz_hi = ceil(Int, nuz)
            lox = min(lox, mx_lo); hix = max(hix, mx_hi)
            loy = min(loy, my_lo); hiy = max(hiy, my_hi)
            loz = min(loz, mz_lo); hiz = max(hiz, mz_hi)
        end
        if lox != 0 || hix != 0 || loy != 0 || hiy != 0 || loz != 0 || hiz != 0
            cell_shift[(Int32(ci), Int32(cj), Int32(ck))] = ((lox, hix), (loy, hiy), (loz, hiz))
        end
    end
    isempty(cell_shift) && return 0

    active_set = Set{NTuple{6, Int32}}()
    sizehint!(active_set, n_act)
    @inbounds for b in 1:n_act
        push!(active_set, (coords[1, b], coords[2, b], coords[3, b], coords[4, b], coords[5, b], coords[6, b]))
    end
    reqs = Set{NTuple{6, Int32}}()
    @inbounds for b in 1:n_act
        ci, cj, ck = coords[1, b], coords[2, b], coords[3, b]
        sh = get(cell_shift, (ci, cj, ck), nothing)
        sh === nothing && continue
        maximum(@view f[:, :, :, :, b]) > f_spawn || continue
        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
        (lox, hix), (loy, hiy), (loz, hiz) = sh
        for dz in loz:hiz, dy in loy:hiy, dx in lox:hix
            (dx == 0 && dy == 0 && dz == 0) && continue
            nx_i = periodic_v ? (mod(ivx + dx - 1, nvx) + 1) : (ivx + dx)
            ny_i = periodic_v ? (mod(ivy + dy - 1, nvy) + 1) : (ivy + dy)
            nz_i = periodic_v ? (mod(ivz + dz - 1, nvz) + 1) : (ivz + dz)
            (1 <= nx_i <= nvx && 1 <= ny_i <= nvy && 1 <= nz_i <= nvz) || continue
            t = (ci, cj, ck, Int32(nx_i), Int32(ny_i), Int32(nz_i))
            t ∉ active_set && push!(reqs, t)
        end
    end
    isempty(reqs) && return 0
    ensure_patch_capacity!(patch, n_act + length(reqs))
    coords = patch.block_coords
    f = patch.f
    added = 0
    for t in reqs
        added += 1
        bn = n_act + added
        @inbounds for d in 1:6
            coords[d, bn] = t[d]
        end
        fill!(@view(f[:, :, :, :, bn]), zero(FT))
        fill!(@view(patch.f0[:, :, :, :, bn]), zero(FT))
    end
    patch.n_active = n_act + added
    _build_patch_neighbors!(patch, periodic_v)
    return added
end

function _sldg_velocity_E_cell!(
        cell_idx::Int,
        f::AbstractArray{FT, 5},
        bidx::AbstractArray{Int32, 6},
        vbufs,
        em,
        p,
    ) where {FT}
    vbuf_a, vbuf_b = vbufs
    tid = Threads.threadid()
    buf_a = vbuf_a[tid]
    buf_b = vbuf_b[tid]
    bx_a, by_a, bz_a, b0x, b0y, b0z, ex_a, ey_a, ez_a, ct_a = em
    has_B0, use_exb, vE_cap, sl_bv, dv_inv, qm_dt, i0, j0, k0,
        nx, ny, nvx, nvy, nvz, nn, periodic_v, axes_order, vpv = p
    Pv = _val_int(vpv)
    nxy = nx * ny
    kl = ((cell_idx - 1) ÷ nxy) + 1
    rem_xy = (cell_idx - 1) % nxy
    jl = (rem_xy ÷ nx) + 1
    il = (rem_xy % nx) + 1
    ci = i0 + il - 1
    cj = j0 + jl - 1
    ck = k0 + kl - 1
    @inbounds ct_a !== nothing && ct_a[ci, cj, ck, 1] == Int32(2) && return nothing

    # Skip empty sparse cells quickly
    has_any = false
    @inbounds for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
        if bidx[ivx, ivy, ivz, il, jl, kl] != Int32(0)
            has_any = true
            break
        end
    end
    has_any || return nothing

    @inbounds for sp in 1:nn
        E = SVector{3, Float64}(
            Float64(ex_a[ci, cj, ck, sp]),
            Float64(ey_a[ci, cj, ck, sp]),
            Float64(ez_a[ci, cj, ck, sp]),
        )
        E_eff = if use_exb
            B = SVector{3, Float64}(
                Float64(bx_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0x[ci, cj, ck, sp]) : 0.0),
                Float64(by_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0y[ci, cj, ck, sp]) : 0.0),
                Float64(bz_a[ci, cj, ck, sp]) + (has_B0 ? Float64(b0z[ci, cj, ck, sp]) : 0.0),
            )
            _exb_drift(E, B, vE_cap)[2]
        else
            E
        end
        nux = qm_dt * E_eff[1] * dv_inv[1]
        nuy = qm_dt * E_eff[2] * dv_inv[2]
        nuz = qm_dt * E_eff[3] * dv_inv[3]
        (abs(nux) < 1.0e-12 && abs(nuy) < 1.0e-12 && abs(nuz) < 1.0e-12) && continue
        nus = (nux, nuy, nuz)

        # Load active velocity blocks of this cell & spatial node into contiguous cache buffer
        fill!(buf_a, zero(FT))
        for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
            b = Int(bidx[ivx, ivy, ivz, il, jl, kl])
            b == 0 && continue
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                buf_a[β, γ, δ, ivx, ivy, ivz] = f[β, γ, δ, sp, b]
            end
        end

        src = buf_a
        dst = buf_b
        for ax in axes_order
            nu = nus[ax]
            abs(nu) < 1.0e-12 && continue
            m, alpha = _sldg_decompose_shift(nu)
            SL, SR = sldg_shift_matrices(sl_bv, FT(alpha))
            if ax == 1
                _sldg_vel_shift_buf!(dst, src, m, SL, SR, nvx, nvy, nvz, periodic_v, Val(1), vpv)
            elseif ax == 2
                _sldg_vel_shift_buf!(dst, src, m, SL, SR, nvx, nvy, nvz, periodic_v, Val(2), vpv)
            else
                _sldg_vel_shift_buf!(dst, src, m, SL, SR, nvx, nvy, nvz, periodic_v, Val(3), vpv)
            end
            src, dst = dst, src
        end

        # Store updated velocity blocks back into patch.f
        for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
            b = Int(bidx[ivx, ivy, ivz, il, jl, kl])
            b == 0 && continue
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                f[β, γ, δ, sp, b] = src[β, γ, δ, ivx, ivy, ivz]
            end
        end
    end
    return nothing
end

"""
    sldg_velocity_E_sweep!(ps, ws, fields, sl_bv, grid, dt_sub; kwargs...)

Apply commuting exact-`L²` 1D SLDG velocity-space shifts driven by `E_rem = E + vE × B`
(when `use_exb = true`) or raw `E` (when `use_exb = false`) for arbitrary velocity Courant
numbers `|q/m * E * dt_sub / dv|`.
"""
function sldg_velocity_E_sweep!(
        ps::PhaseSpaceLevel{ND, FT},
        ws,
        fields::DGHybridFields{ND},
        sl_bv::SLDGBasis{Pv, FT},
        grid::DGGrid{ND},
        dt_sub::Real;
        qm_override::Union{Nothing, Real} = nothing,
        use_exb::Bool = true,
        vE_cap::Real = Inf,
        cell_type_imf::Union{Nothing, AMReX.JliMultiFab} = nothing,
        adapt_sparse::Bool = false,
        f_spawn::Real = 1.0e-7,
        reverse_order::Bool = false,
    ) where {ND, FT, Pv}
    L = ps.lev + 1
    dt_f = Float64(dt_sub)
    qm_dt = (qm_override === nothing ? grid.qm : Float64(qm_override)) * dt_f
    qm_dt == 0.0 && return nothing
    nvx, nvy, nvz = grid.Nv
    nn = grid.P^ND
    has_B0 = fields.has_B0
    dv_inv = grid.dv_inv
    vE_cap_f = Float64(vE_cap)
    periodic_v = grid.periodic_v
    axes_order = reverse_order ? (3, 2, 1) : (1, 2, 3)

    vbuf_a, vbuf_b = _ensure_sldg_vel_buffers!(ws, Pv, nvx, nvy, nvz)

    AMReX.each_fab(fields.Ex[L]) do mfi, _, ex_a
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        n_act = patch.n_active
        n_act == 0 && return
        ey_a = AMReX.array4(fields.Ey[L], mfi)
        ez_a = AMReX.array4(fields.Ez[L], mfi)
        bx_a = AMReX.array4(fields.Bx[L], mfi)
        by_a = AMReX.array4(fields.By[L], mfi)
        bz_a = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx_a
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by_a
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz_a
        ct_a = cell_type_imf !== nothing ? AMReX.iarray4(cell_type_imf, mfi) : nothing

        if patch.sparse && adapt_sparse
            _sldg_activate_shifted_vblocks!(
                patch, bx_a, by_a, bz_a, b0x, b0y, b0z, has_B0,
                ex_a, ey_a, ez_a, ct_a, use_exb, vE_cap_f,
                dv_inv, qm_dt, grid.Nv, periodic_v, FT(f_spawn),
            )
            n_act = patch.n_active
        end

        rx, ry, rz = patch.rx, patch.ry, patch.rz
        i0, j0, k0 = first(rx), first(ry), first(rz)
        nx, ny, nz = length(rx), length(ry), length(rz)
        bidx = _ensure_sldg_bidx!(ws, gid, nvx, nvy, nvz, nx, ny, nz)
        fill!(bidx, Int32(0))
        coords = patch.block_coords
        @inbounds for b in 1:n_act
            il = Int(coords[1, b]) - i0 + 1
            jl = Int(coords[2, b]) - j0 + 1
            kl = Int(coords[3, b]) - k0 + 1
            bidx[Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b]), il, jl, kl] = Int32(b)
        end

        f = patch.f
        n_cells = nx * ny * nz
        vbufs = (vbuf_a, vbuf_b)
        em = (bx_a, by_a, bz_a, b0x, b0y, b0z, ex_a, ey_a, ez_a, ct_a)
        p = (
            has_B0, use_exb, vE_cap_f, sl_bv, dv_inv, qm_dt, i0, j0, k0,
            nx, ny, nvx, nvy, nvz, nn, periodic_v, axes_order, Val(Pv),
        )
        if n_cells >= 4
            @_cpu_batch for cell_idx in 1:n_cells
                _sldg_velocity_E_cell!(cell_idx, f, bidx, vbufs, em, p)
            end
        else
            for cell_idx in 1:n_cells
                _sldg_velocity_E_cell!(cell_idx, f, bidx, vbufs, em, p)
            end
        end
    end
    return nothing
end
