# ==============================================================================
# Nodal Gauss-Lobatto-Legendre (GLL) Basis & 1D AMR Mortar Operators
# ==============================================================================

"""
    GLLBasis{P, FT}

Nodal Gauss-Lobatto-Legendre (GLL) spectral-element basis with `P` nodes per
dimension (polynomial degree `p = P - 1`).

Stores:
- `ξ`: GLL nodes on `[-1, 1]`
- `w`, `w_inv`: GLL quadrature weights and their reciprocals
- `D`: strong differentiation matrix
- `D_weak`: weak differentiation matrix `-M⁻¹ Dᵀ M`
- `M_int`: exact nodal antiderivative matrix `M_int[α, β] = ∫_{-1}^{ξ_α} ℓ_β(s) ds`
- `modal_hi`: normalized highest-degree Legendre mode `L_{P-1}(ξ)`
- `P_left`, `P_right`: `P × P` Lagrange prolongation matrices mapping `[-1, 1]`
  to `[-1, 0]` and `[0, 1]` for 2:1 spatial AMR
- `R_left`, `R_right`: `P × P` exact conservative `L²` restriction matrices
  satisfying `R_left * P_left + R_right * P_right = I` and exact integral conservation
"""
struct GLLBasis{P, FT, M <: SMatrix{P, P, FT}}
    ξ::SVector{P, FT}
    w::SVector{P, FT}
    w_inv::SVector{P, FT}
    D::M
    D_weak::M
    M_int::M
    modal_hi::SVector{P, FT}
    P_left::M
    P_right::M
    R_left::M
    R_right::M
end

function _nodal_antiderivative(ξ::AbstractVector{Float64})
    P = length(ξ)
    V = Matrix{Float64}(undef, P, P)
    for j in 1:P, k in 1:P
        V[j, k] = ξ[j]^(k - 1)
    end
    C = inv(V)
    M = zeros(Float64, P, P)
    for α in 1:P, β in 1:P
        s = 0.0
        for k in 1:P
            s += C[k, β] * (ξ[α]^k - (-1.0)^k) / k
        end
        M[α, β] = s
    end
    return M
end

function _legendre_mode_hi(ξ::AbstractVector{Float64}, w::AbstractVector{Float64})
    P = length(ξ)
    p = P - 1
    v = Vector{Float64}(undef, P)
    for i in 1:P
        x = ξ[i]
        p0 = 1.0; p1 = x
        if p == 0
            v[i] = p0
        elseif p == 1
            v[i] = p1
        else
            for k in 2:p
                pk = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                p0, p1 = p1, pk
            end
            v[i] = p1
        end
    end
    nrm2 = sum(w[i] * v[i]^2 for i in 1:P)
    return v ./ sqrt(nrm2)
end

function _lagrange_eval_matrix(ξ_src::AbstractVector{Float64}, ξ_dst::AbstractVector{Float64})
    P = length(ξ_src)
    bw = ones(Float64, P)
    for j in 1:P
        prod_w = 1.0
        for k in 1:P
            k == j && continue
            prod_w *= (ξ_src[j] - ξ_src[k])
        end
        bw[j] = 1.0 / prod_w
    end
    M = zeros(Float64, P, P)
    for i in 1:P
        x = ξ_dst[i]
        exact = 0
        for j in 1:P
            if abs(x - ξ_src[j]) < 1.0e-14
                exact = j
                break
            end
        end
        if exact > 0
            M[i, exact] = 1.0
        else
            s = 0.0
            for j in 1:P
                t = bw[j] / (x - ξ_src[j])
                M[i, j] = t
                s += t
            end
            for j in 1:P
                M[i, j] /= s
            end
        end
    end
    return M
end

function _build_gll_basis(::Val{P}, ::Type{FT}) where {P, FT <: AbstractFloat}
    P >= 2 || throw(ArgumentError("GLLBasis requires P >= 2, got P = $P"))
    nodes, weights = gausslobatto(P)
    nodes[1] = -1.0
    nodes[end] = 1.0

    b = LobattoLegendre(P - 1)
    D_f64 = Matrix{Float64}(b.D)

    Dw_f64 = Matrix{Float64}(undef, P, P)
    for n in 1:P, m in 1:P
        Dw_f64[n, m] = -(weights[m] / weights[n]) * D_f64[m, n]
    end

    Mint_f64 = _nodal_antiderivative(nodes)
    mhi_f64 = _legendre_mode_hi(nodes, weights)

    ξ_left = 0.5 .* (nodes .- 1.0)
    ξ_right = 0.5 .* (nodes .+ 1.0)
    PL_f64 = _lagrange_eval_matrix(nodes, ξ_left)
    PR_f64 = _lagrange_eval_matrix(nodes, ξ_right)

    M_gll = Diagonal(weights)
    G = 0.5 .* (PL_f64' * M_gll * PL_f64 .+ PR_f64' * M_gll * PR_f64)
    G_inv = inv(G)
    RL_f64 = 0.5 .* (G_inv * PL_f64' * M_gll)
    RR_f64 = 0.5 .* (G_inv * PR_f64' * M_gll)

    MType = SMatrix{P, P, FT, P * P}
    return GLLBasis{P, FT, MType}(
        SVector{P, FT}(nodes),
        SVector{P, FT}(weights),
        SVector{P, FT}(inv.(weights)),
        MType(D_f64),
        MType(Dw_f64),
        MType(Mint_f64),
        SVector{P, FT}(mhi_f64),
        MType(PL_f64),
        MType(PR_f64),
        MType(RL_f64),
        MType(RR_f64),
    )
end

const _BASIS_CACHE_F64 = (
    _build_gll_basis(Val(2), Float64),
    _build_gll_basis(Val(3), Float64),
    _build_gll_basis(Val(4), Float64),
    _build_gll_basis(Val(5), Float64),
)

const _BASIS_CACHE_F32 = (
    _build_gll_basis(Val(2), Float32),
    _build_gll_basis(Val(3), Float32),
    _build_gll_basis(Val(4), Float32),
    _build_gll_basis(Val(5), Float32),
)

"Return a cached `GLLBasis{P, FT}` for `P ∈ 2:5` (or build on demand for higher `P`)."
@inline function gll_basis(::Val{P}, ::Type{FT} = Float64) where {P, FT <: AbstractFloat}
    if FT === Float64 && 2 <= P <= 5
        return _BASIS_CACHE_F64[P - 1]
    elseif FT === Float32 && 2 <= P <= 5
        return _BASIS_CACHE_F32[P - 1]
    end
    return _build_gll_basis(Val(P), FT)
end

gll_basis(P::Integer, ::Type{FT} = Float64) where {FT <: AbstractFloat} =
    gll_basis(Val(Int(P)), FT)
