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
- `P_left`, `P_right`: `P × P` Lagrange prolongation matrices mapping `[-1, 1]`
  to `[-1, 0]` and `[0, 1]` for 2:1 spatial AMR
- `R_left`, `R_right`: `P × P` conservative `L²` restriction matrices
  `R_s = 0.5 * M⁻¹ P_sᵀ M` satisfying `R_left * P_left + R_right * P_right = I`
"""
struct GLLBasis{P, FT, M <: SMatrix{P, P, FT}}
    ξ::SVector{P, FT}
    w::SVector{P, FT}
    w_inv::SVector{P, FT}
    D::M
    D_weak::M
    P_left::M
    P_right::M
    R_left::M
    R_right::M
end

function _lagrange_eval_matrix(ξ_src::AbstractVector{Float64}, ξ_dst::AbstractVector{Float64})
    P = length(ξ_src)
    # Barycentric weights for Lagrange interpolation on ξ_src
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

    # 2:1 child reference coordinates inside parent [-1, 1]
    ξ_left = 0.5 .* (nodes .- 1.0)   # [-1, 0]
    ξ_right = 0.5 .* (nodes .+ 1.0)  # [0, 1]
    PL_f64 = _lagrange_eval_matrix(nodes, ξ_left)
    PR_f64 = _lagrange_eval_matrix(nodes, ξ_right)

    # Exact conservative L² restriction:
    # G = 0.5 * (P_L' M_GLL P_L + P_R' M_GLL P_R), R_s = 0.5 * G⁻¹ P_s' M_GLL
    # Guarantees both R_L P_L + R_R P_R = I and exact mass conservation w' (R_L u_L + R_R u_R) = 0.5 w' (u_L + u_R).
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

"""
    gll_basis(::Val{P}, ::Type{FT}=Float64)

Return the cached `P`-node GLL basis in floating-point type `FT`.
"""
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
