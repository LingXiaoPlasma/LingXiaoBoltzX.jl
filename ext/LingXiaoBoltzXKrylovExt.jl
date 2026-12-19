module LingXiaoBoltzXKrylovExt

using Krylov: Krylov
using LingXiaoBoltzX: LingXiaoBoltzX

function LingXiaoBoltzX._krylov_gmres(op, rhs; kwargs...)
    return Krylov.gmres(op, rhs; kwargs...)
end

function LingXiaoBoltzX._krylov_gmres_workspace(n_dof::Int, ::Type{FT}; memory::Int = 20) where {FT}
    return Krylov.GmresWorkspace(n_dof, n_dof, Vector{FT}; memory = memory)
end

function LingXiaoBoltzX._krylov_gmres_ws_solve!(
        gws::Krylov.GmresWorkspace, op, rhs, atol, rtol, itmax::Int,
    )
    Krylov.gmres!(gws, op, rhs; atol = atol, rtol = rtol, itmax = itmax)
    return gws.x
end

function LingXiaoBoltzX._krylov_gmres_oneshot_solve!(
        dst, op, rhs, M, atol, rtol, itmax::Int,
    )
    n_dof = length(rhs)
    gws = Krylov.GmresWorkspace(n_dof, n_dof, typeof(rhs); memory = min(20, max(1, itmax)))
    Krylov.gmres!(gws, op, rhs; M = M, atol = atol, rtol = rtol, itmax = itmax)
    copyto!(dst, Krylov.solution(gws))
    return nothing
end

end # module LingXiaoBoltzXKrylovExt
