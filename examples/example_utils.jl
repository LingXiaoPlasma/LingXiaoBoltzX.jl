# Shared helpers for LingXiaoBoltzX.jl runnable examples (ported from LingXiaoBoltz.jl)

using AMReX
using LingXiaoBoltzX

"""
    example_steps(default::Integer) -> Int

Number of time steps to run. Returns `default` unless `LINGXIAOXDG_EXAMPLE_STEPS`
is set to a positive integer (smoke-mode override).
"""
function example_steps(default::Integer)
    default > 0 || throw(ArgumentError("default step count must be positive, got $default"))
    raw = get(ENV, "LINGXIAOXDG_EXAMPLE_STEPS", "")
    isempty(raw) && return Int(default)
    n = tryparse(Int, raw)
    n === nothing && error("LINGXIAOXDG_EXAMPLE_STEPS must be an integer, got \"$raw\"")
    return max(1, n)
end

smoke_mode() = !isempty(get(ENV, "LINGXIAOXDG_EXAMPLE_STEPS", ""))

"""
    cfl_steps(sim, t_end, dt) -> (n_steps, dt)

Uniform step count and step size reaching `t_end`, using `compute_vlasov_dt(sim)`
when `dt === nothing`.
"""
function cfl_steps(sim, t_end, dt)
    dt_use = dt === nothing ? compute_vlasov_dt(sim) : Float64(dt)
    n = max(1, ceil(Int, Float64(t_end) / dt_use))
    return example_steps(n), Float64(t_end) / n
end

"""
    extract_1d_field(mf, basis, grid, lev=0) -> (x, vals)

Gather all GLL nodal coordinates and values of a 1D AMReX `MultiFab` in sorted `x` order.
"""
function extract_1d_field(mf::AMReX.JlMultiFab, basis::GLLBasis{P, Float64}, grid::DGGrid{1}, lev::Int = 0) where {P}
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)[1]
    dx = AMReX.cell_sizes(geom)[1]
    ξ = basis.ξ
    xs = Float64[]
    ys = Float64[]
    AMReX.each_fab(mf) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        for i in rx, a in 1:P
            push!(xs, plo + dx * (i + 0.5 * (ξ[a] + 1.0)))
            push!(ys, arr[i, 0, 0, a])
        end
    end
    perm = sortperm(xs)
    return xs[perm], ys[perm]
end

"""
    extract_1d_phase_space(sim; lev=0) -> (x, vx, f_phase)

Extract the reduced 2D phase-space distribution `f(x, vx) = ∫∫ f dvy dvz`
for a 1D3V `Simulation`.
"""
function extract_1d_phase_space(sim::Simulation{1}; lev::Int = 0)
    grid = sim.grid
    bx = sim.basis_f64
    bv = sim.basis_v
    P = grid.P
    Pv = grid.Pv
    geom = AMReX.geometry(grid, lev)
    plo = AMReX.prob_lo_tuple(geom)[1]
    dx = AMReX.cell_sizes(geom)[1]
    dom = AMReX.domain(geom)
    rx_dom = AMReX.bounds(dom)[1]
    xlo = first(rx_dom)
    Nx = length(rx_dom)
    Nvx = grid.Nv[1]

    x_nodes = [plo + dx * ((xlo + ix - 1) + 0.5 * (bx.ξ[a] + 1.0)) for ix in 1:Nx for a in 1:P]
    vx_nodes = [grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (Float64(bv.ξ[β]) + 1.0)) for ivx in 1:Nvx for β in 1:Pv]

    f_phase = zeros(Float64, length(x_nodes), length(vx_nodes))
    wv = bv.w
    vyz_scale = (grid.dv[2] * 0.5) * (grid.dv[3] * 0.5)

    for patch in values(sim.phase[lev + 1].patches)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ix = Int(coords[1, b]) - xlo + 1
            ivx = Int(coords[4, b])
            for ax in 1:P
                idx_x = (ix - 1) * P + ax
                for β in 1:Pv
                    idx_vx = (ivx - 1) * Pv + β
                    s = 0.0
                    for δ in 1:Pv, γ in 1:Pv
                        s += Float64(wv[γ] * wv[δ]) * Float64(f[β, γ, δ, ax, b])
                    end
                    f_phase[idx_x, idx_vx] += s * vyz_scale
                end
            end
        end
    end
    return x_nodes, vx_nodes, f_phase
end

"""
    extract_vdf_slice_vx_vy(sim; cell_i=0, sp_node=1, lev=0) -> (vx, vy, slice)

Extract a 2D `(vx, vy)` slice integrated over `vz` at 0-based spatial cell `cell_i`.
"""
function extract_vdf_slice_vx_vy(sim::Simulation{1}; cell_i::Int = 0, sp_node::Int = 1, lev::Int = 0)
    grid = sim.grid
    bv = sim.basis_v
    Pv = grid.Pv
    Nvx, Nvy, _ = grid.Nv
    vx_nodes = [grid.vmin[1] + grid.dv[1] * ((iv - 1) + 0.5 * (Float64(bv.ξ[a]) + 1.0)) for iv in 1:Nvx for a in 1:Pv]
    vy_nodes = [grid.vmin[2] + grid.dv[2] * ((iv - 1) + 0.5 * (Float64(bv.ξ[a]) + 1.0)) for iv in 1:Nvy for a in 1:Pv]
    slice = zeros(Float64, length(vx_nodes), length(vy_nodes))
    wv = bv.w
    dz_scale = 0.5 * grid.dv[3]

    for patch in values(sim.phase[lev + 1].patches)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            Int(coords[1, b]) == cell_i || continue
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b])
            for γ in 1:Pv, β in 1:Pv
                s = 0.0
                for δ in 1:Pv
                    s += Float64(wv[δ]) * Float64(f[β, γ, δ, sp_node, b])
                end
                slice[(ivx - 1) * Pv + β, (ivy - 1) * Pv + γ] += s * dz_scale
            end
        end
    end
    return (; vx = vx_nodes, vy = vy_nodes, slice = slice)
end
