# LingXiaoBoltzX.jl Demonstration 4: Counter-Streaming Beam (Two-Stream) Instability
# Ported from LingXiaoBoltz.jl/examples/demo_two_stream.jl
#
# Physics: Electrostatic two-stream instability producing exponential electric field
# energy growth, nonlinear saturation, and a phase-space BGK vortex hole in f(x, vx).

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoBoltzX

function setup_two_stream(;
        Nx::Integer = 24,
        Nv::NTuple{3, Integer} = (48, 1, 1),
        k::Real = 0.5,
        v0::Real = 1.3,
        vth::Real = 0.35,
        alpha::Real = 0.05,
        P::Integer = 4,
        cfl::Real = 0.25,
        FT::Type = Float64,
    )
    L = 2π / Float64(k)
    sim = Simulation(;
        dim = 1,
        N_cells = (Int(Nx),),
        x_bounds = ((0.0, L),),
        Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])),
        v_bounds = ((-4.0, 4.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = Int(P), Pv = Int(P),
        FT = FT,
        max_grid_size = 12,
        stepper = :poisson_rk2,
        cfl = cfl,
        qm = 1.0,
        Bx0 = 0.0,
        n_bg = 1.0,
        use_limiter = true,
    )

    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = sim.basis_x.ξ
    ξv = sim.basis_v.ξ
    norm_vx = 0.5 / (sqrt(2π) * Float64(vth))
    norm_vyz = 0.25
    inv_2vth2 = 1.0 / (2.0 * Float64(vth)^2)

    for patch in values(sim.phase[1].patches)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b])
            ivx = Int(coords[4, b])
            for ax in 1:grid.P
                x = plo[1] + dx[1] * (ci + 0.5 * (Float64(ξx[ax]) + 1.0))
                pert = 1.0 + Float64(alpha) * cos(Float64(k) * x)
                for β in 1:grid.Pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                    f1 = exp(-((vx - Float64(v0))^2) * inv_2vth2)
                    f2 = exp(-((vx + Float64(v0))^2) * inv_2vth2)
                    fval = FT(norm_vx * (f1 + f2) * pert * norm_vyz)
                    for δ in 1:grid.Pv, γ in 1:grid.Pv
                        f[β, γ, δ, ax, b] = fval
                        patch.f0[β, γ, δ, ax, b] = fval
                    end
                end
            end
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    solve_poisson!(sim.fields, sim.basis_f64, grid, 0; n_bg = sim.n_bg, method = sim.poisson_method)
    return sim
end

function run_demo_two_stream(; t_end::Real = 13.8, dt::Union{Real, Nothing} = nothing, kwargs...)
    sim = setup_two_stream(; kwargs...)
    n_steps, dt_use = cfl_steps(sim, t_end, dt)

    times = Float64[sim.t]
    WE_history = Float64[compute_diagnostics(sim).electric_energy]

    for _ in 1:n_steps
        step!(sim; dt = dt_use)
        push!(times, sim.t)
        push!(WE_history, compute_diagnostics(sim).electric_energy)
    end

    x_ps, vx_nodes, f_phase = extract_1d_phase_space(sim)
    _, n_final = extract_1d_field(sim.fields.n[1], sim.basis_f64, sim.grid)

    return (
        sim = sim,
        x = x_ps,
        vx = vx_nodes,
        times = times,
        WE_history = WE_history,
        f_phase = f_phase,
        n_final = n_final,
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_two_stream()
        println("Two-stream demo finished at t = $(round(res.t_final, digits = 2)), max W_E = $(round(maximum(res.WE_history), sigdigits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
