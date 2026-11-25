# LingXiaoBoltzX.jl Demonstration 3: Collisionless Kinetic Landau Damping
# Ported from LingXiaoBoltz.jl/examples/demo_landau_damping.jl
#
# Physics: Electrostatic Langmuir wave damping in the 1D1V/1D3V Vlasov–Poisson system.
# Reference: ω_r ≈ 1.4156, γ_L ≈ -0.1533 for k = 0.5, v_th = 1.0.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoBoltzX

function setup_landau_damping(;
        Nx::Integer = 24,
        Nv::NTuple{3, Integer} = (48, 1, 1),
        k::Real = 0.5,
        alpha::Real = 0.05,
        vth::Real = 1.0,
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
        v_bounds = ((-6.0, 6.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = Int(P), Pv = Int(P),
        FT = FT,
        max_grid_size = 12,
        stepper = :poisson_rk2,
        cfl = cfl,
        qm = 1.0,   # With dEx/dx = +(n - n_bg), qm = +1 gives exact restoring Langmuir oscillation
        Bx0 = 0.0,
        n_bg = 1.0,
        use_limiter = false,
    )

    # 1D Maxwellian along vx, uniform across vy, vz ∈ [-1, 1] (Δvy Δvz = 4)
    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = sim.basis_x.ξ
    ξv = sim.basis_v.ξ
    norm_vx = 1.0 / (sqrt(2π) * Float64(vth))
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
                n_loc = 1.0 + Float64(alpha) * cos(Float64(k) * x)
                for β in 1:grid.Pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                    fval = FT(n_loc * norm_vx * exp(-vx * vx * inv_2vth2) * norm_vyz)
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

function run_demo_landau_damping(; t_end::Real = 10.0, dt::Union{Real, Nothing} = nothing, kwargs...)
    sim = setup_landau_damping(; kwargs...)
    n_steps, dt_use = cfl_steps(sim, t_end, dt)

    x_nodes, E_initial = extract_1d_field(sim.fields.Ex[1], sim.basis_f64, sim.grid)
    times = Float64[sim.t]
    E_history = Float64[maximum(abs, E_initial)]
    E_mid = copy(E_initial)

    for s in 1:n_steps
        step!(sim; dt = dt_use)
        _, Ex_now = extract_1d_field(sim.fields.Ex[1], sim.basis_f64, sim.grid)
        push!(times, sim.t)
        push!(E_history, maximum(abs, Ex_now))
        if s == div(n_steps, 2)
            E_mid = copy(Ex_now)
        end
    end

    _, E_final = extract_1d_field(sim.fields.Ex[1], sim.basis_f64, sim.grid)
    x_ps, vx_nodes, f_phase = extract_1d_phase_space(sim)

    return (
        sim = sim,
        x = x_ps,
        vx = vx_nodes,
        times = times,
        E_history = E_history,
        E_initial = E_initial,
        E_mid = E_mid,
        E_final = E_final,
        f_phase = f_phase,
        gamma_theory = 0.1533,
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_landau_damping()
        println("Landau damping demo finished at t = $(round(res.t_final, digits = 2)), |Ex|_0 = $(round(res.E_history[1], sigdigits = 3)), |Ex|_end = $(round(res.E_history[end], sigdigits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
