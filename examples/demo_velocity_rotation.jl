# LingXiaoBoltzX.jl Demonstration 1: Velocity Space Rotation & Gyration
# Ported from LingXiaoBoltz.jl/examples/demo_velocity_rotation.jl
#
# Physics: An off-center Maxwellian ion beam in (vx, vy) gyrates under a uniform
# perpendicular magnetic field B = (0, 0, B0) at cyclotron frequency Ω = q B0 / m.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoBoltzX
using TimerOutputs

function _vlasov_only_ssprk3_step!(sim::Simulation, dt::Float64)
    grid = sim.grid
    ps = sim.phase[1]
    geom = AMReX.geometry(grid, 0)
    for patch in values(ps.patches)
        copyto!(patch.f0, patch.f)
    end
    # Stage 1: f1 = f0 + dt L(f0)
    exchange_vlasov_ghosts!(ps, geom, grid)
    vlasov_stage_update!(
        ps, sim.fields, sim.basis_x, sim.basis_v, grid, 0.0, 1.0, dt;
        dest_field = :rhs, src_field = :f, base_field = :f0
    )
    for patch in values(ps.patches)
        copyto!(patch.f, patch.rhs)
    end
    # Stage 2: f2 = 3/4 f0 + 1/4 f1 + 1/4 dt L(f1)
    exchange_vlasov_ghosts!(ps, geom, grid)
    vlasov_stage_update!(
        ps, sim.fields, sim.basis_x, sim.basis_v, grid, 0.75, 0.25, 0.25 * dt;
        dest_field = :rhs, src_field = :f, base_field = :f0
    )
    for patch in values(ps.patches)
        copyto!(patch.f, patch.rhs)
    end
    # Stage 3: f^{n+1} = 1/3 f0 + 2/3 f2 + 2/3 dt L(f2)
    exchange_vlasov_ghosts!(ps, geom, grid)
    vlasov_stage_update!(
        ps, sim.fields, sim.basis_x, sim.basis_v, grid, 1.0 / 3.0, 2.0 / 3.0, (2.0 / 3.0) * dt;
        dest_field = :rhs, src_field = :f, base_field = :f0
    )
    for patch in values(ps.patches)
        copyto!(patch.f, patch.rhs)
    end
    sim.t += dt
    sim.step += 1
    return sim
end

function setup_velocity_rotation(;
        Nx::Integer = 1,
        Nv::NTuple{3, Integer} = (8, 8, 2),
        u0::Real = 1.5,
        vth::Real = 0.6,
        B0::Real = 1.0,
        P::Integer = 4,
        FT::Type = Float64,
    )
    sim = Simulation(;
        dim = 1,
        N_cells = (Int(Nx),),
        x_bounds = ((0.0, 1.0),),
        Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-2.0, 2.0)),
        P = Int(P), Pv = Int(P),
        FT = FT,
        qm = 1.0,
        Bx0 = 0.0,
        periodic = (true,),
        periodic_v = false,
        use_limiter = false,
    )

    init_maxwellian!(
        sim;
        n_fn = (x, y, z) -> 1.0,
        u_fn = (x, y, z) -> (Float64(u0), 0.0, 0.0),
        B_fn = (x, y, z) -> (0.0, 0.0, Float64(B0)),
        vth = vth,
    )
    # Fixed background Bz = B0, E = 0 for pure velocity-space gyration
    AMReX.set_val!(sim.fields.Ex[1], 0.0)
    AMReX.set_val!(sim.fields.Ey[1], 0.0)
    AMReX.set_val!(sim.fields.Ez[1], 0.0)
    AMReX.set_val!(sim.fields.Bx[1], 0.0)
    AMReX.set_val!(sim.fields.By[1], 0.0)
    AMReX.set_val!(sim.fields.Bz[1], Float64(B0))
    return sim
end

function run_demo_velocity_rotation(; t_end::Real = 2π, u0::Real = 1.5, kwargs...)
    sim = setup_velocity_rotation(; u0 = u0, kwargs...)
    dt = 0.01
    t_end = smoke_mode() ? dt * example_steps(3) : Float64(t_end)

    s0 = extract_vdf_slice_vx_vy(sim)
    for target in (0.25 * t_end, 0.5 * t_end, t_end)
        while sim.t < target - 1.0e-12
            step_dt = min(dt, target - sim.t)
            _vlasov_only_ssprk3_step!(sim, step_dt)
        end
        if isapprox(target, 0.25 * t_end)
            global _s1_rot = extract_vdf_slice_vx_vy(sim)
        elseif isapprox(target, 0.5 * t_end)
            global _s2_rot = extract_vdf_slice_vx_vy(sim)
        else
            global _s3_rot = extract_vdf_slice_vx_vy(sim)
        end
    end

    return (
        sim = sim,
        u0 = Float64(u0),
        vx = s0.vx,
        vy = s0.vy,
        f0 = s0.slice,
        f1 = _s1_rot.slice,
        f2 = _s2_rot.slice,
        f3 = _s3_rot.slice,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_velocity_rotation()
        println("Velocity rotation demo finished at t = $(round(res.sim.t, digits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
