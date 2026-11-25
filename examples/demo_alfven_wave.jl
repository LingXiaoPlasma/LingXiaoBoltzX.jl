# LingXiaoBoltzX.jl Demonstration 2: Circularly Polarized Alfvén Wave Propagation
# Ported from LingXiaoBoltz.jl/examples/demo_alfven_wave.jl
#
# Physics: Finite-amplitude circularly polarized transverse Alfvén wave propagating
# along a uniform guide field Bx = B0 in 1D3V phase space on a multi-patch AMReX grid.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoBoltzX

function setup_alfven_wave(;
        Nx::Integer = 16,
        Nv::NTuple{3, Integer} = (4, 4, 4),
        deltaB::Real = 0.2,
        vth::Real = 0.5,
        B0::Real = 1.0,
        P::Integer = 4,
        max_grid_size::Integer = 8,
        stepper::Symbol = :lowstorage_rk2,
        cfl::Real = 0.35,
        FT::Type = Float64,
    )
    Lx = 2π
    sim = Simulation(;
        dim = 1,
        N_cells = (Int(Nx),),
        x_bounds = ((0.0, Lx),),
        Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])),
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        P = Int(P), Pv = Int(P),
        FT = FT,
        max_grid_size = Int(max_grid_size),
        Bx0 = B0,
        qm = 1.0,
        cfl = cfl,
        n_subcycles = 4,
        stepper = stepper,
        use_limiter = true,
    )
    init_alfven_wave_1d!(sim; dB = deltaB, vth = vth)
    return sim
end

function run_demo_alfven_wave(; t_end::Real = 0.2, dt::Real = 0.0035, kwargs...)
    t_end = smoke_mode() ? dt * example_steps(3) : Float64(t_end)
    sim = setup_alfven_wave(; kwargs...)

    x, By0 = extract_1d_field(sim.fields.By[1], sim.basis_f64, sim.grid)
    _, Bz0 = extract_1d_field(sim.fields.Bz[1], sim.basis_f64, sim.grid)

    run_simulation!(sim; t_end = t_end, dt = dt)

    _, By = extract_1d_field(sim.fields.By[1], sim.basis_f64, sim.grid)
    _, Bz = extract_1d_field(sim.fields.Bz[1], sim.basis_f64, sim.grid)

    return (sim = sim, x = x, By0 = By0, Bz0 = Bz0, By = By, Bz = Bz, t_final = sim.t)
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_alfven_wave()
        println("Alfvén wave demo finished at t = $(round(res.t_final, digits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
