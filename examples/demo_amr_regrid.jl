# LingXiaoBoltzX.jl Demonstration 7: 2-Level Spatial AMR & Dynamic Regrid
# Exclusive AMReX.jl capability: 2:1 spatial AmrCore refinement with exact GLL
# prolongation, conservative L² restriction, coarse–fine mortars, and dynamic regrid.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoBoltzX

function run_demo_amr_regrid(; t_end::Real = 0.2, dt::Real = 0.0025)
    L = 10.0
    sim = Simulation(;
        dim = 1,
        N_cells = (8,),
        x_bounds = ((0.0, L),),
        Nv = (4, 4, 4),
        v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
        P = 3, Pv = 3,
        FT = Float64,
        max_grid_size = 8,
        max_level = 1,
        Bx0 = 1.0,
        n_subcycles = 4,
        use_limiter = false,
        refine_boxes = [(2.5, 0.0, 0.0, 7.5, 1.0, 1.0)],
    )
    init_alfven_wave_1d!(sim; dB = 0.15, vth = 0.5)

    n_steps = example_steps(round(Int, Float64(t_end) / Float64(dt)))
    regrid_step = max(1, div(n_steps, 2))
    mass0 = compute_diagnostics(sim; lev = 0).mass

    ts = Float64[0.0]
    rel_mass_err = Float64[0.0]
    t_regrid = 0.0

    for s in 1:n_steps
        step!(sim; dt = dt)
        if s == regrid_step
            t_regrid = sim.t
            regrid_simulation!(
                sim, (lev, tags, time) -> begin
                    AMReX.each_fab(tags) do _, vbx, tarr
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            tarr[i, j, k, 1] = (i <= 3) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
                        end
                    end
                end
            )
        end
        push!(ts, sim.t)
        push!(rel_mass_err, abs(compute_diagnostics(sim; lev = 0).mass - mass0) / mass0)
    end

    x0, by0 = extract_1d_field(sim.fields.By[1], sim.basis_f64, sim.grid, 0)
    x1, by1 = extract_1d_field(sim.fields.By[2], sim.basis_f64, sim.grid, 1)

    return (;
        sim = sim, x0 = x0, by0 = by0, x1 = x1, by1 = by1,
        ts = ts, rel_mass_err = rel_mass_err, t_regrid = t_regrid, t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_amr_regrid()
        println("AMR regrid demo finished at t = $(round(res.t_final, digits = 3)), max rel mass err = $(maximum(res.rel_mass_err)).")
    finally
        AMReX.amrex_finalize()
    end
end
