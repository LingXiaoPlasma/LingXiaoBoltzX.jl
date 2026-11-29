using Test
using LingXiaoBoltzX

function warm_and_measure(f, args...; kwargs...)
    f(args...; kwargs...)
    f(args...; kwargs...)
    return @allocated f(args...; kwargs...)
end

function _check_alloc_suite(label::String, sim::Simulation)
    ps = sim.phase[1]
    vsu() = vlasov_stage_update!(ps, sim.fields, sim.basis_x, sim.basis_v, sim.grid, 0.0, 1.0, 1.0e-4)
    mom() = compute_moments!(sim.fields, ps, sim.basis_v, sim.grid)
    lim() = zhang_shu_limiter!(ps, sim.basis_x, sim.basis_v)
    ohm() = compute_ohm_electric_field!(sim.fields, sim.basis_f64, sim.grid, 0)
    far() = faraday_glm_rhs!(sim.fields, sim.basis_f64, sim.grid, 0)
    sub() = solve_fields_subcycled!(sim.fields, sim.basis_f64, sim.grid, 1.0e-4; n_sub = 2)
    stp() = step!(sim; dt = 1.0e-4)

    @testset "$label" begin
        @test warm_and_measure(vsu) == 0
        @test warm_and_measure(mom) == 0
        @test warm_and_measure(lim) == 0
        @test warm_and_measure(ohm) == 0
        @test warm_and_measure(far) == 0
        @test warm_and_measure(sub) == 0
        # step! only incurs tiny AMReX C++ wrapper overhead (~96 B)
        @test warm_and_measure(stp) <= 256
    end
    return nothing
end

@testset "Allocation-free hot kernels (LingXiaoBoltzX)" begin
    s1 = Simulation(;
        dim = 1, N_cells = (16,), x_bounds = ((0.0, 2π),),
        Nv = (6, 6, 6), P = 4, v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    )
    s2 = Simulation(;
        dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
        Nv = (4, 4, 4), P = 3, v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    )

    _check_alloc_suite("1D3V", s1)
    _check_alloc_suite("2D3V", s2)
end
