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

    @testset "Steady-state :pe / :cgl / :inertial closure scratch reuse" begin
        for em in (:pe, :cgl, :inertial)
            sc = Simulation(;
                dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
                Nv = (2, 2, 2), P = 3, electron_model = em,
                electron_mass = 0.1, Te = 0.5, eta = 0.05,
                cgl_isotropization_rate = 0.5,
                v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            )
            @test isempty(sc.fields.closure_ws.slots)
            init_alfven_wave_1d!(sc; dB = 0.05, vth = 0.5)
            initialize_electron_pressure!(sc.fields, sc.grid, 0.5; electron_model = em)
            sub_fn() = solve_fields_subcycled!(
                sc.fields, sc.basis_f64, sc.grid, 1.0e-4, 0;
                n_sub = 2, electron_model = em, electron_mass = sc.electron_mass,
                Te = sc.Te, eta = sc.eta,
            )
            sub_fn()
            if em === :pe
                pe_fn() = advance_electron_pressure_pe!(sc.fields, sc.basis_f64, sc.grid, 1.0e-4, 0; eta = sc.eta)
                @test warm_and_measure(pe_fn) == 0
            elseif em === :cgl
                cgl_fn() = advance_electron_pressure_cgl!(sc.fields, sc.basis_f64, sc.grid, 1.0e-4, 0; isotropization_rate = sc.cgl_isotropization_rate)
                @test warm_and_measure(cgl_fn) == 0
            else
                @test warm_and_measure(sub_fn) == 0
            end
        end
    end

    @testset "Obstacle field BCs scratch reuse (:conducting, :dielectric, :insulating)" begin
        for fbc in (:conducting, :dielectric, :insulating)
            obs = SphericalObstacle(; center = (4.15, 3.9, 0.0), radius = 1.5, field_bc = fbc)
            so = Simulation(;
                dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 8.0), (0.0, 8.0)),
                Nv = (2, 2, 2), P = 3, Pv = 2, obstacle = obs,
            )
            init_alfven_wave_2d!(so; dB = 0.05, vth = 0.5)
            obs_fn() = apply_obstacle_fields!(so.fields, so.obstacle, so.obstacle_masks[1], so.basis_f64, so.grid, 0)
            obs_fn()
            @test warm_and_measure(obs_fn) == 0
        end
    end
end
