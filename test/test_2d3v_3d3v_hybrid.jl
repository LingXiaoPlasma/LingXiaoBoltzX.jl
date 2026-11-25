using Test
using AMReX
using LingXiaoBoltzX

@testset "2D3V and 3D3V Multi-Patch Hybrid Vlasov-Maxwell" begin
    @testset "2D3V Alfvén Wave: 1-Patch vs 4-Patch Invariance" begin
        L = 10.0
        sim_1p = Simulation(;
            dim = 2, N_cells = (8, 4), x_bounds = ((0.0, L), (0.0, L)),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = 8,
            ch = 1.0, cp = 0.2, n_subcycles = 4, use_limiter = true,
        )
        sim_4p = Simulation(;
            dim = 2, N_cells = (8, 4), x_bounds = ((0.0, L), (0.0, L)),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = (4, 2, 1),
            ch = 1.0, cp = 0.2, n_subcycles = 4, use_limiter = true,
        )
        @test length(sim_4p.phase[1].patches) == 4

        init_alfven_wave_2d!(sim_1p; dB = 0.1, vth = 0.5, Bx0 = 1.0)
        init_alfven_wave_2d!(sim_4p; dB = 0.1, vth = 0.5, Bx0 = 1.0)

        d0 = compute_diagnostics(sim_1p)
        dt = min(0.02, compute_vlasov_dt(sim_1p))
        for _ in 1:5
            step!(sim_1p; dt = dt)
            step!(sim_4p; dt = dt)
        end

        d1_1p = compute_diagnostics(sim_1p)
        d1_4p = compute_diagnostics(sim_4p)

        @test abs(d1_1p.mass - d0.mass) / d0.mass < 1.0e-3
        @test abs(d1_1p.mass - d1_4p.mass) / d1_1p.mass < 1.0e-12
        @test abs(d1_1p.kinetic_energy - d1_4p.kinetic_energy) / d1_1p.kinetic_energy < 1.0e-12
        @test abs(d1_1p.magnetic_energy - d1_4p.magnetic_energy) / d1_1p.magnetic_energy < 1.0e-12
    end

    @testset "3D3V Hybrid Multi-Patch Smoke & Conservation" begin
        L = 10.0
        sim3 = Simulation(;
            dim = 3, N_cells = (4, 2, 2), x_bounds = ((0.0, L), (0.0, L), (0.0, L)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 2, Pv = 2, FT = Float64, max_grid_size = (2, 2, 2),
            ch = 1.0, cp = 0.2, n_subcycles = 2, use_limiter = true,
        )
        @test length(sim3.phase[1].patches) == 2

        init_alfven_wave_3d!(sim3; dB = 0.05, vth = 0.5, Bx0 = 1.0)
        d0 = compute_diagnostics(sim3)
        dt = min(0.01, compute_vlasov_dt(sim3))
        for _ in 1:3
            step!(sim3; dt = dt)
        end
        d1 = compute_diagnostics(sim3)
        @test isfinite(d1.mass) && isfinite(d1.magnetic_energy)
        @test abs(d1.mass - d0.mass) / d0.mass < 1.0e-2
    end
end
