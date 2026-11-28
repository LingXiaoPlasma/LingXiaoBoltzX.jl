using Test
using StaticArrays
using LinearAlgebra
using AMReX
using LingXiaoBoltzX

@testset "Milestone 3: Advanced Limiters (:subcell, :moment_preserving) & CFL Alleviation" begin
    @testset "Limiters: :subcell and :moment_preserving" begin
        for mode in (:subcell, :moment_preserving)
            sim = Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
                Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, limiter_mode = mode,
            )
            init_alfven_wave_1d!(sim; dB = 0.05, vth = 0.5)
            # Inject small negative undershoots into one block
            p = first(values(sim.phase[1].patches))
            p.f[1, 1, 1, 1, 1] = -1.0e-3
            d_pre = compute_diagnostics(sim)
            apply_limiter!(sim.phase[1], sim.basis_x, sim.basis_v, sim.grid; mode = mode)
            d_post = compute_diagnostics(sim)
            @test d_post.f_min >= 0.0
            @test abs(d_post.mass - d_pre.mass) / d_pre.mass < 1.0e-3
            if mode === :moment_preserving
                @test abs(d_post.kinetic_energy - d_pre.kinetic_energy) / d_pre.kinetic_energy < 1.0e-3
            end
        end
    end

    @testset "Rodrigues Rotation Exact Energy Preservation" begin
        v = SVector(1.0, 2.0, -0.5)
        B = SVector(0.3, -0.4, 1.2)
        v_rot = rodrigues_rotate(v, B, 0.7)
        @test norm(v_rot) ≈ norm(v) atol = 1.0e-13
        @test dot(v_rot, B) ≈ dot(v, B) atol = 1.0e-13
    end

    @testset "CFL Alleviation Steppers: :imex_ark2, :lts, :boris_strang" begin
        for st in (:imex_ark2, :lts, :boris_strang)
            sim = Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 8.0),),
                Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
                P = 3, stepper = st, Bx0 = 1.0, n_subcycles = 4, r_core = 1.2,
            )
            init_alfven_wave_1d!(sim; dB = 0.05, vth = 0.5)
            d0 = compute_diagnostics(sim)
            for _ in 1:3
                step!(sim; dt = 0.02)
            end
            d1 = compute_diagnostics(sim)
            @test isfinite(d1.mass) && isfinite(d1.magnetic_energy)
            @test abs(d1.mass - d0.mass) / d0.mass < 5.0e-2
        end

        # Regression check for :imex_ark2 with split static background field (has_B0 == true)
        sim_imex_b0 = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 8.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, stepper = :imex_ark2, Bx0 = 0.0,
            background_field = UniformBackgroundField(1.0, 0.0, 0.0),
            n_subcycles = 4, r_core = 1.2,
        )
        init_alfven_wave_1d!(sim_imex_b0; dB = 0.05, vth = 0.5)
        for _ in 1:2
            step!(sim_imex_b0; dt = 0.02)
        end
        d_b0 = compute_diagnostics(sim_imex_b0)
        @test isfinite(d_b0.mass) && isfinite(d_b0.magnetic_energy)
    end
end
