ENV["OMP_NUM_THREADS"] = get(ENV, "OMP_NUM_THREADS", "1")

using Test
using AMReX
using LingXiaoXDG

if !AMReX.amrex_initialized()
    AMReX.amrex_init(false)
end

try
    @testset "2-Rank MPI Parity Suite (1D3V & 2D3V)" begin
        nprocs = Int(AMReX.parallel_nprocs())
        myproc = Int(AMReX.parallel_myproc())
        @test nprocs == 2
        @test 0 <= myproc < 2

        # 1D3V Alfvén Wave split across 2 MPI ranks
        sim1 = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 6, 6), v_bounds = ((-2.0, 2.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 4, FT = Float64, max_grid_size = 4, Bx0 = 1.0,
            n_subcycles = 4, use_limiter = true,
        )
        init_alfven_wave_1d!(sim1; dB = 0.1, vth = 0.5)
        @test length(sim1.phase[1].patches) == 1  # 2 patches total -> 1 per rank

        d0 = compute_diagnostics(sim1)
        for _ in 1:10
            step!(sim1; dt = 0.02)
        end
        d1 = compute_diagnostics(sim1)

        @test abs(d1.mass - d0.mass) / d0.mass < 5.0e-3
        @test d1.f_min >= 0.0

        # 2D3V Alfvén Wave split across 2 MPI ranks (4 patches total -> 2 per rank)
        sim2 = Simulation(;
            dim = 2, N_cells = (8, 4), x_bounds = ((0.0, 10.0), (0.0, 10.0)),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = (4, 2, 1),
            ch = 1.0, cp = 0.2, n_subcycles = 4, use_limiter = true,
        )
        init_alfven_wave_2d!(sim2; dB = 0.1, vth = 0.5, Bx0 = 1.0)
        d2_0 = compute_diagnostics(sim2)
        for _ in 1:5
            step!(sim2; dt = 0.01)
        end
        d2_1 = compute_diagnostics(sim2)
        @test abs(d2_1.mass - d2_0.mass) / d2_0.mass < 1.0e-3

        if myproc == 0
            println("MPI_1D3V_RESULT ", d1.mass, " ", d1.kinetic_energy, " ", d1.magnetic_energy)
            println("MPI_2D3V_RESULT ", d2_1.mass, " ", d2_1.kinetic_energy, " ", d2_1.magnetic_energy)
        end
    end
finally
    AMReX.amrex_finalize()
end
