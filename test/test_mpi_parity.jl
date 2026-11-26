ENV["OMP_NUM_THREADS"] = get(ENV, "OMP_NUM_THREADS", "1")

using Test
using AMReX
using LingXiaoBoltzX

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

        # 2-Rank 2-Level Spatial AMR (1D3V) + Dynamic Regrid
        sim_amr1 = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = 4,
            max_level = 1, Bx0 = 1.0, n_subcycles = 2, use_limiter = true,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 1.0, 1.0)],
        )
        @test n_levels(sim_amr1.grid) == 2
        init_alfven_wave_1d!(sim_amr1; dB = 0.1, vth = 0.5)
        da0 = compute_diagnostics(sim_amr1; lev = 0)
        dt_amr = min(0.01, compute_vlasov_dt(sim_amr1))
        for _ in 1:3
            step!(sim_amr1; dt = dt_amr)
        end
        da1 = compute_diagnostics(sim_amr1; lev = 0)
        @test isfinite(da1.mass) && isfinite(da1.magnetic_energy)
        @test abs(da1.mass - da0.mass) / da0.mass < 5.0e-3

        regrid_simulation!(
            sim_amr1, (lev, tags, time) -> begin
                AMReX.each_fab(tags) do _, vbx, tarr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        tarr[i, j, k, 1] = (i <= 3) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
                    end
                end
            end
        )
        @test n_levels(sim_amr1.grid) == 2
        da_post = compute_diagnostics(sim_amr1; lev = 0)
        @test abs(da_post.mass - da1.mass) / da1.mass < 1.0e-10
        step!(sim_amr1; dt = dt_amr)
        da2 = compute_diagnostics(sim_amr1; lev = 0)
        @test isfinite(da2.mass) && abs(da2.mass - da_post.mass) / da_post.mass < 5.0e-3

        # 2-Rank 2-Level Spatial AMR (2D3V)
        sim_amr2 = Simulation(;
            dim = 2, N_cells = (8, 4), x_bounds = ((0.0, 10.0), (0.0, 5.0)),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 2, Pv = 2, FT = Float64, max_grid_size = (4, 2, 1),
            max_level = 1, ch = 1.0, cp = 0.2, n_subcycles = 2, use_limiter = true,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 5.0, 1.0)],
        )
        @test n_levels(sim_amr2.grid) == 2
        init_alfven_wave_2d!(sim_amr2; dB = 0.1, vth = 0.5, Bx0 = 1.0)
        da2_0 = compute_diagnostics(sim_amr2; lev = 0)
        dt_amr2 = min(0.01, compute_vlasov_dt(sim_amr2))
        step!(sim_amr2; dt = dt_amr2)
        da2_1 = compute_diagnostics(sim_amr2; lev = 0)
        @test isfinite(da2_1.mass) && abs(da2_1.mass - da2_0.mass) / da2_0.mass < 1.0e-2

        # 2-Rank Berger-Colella Temporal Subcycling (1D3V) with exact mass conservation
        sim_sub = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = 4,
            max_level = 1, periodic_v = true, Bx0 = 1.0,
            n_subcycles = 2, use_limiter = false, amr_subcycle = true,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 1.0, 1.0)],
        )
        init_alfven_wave_1d!(sim_sub; dB = 0.2, vth = 0.6)
        ms0 = compute_diagnostics(sim_sub; lev = 0).mass
        dt_s = min(0.015, compute_subcycle_dt(sim_sub))
        for _ in 1:3
            step!(sim_sub; dt = dt_s)
        end
        ms1 = compute_diagnostics(sim_sub; lev = 0).mass
        @test abs(ms1 - ms0) / ms0 < 1.0e-12

        if myproc == 0
            println("MPI_1D3V_RESULT ", d1.mass, " ", d1.kinetic_energy, " ", d1.magnetic_energy)
            println("MPI_2D3V_RESULT ", d2_1.mass, " ", d2_1.kinetic_energy, " ", d2_1.magnetic_energy)
        end
    end
finally
    AMReX.amrex_finalize()
end
