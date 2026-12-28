ENV["OMP_NUM_THREADS"] = get(ENV, "OMP_NUM_THREADS", "1")

using Test
using AMReX
using JLD2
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

        # M2D.2a: Rank-to-rank exact diagnostic agreement on 1D3V (min == max across ranks)
        @test isapprox(AMReX.parallel_reduce_max_real(d1.mass), AMReX.parallel_reduce_min_real(d1.mass); rtol = 1.0e-14)
        @test isapprox(AMReX.parallel_reduce_max_real(d1.kinetic_energy), AMReX.parallel_reduce_min_real(d1.kinetic_energy); rtol = 1.0e-14)
        @test isapprox(AMReX.parallel_reduce_max_real(d1.magnetic_energy), AMReX.parallel_reduce_min_real(d1.magnetic_energy); rtol = 1.0e-14)

        # M2D.2b: 3D3V 2-Rank MPI Test (4x2x2 with max_grid_size = (2,2,2) -> 1 patch per rank)
        sim3 = Simulation(;
            dim = 3, N_cells = (4, 2, 2), x_bounds = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 2, Pv = 2, FT = Float64, max_grid_size = (2, 2, 2),
            ch = 1.0, cp = 0.2, n_subcycles = 2, use_limiter = true,
        )
        @test length(sim3.phase[1].patches) == 1
        init_alfven_wave_3d!(sim3; dB = 0.05, vth = 0.5, Bx0 = 1.0)
        d3_0 = compute_diagnostics(sim3)
        dt3 = min(0.01, compute_vlasov_dt(sim3))
        for _ in 1:3
            step!(sim3; dt = dt3)
        end
        d3_1 = compute_diagnostics(sim3)
        @test isfinite(d3_1.mass) && isfinite(d3_1.magnetic_energy)
        @test abs(d3_1.mass - d3_0.mass) / d3_0.mass < 1.0e-2
        @test d3_1.f_min >= 0.0
        @test isapprox(AMReX.parallel_reduce_max_real(d3_1.kinetic_energy), AMReX.parallel_reduce_min_real(d3_1.kinetic_energy); rtol = 1.0e-14)

        # M2D.2c: 2-Rank Checkpoint Save -> Load -> Advance Parity
        ckpt_dir = joinpath(tempdir(), "boltzx_m2d_ckpt_2rank")
        if myproc == 0
            rm(ckpt_dir; recursive = true, force = true)
            mkpath(ckpt_dir)
        end
        AMReX.parallel_barrier()
        save_checkpoint(ckpt_dir, sim1)
        AMReX.parallel_barrier()

        sim1_re = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 6, 6), v_bounds = ((-2.0, 2.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 4, FT = Float64, max_grid_size = 4, Bx0 = 1.0,
            n_subcycles = 4, use_limiter = true,
        )
        load_checkpoint!(ckpt_dir, sim1_re)
        AMReX.parallel_barrier()
        if myproc == 0
            rm(ckpt_dir; recursive = true, force = true)
        end

        for _ in 1:2
            step!(sim1; dt = 0.02)
            step!(sim1_re; dt = 0.02)
        end
        d1_cont = compute_diagnostics(sim1)
        d1_rest = compute_diagnostics(sim1_re)
        @test isapprox(d1_rest.mass, d1_cont.mass; rtol = 1.0e-12)
        @test isapprox(d1_rest.kinetic_energy, d1_cont.kinetic_energy; rtol = 1.0e-12)
        @test isapprox(d1_rest.magnetic_energy, d1_cont.magnetic_energy; rtol = 1.0e-12)

        # M3B.3: 2-Rank Insulating Obstacle Laplace Solve (∇²E = 0 across rank boundary)
        obs_mpi = SphericalObstacle(; center = (4.1, 3.9, 0.0), radius = 1.6, field_bc = :insulating)
        sim_obs_mpi = Simulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 8.0), (0.0, 8.0)),
            Nv = (2, 2, 2), P = 3, Pv = 2, max_grid_size = (4, 4, 1),
            obstacle = obs_mpi,
        )
        g_m = AMReX.geometry(sim_obs_mpi.grid, 0)
        plo_m = AMReX.prob_lo_tuple(g_m); dx_m = AMReX.cell_sizes(g_m)
        ex_h(x, y) = 0.5 + 0.3 * x - 0.7 * y
        ez_h(x, y) = x^2 - y^2
        AMReX.each_fab(sim_obs_mpi.fields.Ex[1]) do mfi, vbx, ex_a
            ey_a = AMReX.array4(sim_obs_mpi.fields.Ey[1], mfi)
            ez_a = AMReX.array4(sim_obs_mpi.fields.Ez[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^2)
                x, y, _ = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim_obs_mpi.basis_f64.ξ, plo_m, dx_m, Val(2))
                if obstacle_distance(obs_mpi, x, y, 0.0) < 0.0
                    ex_a[i, j, k, sp] = -50.0; ey_a[i, j, k, sp] = 20.0; ez_a[i, j, k, sp] = -30.0
                else
                    ex_a[i, j, k, sp] = ex_h(x, y); ey_a[i, j, k, sp] = 1.25; ez_a[i, j, k, sp] = ez_h(x, y)
                end
            end
        end
        apply_obstacle_fields!(sim_obs_mpi.fields, obs_mpi, sim_obs_mpi.obstacle_masks[1], sim_obs_mpi.basis_f64, sim_obs_mpi.grid, 0)
        loc_err = 0.0
        AMReX.each_fab(sim_obs_mpi.fields.Ex[1]) do mfi, vbx, ex_a
            ey_a = AMReX.array4(sim_obs_mpi.fields.Ey[1], mfi)
            ez_a = AMReX.array4(sim_obs_mpi.fields.Ez[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^2)
                x, y, _ = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim_obs_mpi.basis_f64.ξ, plo_m, dx_m, Val(2))
                loc_err = max(loc_err, abs(ex_a[i, j, k, sp] - ex_h(x, y)), abs(ey_a[i, j, k, sp] - 1.25), abs(ez_a[i, j, k, sp] - ez_h(x, y)))
            end
        end
        @test AMReX.parallel_reduce_max_real(loc_err) < 1.0e-9

        # 2-Rank :sldg 1D3V, 2D3V & 2-Level AMR (Phase 1 CPU+MPI+AMR)
        if !AMReX.is_gpu_build()
            sim_sldg1 = Simulation(;
                dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
                Nv = (4, 6, 6), v_bounds = ((-2.0, 2.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, Pv = 3, FT = Float64, max_grid_size = 4, Bx0 = 1.0,
                stepper = :sldg, cfl = 0.4, n_subcycles = 0, use_limiter = false,
            )
            init_alfven_wave_1d!(sim_sldg1; dB = 0.05, vth = 0.5)
            ds1_0 = compute_diagnostics(sim_sldg1)
            for _ in 1:4
                step!(sim_sldg1)
            end
            ds1_1 = compute_diagnostics(sim_sldg1)
            @test isfinite(ds1_1.mass) && isfinite(ds1_1.magnetic_energy)
            @test abs(ds1_1.mass - ds1_0.mass) / ds1_0.mass < 5.0e-3

            sim_sldg2 = Simulation(;
                dim = 2, N_cells = (8, 4), x_bounds = ((0.0, 10.0), (0.0, 10.0)),
                Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
                P = 3, Pv = 2, FT = Float64, max_grid_size = (4, 2, 1),
                stepper = :sldg, cfl = 0.4, n_subcycles = 0, use_limiter = false,
            )
            init_alfven_wave_2d!(sim_sldg2; dB = 0.05, vth = 0.6, Bx0 = 1.0)
            ds2_0 = compute_diagnostics(sim_sldg2)
            for _ in 1:3
                step!(sim_sldg2)
            end
            ds2_1 = compute_diagnostics(sim_sldg2)
            @test isfinite(ds2_1.mass) && isfinite(ds2_1.magnetic_energy)
            @test abs(ds2_1.mass - ds2_0.mass) / ds2_0.mass < 5.0e-2

            sim_sldg_amr = Simulation(;
                dim = 1, N_cells = (8,), x_bounds = ((0.0, 8.0),),
                Nv = (4, 2, 2), v_bounds = ((-2.0, 2.0), (-1.0, 1.0), (-1.0, 1.0)),
                P = 3, Pv = 2, max_grid_size = 4, max_level = 1, periodic_v = true,
                stepper = :sldg, cfl = 0.4, n_subcycles = 0, use_limiter = false,
                refine_boxes = [(2.0, 0.0, 0.0, 6.0, 1.0, 1.0)],
            )
            init_maxwellian!(
                sim_sldg_amr;
                n_fn = (x, y, z) -> 1.5 + 0.5 * sin(2π * x / 8.0),
                u_fn = (x, y, z) -> (0.2, 0.0, 0.0),
                vth = 0.6,
            )
            ms0_sldg = compute_diagnostics(sim_sldg_amr; lev = 0).mass
            sl_bx_m = sldg_basis(Val(3), Float64)
            for _ in 1:3
                LingXiaoBoltzX._sldg_spatial_half_step!(sim_sldg_amr, sim_sldg_amr.phase, sl_bx_m, 0.2, (1,))
            end
            ms1_sldg = compute_diagnostics(sim_sldg_amr; lev = 0).mass
            @test abs(ms1_sldg - ms0_sldg) / ms0_sldg < 1.0e-11

            regrid_simulation!(
                sim_sldg_amr, (lev, tags, time) -> begin
                    AMReX.each_fab(tags) do _, vbx, tarr
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            tarr[i, j, k, 1] = (i <= 3) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
                        end
                    end
                end
            )
            @test isempty(sim_sldg_amr.sldg_ws)
            step!(sim_sldg_amr)
            @test isfinite(compute_diagnostics(sim_sldg_amr; lev = 0).mass)
        end

        if myproc == 0
            println("MPI_1D3V_RESULT ", d1.mass, " ", d1.kinetic_energy, " ", d1.magnetic_energy)
            println("MPI_2D3V_RESULT ", d2_1.mass, " ", d2_1.kinetic_energy, " ", d2_1.magnetic_energy)
        end
    end
finally
    AMReX.amrex_finalize()
end
