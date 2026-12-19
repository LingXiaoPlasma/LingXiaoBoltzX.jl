using Test
using AMReX
using Adapt
using KernelAbstractions
using LingXiaoBoltzX

@testset "Milestone 4: Normalization, VisMF+JLD2 Checkpoint, VDF Export, Callbacks & KA GPU Kernel" begin
    @testset "HybridUnits Normalization" begin
        u = HybridUnits(; B0 = 5.0e-9, n0 = 1.0e7)
        @test u.vA > 0 && u.di > 0 && u.Omega_ci > 0
        @test to_si_velocity(to_normalized_velocity(4.0e5, u), u) ≈ 4.0e5
        @test to_si_length(to_normalized_length(1.0e5, u), u) ≈ 1.0e5
        @test to_si_time(to_normalized_time(12.3, u), u) ≈ 12.3
        @test to_si_B(to_normalized_B(1.0e-8, u), u) ≈ 1.0e-8
        @test to_si_E(to_normalized_E(1.0e-3, u), u) ≈ 1.0e-3
        @test to_si_density(to_normalized_density(5.0e6, u), u) ≈ 5.0e6
    end

    @testset "VisMF + JLD2 Checkpoint/Restart Bitwise Parity & VDF .vtr Export" begin
        sim = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, max_grid_size = 4, Bx0 = 1.0,
        )
        init_alfven_wave_1d!(sim; dB = 0.05, vth = 0.5)
        scb = SummaryCallback(2)

        mktempdir() do tmpdir
            pcb = PlotfileCallback(joinpath(tmpdir, "plt"), 4)
            run_simulation!(sim; t_end = 0.04, dt = 0.01, callbacks = [scb, pcb])
            @test length(scb.history) == 2
            @test isdir(joinpath(tmpdir, "plt_00004"))

            ckpt = joinpath(tmpdir, "ckpt_00004")
            save_checkpoint(ckpt, sim)

            # Advance original 2 more steps
            for _ in 1:2
                step!(sim; dt = 0.01)
            end
            d_orig = compute_diagnostics(sim)

            # Reload into a fresh Simulation and advance 2 steps
            sim2 = Simulation(;
                dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
                Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
                P = 3, max_grid_size = 4, Bx0 = 1.0,
            )
            load_checkpoint!(ckpt, sim2)
            @test sim2.step == 4 && sim2.t ≈ 0.04
            for _ in 1:2
                step!(sim2; dt = 0.01)
            end
            d_rest = compute_diagnostics(sim2)
            @test abs(d_orig.mass - d_rest.mass) < 1.0e-13
            @test abs(d_orig.magnetic_energy - d_rest.magnetic_energy) < 1.0e-13

            # Export 3D VDF to .vtr
            vdf_file = write_vtk_vdf(joinpath(tmpdir, "vdf_cell0"), sim; cell = (0, 0, 0))
            @test isfile(vdf_file)
        end
    end

    @testset "Portable KernelAbstractions 1D3V Kernel Parity" begin
        sim = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 8.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, max_grid_size = 4, Bx0 = 1.0,
        )
        init_alfven_wave_1d!(sim; dB = 0.1, vth = 0.5)
        exchange_vlasov_ghosts!(sim.phase[1], AMReX.geometry(sim.grid, 0), sim.grid)
        vlasov_stage_update!(sim.phase[1], sim.fields, sim.basis_x, sim.basis_v, sim.grid, 0.0, 1.0, 0.01)

        patch = first(values(sim.phase[1].patches))
        ref_rhs = copy(patch.rhs)

        # Extract plain arrays of E, B for the single patch and run KA kernel
        nx = length(patch.rx); P = sim.grid.P
        Ex = zeros(nx, P); Ey = zeros(nx, P); Ez = zeros(nx, P)
        Bx = zeros(nx, P); By = zeros(nx, P); Bz = zeros(nx, P)
        AMReX.each_fab(sim.fields.Ex[1]) do mfi, vbx, ex_a
            ey_a = AMReX.array4(sim.fields.Ey[1], mfi); ez_a = AMReX.array4(sim.fields.Ez[1], mfi)
            bx_a = AMReX.array4(sim.fields.Bx[1], mfi); by_a = AMReX.array4(sim.fields.By[1], mfi); bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for i in rx, a in 1:P
                ii = i - first(rx) + 1
                Ex[ii, a] = ex_a[i, 0, 0, a]; Ey[ii, a] = ey_a[i, 0, 0, a]; Ez[ii, a] = ez_a[i, 0, 0, a]
                Bx[ii, a] = bx_a[i, 0, 0, a]; By[ii, a] = by_a[i, 0, 0, a]; Bz[ii, a] = bz_a[i, 0, 0, a]
            end
        end
        ka_dest = zero(patch.rhs)
        inv_dx = AMReX.inv_cell_sizes(sim.grid, 0)[1]
        ka_vlasov_stage_update_1d!(
            ka_dest, patch.f, patch.f0, 0.0, 1.0, 0.01,
            Ex, Ey, Ez, Bx, By, Bz, patch, sim.basis_x, sim.basis_v, inv_dx, sim.grid;
            backend = KernelAbstractions.CPU(),
        )
        @test maximum(abs, ka_dest .- ref_rhs) < 1.0e-13
    end
end
