using Test
using AMReX
using LingXiaoBoltzX

@testset "1D3V Hybrid Vlasov-Maxwell (Alfvén Wave, Multi-Patch & Sparse Parity)" begin
    L = 10.0
    k = 2π / L
    dB = 0.1
    vth = 0.5

    # 1. Single-patch vs Multi-patch (max_grid_size=4) 1D3V Alfvén Wave
    sim_1p = Simulation(;
        dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
        Nv = (4, 6, 6), v_bounds = ((-2.0, 2.0), (-3.0, 3.0), (-3.0, 3.0)),
        P = 4, FT = Float64, max_grid_size = 8, Bx0 = 1.0,
        n_subcycles = 4, use_limiter = true,
    )
    sim_mp = Simulation(;
        dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
        Nv = (4, 6, 6), v_bounds = ((-2.0, 2.0), (-3.0, 3.0), (-3.0, 3.0)),
        P = 4, FT = Float64, max_grid_size = 4, Bx0 = 1.0,
        n_subcycles = 4, use_limiter = true,
    )

    init_alfven_wave_1d!(sim_1p; dB = dB, vth = vth, k = k)
    init_alfven_wave_1d!(sim_mp; dB = dB, vth = vth, k = k)

    d0 = compute_diagnostics(sim_1p)

    # Evolve for t = 1.0 (50 steps of dt = 0.02, matching LingXiaoBoltz.jl/test/test_alfven_wave.jl)
    for _ in 1:50
        step!(sim_1p; dt = 0.02)
        step!(sim_mp; dt = 0.02)
    end

    d1_1p = compute_diagnostics(sim_1p)
    d1_mp = compute_diagnostics(sim_mp)

    # Mass conservation (open 4*vth vx box has ~0.25% tail outflow) & positivity
    @test abs(d1_1p.mass - d0.mass) / d0.mass < 5.0e-3
    @test d1_1p.f_min >= 0.0

    # Magnetic energy boundedness & wave propagation phase check
    b_err = 0.0
    dx = AMReX.cell_sizes(sim_1p.grid, 0)[1]
    ξ = sim_1p.basis_f64.ξ
    AMReX.each_fab(sim_1p.fields.By[1]) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for kk in rz, j in ry, i in rx, a in 1:4
            x = dx * (i + 0.5 * (ξ[a] + 1.0))
            b_err = max(b_err, abs(arr[i, j, kk, a] - dB * cos(k * (x - 1.0))))
        end
    end
    @test b_err < 0.05

    # Exact multi-patch decomposition invariance (1-patch vs 2-patch, machine precision)
    @test abs(d1_1p.mass - d1_mp.mass) / d1_1p.mass < 1.0e-12
    @test abs(d1_1p.kinetic_energy - d1_mp.kinetic_energy) / d1_1p.kinetic_energy < 1.0e-12
    @test abs(d1_1p.magnetic_energy - d1_mp.magnetic_energy) / d1_1p.magnetic_energy < 1.0e-12

    # 2. Low-storage RK2 stepper + exact discrete mass conservation (periodic_v=true, no limiter)
    sim_rk2 = Simulation(;
        dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
        Nv = (4, 6, 6), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        P = 4, FT = Float64, max_grid_size = 4, Bx0 = 1.0,
        periodic_v = true, stepper = :lowstorage_rk2, n_subcycles = 4, use_limiter = false,
    )
    init_alfven_wave_1d!(sim_rk2; dB = dB, vth = vth, k = k)
    d0_rk2 = compute_diagnostics(sim_rk2)
    for _ in 1:10
        step!(sim_rk2; dt = 0.02)
    end
    d1_rk2 = compute_diagnostics(sim_rk2)
    @test abs(d1_rk2.mass - d0_rk2.mass) / d0_rk2.mass < 1.0e-12

    # 3. Block-sparse velocity space vs dense parity
    sim_sp = Simulation(;
        dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
        Nv = (6, 6, 6), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
        P = 3, FT = Float64, max_grid_size = 4, Bx0 = 1.0,
        sparse = true, adapt_sparse = true, f_spawn = 1.0e-8, f_prune = 1.0e-11,
    )
    sim_dn = Simulation(;
        dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
        Nv = (6, 6, 6), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
        P = 3, FT = Float64, max_grid_size = 4, Bx0 = 1.0,
        sparse = false,
    )
    init_alfven_wave_1d!(sim_sp; dB = dB, vth = 0.45, k = k, f_thresh = 1.0e-7)
    init_alfven_wave_1d!(sim_dn; dB = dB, vth = 0.45, k = k)
    @test active_block_ratio(sim_sp.phase[1], sim_sp.grid) < 0.75
    for _ in 1:5
        step!(sim_sp; dt = 0.01)
        step!(sim_dn; dt = 0.01)
    end
    dsp = compute_diagnostics(sim_sp)
    ddn = compute_diagnostics(sim_dn)
    @test abs(dsp.mass - ddn.mass) / ddn.mass < 1.0e-4
    @test abs(dsp.magnetic_energy - ddn.magnetic_energy) / ddn.magnetic_energy < 1.0e-4
end
