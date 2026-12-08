using Test
using AMReX
using LingXiaoBoltzX

@testset "2D Magnetosphere BCs, Reservoir & Boris-Strang" begin
    bg = LineDipole2D(; center = (0.0, 0.0), moment = 400.0, core_radius = 1.6)
    obs = SphericalObstacle(
        ;
        center = (0.0, 0.0, 0.0),
        radius = 3.2,
        particle_bc = :reservoir,
        field_bc = :conducting,
        reservoir_n = 0.35,
        reservoir_T = 0.0625,
        reservoir_r_max = 4.8,
        line_tied_B1 = true,
    )
    b_imf = (0.0, -1.0, 0.0)
    e_sw = (0.0, 0.0, 3.5)
    x_lo_bc = FaceBC(
        :inflow;
        n_sw = 1.0, u_sw = (3.5, 0.0, 0.0), vth_sw = 0.5,
        B_sw = b_imf, E_sw = e_sw, shield_B0 = true,
    )
    y_open_bc = FaceBC(
        :inflow;
        n_sw = 1.0, u_sw = (3.5, 0.0, 0.0), vth_sw = 0.5,
        B_sw = b_imf, E_sw = e_sw, shield_B0 = false, field_kind = :outflow,
    )
    bcs = DomainBoundaries2D(
        ; x_lo = x_lo_bc, x_hi = FaceBC(:outflow), y_lo = y_open_bc, y_hi = y_open_bc,
    )

    sim = Simulation(
        ;
        dim = 2,
        N_cells = (16, 12),
        x_bounds = ((-16.0, 16.0), (-12.0, 12.0)),
        Nv = (6, 6, 6),
        v_bounds = ((-4.0, 8.0), (-6.0, 6.0), (-6.0, 6.0)),
        P = 2,
        Pv = 2,
        FT = Float32,
        periodic = (false, false),
        stepper = :boris_strang,
        electron_model = :adiabatic,
        Te = 0.375,
        gamma_e = 5.0 / 3.0,
        eta = 0.01,
        upwind_fields = true,
        n_floor = 0.05,
        background_field = bg,
        bcs = bcs,
        obstacle = obs,
    )

    init_maxwellian!(
        sim;
        n_fn = (x, y, z) -> 1.0,
        u_fn = (x, y, z) -> (3.5, 0.0, 0.0),
        B_fn = (x, y, z) -> b_imf,
        vth = 0.5,
    )
    apply_obstacle_particles!(sim.phase[1], obs, sim.obstacle_masks[1], sim.basis_x, sim.basis_v, sim.grid, 0)
    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid; n_floor = sim.n_floor)
    apply_domain_boundaries_fields!(sim.fields, sim.grid, bcs, 0)
    compute_ohm_electric_field!(
        sim.fields, sim.basis_f64, sim.grid, 0;
        Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
        eta = sim.eta, n_floor = sim.n_floor,
    )
    apply_domain_boundaries_E!(sim.fields, sim.grid, bcs, 0)
    apply_obstacle_fields!(sim.fields, obs, sim.obstacle_masks[1], sim.basis_f64, sim.grid, 0)

    # 1. Verify shielded inflow B1 + B0 == B_imf and E == E_sw on x_lo face
    AMReX.each_fab(sim.fields.By[1]) do mfi, vbx, by_a
        b0y_a = AMReX.array4(sim.fields.B0y[1], mfi)
        ez_a = AMReX.array4(sim.fields.Ez[1], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        if 0 in rx
            for k in rz, j in ry, ay in 1:2
                sp = node_index_2d(1, ay, 2)
                @test isapprox(by_a[0, j, k, sp] + b0y_a[0, j, k, sp], -1.0; atol = 1.0e-12)
                @test isapprox(ez_a[0, j, k, sp], 3.5; atol = 1.0e-12)
            end
        end
    end

    # 2. Verify reservoir enforces cold floor inside core (r <= R_body)
    AMReX.each_fab(sim.fields.n[1]) do mfi, vbx, n_a
        ct_a = AMReX.iarray4(sim.obstacle_masks[1], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            if ct_a[i, j, k, 1] == Int32(2)
                for sp in 1:4
                    @test isapprox(n_a[i, j, k, sp], 0.35; rtol = 1.0e-4)
                end
            end
        end
    end

    # 3. Verify solid-cell CFL exclusion & boris_dt >> vlasov_dt
    dt_v = compute_vlasov_dt(sim)
    dt_b = compute_boris_dt(sim)
    @test dt_b > 5.0 * dt_v

    # 4. Run 3 :boris_strang steps and verify finiteness + reservoir + shielded inflow hold
    for _ in 1:3
        step!(sim)
    end
    @test sim.step == 3
    @test isfinite(AMReX.norm0(sim.fields.n[1], Int32(0), Int32(0)))
    @test isfinite(AMReX.norm0(sim.fields.By[1], Int32(0), Int32(0)))

    AMReX.each_fab(sim.fields.By[1]) do mfi, vbx, by_a
        b0y_a = AMReX.array4(sim.fields.B0y[1], mfi)
        ez_a = AMReX.array4(sim.fields.Ez[1], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        if 0 in rx
            for k in rz, j in ry, ay in 1:2
                sp = node_index_2d(1, ay, 2)
                @test isapprox(by_a[0, j, k, sp] + b0y_a[0, j, k, sp], -1.0; atol = 1.0e-12)
                @test isapprox(ez_a[0, j, k, sp], 3.5; atol = 1.0e-12)
            end
        end
    end
end

@testset "2D Tikhonov Hall Regularization in Ohm's Law" begin
    # Verify 2D Ohm's law uses w_hall = n / (n^2 + n_floor)
    nf = 0.05
    sim_t = Simulation(
        ;
        dim = 2,
        N_cells = (4, 4),
        x_bounds = ((-4.0, 4.0), (-4.0, 4.0)),
        Nv = (2, 2, 2),
        v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        max_grid_size = 4,
        periodic = (true, true),
        P = 2,
        Pv = 2,
    )
    grid, basis, fields = sim_t.grid, sim_t.basis_f64, sim_t.fields
    AMReX.set_val!(fields.Bx[1], 2.0)
    AMReX.set_val!(fields.By[1], 1.0)
    AMReX.set_val!(fields.Bz[1], 0.0)
    AMReX.set_val!(fields.ux[1], 0.0)
    AMReX.set_val!(fields.uy[1], 0.0)
    AMReX.set_val!(fields.uz[1], 0.0)

    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    AMReX.each_fab(fields.n[1]) do mfi, vbx, n_a
        by_a = AMReX.array4(fields.By[1], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, sp in 1:4
            x, _, _ = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 2, basis.ξ, plo, dx, Val(2))
            by_a[i, j, k, sp] = x
            n_a[i, j, k, sp] = if i == 1 && j == 1
                0.0
            elseif i == 1 && j == 2
                sqrt(nf)
            else
                1.0
            end
        end
    end
    compute_ohm_electric_field!(fields, basis, grid, 0; Te = 0.0, eta = 0.0, n_floor = nf)
    checked = [false, false, false]
    AMReX.each_fab(fields.Ey[1]) do mfi, vbx, ey_a
        n_a = AMReX.array4(fields.n[1], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, sp in 1:4
            (i == 1 || i == 2) || continue
            nv = n_a[i, j, k, sp]
            w_expected = nv > 0.0 ? nv / (nv * nv + nf) : 0.0
            @test isapprox(ey_a[i, j, k, sp], 2.0 * w_expected; rtol = 1.0e-10, atol = 1.0e-12)
            nv == 0.0 && (checked[1] = true)
            isapprox(nv, sqrt(nf)) && (checked[2] = true)
            nv == 1.0 && (checked[3] = true)
        end
    end
    @test all(checked)
end
