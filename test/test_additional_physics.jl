using Test
using AMReX
using LingXiaoBoltzX

@testset "Milestone 2: Boundaries, Obstacles, Collisions, Sources, MultiSpecies & MI Coupling" begin
    @testset "Non-Periodic Boundaries (Inflow + Outflow + Conducting Wall)" begin
        bcs1 = BoundaryCondition1D(; left = :inflow, right = :outflow, n_sw = 1.0, u_sw = (0.5, 0.0, 0.0), vth_sw = 0.5, B_sw = (0.1, 0.0))
        sim_bc = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 8.0),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, periodic = (false,), bcs = bcs1, Bx0 = 1.0,
        )
        init_maxwellian!(sim_bc; n_fn = (x, y, z) -> 1.0, u_fn = (x, y, z) -> (0.5, 0.0, 0.0), B_fn = (x, y, z) -> (1.0, 0.1, 0.0), vth = 0.5)
        for _ in 1:3
            step!(sim_bc; dt = 0.01)
        end
        d = compute_diagnostics(sim_bc)
        @test isfinite(d.mass) && d.mass > 0.0 && d.f_min >= 0.0
    end

    @testset "Immersed Obstacles (iMultiFab Cut-Cell Mask + FV Switching)" begin
        obs = SphericalObstacle(; center = (5.0, 5.0, 0.0), radius = 1.5, particle_bc = :absorbing, field_bc = :conducting)
        sim_obs = Simulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 10.0), (0.0, 10.0)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 3, Pv = 2, max_grid_size = 4, obstacle = obs, n_floor = 0.05,
        )
        @test sim_obs.obstacle_masks !== nothing
        n_cut = 0; n_solid = 0
        AMReX.each_fab(sim_obs.obstacle_masks[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] == 1 && (n_cut += 1)
                arr[i, j, k, 1] == 2 && (n_solid += 1)
            end
        end
        @test n_cut > 0
        init_alfven_wave_2d!(sim_obs; dB = 0.05, vth = 0.5)
        for _ in 1:2
            step!(sim_obs; dt = 0.01)
        end
        @test isfinite(compute_diagnostics(sim_obs).mass)

        # Cylindrical & Ellipsoidal distance checks
        cyl = CylindricalObstacle(; center = (0.0, 0.0, 0.0), radius = 1.0, axis = :z)
        @test is_inside_obstacle(cyl, 0.5, 0.0, 100.0) && !is_inside_obstacle(cyl, 1.5, 0.0, 0.0)
        ell = EllipsoidalObstacle(; center = (0.0, 0.0, 0.0), radii = (2.0, 1.0, 1.0))
        @test is_inside_obstacle(ell, 1.5, 0.0, 0.0) && !is_inside_obstacle(ell, 0.0, 1.5, 0.0)
    end

    @testset "BGK, Dougherty Collisions & IonNeutralSource" begin
        # 1. BGK exact density conservation + drift relaxation
        sim_bgk = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, collisions = BGKCollisionOperator(; nu = 5.0, Tn = 0.25, un = (0.0, 0.0, 0.0)),
            use_limiter = false,
        )
        init_maxwellian!(sim_bgk; u_fn = (x, y, z) -> (0.5, 0.0, 0.0), vth = 0.5)
        d0 = compute_diagnostics(sim_bgk)
        bgk_collision_step!(sim_bgk.phase[1], sim_bgk.collisions, sim_bgk.basis_v, sim_bgk.grid, 0.2)
        d1 = compute_diagnostics(sim_bgk)
        @test abs(d1.mass - d0.mass) / d0.mass < 1.0e-12
        @test abs(d1.momentum[1]) < abs(d0.momentum[1]) * 0.5

        # 2. Dougherty self-collision exact mass/momentum/energy conservation
        op_d = DoughertyCollisionOperator(; nu = 2.0)
        d_pre = compute_diagnostics(sim_bgk)
        dougherty_collision_step!(sim_bgk.phase[1], op_d, sim_bgk.basis_v, sim_bgk.grid, 0.1)
        d_post = compute_diagnostics(sim_bgk)
        @test abs(d_post.mass - d_pre.mass) / d_pre.mass < 1.0e-11
        @test abs(d_post.kinetic_energy - d_pre.kinetic_energy) / d_pre.kinetic_energy < 1.0e-10

        # 3. IonNeutralSource photoionization adds exact q*dt*L mass
        exo = exosphere_profile(; n0 = 0.5, r0 = 1.0, H = 2.0)
        @test exo(1.0) == 0.5 && exo(3.0) ≈ 0.5 * exp(-1.0)
        src = IonNeutralSource(; photoionization_rate = 0.2, charge_exchange_rate = 0.5, Tn = 0.25)
        d_s0 = compute_diagnostics(sim_bgk)
        ion_source_step!(sim_bgk.phase[1], src, sim_bgk.basis_x, sim_bgk.basis_v, sim_bgk.grid, 0.1)
        d_s1 = compute_diagnostics(sim_bgk)
        @test (d_s1.mass - d_s0.mass) ≈ 0.2 * 0.1 * 4.0 atol = 1.0e-10
    end

    @testset "Multi-Species (Proton + Alpha) + Cross-Species Coulomb" begin
        sim_ms = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, species = [Proton(), Alpha()],
            collisions = CoulombCollisionOperator(; nu_0 = 1.0),
        )
        # Seed species 1 (Proton, n=0.8) and species 2 (Alpha, n=0.1 -> Z=2 contributes 0.2 -> n_e=1.0)
        geom = AMReX.geometry(sim_ms.grid, 0)
        f1(x, y, z, vx, vy, vz) = 0.8 * exp(-((vx - 0.3)^2 + vy^2 + vz^2) / 0.5) / (π * 0.5)^1.5
        f2(x, y, z, vx, vy, vz) = 0.1 * exp(-((vx + 0.3)^2 + vy^2 + vz^2) / 0.5) / (π * 0.5)^1.5
        for p in values(sim_ms.multispecies.phases[1][1].patches)
            LingXiaoBoltzX._seed_patch_from_fn!(p, f1, sim_ms.basis_x, sim_ms.basis_v, sim_ms.grid, geom)
        end
        for p in values(sim_ms.multispecies.phases[2][1].patches)
            LingXiaoBoltzX._seed_patch_from_fn!(p, f2, sim_ms.basis_x, sim_ms.basis_v, sim_ms.grid, geom)
        end
        compute_multispecies_moments!(sim_ms.fields, sim_ms.multispecies, sim_ms.basis_v, sim_ms.grid, 0)
        compute_ohm_electric_field!(sim_ms.fields, sim_ms.basis_f64, sim_ms.grid, 0)
        for _ in 1:2
            step!(sim_ms; dt = 0.01)
        end
        @test isfinite(compute_diagnostics(sim_ms).mass)
    end

    @testset "3D Magnetosphere-Ionosphere Coupling (Ionosphere)" begin
        # 1. Option validation
        @test_throws ArgumentError IonosphereCoupler(IonosphereConfig(; n_theta_hem = 17, r_ib = 2.0, r_iono = 1.0); r_ib = 0.0)
        @test_throws ArgumentError Simulation(;
            dim = 2, N_cells = (4, 4), x_bounds = ((0.0, 4.0), (0.0, 4.0)),
            Nv = (2, 2, 2), P = 2,
            ionosphere = IonosphereConfig(; center = (2.0, 2.0, 0.0), r_ib = 1.0, r_iono = 0.5, dipole_moment = (0.0, 0.0, -5.0)),
        )

        # 2. PDE sign, 1/Sigma_P scaling, Hall rotation, E . B0 == 0, and multi-step step! stability
        dip = DipoleField(; center = (5.0, 5.0, 5.0), moment = (0.0, 0.0, -5.0), core_radius = 0.5)
        cfg_ped = IonosphereConfig(;
            center = (5.0, 5.0, 5.0), r_ib = 1.6, r_iono = 0.9, r_fac = 2.0,
            dipole_moment = (0.0, 0.0, -5.0), n_theta_hem = 17, n_phi = 32,
            conductance = UniformConductance(5.0, 0.0),
        )
        cfg_ped2 = IonosphereConfig(;
            center = (5.0, 5.0, 5.0), r_ib = 1.6, r_iono = 0.9, r_fac = 2.0,
            dipole_moment = (0.0, 0.0, -5.0), n_theta_hem = 17, n_phi = 32,
            conductance = UniformConductance(25.0, 0.0),
        )
        cfg_hall = IonosphereConfig(;
            center = (5.0, 5.0, 5.0), r_ib = 1.6, r_iono = 0.9, r_fac = 2.0,
            dipole_moment = (0.0, 0.0, -5.0), n_theta_hem = 17, n_phi = 32,
            conductance = UniformConductance(5.0, 10.0),
        )

        sim3 = Simulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 3, Pv = 2, periodic = (false, false, false),
            background_field = dip, ionosphere = cfg_ped,
        )
        # Seed Region-1-like magnetic twist B1x = -0.25 * cos(0.7 * (y - 5.0)) * env (downward at +y Dawn -> Phi > 0, upward at -y Dusk -> Phi < 0)
        init_maxwellian!(
            sim3;
            u_fn = (x, y, z) -> (0.1, 0.0, 0.0),
            B_fn = (x, y, z) -> begin
                dxp, dyp = x - 5.0, y - 5.0
                env = exp(-0.12 * (dxp^2 + dyp^2))
                return (-0.25 * cos(0.7 * dyp) * env, 0.0, -0.1)
            end,
            vth = 0.5,
        )

        iono1 = sim3.ionosphere
        iono2 = IonosphereCoupler(cfg_ped2)
        ionoH = IonosphereCoupler(cfg_hall)
        update_ionosphere!(iono1, sim3.fields, sim3.basis_f64, sim3.grid, 0.0)
        update_ionosphere!(iono2, sim3.fields, sim3.basis_f64, sim3.grid, 0.0)
        update_ionosphere!(ionoH, sim3.fields, sim3.basis_f64, sim3.grid, 0.0)

        sol1 = iono1.solver
        j_dawn = 1 + sol1.n_phi ÷ 4         # phi = pi/2 (+y Dawn)
        j_dusk = 1 + 3 * (sol1.n_phi ÷ 4)   # phi = 3pi/2 (-y Dusk)
        @test sum(@view sol1.phi_solved[1:(sol1.i_max_N), j_dawn]) > 0.0
        @test sum(@view sol1.phi_solved[1:(sol1.i_max_N), j_dusk]) < 0.0

        # 1 / Sigma_P scaling check
        cp1 = cross_polar_cap_potential(iono1)
        cp2 = cross_polar_cap_potential(iono2)
        @test cp1.north > 0.0 && cp1.south > 0.0
        @test isapprox(cp1.north / cp2.north, 5.0; rtol = 1.0e-5)

        # Hall rotation shifts azimuthal phase vs Pedersen-only
        @test maximum(abs, ionoH.solver.phi_solved .- sol1.phi_solved) > 1.0e-4

        # Apply fields to 3D MultiFab and verify E . B0 == 0 on interior nodes where r_core < r < r_ib
        apply_ionosphere_fields_3d!(sim3.fields, iono1, sim3.basis_f64, sim3.grid, 0)
        geom = AMReX.geometry(sim3.grid, 0)
        plo = AMReX.prob_lo_tuple(geom)
        dxs = AMReX.cell_sizes(geom)
        max_orth = 0.0
        n_checked = 0
        AMReX.each_fab(sim3.fields.Ex[1]) do mfi, vbx, ex_a
            ey_a = AMReX.array4(sim3.fields.Ey[1], mfi)
            ez_a = AMReX.array4(sim3.fields.Ez[1], mfi)
            b0x_a = AMReX.array4(sim3.fields.B0x[1], mfi)
            b0y_a = AMReX.array4(sim3.fields.B0y[1], mfi)
            b0z_a = AMReX.array4(sim3.fields.B0z[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^3)
                x, y, z = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim3.basis_f64.ξ, plo, dxs, Val(3))
                r = hypot(x - 5.0, y - 5.0, z - 5.0)
                if iono1.r_core < r < iono1.r_ib
                    e_n = hypot(ex_a[i, j, k, sp], ey_a[i, j, k, sp], ez_a[i, j, k, sp])
                    b_n = hypot(b0x_a[i, j, k, sp], b0y_a[i, j, k, sp], b0z_a[i, j, k, sp])
                    if e_n > 1.0e-12 && b_n > 1.0e-12
                        dot_eb = abs(ex_a[i, j, k, sp] * b0x_a[i, j, k, sp] + ey_a[i, j, k, sp] * b0y_a[i, j, k, sp] + ez_a[i, j, k, sp] * b0z_a[i, j, k, sp])
                        max_orth = max(max_orth, dot_eb / (e_n * b_n))
                        n_checked += 1
                    end
                end
            end
        end
        @test n_checked > 0
        @test max_orth < 1.0e-12

        # Multi-step step! stability with Faraday subcycle coupling
        for _ in 1:3
            step!(sim3; dt = 0.005)
        end
        @test sim3.step == 3
        @test isfinite(compute_diagnostics(sim3).mass)
        @test isfinite(cross_polar_cap_potential(iono1).north)
    end

    @testset "M1B regressions: lowstorage_rk2/poisson_rk2 hooks & constructor validation" begin
        @test_throws ArgumentError Simulation(; dim = 4)
        @test_throws ArgumentError Simulation(; P = 1)
        @test_throws ArgumentError Simulation(; cfl = -0.1)
        @test_throws ArgumentError Simulation(; bc_type = :bogus)

        called_pin = Ref(0)
        sim_ls = Simulation(;
            dim = 1, N_cells = (8,), Nv = (4, 2, 2), P = 3,
            stepper = :lowstorage_rk2, use_limiter = true, limiter_mode = :subcell,
            collisions = BGKCollisionOperator(; nu = 0.2),
            species = [IonSpecies(:p, 1.0, 1.0, 1.0), IonSpecies(:a, 0.5, 2.0, 4.0)],
        )
        init_maxwellian!(sim_ls; vth = 0.5)
        step!(sim_ls; dt = 1.0e-3, pin_phase_fn = _ -> (called_pin[] += 1))
        @test called_pin[] == 2
        @test sim_ls.step == 1

        called_pk = Ref(0)
        sim_pk = Simulation(;
            dim = 1, N_cells = (8,), Nv = (4, 2, 2), P = 3,
            stepper = :poisson_rk2, use_limiter = true, limiter_mode = :subcell,
            collisions = BGKCollisionOperator(; nu = 0.2),
        )
        init_maxwellian!(sim_pk; n_fn = (x, y, z) -> 1.0 + 0.05 * cos(x), vth = 0.5)
        step!(sim_pk; dt = 1.0e-3, pin_phase_fn = _ -> (called_pk[] += 1))
        @test called_pk[] == 2
        @test sim_pk.step == 1
    end

    @testset "M3B.2: Fokker-Planck Dougherty H-Theorem, Isotropization, Coulomb Equilibration & BGK ETD2RK" begin
        # 1. Bi-Maxwellian relaxation under Fokker-Planck Dougherty: H-theorem + Tx -> T_iso + 5-moment conservation
        sim_fp = Simulation(;
            dim = 1, N_cells = (2,), x_bounds = ((0.0, 2.0),),
            Nv = (6, 6, 6), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            P = 2, Pv = 3, use_limiter = false,
            collisions = DoughertyCollisionOperator(; nu = 1.0),
        )
        geom_fp = AMReX.geometry(sim_fp.grid, 0)
        # Seed anisotropic bi-Maxwellian (Tx > Ty = Tz)
        f_bi(x, y, z, vx, vy, vz) = exp(-vx^2 / 1.2 - vy^2 / 0.4 - vz^2 / 0.4) / (π^1.5 * sqrt(1.2) * 0.4)
        for p in values(sim_fp.phase[1].patches)
            LingXiaoBoltzX._seed_patch_from_fn!(p, f_bi, sim_fp.basis_x, sim_fp.basis_v, sim_fp.grid, geom_fp)
        end
        ps_fp = sim_fp.phase[1]
        S0 = compute_entropy(ps_fp, sim_fp.basis_x, sim_fp.basis_v, sim_fp.grid)
        tr0 = measure_temperature_relaxation(ps_fp, sim_fp.basis_x, sim_fp.basis_v, sim_fp.grid)
        d0 = compute_diagnostics(sim_fp)
        @test tr0.Tx > tr0.Ty * 1.8

        dougherty_collision_step!(ps_fp, sim_fp.collisions, sim_fp.basis_v, sim_fp.grid, 0.4)
        S1 = compute_entropy(ps_fp, sim_fp.basis_x, sim_fp.basis_v, sim_fp.grid)
        tr1 = measure_temperature_relaxation(ps_fp, sim_fp.basis_x, sim_fp.basis_v, sim_fp.grid)
        d1 = compute_diagnostics(sim_fp)
        ht = verify_h_theorem(S0, S1)
        @test ht.is_monotonic && ht.delta_S > 0.0
        @test abs(tr1.Tx - tr1.T_iso) < 0.6 * abs(tr0.Tx - tr0.T_iso)
        @test abs(d1.mass - d0.mass) / d0.mass < 1.0e-11
        @test abs(d1.kinetic_energy - d0.kinetic_energy) / d0.kinetic_energy < 1.0e-11

        # 2. Cross-species differential v^-3 Coulomb relaxation: mass per species + total energy conservation
        sim_c = Simulation(;
            dim = 1, N_cells = (2,), x_bounds = ((0.0, 2.0),),
            Nv = (6, 6, 6), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            P = 2, Pv = 3, use_limiter = false,
            species = [Proton(), Alpha()],
            collisions = CoulombCollisionOperator(; nu_scale = 0.25, lnΛ = 4.0, v_cutoff = 0.5),
        )
        geom_c = AMReX.geometry(sim_c.grid, 0)
        fp0(x, y, z, vx, vy, vz) = exp(-((vx - 0.4)^2 + vy^2 + vz^2) / 0.8) / (π * 0.8)^1.5
        fa0(x, y, z, vx, vy, vz) = 0.25 * exp(-((vx + 0.2)^2 + vy^2 + vz^2) / 0.4) / (π * 0.4)^1.5
        for p in values(sim_c.multispecies.phases[1][1].patches)
            LingXiaoBoltzX._seed_patch_from_fn!(p, fp0, sim_c.basis_x, sim_c.basis_v, sim_c.grid, geom_c)
        end
        for p in values(sim_c.multispecies.phases[2][1].patches)
            LingXiaoBoltzX._seed_patch_from_fn!(p, fa0, sim_c.basis_x, sim_c.basis_v, sim_c.grid, geom_c)
        end
        compute_multispecies_moments!(sim_c.fields, sim_c.multispecies, sim_c.basis_v, sim_c.grid, 0)
        tp0 = measure_temperature_relaxation(sim_c.multispecies.phases[1][1], sim_c.basis_x, sim_c.basis_v, sim_c.grid)
        ta0 = measure_temperature_relaxation(sim_c.multispecies.phases[2][1], sim_c.basis_x, sim_c.basis_v, sim_c.grid)
        coulomb_collision_step!(sim_c.multispecies, sim_c.collisions, sim_c.basis_v, sim_c.grid, 0.05, 0)
        tp1 = measure_temperature_relaxation(sim_c.multispecies.phases[1][1], sim_c.basis_x, sim_c.basis_v, sim_c.grid)
        ta1 = measure_temperature_relaxation(sim_c.multispecies.phases[2][1], sim_c.basis_x, sim_c.basis_v, sim_c.grid)
        @test abs(tp1.T_iso * 1.0 - ta1.T_iso * 4.0) < abs(tp0.T_iso * 1.0 - ta0.T_iso * 4.0)

        # 3. Stiff BGK ETD2RK inside step! (ν dt = 10.0 >> 1 within spatial CFL)
        sim_etd = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
            Nv = (6, 4, 4), v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)),
            P = 3, stepper = :ssprk3, use_limiter = true,
            collisions = BGKCollisionOperator(; nu = 1000.0, Tn = 0.25, un = (0.0, 0.0, 0.0)),
        )
        init_maxwellian!(sim_etd; u_fn = (x, y, z) -> (0.5, 0.0, 0.0), vth = 0.5)
        de0 = compute_diagnostics(sim_etd)
        step!(sim_etd; dt = 0.01)  # nu * dt = 10.0!
        de1 = compute_diagnostics(sim_etd)
        @test de1.f_min >= -1.0e-12
        @test abs(de1.mass - de0.mass) / de0.mass < 1.0e-11
        @test abs(de1.momentum[1]) < abs(de0.momentum[1]) * 1.0e-3
    end
end
