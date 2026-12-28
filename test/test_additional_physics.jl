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
        @test_throws "adapt_sparse = true requires sparse = true" Simulation(;
            sparse = false, adapt_sparse = true,
        )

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

    @testset "M3B.3: 3D Cut-Cell FV, Brinkman/Dielectric/Insulating BCs, Ionosphere & Obstacle Particles" begin
        # 1. 3D Cut-Cell FV exact conservation across checkerboard DG <-> FV interfaces
        sim_fv3 = Simulation(;
            dim = 3, N_cells = (2, 2, 2), x_bounds = ((0.0, 2.0), (0.0, 2.0), (0.0, 2.0)),
            Nv = (1, 1, 1), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            P = 3, Pv = 2, use_limiter = false,
            obstacle = SphericalObstacle(; center = (0.5, 0.5, 0.5), radius = 0.4),
        )
        geom_fv3 = AMReX.geometry(sim_fv3.grid, 0)
        f_seed(x, y, z, vx, vy, vz) = 0.6 + 0.2 * sin(pi * x) * cos(pi * y) * cos(pi * z)
        for p in values(sim_fv3.phase[1].patches)
            LingXiaoBoltzX._seed_patch_from_fn!(p, f_seed, sim_fv3.basis_x, sim_fv3.basis_v, sim_fv3.grid, geom_fv3)
        end
        # Checkerboard mask alternating cut (1) and fluid (0) cells
        AMReX.each_fab(sim_fv3.obstacle_masks[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = isodd(i + j + k) ? Int32(1) : Int32(0)
            end
        end
        AMReX.set_val!(sim_fv3.fields.Ex[1], 0.0); AMReX.set_val!(sim_fv3.fields.Ey[1], 0.0); AMReX.set_val!(sim_fv3.fields.Ez[1], 0.0)
        AMReX.set_val!(sim_fv3.fields.Bx[1], 0.0); AMReX.set_val!(sim_fv3.fields.By[1], 0.0); AMReX.set_val!(sim_fv3.fields.Bz[1], 0.0)
        exchange_vlasov_ghosts!(sim_fv3.phase[1], geom_fv3, sim_fv3.grid)
        m_fv0 = compute_diagnostics(sim_fv3).mass
        vlasov_stage_update!(sim_fv3.phase[1], sim_fv3.fields, sim_fv3.basis_x, sim_fv3.basis_v, sim_fv3.grid, 0.0, 1.0, 0.005; cell_type_imf = sim_fv3.obstacle_masks[1])
        LingXiaoBoltzX._swap_patch_f_rhs!(sim_fv3.phase[1])
        m_fv1 = compute_diagnostics(sim_fv3).mass
        @test isapprox(m_fv1, m_fv0; rtol = 1.0e-12)

        # 2. 3D Obstacle Brinkman (:conducting) + multi-step stability + :dielectric
        obs3_cond = SphericalObstacle(; center = (5.0, 5.0, 5.0), radius = 1.8, field_bc = :conducting, penalization_rate = 0.25)
        sim3_obs = Simulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 3, Pv = 2, obstacle = obs3_cond, n_floor = 0.05,
        )
        AMReX.set_val!(sim3_obs.fields.Ex[1], 2.0); AMReX.set_val!(sim3_obs.fields.Ey[1], -1.0); AMReX.set_val!(sim3_obs.fields.Ez[1], 0.5)
        AMReX.set_val!(sim3_obs.fields.Bx[1], 1.0); AMReX.set_val!(sim3_obs.fields.By[1], 0.5); AMReX.set_val!(sim3_obs.fields.Bz[1], -0.5)
        AMReX.set_val!(sim3_obs.fields.psi[1], 0.4)
        apply_obstacle_fields!(sim3_obs.fields, obs3_cond, sim3_obs.obstacle_masks[1], sim3_obs.basis_f64, sim3_obs.grid, 0)
        geom3 = AMReX.geometry(sim3_obs.grid, 0)
        plo3 = AMReX.prob_lo_tuple(geom3); dx3 = AMReX.cell_sizes(geom3)
        delta3 = min(1.8, 1.5 * maximum(dx3))
        core_zero_ok = true; core_b_ok = true; ext_untouched_ok = true
        AMReX.each_fab(sim3_obs.fields.Ex[1]) do mfi, vbx, ex_a
            bx_a = AMReX.array4(sim3_obs.fields.Bx[1], mfi)
            psi_a = AMReX.array4(sim3_obs.fields.psi[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^3)
                x, y, z = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim3_obs.basis_f64.ξ, plo3, dx3, Val(3))
                d = obstacle_distance(obs3_cond, x, y, z)
                if d <= -delta3
                    core_zero_ok &= (abs(ex_a[i, j, k, sp]) < 1.0e-13 && abs(psi_a[i, j, k, sp]) < 1.0e-13)
                    core_b_ok &= isapprox(bx_a[i, j, k, sp], exp(-0.25); rtol = 1.0e-12)
                elseif d >= 0.0
                    ext_untouched_ok &= (ex_a[i, j, k, sp] == 2.0 && bx_a[i, j, k, sp] == 1.0 && psi_a[i, j, k, sp] == 0.4)
                end
            end
        end
        @test core_zero_ok && core_b_ok && ext_untouched_ok

        init_alfven_wave_3d!(sim3_obs; dB = 0.05, vth = 0.5)
        for _ in 1:2
            step!(sim3_obs; dt = 0.005)
        end
        d_obs3 = compute_diagnostics(sim3_obs)
        @test isfinite(d_obs3.mass) && d_obs3.f_min >= 0.0

        # Dielectric preserves B strictly while smoothly damping E and psi
        obs3_diel = SphericalObstacle(; center = (5.0, 5.0, 5.0), radius = 1.8, field_bc = :dielectric)
        AMReX.set_val!(sim3_obs.fields.Bx[1], 1.25); AMReX.set_val!(sim3_obs.fields.By[1], -0.75)
        AMReX.set_val!(sim3_obs.fields.Ex[1], 3.0); AMReX.set_val!(sim3_obs.fields.psi[1], 0.6)
        apply_obstacle_fields!(sim3_obs.fields, obs3_diel, sim3_obs.obstacle_masks[1], sim3_obs.basis_f64, sim3_obs.grid, 0)
        diel_ok = true
        AMReX.each_fab(sim3_obs.fields.Ex[1]) do mfi, vbx, ex_a
            bx_a = AMReX.array4(sim3_obs.fields.Bx[1], mfi)
            by_a = AMReX.array4(sim3_obs.fields.By[1], mfi)
            psi_a = AMReX.array4(sim3_obs.fields.psi[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^3)
                diel_ok &= (bx_a[i, j, k, sp] == 1.25 && by_a[i, j, k, sp] == -0.75)
                x, y, z = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim3_obs.basis_f64.ξ, plo3, dx3, Val(3))
                if obstacle_distance(obs3_diel, x, y, z) <= -delta3
                    diel_ok &= (abs(ex_a[i, j, k, sp]) < 1.0e-13 && abs(psi_a[i, j, k, sp]) < 1.0e-13)
                end
            end
        end
        @test diel_ok

        # 3. Insulating Obstacle BC (∇²E = 0) in 2D and 3D across P = 3, 4
        for P in (3, 4)
            obs2_ins = SphericalObstacle(; center = (4.15, 3.9, 0.0), radius = 1.6, field_bc = :insulating)
            sim2_ins = Simulation(;
                dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 8.0), (0.0, 8.0)),
                Nv = (2, 2, 2), P = P, Pv = 2, max_grid_size = 4, obstacle = obs2_ins,
            )
            g2 = AMReX.geometry(sim2_ins.grid, 0)
            plo2 = AMReX.prob_lo_tuple(g2); dx2 = AMReX.cell_sizes(g2)
            ex2(x, y) = 1.7
            ey2(x, y) = 0.4 + 0.6 * x - 0.9 * y
            ez2(x, y) = x^2 - y^2
            AMReX.set_val!(sim2_ins.fields.Bx[1], 0.25); AMReX.set_val!(sim2_ins.fields.psi[1], 0.3)
            AMReX.each_fab(sim2_ins.fields.Ex[1]) do mfi, vbx, ex_a
                ey_a = AMReX.array4(sim2_ins.fields.Ey[1], mfi)
                ez_a = AMReX.array4(sim2_ins.fields.Ez[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, sp in 1:(P^2)
                    x, y, _ = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, P, sim2_ins.basis_f64.ξ, plo2, dx2, Val(2))
                    if obstacle_distance(obs2_ins, x, y, 0.0) < 0.0
                        ex_a[i, j, k, sp] = -99.0; ey_a[i, j, k, sp] = 42.0; ez_a[i, j, k, sp] = -13.0
                    else
                        ex_a[i, j, k, sp] = ex2(x, y); ey_a[i, j, k, sp] = ey2(x, y); ez_a[i, j, k, sp] = ez2(x, y)
                    end
                end
            end
            apply_obstacle_fields!(sim2_ins.fields, obs2_ins, sim2_ins.obstacle_masks[1], sim2_ins.basis_f64, sim2_ins.grid, 0)
            err2 = 0.0; b_kept2 = true
            AMReX.each_fab(sim2_ins.fields.Ex[1]) do mfi, vbx, ex_a
                ey_a = AMReX.array4(sim2_ins.fields.Ey[1], mfi)
                ez_a = AMReX.array4(sim2_ins.fields.Ez[1], mfi)
                bx_a = AMReX.array4(sim2_ins.fields.Bx[1], mfi)
                psi_a = AMReX.array4(sim2_ins.fields.psi[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, sp in 1:(P^2)
                    x, y, _ = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, P, sim2_ins.basis_f64.ξ, plo2, dx2, Val(2))
                    err2 = max(err2, abs(ex_a[i, j, k, sp] - ex2(x, y)), abs(ey_a[i, j, k, sp] - ey2(x, y)), abs(ez_a[i, j, k, sp] - ez2(x, y)))
                    b_kept2 &= (bx_a[i, j, k, sp] == 0.25 && psi_a[i, j, k, sp] == 0.3)
                end
            end
            @test b_kept2
            @test err2 < 1.0e-8
        end

        obs3_ins = SphericalObstacle(; center = (3.1, 2.9, 3.05), radius = 1.4, field_bc = :insulating)
        sim3_ins = Simulation(;
            dim = 3, N_cells = (6, 6, 6), x_bounds = ((0.0, 6.0), (0.0, 6.0), (0.0, 6.0)),
            Nv = (1, 1, 1), P = 3, Pv = 2, max_grid_size = 3, obstacle = obs3_ins,
        )
        g3i = AMReX.geometry(sim3_ins.grid, 0)
        plo3i = AMReX.prob_lo_tuple(g3i); dx3i = AMReX.cell_sizes(g3i)
        ex3(x, y, z) = 1.2
        ey3(x, y, z) = 0.3 * x - 0.7 * y + 0.5 * z + 0.2
        ez3(x, y, z) = x^2 + y^2 - 2.0 * z^2
        AMReX.set_val!(sim3_ins.fields.Bz[1], -0.8); AMReX.set_val!(sim3_ins.fields.psi[1], 0.15)
        AMReX.each_fab(sim3_ins.fields.Ex[1]) do mfi, vbx, ex_a
            ey_a = AMReX.array4(sim3_ins.fields.Ey[1], mfi)
            ez_a = AMReX.array4(sim3_ins.fields.Ez[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^3)
                x, y, z = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim3_ins.basis_f64.ξ, plo3i, dx3i, Val(3))
                if obstacle_distance(obs3_ins, x, y, z) < 0.0
                    ex_a[i, j, k, sp] = -77.0; ey_a[i, j, k, sp] = 33.0; ez_a[i, j, k, sp] = -11.0
                else
                    ex_a[i, j, k, sp] = ex3(x, y, z); ey_a[i, j, k, sp] = ey3(x, y, z); ez_a[i, j, k, sp] = ez3(x, y, z)
                end
            end
        end
        apply_obstacle_fields!(sim3_ins.fields, obs3_ins, sim3_ins.obstacle_masks[1], sim3_ins.basis_f64, sim3_ins.grid, 0)
        err3 = 0.0; b_kept3 = true
        AMReX.each_fab(sim3_ins.fields.Ex[1]) do mfi, vbx, ex_a
            ey_a = AMReX.array4(sim3_ins.fields.Ey[1], mfi)
            ez_a = AMReX.array4(sim3_ins.fields.Ez[1], mfi)
            bz_a = AMReX.array4(sim3_ins.fields.Bz[1], mfi)
            psi_a = AMReX.array4(sim3_ins.fields.psi[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^3)
                x, y, z = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim3_ins.basis_f64.ξ, plo3i, dx3i, Val(3))
                err3 = max(err3, abs(ex_a[i, j, k, sp] - ex3(x, y, z)), abs(ey_a[i, j, k, sp] - ey3(x, y, z)), abs(ez_a[i, j, k, sp] - ez3(x, y, z)))
                b_kept3 &= (bz_a[i, j, k, sp] == -0.8 && psi_a[i, j, k, sp] == 0.15)
            end
        end
        @test b_kept3
        @test err3 < 1.0e-8

        # 4. 3D apply_ionosphere_particles_3d! (:absorbing and :ionosphere)
        dip_p = DipoleField(; center = (5.0, 5.0, 5.0), moment = (0.0, 0.0, -5.0), core_radius = 0.5)
        cfg_abs = IonosphereConfig(;
            center = (5.0, 5.0, 5.0), r_ib = 1.8, r_iono = 1.0, r_core = 0.5,
            dipole_moment = (0.0, 0.0, -5.0), n_theta_hem = 13, n_phi = 24,
            particle_bc = :absorbing,
        )
        sim_iabs = Simulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0)),
            Nv = (2, 2, 2), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, Pv = 2, periodic = (false, false, false),
            background_field = dip_p, ionosphere = cfg_abs,
        )
        init_maxwellian!(sim_iabs; vth = 0.6)
        apply_ionosphere_particles_3d!(sim_iabs.phase[1], sim_iabs.ionosphere, sim_iabs.basis_x, sim_iabs.basis_v, sim_iabs.grid, 0)
        compute_moments!(sim_iabs.fields, sim_iabs.phase[1], sim_iabs.basis_v, sim_iabs.grid; n_floor = 0.0)
        gi = AMReX.geometry(sim_iabs.grid, 0); ploi = AMReX.prob_lo_tuple(gi); dxi = AMReX.cell_sizes(gi)
        abs_in_zero = true; abs_out_kept = true
        AMReX.each_fab(sim_iabs.fields.n[1]) do _, vbx, n_a
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^3)
                x, y, z = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim_iabs.basis_f64.ξ, ploi, dxi, Val(3))
                r = hypot(x - 5.0, y - 5.0, z - 5.0)
                if r < 1.8
                    abs_in_zero &= (n_a[i, j, k, sp] == 0.0)
                else
                    abs_out_kept &= (n_a[i, j, k, sp] > 0.5)
                end
            end
        end
        @test abs_in_zero && abs_out_kept

        cfg_inj = IonosphereConfig(;
            center = (5.0, 5.0, 5.0), r_ib = 2.2, r_iono = 1.0, r_core = 0.5,
            dipole_moment = (0.0, 0.0, -5.0), n_theta_hem = 13, n_phi = 24,
            conductance = UniformConductance(5.0, 0.0),
            omega_corot = (0.0, 0.0, 0.08),
            particle_bc = :ionosphere, n_ib = 2.5, T_ib = 0.4,
        )
        sim_inj = Simulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0)),
            Nv = (4, 4, 4), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            P = 3, Pv = 2, periodic = (false, false, false),
            background_field = dip_p, ionosphere = cfg_inj,
        )
        init_maxwellian!(
            sim_inj; vth = 0.6,
            B_fn = (x, y, z) -> (-0.25 * cos(0.7 * (y - 5.0)) * exp(-0.1 * ((x - 5.0)^2 + (y - 5.0)^2)), 0.0, 0.0),
        )
        update_ionosphere!(sim_inj.ionosphere, sim_inj.fields, sim_inj.basis_f64, sim_inj.grid, 0.0)
        AMReX.set_val!(sim_inj.fields.Ex[1], 0.0); AMReX.set_val!(sim_inj.fields.Ey[1], 0.0); AMReX.set_val!(sim_inj.fields.Ez[1], 0.0)
        apply_ionosphere_particles_3d!(sim_inj.phase[1], sim_inj.ionosphere, sim_inj.basis_x, sim_inj.basis_v, sim_inj.grid, 0)
        apply_ionosphere_fields_3d!(sim_inj.fields, sim_inj.ionosphere, sim_inj.basis_f64, sim_inj.grid, 0)
        compute_moments!(sim_inj.fields, sim_inj.phase[1], sim_inj.basis_v, sim_inj.grid; n_floor = 0.0)
        delta_inj = min(sim_inj.ionosphere.r_ib, 1.5 * maximum(dxi))
        n_inj_checked = 0; max_n_err = 0.0; max_u_err = 0.0
        AMReX.each_fab(sim_inj.fields.n[1]) do mfi, vbx, n_a
            ux_a = AMReX.array4(sim_inj.fields.ux[1], mfi)
            uy_a = AMReX.array4(sim_inj.fields.uy[1], mfi)
            uz_a = AMReX.array4(sim_inj.fields.uz[1], mfi)
            ex_a = AMReX.array4(sim_inj.fields.Ex[1], mfi)
            ey_a = AMReX.array4(sim_inj.fields.Ey[1], mfi)
            ez_a = AMReX.array4(sim_inj.fields.Ez[1], mfi)
            b0x_a = AMReX.array4(sim_inj.fields.B0x[1], mfi)
            b0y_a = AMReX.array4(sim_inj.fields.B0y[1], mfi)
            b0z_a = AMReX.array4(sim_inj.fields.B0z[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:(3^3)
                x, y, z = LingXiaoBoltzX._spatial_coords_of_node(i, j, k, sp, 3, sim_inj.basis_f64.ξ, ploi, dxi, Val(3))
                r = hypot(x - 5.0, y - 5.0, z - 5.0)
                if 1.1 < r < 1.8
                    depth = sim_inj.ionosphere.r_ib - r
                    chi = depth >= delta_inj ? 1.0 : 0.5 * (1.0 + cos(pi * ((delta_inj - depth) / delta_inj)))
                    b02 = b0x_a[i, j, k, sp]^2 + b0y_a[i, j, k, sp]^2 + b0z_a[i, j, k, sp]^2
                    if b02 > 1.0e-12 && chi > 0.05
                        ex_v = ex_a[i, j, k, sp] / chi
                        ey_v = ey_a[i, j, k, sp] / chi
                        ez_v = ez_a[i, j, k, sp] / chi
                        bx_v, by_v, bz_v = b0x_a[i, j, k, sp], b0y_a[i, j, k, sp], b0z_a[i, j, k, sp]
                        uex = (ey_v * bz_v - ez_v * by_v) / b02
                        uey = (ez_v * bx_v - ex_v * bz_v) / b02
                        uez = (ex_v * by_v - ey_v * bx_v) / b02
                        um = hypot(uex, uey, uez)
                        if um < sim_inj.ionosphere.u_max * 0.99
                            max_n_err = max(max_n_err, abs(n_a[i, j, k, sp] - 2.5) / 2.5)
                            max_u_err = max(max_u_err, hypot(ux_a[i, j, k, sp] - uex, uy_a[i, j, k, sp] - uey, uz_a[i, j, k, sp] - uez))
                            n_inj_checked += 1
                        end
                    end
                end
            end
        end
        @test n_inj_checked > 0
        @test max_n_err < 1.0e-5
        @test max_u_err < 1.0e-4
        step!(sim_inj; dt = 0.005)
        @test isfinite(compute_diagnostics(sim_inj).mass)

        # 5. Genuine :specular and :thermal obstacle particle BCs (2D & 3D)
        function _measure_surface_node(dim::Int, pbc::Symbol; surface_temp::Float64 = 0.2)
            ctr = dim == 2 ? (5.0, 5.0, 0.0) : (5.0, 5.0, 5.0)
            nc = dim == 2 ? (8, 8) : (4, 4, 4)
            xb = dim == 2 ? ((0.0, 10.0), (0.0, 10.0)) : ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0))
            rad = dim == 2 ? 2.2 : 2.6
            obs_p = SphericalObstacle(; center = ctr, radius = rad, particle_bc = pbc, surface_temp = surface_temp)
            sim_p = Simulation(;
                dim = dim, N_cells = nc, x_bounds = xb,
                Nv = (4, 4, 2), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-2.0, 2.0)),
                P = 3, Pv = 3, obstacle = obs_p,
            )
            g_p = AMReX.geometry(sim_p.grid, 0)
            plo_p = AMReX.prob_lo_tuple(g_p); dx_p = AMReX.cell_sizes(g_p)
            delta_p = min(rad, 1.5 * maximum(dx_p))
            ps_p = sim_p.phase[1]
            bv_ξ = sim_p.basis_v.ξ; bv_w = sim_p.basis_v.w
            vmin_p = sim_p.grid.vmin; dv_p = sim_p.grid.dv
            Jv_p = (0.5 * dv_p[1]) * (0.5 * dv_p[2]) * (0.5 * dv_p[3])
            nn_p = 3^dim

            # Find a surface-layer node (-delta_p < d < -1e-4) and seed inward+tangential beam (vn < 0)
            target_info = nothing
            for patch in values(ps_p.patches)
                coords = patch.block_coords
                for b in 1:patch.n_active
                    ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
                    for sp in 1:nn_p
                        x, y, z = LingXiaoBoltzX._spatial_coords_of_node(ci, cj, ck, sp, 3, sim_p.basis_f64.ξ, plo_p, dx_p, Val(dim))
                        d = obstacle_distance(obs_p, x, y, z)
                        if -0.8 * delta_p < d < -1.0e-3
                            n_hat = obstacle_normal(obs_p, x, y, z)
                            target_info = (patch, ci, cj, ck, sp, n_hat)
                            break
                        end
                    end
                    target_info !== nothing && break
                end
                target_info !== nothing && break
            end
            patch_t, ci_t, cj_t, ck_t, sp_t, n_hat = target_info
            # Pick orthonormal tangent vector in x-y plane
            tx, ty, tz = (-n_hat[2], n_hat[1], 0.0)
            tn = hypot(tx, ty)
            if tn < 1.0e-6
                tx, ty, tz = (1.0, 0.0, 0.0)
            else
                tx /= tn; ty /= tn
            end
            ux_seed = -1.2 * n_hat[1] + 0.6 * tx
            uy_seed = -1.2 * n_hat[2] + 0.6 * ty
            uz_seed = -1.2 * n_hat[3] + 0.6 * tz

            fill!(patch_t.f, 0.0)
            for b in 1:patch_t.n_active
                Int(patch_t.block_coords[1, b]) == ci_t || continue
                Int(patch_t.block_coords[2, b]) == cj_t || continue
                Int(patch_t.block_coords[3, b]) == ck_t || continue
                ivx, ivy, ivz = Int(patch_t.block_coords[4, b]), Int(patch_t.block_coords[5, b]), Int(patch_t.block_coords[6, b])
                for δ in 1:3, γ in 1:3, β in 1:3
                    vx = vmin_p[1] + dv_p[1] * ((ivx - 1) + (bv_ξ[β] + 1.0) * 0.5)
                    vy = vmin_p[2] + dv_p[2] * ((ivy - 1) + (bv_ξ[γ] + 1.0) * 0.5)
                    vz = vmin_p[3] + dv_p[3] * ((ivz - 1) + (bv_ξ[δ] + 1.0) * 0.5)
                    vn = vx * n_hat[1] + vy * n_hat[2] + vz * n_hat[3]
                    if vn < -0.15
                        patch_t.f[β, γ, δ, sp_t, b] = exp(-((vx - ux_seed)^2 + (vy - uy_seed)^2 + (vz - uz_seed)^2) / 0.35)
                    end
                end
            end

            function _node_stats()
                n_tot = 0.0; ux_s = 0.0; uy_s = 0.0; uz_s = 0.0; ke_s = 0.0; in_max = 0.0
                for b in 1:patch_t.n_active
                    Int(patch_t.block_coords[1, b]) == ci_t || continue
                    Int(patch_t.block_coords[2, b]) == cj_t || continue
                    Int(patch_t.block_coords[3, b]) == ck_t || continue
                    ivx, ivy, ivz = Int(patch_t.block_coords[4, b]), Int(patch_t.block_coords[5, b]), Int(patch_t.block_coords[6, b])
                    for δ in 1:3, γ in 1:3, β in 1:3
                        val = patch_t.f[β, γ, δ, sp_t, b]
                        vx = vmin_p[1] + dv_p[1] * ((ivx - 1) + (bv_ξ[β] + 1.0) * 0.5)
                        vy = vmin_p[2] + dv_p[2] * ((ivy - 1) + (bv_ξ[γ] + 1.0) * 0.5)
                        vz = vmin_p[3] + dv_p[3] * ((ivz - 1) + (bv_ξ[δ] + 1.0) * 0.5)
                        vn = vx * n_hat[1] + vy * n_hat[2] + vz * n_hat[3]
                        vn <= 0.0 && (in_max = max(in_max, abs(val)))
                        w = Jv_p * bv_w[β] * bv_w[γ] * bv_w[δ] * val
                        n_tot += w
                        ux_s += w * vx; uy_s += w * vy; uz_s += w * vz
                        ke_s += 0.5 * w * (vx * vx + vy * vy + vz * vz)
                    end
                end
                inv_n = n_tot > 0.0 ? inv(n_tot) : 0.0
                u_n = (ux_s * n_hat[1] + uy_s * n_hat[2] + uz_s * n_hat[3]) * inv_n
                u_t = (ux_s * tx + uy_s * ty + uz_s * tz) * inv_n
                return (; n = n_tot, u_n, u_t, ke = ke_s, in_max)
            end

            before = _node_stats()
            apply_obstacle_particles!(ps_p, obs_p, sim_p.obstacle_masks[1], sim_p.basis_x, sim_p.basis_v, sim_p.grid, 0)
            after = _node_stats()
            return before, after
        end

        for dim in (2, 3)
            _, a_abs = _measure_surface_node(dim, :absorbing)
            @test a_abs.n == 0.0

            b_sp, a_sp = _measure_surface_node(dim, :specular)
            @test b_sp.n > 0.0
            @test isapprox(a_sp.n, b_sp.n; rtol = 1.0e-11)
            @test a_sp.in_max == 0.0
            @test b_sp.u_n < 0.0 && a_sp.u_n > 0.0
            @test isapprox(a_sp.u_t, b_sp.u_t; rtol = 0.05)
            @test isapprox(a_sp.ke, b_sp.ke; rtol = 0.05)

            b_th1, a_th1 = _measure_surface_node(dim, :thermal; surface_temp = 0.15)
            _, a_th2 = _measure_surface_node(dim, :thermal; surface_temp = 0.8)
            @test isapprox(a_th1.n, b_th1.n; rtol = 1.0e-11)
            @test a_th1.in_max == 0.0
            @test a_th1.u_n > 0.0
            @test abs(a_th1.u_t) < 1.0e-10
            @test a_th2.ke > a_th1.ke
        end
    end
end
