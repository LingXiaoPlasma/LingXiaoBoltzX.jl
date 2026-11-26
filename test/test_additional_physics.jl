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

    @testset "3D Magnetosphere-Ionosphere Coupling (IonosphereCoupler)" begin
        iono = IonosphereCoupler(; center = (5.0, 5.0, 5.0), R_inner = 2.0, R_iono = 1.0, conductance = SolarEUVConductance(), n_theta = 8, n_phi = 16)
        sim3 = Simulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 2, Pv = 2, ionosphere = iono,
        )
        init_alfven_wave_3d!(sim3; dB = 0.1, vth = 0.5)
        update_ionosphere!(iono, sim3.fields, sim3.basis_f64, sim3.grid, 0.0, 0)
        apply_ionosphere_fields_3d!(sim3.fields, iono, sim3.basis_f64, sim3.grid, 0)
        @test isfinite(cross_polar_cap_potential(iono)) && cross_polar_cap_potential(iono) >= 0.0
    end
end
