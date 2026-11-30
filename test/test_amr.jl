using Test
using AMReX
using LingXiaoBoltzX

@testset "2-Level Spatial AMR (Exact GLL Prolongation, Restriction & Mortars)" begin
    @testset "2D GLL Prolongation & Restriction Conservation" begin
        P = 4
        b = gll_basis(P, Float64)
        uc = [sin(0.7 * b.ξ[ax]) * cos(0.9 * b.ξ[ay]) + 2.0 for ax in 1:P, ay in 1:P] |> vec
        u00 = zeros(P^2); u10 = zeros(P^2); u01 = zeros(P^2); u11 = zeros(P^2)
        prolongate_dg_2d!(u00, u10, u01, u11, uc, b)
        uc_rec = zeros(P^2)
        restrict_dg_2d!(uc_rec, u00, u10, u01, u11, b)
        @test uc_rec ≈ uc atol = 1.0e-13
    end

    @testset "3D GLL Prolongation & Restriction Conservation" begin
        P = 3
        b = gll_basis(P, Float64)
        uc = zeros(P^3)
        for az in 1:P, ay in 1:P, ax in 1:P
            uc[node_index_3d(ax, ay, az, P)] = 1.5 + 0.4 * b.ξ[ax] - 0.3 * b.ξ[ay]^2 + 0.2 * b.ξ[ax] * b.ξ[az]
        end
        children = ntuple(_ -> zeros(P^3), Val(8))
        prolongate_dg_3d!(children, uc, b)
        uc_rec = zeros(P^3)
        restrict_dg_3d!(uc_rec, children, b)
        @test uc_rec ≈ uc atol = 1.0e-13
    end

    @testset "1D3V 2-Level AmrCore Hybrid Wave & Dynamic Regrid" begin
        L = 10.0
        sim = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = 8,
            max_level = 1, Bx0 = 1.0, n_subcycles = 4, use_limiter = true,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 1.0, 1.0)],
        )
        @test n_levels(sim.grid) == 2

        init_alfven_wave_1d!(sim; dB = 0.1, vth = 0.5)
        d0 = compute_diagnostics(sim; lev = 0)

        dt = min(0.01, compute_vlasov_dt(sim))
        for _ in 1:5
            step!(sim; dt = dt)
        end
        d1 = compute_diagnostics(sim; lev = 0)
        @test isfinite(d1.mass) && isfinite(d1.magnetic_energy)
        @test abs(d1.mass - d0.mass) / d0.mass < 1.0e-3

        # Inject fine-scale sub-coarse perturbation in an overlapping cell to verify
        # fine-preserving regridding keeps it intact when that cell stays refined
        sentinel_val = 0.424242
        AMReX.each_fab(sim.fields.By[2]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            if 4 in rx
                arr[4, first(ry), first(rz), 1] = sentinel_val
            end
        end

        # Dynamic regrid via AMReX.on_error_est! shifting refined region (overlapping coarse cell i=2 -> fine i=4,5)
        regrid_simulation!(
            sim, (lev, tags, time) -> begin
                AMReX.each_fab(tags) do _, vbx, tarr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        tarr[i, j, k, 1] = (i <= 3) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
                    end
                end
            end
        )
        @test n_levels(sim.grid) == 2
        found_sentinel = false
        AMReX.each_fab(sim.fields.By[2]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            if 4 in rx
                @test arr[4, first(ry), first(rz), 1] ≈ sentinel_val atol = 1.0e-14
                found_sentinel = true
            end
        end
        @test found_sentinel

        d_post = compute_diagnostics(sim; lev = 0)
        @test abs(d_post.mass - d1.mass) / d1.mass < 1.0e-10
        step!(sim; dt = dt)
        d2 = compute_diagnostics(sim; lev = 0)
        @test abs(d2.mass - d_post.mass) / d_post.mass < 1.0e-3
    end

    @testset "2D3V 2-Level AmrCore Hybrid Wave & Dynamic Regrid" begin
        sim2 = Simulation(;
            dim = 2, N_cells = (8, 4), x_bounds = ((0.0, 10.0), (0.0, 5.0)),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 2, Pv = 2, FT = Float64, max_grid_size = (4, 4, 1),
            max_level = 1, ch = 1.0, cp = 0.2, n_subcycles = 2, use_limiter = true,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 5.0, 1.0)],
        )
        @test n_levels(sim2.grid) == 2
        init_alfven_wave_2d!(sim2; dB = 0.1, vth = 0.5, Bx0 = 1.0)
        d0 = compute_diagnostics(sim2; lev = 0)
        dt = min(0.01, compute_vlasov_dt(sim2))
        for _ in 1:2
            step!(sim2; dt = dt)
        end
        d1 = compute_diagnostics(sim2; lev = 0)
        @test isfinite(d1.mass) && isfinite(d1.magnetic_energy)
        @test abs(d1.mass - d0.mass) / d0.mass < 1.0e-2

        regrid_simulation!(
            sim2, (lev, tags, time) -> begin
                AMReX.each_fab(tags) do _, vbx, tarr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        tarr[i, j, k, 1] = (i <= 3) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
                    end
                end
            end
        )
        @test n_levels(sim2.grid) == 2
        d_post = compute_diagnostics(sim2; lev = 0)
        @test abs(d_post.mass - d1.mass) / d1.mass < 1.0e-10
    end

    @testset "3D3V 2-Level AmrCore Prolongation, Restriction & Step" begin
        sim3 = Simulation(;
            dim = 3, N_cells = (4, 4, 4),
            x_bounds = ((0.0, 4.0), (0.0, 4.0), (0.0, 4.0)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 2, Pv = 2, FT = Float64, max_grid_size = (4, 4, 4),
            max_level = 1, ch = 1.0, cp = 0.2, n_subcycles = 2, use_limiter = true,
            refine_boxes = [(0.0, 0.0, 0.0, 2.0, 2.0, 2.0)],
        )
        @test n_levels(sim3.grid) == 2
        init_alfven_wave_3d!(sim3; dB = 0.05, vth = 0.5, Bx0 = 1.0)
        d0 = compute_diagnostics(sim3; lev = 0)
        dt = min(0.005, compute_vlasov_dt(sim3))
        step!(sim3; dt = dt)
        d1 = compute_diagnostics(sim3; lev = 0)
        @test isfinite(d1.mass) && isfinite(d1.magnetic_energy)
        @test abs(d1.mass - d0.mass) / d0.mass < 1.0e-2
    end

    @testset "Machine-Precision Conservative DG Mortar Refluxing (1D3V & 2D3V)" begin
        # 1D3V: periodic in x and v, no limiter -> refluxing must conserve composite mass to machine precision
        sim_c1 = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = 4,
            max_level = 1, periodic_v = true, Bx0 = 1.0,
            n_subcycles = 2, use_limiter = false,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 1.0, 1.0)],
        )
        init_alfven_wave_1d!(sim_c1; dB = 0.25, vth = 0.6)
        m0_1d = compute_diagnostics(sim_c1; lev = 0).mass
        dt1 = min(0.01, compute_vlasov_dt(sim_c1))
        for _ in 1:5
            step!(sim_c1; dt = dt1)
        end
        m1_1d = compute_diagnostics(sim_c1; lev = 0).mass
        @test abs(m1_1d - m0_1d) / m0_1d < 1.0e-12

        # 2D3V: periodic in (x, y) and v, sharp density variation across coarse-fine interface
        sim_c2 = Simulation(;
            dim = 2, N_cells = (8, 4), x_bounds = ((0.0, 10.0), (0.0, 5.0)),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 2, FT = Float64, max_grid_size = (4, 2, 1),
            max_level = 1, periodic_v = true, ch = 1.0, cp = 0.2,
            n_subcycles = 2, use_limiter = false,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 2.5, 1.0)],
        )
        init_maxwellian!(
            sim_c2;
            n_fn = (x, y, z) -> 1.0 + 0.4 * sin(2π * x / 10.0) * cos(2π * y / 5.0),
            u_fn = (x, y, z) -> (0.3, -0.2, 0.1),
            B_fn = (x, y, z) -> (1.0, 0.1 * cos(2π * x / 10.0), 0.1 * sin(2π * y / 5.0)),
            vth = 0.6,
        )
        m0_2d = compute_diagnostics(sim_c2; lev = 0).mass
        dt2 = min(0.01, compute_vlasov_dt(sim_c2))
        for _ in 1:3
            step!(sim_c2; dt = dt2)
        end
        m1_2d = compute_diagnostics(sim_c2; lev = 0).mass
        @test abs(m1_2d - m0_2d) / m0_2d < 1.0e-12
    end

    @testset "Berger-Colella Temporal Subcycling (1D3V & 2D3V) & Conservation" begin
        # 1D3V subcycling: coarse dt > fine dt, exact stage-weighted flux conservation
        sim_s1 = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = 4,
            max_level = 1, periodic_v = true, Bx0 = 1.0,
            n_subcycles = 2, use_limiter = false, amr_subcycle = true,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 1.0, 1.0)],
        )
        init_alfven_wave_1d!(sim_s1; dB = 0.2, vth = 0.6)
        dt_global = compute_vlasov_dt(sim_s1)
        dt_sub = compute_subcycle_dt(sim_s1)
        @test dt_sub >= dt_global

        m0_s1 = compute_diagnostics(sim_s1; lev = 0).mass
        for _ in 1:4
            step!(sim_s1; dt = min(0.015, dt_sub))
        end
        m1_s1 = compute_diagnostics(sim_s1; lev = 0).mass
        @test isfinite(m1_s1)
        @test abs(m1_s1 - m0_s1) / m0_s1 < 1.0e-12

        # 2D3V subcycling with density + B gradient across coarse-fine interface
        sim_s2 = Simulation(;
            dim = 2, N_cells = (8, 4), x_bounds = ((0.0, 10.0), (0.0, 5.0)),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 2, Pv = 2, FT = Float64, max_grid_size = (4, 2, 1),
            max_level = 1, periodic_v = true, ch = 1.0, cp = 0.2,
            n_subcycles = 2, use_limiter = false, amr_subcycle = true,
            refine_boxes = [(2.5, 0.0, 0.0, 7.5, 2.5, 1.0)],
        )
        init_maxwellian!(
            sim_s2;
            n_fn = (x, y, z) -> 1.0 + 0.3 * sin(2π * x / 10.0) * cos(2π * y / 5.0),
            u_fn = (x, y, z) -> (0.2, -0.15, 0.0),
            B_fn = (x, y, z) -> (1.0, 0.1 * cos(2π * x / 10.0), 0.1 * sin(2π * y / 5.0)),
            vth = 0.6,
        )
        m0_s2 = compute_diagnostics(sim_s2; lev = 0).mass
        for _ in 1:2
            step!(sim_s2; dt = min(0.015, compute_subcycle_dt(sim_s2)))
        end
        m1_s2 = compute_diagnostics(sim_s2; lev = 0).mass
        @test abs(m1_s2 - m0_s2) / m0_s2 < 1.0e-12
    end

    @testset "Physics-Driven Refinement Taggers & RegridCallback" begin
        # Localized Harris-like current sheet + density bump at x = 5.0
        sim_t = Simulation(;
            dim = 1, N_cells = (16,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 3, FT = Float64, max_grid_size = 8,
            max_level = 1, Bx0 = 1.0, n_subcycles = 2, use_limiter = true,
        )
        init_maxwellian!(
            sim_t;
            n_fn = (x, y, z) -> 1.0 + 0.8 * exp(-((x - 5.0) / 0.8)^2),
            B_fn = (x, y, z) -> (1.0, tanh((x - 5.0) / 0.6), 0.0),
            vth = 0.5,
        )
        @test n_levels(sim_t.grid) == 1

        # 1. Tag by current |J| = |∇ × B|
        regrid_simulation!(sim_t, (lev, tags, t) -> tag_by_current!(sim_t, lev, tags; threshold = 0.5, relative = true))
        @test n_levels(sim_t.grid) == 2

        # 2. Tag by normalized density gradient |∇n|/n
        regrid_simulation!(sim_t, (lev, tags, t) -> tag_by_density_gradient!(sim_t, lev, tags; threshold = 0.5, relative = true))
        @test n_levels(sim_t.grid) == 2

        # 3. Tag by Persson-Peraire DG modal energy sensor
        regrid_simulation!(sim_t, (lev, tags, t) -> tag_by_modal_sensor!(sim_t, lev, tags; field = :n, threshold = 1.0e-5))
        @test n_levels(sim_t.grid) == 2

        # 4. Scheduled RegridCallback inside run_simulation!
        cb = RegridCallback((s, lev, tags, t) -> tag_by_current!(s, lev, tags; threshold = 0.5, relative = true); interval = 2)
        dt_t = min(0.005, compute_vlasov_dt(sim_t))
        run_simulation!(sim_t; t_end = 2.0 * dt_t, dt = dt_t, callbacks = [cb])
        @test sim_t.step == 2
        @test n_levels(sim_t.grid) == 2
    end

    @testset "M1B regressions: sparse regrid, 3D modal sensor, and level dt" begin
        # 1. Sparse AMR regrid populates fine patches and preserves total mass
        sim_sp = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = (0.0, 2π), Nv = (4, 2, 2),
            v_bounds = ((-3.0, 3.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 3, max_level = 1, max_grid_size = 4, sparse = true,
        )
        init_maxwellian!(sim_sp; n_fn = (x, y, z) -> 1.0 + 0.2 * sin(x), vth = 0.5, f_thresh = 1.0e-5)
        d0 = compute_diagnostics(sim_sp)
        regrid_simulation!(
            sim_sp,
            (lev, tags, t) -> begin
                AMReX.each_fab(tags) do _, vbx, tarr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        i < 4 && (tarr[i, j, k, 1] = Int8(AMReX.TagSet))
                    end
                end
            end,
        )
        @test n_levels(sim_sp.grid) == 2
        @test sum(p -> p.n_active, values(sim_sp.phase[2].patches)) > 0
        d1 = compute_diagnostics(sim_sp)
        @test d1.mass ≈ d0.mass rtol = 1.0e-11
        step!(sim_sp; dt = 1.0e-4)
        @test isfinite(compute_diagnostics(sim_sp).mass)

        # 2. 3D modal sensor detects sharp high-mode structure along Z alone
        sim3_tag = Simulation(;
            dim = 3, N_cells = (4, 4, 4),
            x_bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 2.0)),
            Nv = (2, 2, 2), P = 4, max_level = 1, max_grid_size = 4,
        )
        init_maxwellian!(sim3_tag; n_fn = (x, y, z) -> 1.0 + 2.0 * exp(-25.0 * (z - 1.0)^2), vth = 0.5)
        regrid_simulation!(
            sim3_tag,
            (lev, tags, t) -> tag_by_modal_sensor!(sim3_tag, lev, tags; field = :n, threshold = 1.0e-5),
        )
        @test n_levels(sim3_tag.grid) == 2

        # 3. compute_level_vlasov_dt respects Bx0 & multispecies max |qm|
        s1 = Simulation(; dim = 1, N_cells = (8,), Nv = (4, 2, 2), P = 3, qm = 1.0, Bx0 = 2.0)
        init_maxwellian!(s1; n_fn = (x, y, z) -> 1.0, B_fn = (x, y, z) -> (2.0, 0.0, 0.0), vth = 0.5)
        s_ms = Simulation(;
            dim = 1, N_cells = (8,), Nv = (4, 2, 2), P = 3, qm = 1.0, Bx0 = 2.0,
            species = [IonSpecies(:heavy, 1.0, 1.0, 1.0), IonSpecies(:light, 4.0, 1.0, 0.25)],
        )
        init_maxwellian!(s_ms; B_fn = (x, y, z) -> (2.0, 0.0, 0.0), vth = 0.5)
        @test compute_level_vlasov_dt(s_ms, 0) < compute_level_vlasov_dt(s1, 0)
    end

    @testset "M3B.1: Sparse Capacity Growth, CSR, AMRMortarPlan, Multi-Box Reflux & Hook Forwarding" begin
        # 1. Sparse max_blocks_per_cell + dynamic capacity growth + CSR + checkpoint + moment parity
        s_sp = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 2.0),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, Pv = 3, max_grid_size = 4,
            sparse = true, max_blocks_per_cell = 2, sparse_growth_factor = 1.5,
        )
        p0 = s_sp.phase[1].patches[0]
        n_dense = length(p0.rx) * prod(s_sp.grid.Nv)
        @test p0.max_blocks == 4 * 2 && p0.max_blocks < n_dense
        @test p0.growth_factor == 1.5

        init_maxwellian!(s_sp; n_fn = (x, y, z) -> 1.0, vth = 0.8, f_thresh = 1.0e-8)
        @test p0.n_active > 8
        @test p0.max_blocks >= p0.n_active
        @test p0.cell_offsets[end] == p0.n_active + 1

        spawned = activate_halo_blocks!(s_sp.phase[1], s_sp.grid; f_spawn = 1.0e-12)
        @test spawned >= 0
        @test p0.max_blocks >= p0.n_active
        @test p0.cell_offsets[end] == p0.n_active + 1

        compute_moments!(s_sp.fields, s_sp.phase[1], s_sp.basis_v, s_sp.grid)
        s_den = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 2.0),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, Pv = 3, max_grid_size = 4, sparse = false,
        )
        init_maxwellian!(s_den; n_fn = (x, y, z) -> 1.0, vth = 0.8)
        compute_moments!(s_den.fields, s_den.phase[1], s_den.basis_v, s_den.grid)
        max_n_err = Ref(0.0)
        AMReX.each_fab(s_sp.fields.n[1]) do mfi, vbx, n_s
            n_d = AMReX.array4(s_den.fields.n[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, sp in 1:3
                max_n_err[] = max(max_n_err[], abs(n_s[i, j, k, sp] - n_d[i, j, k, sp]))
            end
        end
        @test max_n_err[] < 1.0e-5

        ckpt_dir = mktempdir()
        save_checkpoint(ckpt_dir, s_sp)
        s_sp_small = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 2.0),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, Pv = 3, max_grid_size = 4,
            sparse = true, max_blocks_per_cell = 1, sparse_growth_factor = 1.5,
        )
        load_checkpoint!(ckpt_dir, s_sp_small)
        @test s_sp_small.phase[1].patches[0].n_active == p0.n_active
        @test s_sp_small.phase[1].patches[0].max_blocks >= p0.n_active
        rm(ckpt_dir; recursive = true, force = true)

        # 2. Multi-box 2D AMR subcycled reflux (mass + ∫ B dV conservation) & hook forwarding
        # Coarse 8x8 -> fine 16x16 in [π/2, 3π/2]^2 (8x8 fine cells) with max_grid_size=4 splits fine into 4 boxes!
        sim_mb = Simulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            Nv = (2, 2, 2), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Pv = 2, max_grid_size = 4, max_level = 1,
            periodic_v = true, amr_subcycle = true, n_subcycles = 2, upwind_fields = false, eta_h = 0.0,
            use_limiter = false,
            refine_boxes = [(0.5π, 0.5π, 0.0, 1.5π, 1.5π, 1.0)],
        )
        @test n_levels(sim_mb.grid) == 2
        @test AMReX.size(AMReX.box_array(sim_mb.grid, 1)) > 1  # Multi-box refined level!

        init_maxwellian!(
            sim_mb;
            n_fn = (x, y, z) -> 1.0 + 0.15 * sin(x) * cos(y),
            B_fn = (x, y, z) -> (0.2 * sin(y), 0.3 * cos(x), 0.1 * sin(x + y)),
            vth = 0.6,
        )

        function _integrate_lev0_B(sim)
            P = sim.grid.P
            w = sim.basis_f64.w
            dx = AMReX.cell_sizes(sim.grid, 0)
            jac = 0.25 * dx[1] * dx[2]
            ibx = 0.0; iby = 0.0; ibz = 0.0
            AMReX.each_fab(sim.fields.Bx[1]) do mfi, vbx, bx_a
                by_a = AMReX.array4(sim.fields.By[1], mfi)
                bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    for ay in 1:P, ax in 1:P
                        sp = node_index_2d(ax, ay, P)
                        wt = jac * w[ax] * w[ay]
                        ibx += wt * bx_a[i, j, k, sp]
                        iby += wt * by_a[i, j, k, sp]
                        ibz += wt * bz_a[i, j, k, sp]
                    end
                end
            end
            return (ibx, iby, ibz)
        end

        d0 = compute_diagnostics(sim_mb; lev = 0)
        b0 = _integrate_lev0_B(sim_mb)

        pre_levs = Int[]; post_levs = Int[]; pin_ts = Float64[]
        step!(
            sim_mb; dt = 1.0e-3,
            pre_ohm_fn = l -> push!(pre_levs, l),
            post_ohm_fn = l -> push!(post_levs, l),
            pin_phase_fn = t -> push!(pin_ts, t),
        )
        @test haskey(sim_mb.amr_mortar_plans, 1)
        @test 0 in pre_levs && 1 in pre_levs
        @test 0 in post_levs && 1 in post_levs
        @test !isempty(pin_ts) && 0.0 in pin_ts

        d1 = compute_diagnostics(sim_mb; lev = 0)
        b1 = _integrate_lev0_B(sim_mb)
        @test d1.mass ≈ d0.mass rtol = 1.0e-12
        @test b1[1] ≈ b0[1] atol = 1.0e-12
        @test b1[2] ≈ b0[2] atol = 1.0e-12
        @test b1[3] ≈ b0[3] atol = 1.0e-12

        regrid_simulation!(
            sim_mb,
            (lev, tags, t) -> begin
                AMReX.each_fab(tags) do _, vbx, tarr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        (2 <= i <= 5 && 2 <= j <= 5) && (tarr[i, j, k, 1] = Int8(AMReX.TagSet))
                    end
                end
            end,
        )
        @test isempty(sim_mb.amr_mortar_plans)
    end
end
