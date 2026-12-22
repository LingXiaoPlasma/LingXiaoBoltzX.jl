using Test
using LinearAlgebra
using MagnetostaticsCore: MagnetostaticsCore
using StaticArrays
using AMReX
using LingXiaoBoltzX

@testset "Milestone 1: Electron Closures, Field Splitting, Implicit Midpoint & Poisson/QN" begin
    @testset "Electron Mobility Tensor Identity" begin
        B = SVector(0.3, -0.5, 1.2)
        alpha = 0.25
        mu = electron_mobility_tensor(B[1], B[2], B[3], alpha)
        F = SVector(1.0, -2.0, 0.5)
        u = mu * F
        # Check α u + u × B == F
        @test alpha .* u .+ cross(u, B) ≈ F atol = 1.0e-13
    end

    @testset "Dynamic :pe, :cgl, :inertial, nu_en & eta_h Closures" begin
        # 1. Dynamic :pe
        sim_pe = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Te = 0.5, electron_model = :pe, n_subcycles = 4,
        )
        init_alfven_wave_1d!(sim_pe; dB = 0.05, vth = 0.5)
        initialize_electron_pressure!(sim_pe.fields, sim_pe.grid, 0.5; electron_model = :pe)
        for _ in 1:3
            step!(sim_pe; dt = 0.01)
        end
        d_pe = compute_diagnostics(sim_pe)
        @test isfinite(d_pe.mass) && isfinite(d_pe.magnetic_energy)

        # 2. Double-adiabatic :cgl with isotropization
        sim_cgl = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, Te = 0.5, electron_model = :cgl, cgl_isotropization_rate = 0.5, n_subcycles = 4,
        )
        init_alfven_wave_1d!(sim_cgl; dB = 0.05, vth = 0.5)
        initialize_electron_pressure!(sim_cgl.fields, sim_cgl.grid, 0.5; electron_model = :cgl)
        for _ in 1:3
            step!(sim_cgl; dt = 0.01)
        end
        @test isfinite(compute_diagnostics(sim_cgl).magnetic_energy)

        # 3. :inertial Helmholtz screening + collisional drag nu_en + hyper-resistivity eta_h + upwind_fields
        sim_in = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, electron_model = :inertial, electron_mass = 0.1, nu_en = 0.5,
            eta_h = 1.0e-4, upwind_fields = true, n_subcycles = 0, # auto compute_faraday_nsub!
        )
        init_alfven_wave_1d!(sim_in; dB = 0.05, vth = 0.5)
        nsub = compute_faraday_nsub(sim_in, 0.01)
        @test nsub >= 2 && iseven(nsub)
        for _ in 1:3
            step!(sim_in; dt = 0.01)
        end
        @test isfinite(compute_diagnostics(sim_in).magnetic_energy)
        @test sim_in.upwind_alpha == 0.5
        @test_throws ArgumentError Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 2, upwind_fields = true, upwind_alpha = -0.1,
        )
        sim_ua = Simulation(;
            dim = 2, N_cells = (4, 4), x_bounds = ((0.0, 4.0), (0.0, 4.0)),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 2, upwind_fields = true, upwind_alpha = 0.2, n_subcycles = 2,
        )
        @test sim_ua.upwind_alpha == 0.2
        init_maxwellian!(sim_ua; n_fn = (x, y, z) -> 1.0, vth = 0.5)
        for _ in 1:2
            step!(sim_ua; dt = 0.01)
        end
        @test isfinite(compute_diagnostics(sim_ua).magnetic_energy)
    end

    @testset "Implicit Midpoint Hall-Faraday & Background Field Splitting" begin
        sim_imp = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 10.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, field_solver = :implicit_midpoint, Bx0 = 0.0,
            background_field = UniformBackgroundField(1.0, 0.0, 0.0),
        )
        init_alfven_wave_1d!(sim_imp; dB = 0.05, vth = 0.5)
        d0 = compute_diagnostics(sim_imp)
        for _ in 1:5
            step!(sim_imp; dt = 0.01)
        end
        d1 = compute_diagnostics(sim_imp)
        @test isfinite(d1.magnetic_energy) && abs(d1.mass - d0.mass) / d0.mass < 1.0e-3

        # DipoleField & LineDipole2D analytical evaluation
        dip = DipoleField(; center = (0.0, 0.0, 0.0), moment = (0.0, 0.0, -1.0), core_radius = 0.5)
        b_eq = evaluate_background_field(dip, 2.0, 0.0, 0.0)
        @test b_eq ≈ SVector(0.0, 0.0, 1.0 / 8.0) atol = 1.0e-13
        ld = LineDipole2D(; center = (0.0, 0.0), moment = 1.0, core_radius = 0.5)
        @test evaluate_background_field(ld, 2.0, 0.0) ≈ SVector(0.0, 0.25, 0.0) atol = 1.0e-13

        # M3A: MagnetostaticsCore parity & fill_background_field!
        @test dip isa AbstractBackgroundField
        @test ld isa AbstractBackgroundField
        dip_core = MagnetostaticsCore.Dipole(SVector(0.0, 0.0, -1.0); r_min = 0.5, k = 1.0)
        ld_core = MagnetostaticsCore.LineDipole2D(SVector(0.0, -1.0); r_min = 0.5, k = 1.0)
        comp = MagnetostaticsCore.CompositeField((dip_core, MagnetostaticsCore.UniformField(SVector(0.1, 0.0, 0.0))))
        @test dip(1.3, -0.4, 0.6) ≈ evaluate_background_field(dip_core, 1.3, -0.4, 0.6) atol = 1.0e-14
        @test ld(1.3, -0.4, 0.0) ≈ evaluate_background_field(ld_core, 1.3, -0.4) atol = 1.0e-14
        @test evaluate_background_field(comp, 2.0, 0.0, 0.0) ≈ SVector(0.1, 0.0, 1.0 / 8.0) atol = 1.0e-13

        sim_bg = Simulation(;
            dim = 2, N_cells = (4, 4), x_bounds = ((1.0, 3.0), (-1.0, 1.0)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 2, Pv = 2, max_grid_size = 4, background_field = comp,
        )
        @test sim_bg.fields.has_B0
        fill_background_field!(sim_bg.fields, ld_core, sim_bg.basis_f64, sim_bg.grid)
        @test sim_bg.fields.has_B0
    end

    @testset "Electrostatic Poisson (1D Exact, 2D AMReX MLMG, 2D DG Krylov) & Quasineutral" begin
        # 1D exact Poisson: n(x) = 1 + 0.1 cos(x) => Ex(x) = 0.1 sin(x)
        L = 2π
        sim_p1 = Simulation(;
            dim = 1, N_cells = (16,), x_bounds = ((0.0, L),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 4, stepper = :poisson_rk2, use_limiter = false,
        )
        init_maxwellian!(sim_p1; n_fn = (x, y, z) -> 1.0 + 0.1 * cos(x), vth = 0.5)
        dx = AMReX.cell_sizes(sim_p1.grid, 0)[1]
        ξ = sim_p1.basis_f64.ξ
        AMReX.each_fab(sim_p1.fields.n[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, a in 1:4
                x = dx * (i + 0.5 * (ξ[a] + 1.0))
                arr[i, j, k, a] = 1.0 + 0.1 * cos(x)
            end
        end
        solve_poisson!(sim_p1.fields, sim_p1.basis_f64, sim_p1.grid, 0; n_bg = 1.0)
        ex_err = 0.0
        AMReX.each_fab(sim_p1.fields.Ex[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, a in 1:4
                x = dx * (i + 0.5 * (ξ[a] + 1.0))
                ex_err = max(ex_err, abs(arr[i, j, k, a] - 0.1 * sin(x)))
            end
        end
        @test ex_err < 1.0e-5
        step!(sim_p1; dt = 0.01)
        @test isfinite(compute_diagnostics(sim_p1).electric_energy)

        # 2D AMReX MLMG Poisson & DG Krylov Poisson
        sim_p2 = Simulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, L), (0.0, L)),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 3, Pv = 2, max_grid_size = 4, stepper = :poisson_rk2, poisson_method = :amrex_mlmg,
        )
        init_maxwellian!(sim_p2; n_fn = (x, y, z) -> 1.0 + 0.1 * cos(x) * cos(y), vth = 0.5)
        solve_poisson!(sim_p2.fields, sim_p2.basis_f64, sim_p2.grid, 0; method = :amrex_mlmg)
        @test isfinite(compute_diagnostics(sim_p2).electric_energy) && compute_diagnostics(sim_p2).electric_energy > 0.0
        solve_poisson!(sim_p2.fields, sim_p2.basis_f64, sim_p2.grid, 0; method = :dg_krylov)
        @test isfinite(compute_diagnostics(sim_p2).electric_energy) && compute_diagnostics(sim_p2).electric_energy > 0.0

        # 1D Quasineutral E-region stepper
        sim_qn = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
            Nv = (4, 2, 2), v_bounds = ((-3.0, 3.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 3, stepper = :quasineutral, Te = 0.5, nu_en = 10.0, electron_mass = 0.01,
            E0 = (0.0, 0.05, 0.0), Bx0 = 1.0,
        )
        init_maxwellian!(sim_qn; n_fn = (x, y, z) -> 1.0 + 0.05 * cos(x), vth = 0.5)
        step!(sim_qn; dt = 0.01)
        @test isfinite(compute_diagnostics(sim_qn).electric_energy)
    end

    @testset "M3B.2: :pe Ohmic Heating, :cgl Marginal Isotropization & 2D Vector :inertial W-CG" begin
        # 1. Dynamic :pe with resistive Ohmic heating (γ_e - 1) η |J|^2
        sim_ohm = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            P = 3, Te = 0.5, gamma_e = 5 / 3, electron_model = :pe, eta = 0.5,
        )
        init_alfven_wave_1d!(sim_ohm; dB = 0.2, vth = 0.5)
        initialize_electron_pressure!(sim_ohm.fields, sim_ohm.grid, 0.5; electron_model = :pe)
        AMReX.set_val!(sim_ohm.fields.ux[1], 0.0)
        AMReX.set_val!(sim_ohm.fields.n[1], 1.0)
        _mf_sum(mf, nn) = begin
            s = 0.0
            AMReX.each_fab(mf) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for c in 1:nn, k in rz, j in ry, i in rx
                    s += arr[i, j, k, c]
                end
            end
            s
        end
        pe_before = _mf_sum(sim_ohm.fields.Pe[1], sim_ohm.fields.n_nodes)
        advance_electron_pressure_pe!(
            sim_ohm.fields, sim_ohm.basis_f64, sim_ohm.grid, 0.05, 0;
            gamma_e = sim_ohm.gamma_e, eta = sim_ohm.eta,
        )
        pe_after = _mf_sum(sim_ohm.fields.Pe[1], sim_ohm.fields.n_nodes)
        @test pe_after > pe_before

        # 2. Marginal :cgl firehose/mirror relaxation preserves Pe = (Ppar + 2 Pperp)/3
        sim_m = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
            Nv = (2, 2, 2), P = 3, electron_model = :cgl,
            cgl_isotropization_rate = 5.0, cgl_isotropization_mode = :marginal, Bx0 = 1.0,
        )
        AMReX.set_val!(sim_m.fields.Bx[1], 1.0)
        AMReX.set_val!(sim_m.fields.By[1], 0.0)
        AMReX.set_val!(sim_m.fields.Bz[1], 0.0)
        # Firehose unstable: Ppar - Pperp = 1.5 > B^2 = 1.0
        AMReX.set_val!(sim_m.fields.Pe_par[1], 2.0)
        AMReX.set_val!(sim_m.fields.Pe_perp[1], 0.5)
        AMReX.set_val!(sim_m.fields.Pe[1], 1.0)
        isotropize_cgl_pressure!(sim_m.fields, sim_m.grid, 0.2, 0; rate = 5.0, mode = :marginal)
        _mf_first(mf) = begin
            val = 0.0
            AMReX.each_fab(mf) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                val = arr[first(rx), first(ry), first(rz), 1]
            end
            val
        end
        ppar1 = _mf_first(sim_m.fields.Pe_par[1])
        pperp1 = _mf_first(sim_m.fields.Pe_perp[1])
        @test ppar1 - pperp1 < 1.5
        @test (ppar1 + 2.0 * pperp1) / 3.0 ≈ 1.0 atol = 1.0e-12

        # 3. 2D Vector curl-curl :inertial W-CG
        sim_2d = Simulation(;
            dim = 2, N_cells = (6, 6), x_bounds = ((0.0, 2π), (0.0, 2π)),
            Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            P = 3, electron_model = :inertial, electron_mass = 0.2,
        )
        init_alfven_wave_2d!(sim_2d; dB = 0.05, vth = 0.4)
        solve_fields_subcycled!(
            sim_2d.fields, sim_2d.basis_f64, sim_2d.grid, 0.02, 0;
            n_sub = 4, electron_model = :inertial, electron_mass = 0.2,
        )
        @test isfinite(compute_diagnostics(sim_2d).magnetic_energy)

        # 4. Invalid electron_model validation (Symbol and Val)
        @test_throws ArgumentError compute_ohm_electric_field!(
            sim_2d.fields, sim_2d.basis_f64, sim_2d.grid, 0;
            electron_model = Val(:bogus),
        )
        @test_throws ArgumentError compute_ohm_electric_field!(
            sim_2d.fields, sim_2d.basis_f64, sim_2d.grid, 0;
            electron_model = :bogus,
        )
        @test_throws ArgumentError solve_fields_subcycled!(
            sim_2d.fields, sim_2d.basis_f64, sim_2d.grid, 0.02, 0;
            n_sub = 2, electron_model = Val(:bogus),
        )
        @test_throws ArgumentError solve_fields_subcycled!(
            sim_2d.fields, sim_2d.basis_f64, sim_2d.grid, 0.02, 0;
            n_sub = 2, electron_model = :bogus,
        )
    end
end

@testset "Conducting Wall Field BCs & Upwind Faraday Subcycling" begin
    bcs_cw = DomainBoundaries2D(
        x_lo = FaceBC(:periodic), x_hi = FaceBC(:periodic),
        y_lo = FaceBC(:conducting_wall), y_hi = FaceBC(:conducting_wall),
    )
    sim_cw = Simulation(;
        dim = 2, N_cells = (4, 4), x_bounds = ((-2.0, 2.0), (-2.0, 2.0)),
        Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 3, Pv = 2, max_grid_size = 8, periodic = (true, false), bcs = bcs_cw,
        upwind_fields = true, upwind_alpha = 0.0,
    )
    AMReX.set_val!(sim_cw.fields.Bx[1], 1.2)
    AMReX.set_val!(sim_cw.fields.By[1], 0.5)
    AMReX.set_val!(sim_cw.fields.Bz[1], 0.3)
    AMReX.set_val!(sim_cw.fields.Ex[1], 0.7)
    AMReX.set_val!(sim_cw.fields.Ey[1], 0.8)
    AMReX.set_val!(sim_cw.fields.Ez[1], 0.9)
    AMReX.each_fab(sim_cw.fields.psi[1]; tiling = false) do _, vbx, ps_a
        rx, ry, _ = AMReX.bounds(vbx)
        for j in ry, i in rx, ay in 1:3, ax in 1:3
            ps_a[i, j, 0, node_index_2d(ax, ay, 3)] = 0.1 * ay + 0.01 * i
        end
    end
    apply_domain_boundaries_fields!(sim_cw.fields, sim_cw.grid, bcs_cw, 0)
    AMReX.each_fab(sim_cw.fields.Bx[1]; tiling = false) do mfi, vbx, bx_a
        by_a = AMReX.array4(sim_cw.fields.By[1], mfi)
        bz_a = AMReX.array4(sim_cw.fields.Bz[1], mfi)
        ps_a = AMReX.array4(sim_cw.fields.psi[1], mfi)
        ex_a = AMReX.array4(sim_cw.fields.Ex[1], mfi)
        ez_a = AMReX.array4(sim_cw.fields.Ez[1], mfi)
        rx, ry, _ = AMReX.bounds(vbx)
        for i in rx, ax in 1:3
            sp_lo = node_index_2d(ax, 1, 3); sp_lo_i = node_index_2d(ax, 2, 3)
            sp_hi = node_index_2d(ax, 3, 3); sp_hi_i = node_index_2d(ax, 2, 3)
            @test by_a[i, 0, 0, sp_lo] == 0.0
            @test by_a[i, 3, 0, sp_hi] == 0.0
            @test ex_a[i, 0, 0, sp_lo] == 0.0
            @test ez_a[i, 0, 0, sp_lo] == 0.0
            @test ex_a[i, 3, 0, sp_hi] == 0.0
            @test ez_a[i, 3, 0, sp_hi] == 0.0
            @test bx_a[i, 0, 0, sp_lo] == bx_a[i, 0, 0, sp_lo_i]
            @test bz_a[i, 0, 0, sp_lo] == bz_a[i, 0, 0, sp_lo_i]
            @test ps_a[i, 0, 0, sp_lo] == ps_a[i, 0, 0, sp_lo_i]
            @test ps_a[i, 3, 0, sp_hi] == ps_a[i, 3, 0, sp_hi_i]
        end
    end

    # 3D conducting wall on z faces
    bcs_cw3 = DomainBoundaries3D(
        x_lo = FaceBC(:periodic), x_hi = FaceBC(:periodic),
        y_lo = FaceBC(:periodic), y_hi = FaceBC(:periodic),
        z_lo = FaceBC(:conducting_wall), z_hi = FaceBC(:conducting_wall),
    )
    sim_cw3 = Simulation(;
        dim = 3, N_cells = (4, 4, 4), x_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 2, Pv = 2, max_grid_size = 4, periodic = (true, true, false), bcs = bcs_cw3,
    )
    AMReX.set_val!(sim_cw3.fields.Bx[1], 1.0)
    AMReX.set_val!(sim_cw3.fields.By[1], 2.0)
    AMReX.set_val!(sim_cw3.fields.Bz[1], 3.0)
    AMReX.set_val!(sim_cw3.fields.Ex[1], 0.5)
    AMReX.set_val!(sim_cw3.fields.Ey[1], 0.6)
    AMReX.each_fab(sim_cw3.fields.psi[1]; tiling = false) do _, vbx, ps_a
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, az in 1:2, ay in 1:2, ax in 1:2
            ps_a[i, j, k, node_index_3d(ax, ay, az, 2)] = 0.2 * az + 0.01 * k
        end
    end
    apply_domain_boundaries_fields!(sim_cw3.fields, sim_cw3.grid, bcs_cw3, 0)
    AMReX.each_fab(sim_cw3.fields.Bz[1]; tiling = false) do mfi, vbx, bz_a
        ex_a = AMReX.array4(sim_cw3.fields.Ex[1], mfi)
        ey_a = AMReX.array4(sim_cw3.fields.Ey[1], mfi)
        ps_a = AMReX.array4(sim_cw3.fields.psi[1], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for j in ry, i in rx, ay in 1:2, ax in 1:2
            sp_lo = node_index_3d(ax, ay, 1, 2); sp_lo_i = node_index_3d(ax, ay, 2, 2)
            sp_hi = node_index_3d(ax, ay, 2, 2); sp_hi_i = node_index_3d(ax, ay, 1, 2)
            @test bz_a[i, j, 0, sp_lo] == 0.0
            @test bz_a[i, j, 3, sp_hi] == 0.0
            @test ex_a[i, j, 0, sp_lo] == 0.0
            @test ey_a[i, j, 0, sp_lo] == 0.0
            @test ps_a[i, j, 0, sp_lo] == ps_a[i, j, 0, sp_lo_i]
            @test ps_a[i, j, 3, sp_hi] == ps_a[i, j, 3, sp_hi_i]
        end
    end

    # compute_faraday_nsub accounts for upwind_alpha * k1 when upwind_fields = true
    sim_up0 = Simulation(;
        dim = 2, N_cells = (4, 4), x_bounds = ((-2.0, 2.0), (-2.0, 2.0)),
        Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 3, Pv = 2, max_grid_size = 8, periodic = (true, true),
        upwind_fields = true, upwind_alpha = 0.0,
    )
    sim_up = Simulation(;
        dim = 2, N_cells = (4, 4), x_bounds = ((-2.0, 2.0), (-2.0, 2.0)),
        Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 3, Pv = 2, max_grid_size = 8, periodic = (true, true),
        upwind_fields = true, upwind_alpha = 5.0,
    )
    @test compute_faraday_nsub(sim_up, 0.2) > compute_faraday_nsub(sim_up0, 0.2)
end

@testset "Modal-sensor upwind Faraday operator" begin
    # Parameter validation
    @test_throws ArgumentError Simulation(;
        dim = 1, N_cells = 4, Nv = 4, P = 3, Pv = 2, upwind_fields = true, upwind_mode = :bad,
    )
    @test_throws ArgumentError Simulation(;
        dim = 1, N_cells = 4, Nv = 4, P = 3, Pv = 2, upwind_fields = true, upwind_mode = :sensor, upwind_floor = -0.1,
    )
    @test_throws ArgumentError Simulation(;
        dim = 1, N_cells = 4, Nv = 4, P = 3, Pv = 2, upwind_fields = true, upwind_mode = :sensor, upwind_floor = 1.5,
    )
    @test_throws ArgumentError Simulation(;
        dim = 1, N_cells = 4, Nv = 4, P = 3, Pv = 2, upwind_fields = true, upwind_mode = :sensor, upwind_alpha_w = -1.0,
    )

    function _integrate_mf_and_energy(rBx, rBy, rBz, Bx, By, Bz, basis, grid, ::Val{ND}) where {ND}
        geom = AMReX.geometry(grid, 0)
        dx = AMReX.cell_sizes(geom)
        vol = prod(d -> dx[d] / 2.0, 1:ND)
        w = basis.w
        P = grid.P
        sx = 0.0; sy = 0.0; sz = 0.0; ed = 0.0
        AMReX.each_fab(rBy; tiling = false) do mfi, vbx, rby_a
            rbx_a = AMReX.array4(rBx, mfi); rbz_a = AMReX.array4(rBz, mfi)
            bx_a = AMReX.array4(Bx, mfi); by_a = AMReX.array4(By, mfi); bz_a = AMReX.array4(Bz, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                if ND == 1
                    for a in 1:P
                        wt = w[a] * vol
                        sx += wt * rbx_a[i, j, k, a]
                        sy += wt * rby_a[i, j, k, a]
                        sz += wt * rbz_a[i, j, k, a]
                        ed += wt * (bx_a[i, j, k, a] * rbx_a[i, j, k, a] + by_a[i, j, k, a] * rby_a[i, j, k, a] + bz_a[i, j, k, a] * rbz_a[i, j, k, a])
                    end
                elseif ND == 2
                    for ay in 1:P, ax in 1:P
                        c = node_index_2d(ax, ay, P)
                        wt = w[ax] * w[ay] * vol
                        sx += wt * rbx_a[i, j, k, c]
                        sy += wt * rby_a[i, j, k, c]
                        sz += wt * rbz_a[i, j, k, c]
                        ed += wt * (bx_a[i, j, k, c] * rbx_a[i, j, k, c] + by_a[i, j, k, c] * rby_a[i, j, k, c] + bz_a[i, j, k, c] * rbz_a[i, j, k, c])
                    end
                else
                    for az in 1:P, ay in 1:P, ax in 1:P
                        c = node_index_3d(ax, ay, az, P)
                        wt = w[ax] * w[ay] * w[az] * vol
                        sx += wt * rbx_a[i, j, k, c]
                        sy += wt * rby_a[i, j, k, c]
                        sz += wt * rbz_a[i, j, k, c]
                        ed += wt * (bx_a[i, j, k, c] * rbx_a[i, j, k, c] + by_a[i, j, k, c] * rby_a[i, j, k, c] + bz_a[i, j, k, c] * rbz_a[i, j, k, c])
                    end
                end
            end
        end
        return sx, sy, sz, ed
    end

    # 1D, 2D, and 3D conservation, dissipation, and non-periodic safety
    for ND in (1, 2, 3), is_per in (true, false)
        N_cells = ND == 1 ? (6,) : ND == 2 ? (4, 4) : (3, 3, 3)
        xb = ntuple(_ -> (0.0, 2.0), ND)
        per = ND == 1 ? (is_per,) : ND == 2 ? (true, is_per) : (true, true, is_per)
        sim = Simulation(;
            dim = ND, N_cells = N_cells, x_bounds = xb,
            Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            P = 3, Pv = 2, max_grid_size = 4, periodic = per,
            ch = 0.0, upwind_fields = true, upwind_mode = :sensor, upwind_floor = 0.1,
            background_field = UniformBackgroundField(0.1, -0.2, 0.3),
        )
        AMReX.set_val!(sim.fields.Ex[1], 0.0)
        AMReX.set_val!(sim.fields.Ey[1], 0.0)
        AMReX.set_val!(sim.fields.Ez[1], 0.0)
        AMReX.set_val!(sim.fields.n[1], 1.2)
        AMReX.set_val!(sim.fields.ux[1], 0.15)
        AMReX.set_val!(sim.fields.uy[1], -0.1)
        AMReX.set_val!(sim.fields.uz[1], 0.05)

        # Uniform B gives zero dissipation
        AMReX.set_val!(sim.fields.Bx[1], 0.7)
        AMReX.set_val!(sim.fields.By[1], -0.4)
        AMReX.set_val!(sim.fields.Bz[1], 0.9)
        faraday_glm_rhs!(
            sim.fields, sim.basis_f64, sim.grid, 0;
            upwind_fields = true, upwind_mode = :sensor, upwind_floor = 0.1,
        )
        sx0, sy0, sz0, ed0 = _integrate_mf_and_energy(
            sim.fields.rhs_Bx[1], sim.fields.rhs_By[1], sim.fields.rhs_Bz[1],
            sim.fields.Bx[1], sim.fields.By[1], sim.fields.Bz[1],
            sim.basis_f64, sim.grid, Val(ND),
        )
        @test max(abs(sx0), abs(sy0), abs(sz0), abs(ed0)) < 1.0e-13

        # Discontinuous/noisy B: conservative & strictly energy-dissipative
        AMReX.each_fab(sim.fields.By[1]; tiling = false) do mfi, vbx, by_a
            bx_a = AMReX.array4(sim.fields.Bx[1], mfi)
            bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            P = sim.grid.P
            for k in rz, j in ry, i in rx
                for c in 1:(P^ND)
                    s = sin(1.3 * i + 0.7 * j + 1.1 * k + 2.3 * c)
                    t = cos(0.9 * i - 1.5 * j + 0.5 * k + 1.9 * c)
                    if ND >= 2
                        bx_a[i, j, k, c] = 0.5 * s + 0.2 * t
                    end
                    by_a[i, j, k, c] = -0.4 * s + 0.6 * t
                    bz_a[i, j, k, c] = 0.3 * s - 0.5 * t
                end
            end
        end
        faraday_glm_rhs!(
            sim.fields, sim.basis_f64, sim.grid, 0;
            upwind_fields = true, upwind_mode = :sensor, upwind_floor = 0.1,
        )
        sx, sy, sz, ed = _integrate_mf_and_energy(
            sim.fields.rhs_Bx[1], sim.fields.rhs_By[1], sim.fields.rhs_Bz[1],
            sim.fields.Bx[1], sim.fields.By[1], sim.fields.Bz[1],
            sim.basis_f64, sim.grid, Val(ND),
        )
        @test abs(sx) < 1.0e-13
        @test abs(sy) < 1.0e-13
        @test abs(sz) < 1.0e-13
        @test ed < -1.0e-3
    end

    # Transverse-only action in 2D: x-dependent Bx(x) with By = Bz = 0 has rBx == 0
    sim_t = Simulation(;
        dim = 2, N_cells = (6, 4), x_bounds = ((0.0, 2π), (0.0, 2π)),
        Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 3, Pv = 2, max_grid_size = 8, periodic = (true, true),
        ch = 0.0, upwind_fields = true, upwind_mode = :sensor, upwind_floor = 0.1,
    )
    AMReX.set_val!(sim_t.fields.By[1], 0.0)
    AMReX.set_val!(sim_t.fields.Bz[1], 0.0)
    AMReX.each_fab(sim_t.fields.Bx[1]; tiling = false) do _, vbx, bx_a
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, ay in 1:3, ax in 1:3
            bx_a[i, j, k, node_index_2d(ax, ay, 3)] = (iseven(i) ? 1.0 : -1.0) + 0.3 * (ax - 2)
        end
    end
    faraday_glm_rhs!(
        sim_t.fields, sim_t.basis_f64, sim_t.grid, 0;
        upwind_fields = true, upwind_mode = :sensor, upwind_floor = 0.1,
    )
    max_rbx = 0.0
    AMReX.each_fab(sim_t.fields.rhs_Bx[1]; tiling = false) do _, vbx, rbx_a
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx, c in 1:9
            max_rbx = max(max_rbx, abs(rbx_a[i, j, k, c]))
        end
    end
    @test max_rbx == 0.0

    # Scale-selectivity: high-mode element noise produces stronger damping than smooth low mode
    function _sensor_dissipation(high_mode::Bool)
        sim_s = Simulation(;
            dim = 2, N_cells = (8, 4), x_bounds = ((0.0, 2π), (0.0, 2π)),
            Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            P = 4, Pv = 2, max_grid_size = 8, periodic = (true, true),
            ch = 0.0, upwind_fields = true, upwind_mode = :sensor, upwind_floor = 0.1,
        )
        AMReX.set_val!(sim_s.fields.n[1], 1.0)
        AMReX.set_val!(sim_s.fields.Bx[1], 1.0)
        AMReX.set_val!(sim_s.fields.By[1], 0.0)
        geom = AMReX.geometry(sim_s.grid, 0)
        dx = AMReX.cell_sizes(geom)
        ξ = sim_s.basis_f64.ξ
        AMReX.each_fab(sim_s.fields.Bz[1]; tiling = false) do _, vbx, bz_a
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, ay in 1:4, ax in 1:4
                c = node_index_2d(ax, ay, 4)
                x = (i + 0.5 * (ξ[ax] + 1.0)) * dx[1]
                bz_a[i, j, k, c] = high_mode ? ((iseven(ax) ? 1.0 : -1.0) * (iseven(i) ? 1.0 : -1.0)) : sin(x)
            end
        end
        faraday_glm_rhs!(
            sim_s.fields, sim_s.basis_f64, sim_s.grid, 0;
            upwind_fields = true, upwind_mode = :sensor, upwind_floor = 0.1,
        )
        _, _, _, ed = _integrate_mf_and_energy(
            sim_s.fields.rhs_Bx[1], sim_s.fields.rhs_By[1], sim_s.fields.rhs_Bz[1],
            sim_s.fields.Bx[1], sim_s.fields.By[1], sim_s.fields.Bz[1],
            sim_s.basis_f64, sim_s.grid, Val(2),
        )
        return -ed
    end
    @test _sensor_dissipation(true) > 20.0 * _sensor_dissipation(false)

    # compute_faraday_nsub for :sensor mode matches LingXiaoBoltz formula and scales with upwind_alpha_w
    sim_sn0 = Simulation(;
        dim = 2, N_cells = (4, 4), x_bounds = ((-2.0, 2.0), (-2.0, 2.0)),
        Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 3, Pv = 2, max_grid_size = 8, periodic = (true, true),
        upwind_fields = true, upwind_mode = :sensor, upwind_alpha_w = 0.0,
    )
    AMReX.set_val!(sim_sn0.fields.Bx[1], 1.0)
    AMReX.set_val!(sim_sn0.fields.n[1], 1.0)
    sim_snw = Simulation(;
        dim = 2, N_cells = (4, 4), x_bounds = ((-2.0, 2.0), (-2.0, 2.0)),
        Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        P = 3, Pv = 2, max_grid_size = 8, periodic = (true, true),
        upwind_fields = true, upwind_mode = :sensor, upwind_alpha_w = 2.0,
    )
    AMReX.set_val!(sim_snw.fields.Bx[1], 1.0)
    AMReX.set_val!(sim_snw.fields.n[1], 1.0)
    ns0 = compute_faraday_nsub(sim_sn0, 0.2)
    nsw = compute_faraday_nsub(sim_snw, 0.2)
    @test iseven(ns0) && ns0 >= 2
    @test nsw > ns0
end
