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
