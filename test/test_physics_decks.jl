using Test
using AMReX
using LingXiaoBoltzX

# Helper: extract fundamental Fourier mode k = 2π/L of a 1D MultiFab field
function _mode1_complex(mf::AMReX.JlMultiFab, basis::GLLBasis{P, Float64}, grid::DGGrid{1}) where {P}
    L = grid.prob_hi[1] - grid.prob_lo[1]
    k = 2π / L
    dx = AMReX.cell_sizes(grid, 0)[1]
    ξ = basis.ξ; w = basis.w
    re_s = 0.0; im_s = 0.0
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for i in rx, a in 1:P
            x = dx * (i + 0.5 * (ξ[a] + 1.0))
            wt = w[a] * 0.5 * dx
            val = arr[i, 0, 0, a]
            re_s += val * cos(k * x) * wt
            im_s -= val * sin(k * x) * wt
        end
    end
    return complex(2.0 * re_s / L, 2.0 * im_s / L)
end

@testset "Milestone 4: Linear Physics Verification Decks (Resistive, IAW, Whistler, PCAI, Landau)" begin
    @testset "1. Resistive Magnetic Diffusion Deck (γ = -η k²)" begin
        L = 10.0; k = 2π / L; eta = 0.05; amp = 1.0e-3
        sim = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 4, Bx0 = 0.0, eta = eta, use_limiter = false, n_subcycles = 8,
        )
        # Pure resistive diffusion with static ions (u=0, Bx=0)
        init_maxwellian!(sim; B_fn = (x, y, z) -> (0.0, amp * cos(k * x), 0.0), vth = 0.5)
        a0 = abs(_mode1_complex(sim.fields.By[1], sim.basis_f64, sim.grid))
        # Advance purely via Faraday-Ohm resistive subcycling over T = 5.0
        T = 5.0
        solve_fields_subcycled!(sim.fields, sim.basis_f64, sim.grid, T, 0; n_sub = 50, eta = eta)
        a1 = abs(_mode1_complex(sim.fields.By[1], sim.basis_f64, sim.grid))
        gamma_meas = log(a1 / a0) / T
        gamma_exact = -eta * k^2
        @test abs(gamma_meas - gamma_exact) / abs(gamma_exact) < 0.02
    end

    @testset "2. Ion Acoustic Wave (IAW) Isothermal vs Adiabatic Sound Speed" begin
        L = 16.0; k = 2π / L; Te = 1.0; Ti = 0.04; amp = 0.02
        function run_iaw(model::Symbol)
            sim = Simulation(;
                dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
                Nv = (6, 2, 2), v_bounds = ((-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5)),
                P = 3, Bx0 = 0.0, Te = Te, gamma_e = 5 / 3, electron_model = model,
                use_limiter = false, n_subcycles = 2,
            )
            vth = sqrt(Ti)
            init_maxwellian!(sim; n_fn = (x, y, z) -> 1.0 + amp * cos(k * x), vth = vth)
            # Measure oscillation frequency from first zero-crossing of Re(n_k(t))
            dt = 0.05
            t_prev = 0.0
            r_prev = real(_mode1_complex(sim.fields.n[1], sim.basis_f64, sim.grid))
            t_zero = NaN
            for step_i in 1:120
                step!(sim; dt = dt)
                r_cur = real(_mode1_complex(sim.fields.n[1], sim.basis_f64, sim.grid))
                if r_prev > 0.0 && r_cur <= 0.0
                    t_zero = t_prev + dt * r_prev / (r_prev - r_cur)
                    break
                end
                t_prev = sim.t
                r_prev = r_cur
            end
            return (π / 2) / t_zero  # ω = (π/2) / t_quarter_period
        end
        ω_iso = run_iaw(:isothermal)
        ω_adi = run_iaw(:adiabatic)
        @test abs(ω_iso / k - sqrt(Te + 3 * Ti)) / sqrt(Te + 3 * Ti) < 0.12
        @test abs(ω_adi / ω_iso - sqrt((5 / 3 * Te + 3 * Ti) / (Te + 3 * Ti))) < 0.1
    end

    @testset "3. Hall-Whistler Dispersion & :inertial Finite-m_e Downshift" begin
        kd = 0.45; L = 2π / kd; dB = 1.0e-4
        # Exact cold-ion Hall-MHD whistler dispersion: ω = 0.5*k²/D + sqrt((0.5*k²/D)² + k²/D)
        # where D = 1 + m_e k²
        function run_whistler(model::Symbol, me::Float64)
            sim = Simulation(;
                dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
                Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                P = 4, Bx0 = 1.0, electron_model = model, electron_mass = me,
                use_limiter = false, n_subcycles = 8,
            )
            # Cold-ion static-density Hall-Whistler test: set exact uniform n = 1.0
            init_maxwellian!(sim; B_fn = (x, y, z) -> (1.0, dB * cos(kd * x), dB * sin(kd * x)), vth = 0.35)
            AMReX.set_val!(sim.fields.n[1], 1.0)
            AMReX.set_val!(sim.fields.ux[1], 0.0)
            AMReX.set_val!(sim.fields.uy[1], 0.0)
            AMReX.set_val!(sim.fields.uz[1], 0.0)
            # Measure phase rotation Δφ = angle(B_k(T) / B_k(0)) over T = 2.0 (right-hand mode)
            T = 2.0; dt = 0.05; nst = round(Int, T / dt)
            z0 = _mode1_complex(sim.fields.By[1], sim.basis_f64, sim.grid) + im * _mode1_complex(sim.fields.Bz[1], sim.basis_f64, sim.grid)
            # Track unwrapped phase
            phase = 0.0
            z_prev = z0
            for _ in 1:nst
                solve_fields_subcycled!(
                    sim.fields, sim.basis_f64, sim.grid, dt, 0;
                    n_sub = 8, electron_model = model, electron_mass = me
                )
                z_cur = _mode1_complex(sim.fields.By[1], sim.basis_f64, sim.grid) + im * _mode1_complex(sim.fields.Bz[1], sim.basis_f64, sim.grid)
                phase += angle(z_cur / z_prev)
                z_prev = z_cur
            end
            return abs(phase) / T
        end
        # Pure Hall whistler (static ions): ω_Hall = k² / (1 + m_e k²)
        ω_hall = run_whistler(:isothermal, 0.0)
        ω_iner = run_whistler(:inertial, 0.5)
        @test abs(ω_hall - kd^2) / (kd^2) < 0.05
        @test ω_iner < ω_hall * 0.95  # Finite electron inertia downshifts whistler frequency!
        @test abs(ω_iner - kd^2 / (1.0 + 0.5 * kd^2)) / (kd^2 / (1.0 + 0.5 * kd^2)) < 0.05
    end

    @testset "4. Electrostatic Landau Damping Deck (1D3V Vlasov-Poisson)" begin
        k = 0.5; L = 2π / k; amp = 0.02; vth = 1.0
        sim = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
            Nv = (8, 2, 2), v_bounds = ((-5.0, 5.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, Pv = 3, stepper = :poisson_rk2, use_limiter = false,
        )
        init_maxwellian!(sim; n_fn = (x, y, z) -> 1.0 + amp * cos(k * x), vth = vth)
        e0 = compute_diagnostics(sim).electric_energy
        run_simulation!(sim; t_end = 4.0, dt = 0.05)
        e1 = compute_diagnostics(sim).electric_energy
        @test isfinite(e1) && e1 < e0 * 0.5  # Clear Landau damping of electrostatic wave energy
    end

    @testset "5. PCAI (Proton Cyclotron Anisotropy Instability) Growth Deck" begin
        # FLEKS / LingXiaoBoltz PCAI parameters: kd = 2π/10.5, β_∥ = 1.0 (vth_∥ = 1/√2), T_⊥/T_∥ = 3.0
        L = 10.5; k = 2π / L; amp = 1.0e-3
        vth_par = sqrt(0.5); vth_perp = sqrt(1.5)
        sim = Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, L),),
            Nv = (6, 6, 6), v_bounds = ((-3.5, 3.5), (-5.0, 5.0), (-5.0, 5.0)),
            P = 3, Pv = 3, Bx0 = 1.0, use_limiter = false, n_subcycles = 6,
        )
        # Seed bi-Maxwellian with small transverse B perturbation
        geom = AMReX.geometry(sim.grid, 0)
        plo = AMReX.prob_lo_tuple(geom); dx = AMReX.cell_sizes(geom); ξx = sim.basis_f64.ξ
        AMReX.each_fab(sim.fields.Bx[1]) do mfi, vbx, bx_a
            by_a = AMReX.array4(sim.fields.By[1], mfi); bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for kk in rz, j in ry, i in rx, a in 1:3
                x = plo[1] + dx[1] * (i + 0.5 * (ξx[a] + 1.0))
                bx_a[i, j, kk, a] = 1.0
                by_a[i, j, kk, a] = amp * cos(k * x)
                bz_a[i, j, kk, a] = -amp * sin(k * x) # left-hand circularly polarized seed
            end
        end
        norm_bi = 1.0 / ((2π)^1.5 * vth_par * vth_perp^2)
        f_bi(x, y, z, vx, vy, vz) = norm_bi * exp(-vx^2 / (2 * vth_par^2) - (vy^2 + vz^2) / (2 * vth_perp^2))
        for p in values(sim.phase[1].patches)
            LingXiaoBoltzX._seed_patch_from_fn!(p, f_bi, sim.basis_x, sim.basis_v, sim.grid, geom)
        end
        compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid)
        compute_ohm_electric_field!(sim.fields, sim.basis_f64, sim.grid, 0)

        # Measure transverse magnetic perturbation amplitude and linear growth rate over t ∈ [15, 20]
        a0 = hypot(
            abs(_mode1_complex(sim.fields.By[1], sim.basis_f64, sim.grid)),
            abs(_mode1_complex(sim.fields.Bz[1], sim.basis_f64, sim.grid))
        )
        run_simulation!(sim; t_end = 15.0, dt = 0.05)
        a_mid = hypot(
            abs(_mode1_complex(sim.fields.By[1], sim.basis_f64, sim.grid)),
            abs(_mode1_complex(sim.fields.Bz[1], sim.basis_f64, sim.grid))
        )
        run_simulation!(sim; t_end = 20.0, dt = 0.05)
        a1 = hypot(
            abs(_mode1_complex(sim.fields.By[1], sim.basis_f64, sim.grid)),
            abs(_mode1_complex(sim.fields.Bz[1], sim.basis_f64, sim.grid))
        )
        gamma_pcai = log(a1 / a_mid) / 5.0
        # Instability amplifies transverse B mode with analytic PlasmaBO growth rate γ ≈ 0.17 Ω_i
        @test isfinite(a1) && a1 > 4.0 * a0
        @test 0.12 < gamma_pcai < 0.24
    end
end
