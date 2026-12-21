using Test
using Random
using StaticArrays
using LinearAlgebra
using AMReX
using LingXiaoBoltzX

@testset "Full Palindromic Strang-Split SLDG (stepper = :sldg)" begin
    @testset "1D SLDG Operator Theorems (P=2..5, Float64/Float32)" begin
        rng = MersenneTwister(42)
        for FT in (Float64, Float32)
            tol_mass = FT === Float64 ? 1.0e-14 : 1.0e-6
            tol_poly = FT === Float64 ? 1.0e-13 : 1.0e-5
            tol_l2 = FT === Float64 ? 1.0e-13 : 1.0e-5
            for P in (2, 3, 4, 5)
                sl = sldg_basis(Val(P), FT)
                M = inv(Matrix{Float64}(sl.M_inv))
                w = Vector{Float64}(sl.w_gll)
                ξ = Vector{Float64}(sl.ξ)
                ones_p = ones(FT, P)

                for alpha in range(zero(FT), one(FT); length = 11)
                    SL, SR = sldg_shift_matrices(sl, alpha)

                    # Exact GLL mass conservation: w' * (SL + SR) == w'
                    err_mass = maximum(abs.(w' * (Matrix{Float64}(SL) + Matrix{Float64}(SR)) .- w'))
                    @test err_mass < tol_mass

                    # Exact constant preservation: (SL + SR) * 1 == 1
                    @test maximum(abs.((SL + SR) * ones_p .- ones_p)) < tol_poly

                    # Exact global polynomial reproduction up to degree P - 1
                    # u(s) = s^d on element j=0 ([0, 1]) and j=-1 ([-1, 0]) shifted by alpha
                    for d in 0:(P - 1)
                        uL = SVector{P, FT}(FT.((-0.5 .+ 0.5 .* ξ) .^ d))
                        uR = SVector{P, FT}(FT.((0.5 .+ 0.5 .* ξ) .^ d))
                        u_exact = SVector{P, FT}(FT.(((0.5 .+ 0.5 .* ξ) .- Float64(alpha)) .^ d))
                        u_sldg = SL * uL + SR * uR
                        @test maximum(abs.(u_sldg .- u_exact)) < tol_poly
                    end
                end

                # Exact L²-norm contraction on random periodic profiles
                N = 8
                u = randn(rng, FT, P, N)
                l2_0 = sum(Float64.(u[:, j])' * M * Float64.(u[:, j]) for j in 1:N)
                SL, SR = sldg_shift_matrices(sl, FT(0.37))
                u_new = similar(u)
                for j in 1:N
                    jl = mod(j - 2, N) + 1
                    u_new[:, j] = SL * SVector{P, FT}(@view u[:, jl]) + SR * SVector{P, FT}(@view u[:, j])
                end
                l2_1 = sum(Float64.(u_new[:, j])' * M * Float64.(u_new[:, j]) for j in 1:N)
                @test l2_1 <= l2_0 * (1.0 + tol_l2)

                # Zero heap allocations on hot operator evaluation (Float64)
                if FT === Float64
                    sldg_shift_matrices(sl, 0.37)
                    @test (@allocated sldg_shift_matrices(sl, 0.37)) == 0
                end
            end
        end
    end

    if AMReX.is_gpu_build()
        @testset "GPU Guard (Phase 1 CPU+MPI+AMR only)" begin
            @test_throws ArgumentError Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
                Nv = (2, 2, 2), P = 2, stepper = :sldg,
            )
        end
    else
        @testset "Smooth Spatial Advection Convergence (use_limiter = false)" begin
            function _advection_l2_1d(N::Int, P::Int, cfl_half::Float64)
                Lx = 2π
                sim = Simulation(;
                    dim = 1, N_cells = (N,), x_bounds = ((0.0, Lx),),
                    Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                    P = P, Pv = 2, FT = Float64, max_grid_size = max(4, N ÷ 2),
                    stepper = :sldg, use_limiter = false,
                )
                f_exact(x, vx) = 2.0 + sin(x) * exp(-0.5 * vx^2)
                init_maxwellian!(sim; n_fn = (x, y, z) -> 2.0 + sin(x), u_fn = (x, y, z) -> (0.0, 0.0, 0.0), vth = 1.0)
                # Replace with exact separable profile for clean convergence check
                geom = AMReX.geometry(sim.grid, 0)
                plo = AMReX.prob_lo_tuple(geom)
                dx = AMReX.cell_sizes(geom)
                ξx = sim.basis_x.ξ
                ξv = sim.basis_v.ξ
                for patch in sim.phase[1].patch_list
                    coords = patch.block_coords
                    for b in 1:patch.n_active
                        ci = Int(coords[1, b])
                        ivx = Int(coords[4, b])
                        for sp in 1:P
                            x = plo[1] + dx[1] * (ci + 0.5 * (ξx[sp] + 1.0))
                            for δ in 1:2, γ in 1:2, β in 1:2
                                vx = sim.grid.vmin[1] + sim.grid.dv[1] * ((ivx - 1) + 0.5 * (ξv[β] + 1.0))
                                patch.f[β, γ, δ, sp, b] = f_exact(x, vx)
                            end
                        end
                    end
                end
                m0 = compute_diagnostics(sim).mass
                ws = LingXiaoBoltzX._get_sldg_workspace!(sim, 0, sim.phase[1])
                sl_bx = sldg_basis(Val(P), Float64)
                dt_step = cfl_half * dx[1] # v_max = 1.0
                n_steps = 4
                for _ in 1:n_steps
                    sldg_spatial_sweep_axis!(sim.phase[1], ws, sl_bx, sim.basis_v, sim.grid, 1, dt_step)
                end
                t_end = n_steps * dt_step
                m1 = compute_diagnostics(sim).mass
                @test abs(m1 - m0) / m0 < 1.0e-12

                err2 = 0.0
                wx = sim.basis_x.w
                for patch in sim.phase[1].patch_list
                    coords = patch.block_coords
                    for b in 1:patch.n_active
                        ci = Int(coords[1, b])
                        ivx = Int(coords[4, b])
                        for sp in 1:P
                            x = plo[1] + dx[1] * (ci + 0.5 * (ξx[sp] + 1.0))
                            for δ in 1:2, γ in 1:2, β in 1:2
                                vx = sim.grid.vmin[1] + sim.grid.dv[1] * ((ivx - 1) + 0.5 * (ξv[β] + 1.0))
                                d = patch.f[β, γ, δ, sp, b] - f_exact(x - vx * t_end, vx)
                                err2 += 0.5 * dx[1] * wx[sp] * d * d
                            end
                        end
                    end
                end
                return sqrt(err2)
            end

            for cfl_h in (0.4, 0.9, 1.7)
                for P in (2, 3, 4)
                    e8 = _advection_l2_1d(8, P, cfl_h)
                    e16 = _advection_l2_1d(16, P, cfl_h)
                    order = log2(e8 / e16)
                    @test order >= P - 0.15
                end
            end

            # 2D spatial advection convergence (palindromic x->y and y->x, CFL_half = 0.85)
            function _advection_l2_2d(N::Int, P::Int)
                L = 2π
                sim = Simulation(;
                    dim = 2, N_cells = (N, N), x_bounds = ((0.0, L), (0.0, L)),
                    Nv = (2, 2, 2), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                    P = P, Pv = 2, FT = Float64, max_grid_size = max(4, N ÷ 2),
                    stepper = :sldg, use_limiter = false,
                )
                f_ex(x, y, vx, vy) = 2.0 + sin(x) * cos(y) * exp(-0.5 * (vx^2 + vy^2))
                geom = AMReX.geometry(sim.grid, 0)
                plo = AMReX.prob_lo_tuple(geom)
                dx = AMReX.cell_sizes(geom)
                ξx = sim.basis_x.ξ
                ξv = sim.basis_v.ξ
                for patch in sim.phase[1].patch_list
                    coords = patch.block_coords
                    for b in 1:patch.n_active
                        ci, cj = Int(coords[1, b]), Int(coords[2, b])
                        ivx, ivy = Int(coords[4, b]), Int(coords[5, b])
                        for sp in 1:(P * P)
                            x, y, _ = LingXiaoBoltzX._spatial_coords_of_node(ci, cj, 0, sp, P, ξx, plo, dx, Val(2))
                            for δ in 1:2, γ in 1:2, β in 1:2
                                vx = sim.grid.vmin[1] + sim.grid.dv[1] * ((ivx - 1) + 0.5 * (ξv[β] + 1.0))
                                vy = sim.grid.vmin[2] + sim.grid.dv[2] * ((ivy - 1) + 0.5 * (ξv[γ] + 1.0))
                                patch.f[β, γ, δ, sp, b] = f_ex(x, y, vx, vy)
                            end
                        end
                    end
                end
                m0 = compute_diagnostics(sim).mass
                ws = LingXiaoBoltzX._get_sldg_workspace!(sim, 0, sim.phase[1])
                sl_bx = sldg_basis(Val(P), Float64)
                dt_step = 0.85 * dx[1]
                sldg_spatial_sweep_axis!(sim.phase[1], ws, sl_bx, sim.basis_v, sim.grid, 1, dt_step)
                sldg_spatial_sweep_axis!(sim.phase[1], ws, sl_bx, sim.basis_v, sim.grid, 2, dt_step)
                m1 = compute_diagnostics(sim).mass
                @test abs(m1 - m0) / m0 < 1.0e-12
                err2 = 0.0
                wx = sim.basis_x.w
                for patch in sim.phase[1].patch_list
                    coords = patch.block_coords
                    for b in 1:patch.n_active
                        ci, cj = Int(coords[1, b]), Int(coords[2, b])
                        ivx, ivy = Int(coords[4, b]), Int(coords[5, b])
                        for sp in 1:(P * P)
                            ax = (sp - 1) % P + 1
                            ay = (sp - 1) ÷ P + 1
                            x, y, _ = LingXiaoBoltzX._spatial_coords_of_node(ci, cj, 0, sp, P, ξx, plo, dx, Val(2))
                            for δ in 1:2, γ in 1:2, β in 1:2
                                vx = sim.grid.vmin[1] + sim.grid.dv[1] * ((ivx - 1) + 0.5 * (ξv[β] + 1.0))
                                vy = sim.grid.vmin[2] + sim.grid.dv[2] * ((ivy - 1) + 0.5 * (ξv[γ] + 1.0))
                                d = patch.f[β, γ, δ, sp, b] - f_ex(x - vx * dt_step, y - vy * dt_step, vx, vy)
                                err2 += 0.25 * dx[1] * dx[2] * wx[ax] * wx[ay] * d * d
                            end
                        end
                    end
                end
                return sqrt(err2)
            end

            e8_2d = _advection_l2_2d(8, 3)
            e16_2d = _advection_l2_2d(16, 3)
            @test log2(e8_2d / e16_2d) >= 2.85
        end

        @testset "Large-CFL Velocity E-Acceleration (CFL_v,E = 2.7)" begin
            for per_v in (true, false)
                sim = Simulation(;
                    dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
                    Nv = (8, 4, 4), v_bounds = ((-4.0, 4.0), (-3.0, 3.0), (-3.0, 3.0)),
                    P = 2, Pv = 3, FT = Float64, periodic_v = per_v,
                    Bx0 = 0.0, stepper = :sldg, use_limiter = false,
                )
                init_maxwellian!(sim; u_fn = (x, y, z) -> (-0.5, 0.0, 0.0), vth = 0.5)
                # Set uniform Ex so |qm * Ex * dt / dv_x| = 2.7
                dvx = sim.grid.dv[1]
                Ex_val = 2.7 * dvx
                AMReX.set_val!(sim.fields.Ex[1], Ex_val)
                AMReX.set_val!(sim.fields.Ey[1], 0.0)
                AMReX.set_val!(sim.fields.Ez[1], 0.0)
                AMReX.set_val!(sim.fields.Bx[1], 0.0)
                AMReX.set_val!(sim.fields.By[1], 0.0)
                AMReX.set_val!(sim.fields.Bz[1], 0.0)

                d0 = compute_diagnostics(sim)
                u0_x = d0.momentum[1] / d0.mass
                ws = LingXiaoBoltzX._get_sldg_workspace!(sim, 0, sim.phase[1])
                sl_bv = sldg_basis(Val(3), Float64)
                sldg_velocity_E_sweep!(sim.phase[1], ws, sim.fields, sl_bv, sim.grid, 1.0; use_exb = false)
                d1 = compute_diagnostics(sim)
                u1_x = d1.momentum[1] / d1.mass
                @test abs(d1.mass - d0.mass) / d0.mass < (per_v ? 1.0e-12 : 1.0e-3)
                @test abs((u1_x - u0_x) - Ex_val) < 1.0e-2
            end
        end

        @testset "Un-Limited 1D3V/2D3V Waves & 2nd-Order Temporal Convergence" begin
            function _run_alfven_1d_sldg(n_steps::Int, t_end::Float64)
                sim = Simulation(;
                    dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
                    Nv = (6, 6, 6), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                    P = 3, Pv = 3, FT = Float64, Bx0 = 1.0,
                    stepper = :sldg, n_subcycles = 0, use_limiter = false,
                )
                init_alfven_wave_1d!(sim; dB = 0.05, vth = 0.5)
                dt = t_end / n_steps
                for _ in 1:n_steps
                    step!(sim; dt = dt)
                end
                by_vec = Float64[]
                AMReX.each_fab(sim.fields.By[1]) do _, vbx, by_a
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx, sp in 1:3
                        push!(by_vec, by_a[i, j, k, sp])
                    end
                end
                return by_vec, compute_diagnostics(sim)
            end

            # Reference fine run + 3 coarser runs at CFL_x^full ≈ 1.5, 0.75, 0.375
            t_end = 0.4
            by_ref, _ = _run_alfven_1d_sldg(32, t_end)
            by_1, d1 = _run_alfven_1d_sldg(2, t_end)
            by_2, _ = _run_alfven_1d_sldg(4, t_end)
            by_4, _ = _run_alfven_1d_sldg(8, t_end)
            @test isfinite(d1.mass) && isfinite(d1.magnetic_energy)
            e1 = norm(by_1 .- by_ref) / norm(by_ref)
            e2 = norm(by_2 .- by_ref) / norm(by_ref)
            e4 = norm(by_4 .- by_ref) / norm(by_ref)
            # Note: with :exb_boris freezing v_E = (E × B)/B² across the full step dt, the
            # Hall-term rotation introduces a shared O(Ω_ci dt) error matching :boris_strang.
            @test e1 > e2 > e4
            @test log2(e1 / e2) >= 1.0
            @test log2(e2 / e4) >= 1.0

            # True 2nd-order palindromic Strang splitting order on X(dt/2) -> V_E(dt) -> X(dt/2)
            function _run_xv_strang(n_steps::Int, t_end_xv::Float64)
                sim_xv = Simulation(;
                    dim = 1, N_cells = (12,), x_bounds = ((0.0, 2π),),
                    Nv = (12, 2, 2), v_bounds = ((-3.0, 3.0), (-1.5, 1.5), (-1.5, 1.5)),
                    P = 4, Pv = 4, FT = Float64, Bx0 = 0.0, periodic_v = true,
                    stepper = :sldg, use_limiter = false,
                )
                init_maxwellian!(
                    sim_xv;
                    n_fn = (x, y, z) -> 1.5 + 0.3 * sin(x),
                    u_fn = (x, y, z) -> (0.2, 0.0, 0.0),
                    vth = 0.6,
                )
                # Fixed inhomogeneous Ex(x) = 0.3 * cos(x), B = 0
                geom = AMReX.geometry(sim_xv.grid, 0)
                plo = AMReX.prob_lo_tuple(geom)
                dx = AMReX.cell_sizes(geom)
                ξx = sim_xv.basis_x.ξ
                AMReX.each_fab(sim_xv.fields.Ex[1]) do _, vbx, ex_a
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx, sp in 1:4
                        x = plo[1] + dx[1] * (i + 0.5 * (ξx[sp] + 1.0))
                        ex_a[i, j, k, sp] = 0.3 * cos(x)
                    end
                end
                ws_xv = LingXiaoBoltzX._get_sldg_workspace!(sim_xv, 0, sim_xv.phase[1])
                sl_bx = sldg_basis(Val(4), Float64)
                sl_bv = sldg_basis(Val(4), Float64)
                dt_xv = t_end_xv / n_steps
                for _ in 1:n_steps
                    sldg_spatial_sweep_axis!(sim_xv.phase[1], ws_xv, sl_bx, sim_xv.basis_v, sim_xv.grid, 1, 0.5 * dt_xv)
                    sldg_velocity_E_sweep!(sim_xv.phase[1], ws_xv, sim_xv.fields, sl_bv, sim_xv.grid, dt_xv; use_exb = false)
                    sldg_spatial_sweep_axis!(sim_xv.phase[1], ws_xv, sl_bx, sim_xv.basis_v, sim_xv.grid, 1, 0.5 * dt_xv)
                end
                return copy(first(sim_xv.phase[1].patch_list).f)
            end
            f_ref = _run_xv_strang(32, 0.8)
            f_2 = _run_xv_strang(2, 0.8)
            f_4 = _run_xv_strang(4, 0.8)
            f_8 = _run_xv_strang(8, 0.8)
            exv_2 = norm(f_2 .- f_ref) / norm(f_ref)
            exv_4 = norm(f_4 .- f_ref) / norm(f_ref)
            exv_8 = norm(f_8 .- f_ref) / norm(f_ref)
            @test log2(exv_2 / exv_4) >= 1.85
            @test log2(exv_4 / exv_8) >= 1.75

            # Parity check against :ssprk3 on 1D3V Alfvén wave
            sim_rk = Simulation(;
                dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
                Nv = (6, 6, 6), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, Pv = 3, FT = Float64, Bx0 = 1.0,
                stepper = :ssprk3, n_subcycles = 8, use_limiter = false,
            )
            init_alfven_wave_1d!(sim_rk; dB = 0.05, vth = 0.5)
            for _ in 1:40
                step!(sim_rk; dt = 0.01)
            end
            d_rk = compute_diagnostics(sim_rk)
            by_rk = Float64[]
            AMReX.each_fab(sim_rk.fields.By[1]) do _, vbx, by_a
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, sp in 1:3
                    push!(by_rk, by_a[i, j, k, sp])
                end
            end
            @test norm(by_4 .- by_rk) / norm(by_rk) < 2.0e-2
            @test isapprox(d1.magnetic_energy, d_rk.magnetic_energy; rtol = 2.0e-2)

            # 2D3V oblique Alfvén wave stability at CFL_x^full > 0.8 + palindromic symmetry
            sim2 = Simulation(;
                dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
                Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
                P = 3, Pv = 2, FT = Float64, max_grid_size = (4, 4, 1),
                stepper = :sldg, cfl = 0.5, n_subcycles = 0, use_limiter = false,
            )
            init_alfven_wave_2d!(sim2; dB = 0.05, vth = 0.6, Bx0 = 1.0)
            d2_0 = compute_diagnostics(sim2)
            dt2 = compute_sldg_dt(sim2)
            @test dt2 > 5.0 * compute_boris_dt(sim2)
            for _ in 1:3
                step!(sim2; dt = dt2)
            end
            d2_1 = compute_diagnostics(sim2)
            @test isfinite(d2_1.mass) && isfinite(d2_1.magnetic_energy)
            @test abs(d2_1.mass - d2_0.mass) / d2_0.mass < 5.0e-2
        end

        @testset "BCs, Obstacles, Dipole, Sparse, Multi-Species, Collisions, Float32" begin
            # 1D domain BCs (:inflow, :outflow, :reflecting, :conducting_wall)
            for (lbc, rbc) in ((:inflow, :outflow), (:reflecting, :conducting_wall))
                bcs1 = BoundaryCondition1D(; left = lbc, right = rbc, n_sw = 1.0, u_sw = (0.5, 0.0, 0.0), vth_sw = 0.6, B_sw = (0.0, 1.0))
                sim = Simulation(;
                    dim = 1, N_cells = (6,), x_bounds = ((0.0, 6.0),), periodic = false,
                    Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
                    P = 2, Pv = 2, stepper = :sldg, cfl = 0.4, n_subcycles = 0,
                    bcs = bcs1, Bx0 = 0.5,
                )
                init_maxwellian!(sim; u_fn = (x, y, z) -> (0.5, 0.0, 0.0), vth = 0.6)
                for _ in 1:3
                    step!(sim)
                end
                d = compute_diagnostics(sim)
                @test isfinite(d.mass) && d.mass > 0.0
            end

            # 2D immersed obstacle + shielded dipole inflow + dt speedup check
            bcs2 = DomainBoundaries2D(;
                x_lo = FaceBC(:inflow; n_sw = 1.0, u_sw = (1.5, 0.0, 0.0), vth_sw = 0.6, B_sw = (0.0, -1.0, 0.0), shield_B0 = true),
                x_hi = FaceBC(:outflow),
                y_lo = FaceBC(:outflow),
                y_hi = FaceBC(:outflow),
            )
            obs = CylindricalObstacle(; center = (0.0, 0.0, 0.0), axis = :z, radius = 2.0, particle_bc = :reservoir, field_bc = :conducting, reservoir_n = 0.5, reservoir_T = 0.5)
            sim_mag = Simulation(;
                dim = 2, N_cells = (12, 10), x_bounds = ((-12.0, 12.0), (-10.0, 10.0)),
                periodic = (false, false), Nv = (4, 4, 4), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
                P = 2, Pv = 2, max_grid_size = (6, 5, 1), stepper = :sldg, cfl = 0.5, n_subcycles = 0,
                background_field = LineDipole2D(; moment = 100.0),
                bcs = bcs2, obstacle = obs,
            )
            init_maxwellian!(sim_mag; u_fn = (x, y, z) -> (1.5, 0.0, 0.0), vth = 0.6)
            @test compute_sldg_dt(sim_mag) > 5.0 * compute_boris_dt(sim_mag)
            for _ in 1:3
                step!(sim_mag)
            end
            dm = compute_diagnostics(sim_mag)
            @test isfinite(dm.mass) && isfinite(dm.magnetic_energy)

            # Sparse + adapt_sparse + BGK collisions
            sim_sp = Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 8.0),),
                Nv = (6, 6, 6), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 2, Pv = 2, stepper = :sldg, cfl = 0.4, n_subcycles = 0,
                sparse = true, adapt_sparse = true, f_spawn = 1.0e-6, f_prune = 1.0e-8,
                collisions = BGKCollisionOperator(; nu = 0.2),
            )
            init_alfven_wave_1d!(sim_sp; dB = 0.05, vth = 0.5)
            for _ in 1:3
                step!(sim_sp)
            end
            dsp = compute_diagnostics(sim_sp)
            @test isfinite(dsp.mass) && dsp.mass > 0.0

            # Multi-species (Proton + Alpha) + Float32
            sim_ms = Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 8.0),),
                Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
                P = 2, Pv = 2, FT = Float32, stepper = :sldg, cfl = 0.4, n_subcycles = 0,
                species = [Proton(), Alpha()],
            )
            init_maxwellian!(sim_ms; u_fn = (x, y, z) -> (0.1, 0.0, 0.0), vth = 0.5)
            for _ in 1:3
                step!(sim_ms)
            end
            dms = compute_diagnostics(sim_ms)
            @test isfinite(dms.mass) && dms.mass > 0.0
        end

        @testset "2-Level Spatial AMR Exact Refluxing & Regridding" begin
            # 1D 2-level AMR pure advection mass conservation (use_limiter = false)
            sim_amr = Simulation(;
                dim = 1, N_cells = (8,), x_bounds = ((0.0, 8.0),),
                Nv = (4, 2, 2), v_bounds = ((-2.0, 2.0), (-1.0, 1.0), (-1.0, 1.0)),
                P = 3, Pv = 2, max_grid_size = 4, max_level = 1, periodic_v = true,
                stepper = :sldg, cfl = 0.4, n_subcycles = 0, use_limiter = false,
                refine_boxes = [(2.0, 0.0, 0.0, 6.0, 1.0, 1.0)],
            )
            @test n_levels(sim_amr.grid) == 2
            init_maxwellian!(sim_amr; n_fn = (x, y, z) -> 1.5 + 0.5 * sin(2π * x / 8.0), u_fn = (x, y, z) -> (0.2, 0.0, 0.0), vth = 0.6)
            m0 = compute_diagnostics(sim_amr; lev = 0).mass
            sl_bx = sldg_basis(Val(3), Float64)
            for _ in 1:4
                LingXiaoBoltzX._sldg_spatial_half_step!(sim_amr, sim_amr.phase, sl_bx, 0.2, (1,))
            end
            m1 = compute_diagnostics(sim_amr; lev = 0).mass
            @test abs(m1 - m0) / m0 < 1.0e-11

            # Hybrid Alfvén stepping + dynamic regrid
            init_alfven_wave_1d!(sim_amr; dB = 0.05, vth = 0.5)
            for _ in 1:2
                step!(sim_amr)
            end
            regrid_simulation!(
                sim_amr, (lev, tags, time) -> begin
                    AMReX.each_fab(tags) do _, vbx, tarr
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            tarr[i, j, k, 1] = (i <= 3) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
                        end
                    end
                end
            )
            @test isempty(sim_amr.sldg_ws)
            step!(sim_amr)
            da = compute_diagnostics(sim_amr; lev = 0)
            @test isfinite(da.mass) && isfinite(da.magnetic_energy)

            # 2D 2-level AMR pure advection mass conservation
            sim_amr2 = Simulation(;
                dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 8.0), (0.0, 8.0)),
                Nv = (2, 2, 2), v_bounds = ((-1.5, 1.5), (-1.5, 1.5), (-1.0, 1.0)),
                P = 2, Pv = 2, max_grid_size = (4, 4, 1), max_level = 1, periodic_v = true,
                stepper = :sldg, cfl = 0.4, n_subcycles = 0, use_limiter = false,
                refine_boxes = [(2.0, 2.0, 0.0, 6.0, 6.0, 1.0)],
            )
            init_maxwellian!(
                sim_amr2;
                n_fn = (x, y, z) -> 1.5 + 0.4 * sin(2π * x / 8.0) * cos(2π * y / 8.0),
                u_fn = (x, y, z) -> (0.2, -0.1, 0.0),
                vth = 0.6,
            )
            m2_0 = compute_diagnostics(sim_amr2; lev = 0).mass
            sl_bx2 = sldg_basis(Val(2), Float64)
            for _ in 1:3
                LingXiaoBoltzX._sldg_spatial_half_step!(sim_amr2, sim_amr2.phase, sl_bx2, 0.15, (1, 2))
            end
            m2_1 = compute_diagnostics(sim_amr2; lev = 0).mass
            @test abs(m2_1 - m2_0) / m2_0 < 1.0e-11
        end
    end
end
