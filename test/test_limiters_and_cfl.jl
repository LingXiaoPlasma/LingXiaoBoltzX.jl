using Test
using StaticArrays
using LinearAlgebra
using AMReX
using LingXiaoBoltzX

@testset "Milestone 3: Advanced Limiters (:subcell, :moment_preserving) & CFL Alleviation" begin
    @testset "Limiters: :subcell and :moment_preserving" begin
        for mode in (:subcell, :moment_preserving)
            sim = Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
                Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, limiter_mode = mode,
            )
            init_alfven_wave_1d!(sim; dB = 0.05, vth = 0.5)
            # Inject small negative undershoots into one block
            p = first(values(sim.phase[1].patches))
            p.f[1, 1, 1, 1, 1] = -1.0e-3
            d_pre = compute_diagnostics(sim)
            apply_limiter!(sim.phase[1], sim.basis_x, sim.basis_v, sim.grid; mode = mode)
            d_post = compute_diagnostics(sim)
            @test d_post.f_min >= 0.0
            @test abs(d_post.mass - d_pre.mass) / d_pre.mass < 1.0e-3
            if mode === :moment_preserving
                @test abs(d_post.kinetic_energy - d_pre.kinetic_energy) / d_pre.kinetic_energy < 1.0e-3
            end
        end

        # Invalid limiter mode validation (Symbol and Val)
        sim_bad = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
            Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            P = 3,
        )
        @test_throws ArgumentError apply_limiter!(
            sim_bad.phase[1], sim_bad.basis_x, sim_bad.basis_v, sim_bad.grid;
            mode = Val(:bogus),
        )
        @test_throws ArgumentError apply_limiter!(
            sim_bad.phase[1], sim_bad.basis_x, sim_bad.basis_v, sim_bad.grid;
            mode = :bogus,
        )
    end

    @testset "Moment-Preserving Limiter Cancellation-Free Small Undershoot" begin
        sim = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, Pv = 3, limiter_mode = :moment_preserving,
        )
        # Scale Maxwellian so block f_max ≈ 8e-4, then inject a tiny undershoot
        # f_min = -2.8e-12 across the whole spatial fiber so spatial-fiber Zhang-Shu
        # cannot fix it and the shifted dual 5-moment solver must resolve it without
        # catastrophic cancellation.
        init_maxwellian!(sim; n_fn = (x, y, z) -> 3.0e-3, u_fn = (x, y, z) -> (0.2, -0.1, 0.05), vth = 0.6)
        ps = sim.phase[1]
        p = first(values(ps.patches))
        b_core = findfirst(
            b -> p.block_coords[4, b] == 2 && p.block_coords[5, b] == 2 && p.block_coords[6, b] == 2,
            1:p.n_active,
        )
        @test b_core !== nothing
        blk_max = maximum(@view p.f[:, :, :, :, b_core])
        @test 5.0e-4 < blk_max < 2.0e-3
        p.f[1, 1, 1, :, b_core] .= -2.8e-12
        wv = sim.basis_v.w
        ξv = sim.basis_v.ξ
        s_dv = SVector{3, Float64}(sim.grid.dv[1]^2, sim.grid.dv[2]^2, sim.grid.dv[3]^2)
        c0 = (s_dv[1] + s_dv[2] + s_dv[3]) / 3.0
        function _local_5_moments(arr)
            m1 = 0.0; m2 = 0.0; m3 = 0.0; m4 = 0.0; m5 = 0.0
            for δ in 1:3, γ in 1:3, β in 1:3
                wt = wv[β] * wv[γ] * wv[δ] * arr[β, γ, δ]
                m1 += wt
                m2 += wt * ξv[β]
                m3 += wt * ξv[γ]
                m4 += wt * ξv[δ]
                m5 += wt * (s_dv[1] * ξv[β]^2 + s_dv[2] * ξv[γ]^2 + s_dv[3] * ξv[δ]^2 - c0)
            end
            return SVector(m1, m2, m3, m4, m5)
        end
        m_pre = [_local_5_moments(@view p.f[:, :, :, sp, b_core]) for sp in 1:sim.grid.P]
        d_pre = compute_diagnostics(sim)
        @test d_pre.f_min < 0.0

        apply_limiter!(ps, sim.basis_x, sim.basis_v, sim.grid; mode = Val(:moment_preserving))
        d_post = compute_diagnostics(sim)
        @test d_post.f_min >= 0.0
        @test minimum(@view p.f[:, :, :, :, b_core]) >= 0.0
        for sp in 1:sim.grid.P
            m_post = _local_5_moments(@view p.f[:, :, :, sp, b_core])
            for k in 1:5
                @test abs(m_post[k] - m_pre[sp][k]) <= 1.0e-13 * max(abs(m_pre[sp][k]), m_pre[sp][1])
            end
        end
        @test abs(d_post.mass - d_pre.mass) / d_pre.mass < 1.0e-13
        for d in 1:3
            @test abs(d_post.momentum[d] - d_pre.momentum[d]) < 1.0e-15
        end
        @test abs(d_post.kinetic_energy - d_pre.kinetic_energy) / d_pre.kinetic_energy < 1.0e-13

        # Soundness check for _is_gpu_ps (concrete CPU, empty CPU, and abstract-backend CPU patch)
        @test !LingXiaoBoltzX._is_gpu_ps(ps)
        KA = LingXiaoBoltzX.KernelAbstractions
        PP_abs_be = LingXiaoBoltzX.PhasePatch{1, Float64, KA.Backend, Array{Float64, 5}, Array{Float64, 6}, Matrix{Int32}, Vector{Int}}
        f_dummy = zeros(2, 2, 2, 2, 1)
        p_abs = PP_abs_be(
            0, 0:0, 0:0, 0:0, 2, 2, (1, 1, 1), false, 1, 1, 1.5,
            f_dummy, copy(f_dummy), copy(f_dummy), zeros(Int32, 6, 1), zeros(Int32, 8, 1),
            [zeros(2, 2, 2, 1, 1, 1) for _ in 1:2], [Int[], Int[]], [1, 2], [1],
            KA.CPU(),
        )
        ps_abs_cpu = LingXiaoBoltzX.PhaseSpaceLevel{1, Float64, PP_abs_be, Nothing}(0, Dict(0 => p_abs), [p_abs], 1, nothing)
        @test !LingXiaoBoltzX._is_gpu_ps(ps_abs_cpu)
        ps_empty_cpu = LingXiaoBoltzX.PhaseSpaceLevel{1, Float64, typeof(p), Nothing}(0, Dict{Int, typeof(p)}(), typeof(p)[], 1, nothing)
        @test !LingXiaoBoltzX._is_gpu_ps(ps_empty_cpu)
    end

    @testset "Rodrigues Rotation Exact Energy Preservation" begin
        v = SVector(1.0, 2.0, -0.5)
        B = SVector(0.3, -0.4, 1.2)
        v_rot = rodrigues_rotate(v, B, 0.7)
        @test norm(v_rot) ≈ norm(v) atol = 1.0e-13
        @test dot(v_rot, B) ≈ dot(v, B) atol = 1.0e-13
    end

    @testset "CFL Alleviation Steppers: :imex_ark2, :lts, :boris_strang" begin
        for st in (:imex_ark2, :lts, :boris_strang)
            sim = Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 8.0),),
                Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
                P = 3, stepper = st, Bx0 = 1.0, n_subcycles = 4, r_core = 1.2,
            )
            init_alfven_wave_1d!(sim; dB = 0.05, vth = 0.5)
            d0 = compute_diagnostics(sim)
            for _ in 1:3
                step!(sim; dt = 0.02)
            end
            d1 = compute_diagnostics(sim)
            @test isfinite(d1.mass) && isfinite(d1.magnetic_energy)
            @test abs(d1.mass - d0.mass) / d0.mass < 5.0e-2
        end

        # Regression check for :imex_ark2 with split static background field (has_B0 == true)
        sim_imex_b0 = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 8.0),),
            Nv = (4, 4, 4), v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            P = 3, stepper = :imex_ark2, Bx0 = 0.0,
            background_field = UniformBackgroundField(1.0, 0.0, 0.0),
            n_subcycles = 4, r_core = 1.2,
        )
        init_alfven_wave_1d!(sim_imex_b0; dB = 0.05, vth = 0.5)
        for _ in 1:2
            step!(sim_imex_b0; dt = 0.02)
        end
        d_b0 = compute_diagnostics(sim_imex_b0)
        @test isfinite(d_b0.mass) && isfinite(d_b0.magnetic_energy)
    end

    @testset "M3B.2: Limiters Conservation/Zero-Alloc & 2nd-Order Convergence (:lts, ARS(2,2,2))" begin
        # 1. Subcell & moment-preserving exact 5-moment conservation + 0 allocs
        for mode in (:subcell, :moment_preserving)
            sim = Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
                Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, Pv = 3, limiter_mode = mode,
            )
            init_alfven_wave_1d!(sim; dB = 0.05, vth = 0.6)
            ps = sim.phase[1]
            p = first(values(ps.patches))
            b_core = findfirst(b -> p.block_coords[4, b] == 2 && p.block_coords[5, b] == 2 && p.block_coords[6, b] == 2, 1:p.n_active)
            p.f[2, 2, 2, 1, b_core] = -2.0e-4
            d_pre = compute_diagnostics(sim)
            apply_limiter!(ps, sim.basis_x, sim.basis_v, sim.grid; mode = mode)
            d_post = compute_diagnostics(sim)
            @test d_post.f_min >= 0.0
            @test abs(d_post.mass - d_pre.mass) / d_pre.mass < 1.0e-12
            if mode === :moment_preserving
                @test abs(d_post.kinetic_energy - d_pre.kinetic_energy) / d_pre.kinetic_energy < 1.0e-11
                @test abs(d_post.momentum[1] - d_pre.momentum[1]) < 1.0e-11
            end
            # Zero-alloc check on warm path (no negative nodes)
            apply_limiter!(ps, sim.basis_x, sim.basis_v, sim.grid; mode = mode)
            allocs = @allocated apply_limiter!(ps, sim.basis_x, sim.basis_v, sim.grid; mode = mode)
            @test allocs == 0
        end

        # 2. Stiff gyro-motion ARS(2,2,2) stability (Ω_ci dt > 2)
        sim_stiff = Simulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 8.0),),
            Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            P = 3, stepper = :imex_ark2, Bx0 = 25.0, n_subcycles = 8,
        )
        init_maxwellian!(sim_stiff; u_fn = (x, y, z) -> (0.0, 0.2, 0.0), vth = 0.5)
        ws = create_imex_workspace(sim_stiff)
        for _ in 1:3
            imex_ark2_hybrid_step!(sim_stiff, 0.1; ws = ws)
        end
        d_stiff = compute_diagnostics(sim_stiff)
        @test isfinite(d_stiff.mass) && d_stiff.mass > 0.0

        # 3. 2nd-order temporal convergence of ARS(2,2,2) :imex_ark2 & 5-step Heun :lts
        function run_final_f(st::Symbol, dt_val::Float64, T_end::Float64)
            s = Simulation(;
                dim = 1, N_cells = (4,), x_bounds = ((0.0, 4.0),),
                Nv = (4, 4, 4), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, stepper = st, Bx0 = 1.0, use_limiter = false, n_subcycles = 8, r_core = 1.2,
            )
            init_alfven_wave_1d!(s; dB = 0.05, vth = 0.5)
            nsteps = round(Int, T_end / dt_val)
            for _ in 1:nsteps
                step!(s; dt = dt_val)
            end
            p = first(values(s.phase[1].patches))
            return copy(p.f[:, :, :, :, 1:p.n_active])
        end
        for st in (:imex_ark2, :lts)
            T_end = 0.08
            f_ref = run_final_f(st, 0.005, T_end)
            f_c = run_final_f(st, 0.04, T_end)
            f_f = run_final_f(st, 0.02, T_end)
            err_c = maximum(abs.(f_c .- f_ref))
            err_f = maximum(abs.(f_f .- f_ref))
            rate = log2(err_c / err_f)
            @test rate > 1.7
        end
    end

    @testset "2D3V Pv=3 ExB-Frame Boris Rotation" begin
        sim = Simulation(;
            dim = 2, N_cells = (2, 2), x_bounds = ((-2.0, 2.0), (-2.0, 2.0)),
            Nv = (8, 8, 8), v_bounds = ((-7.0, 8.0), (-7.0, 7.0), (-7.0, 7.0)),
            P = 2, Pv = 3, stepper = :boris_strang,
        )
        AMReX.set_val!(sim.fields.By[1], -1.0)
        AMReX.set_val!(sim.fields.Ez[1], 3.5)
        init_maxwellian!(sim; u_fn = (x, y, z) -> (3.5, 0.0, 0.0), vth = sqrt(0.125))
        d0 = compute_diagnostics(sim)
        boris_rotation_step!(
            sim.phase[1], sim.fields, sim.basis_v, sim.grid, 0.25;
            use_exb = true, vE_cap = 6.0, conserve_mass = true,
        )
        d1 = compute_diagnostics(sim)
        @test isapprox(d1.mass, d0.mass; rtol = 1.0e-3)
        @test isapprox(d1.kinetic_energy, d0.kinetic_energy; rtol = 2.0e-2)
    end

    @testset "QMSL Cubic B-Spline Boris Rotation (Pv = 2)" begin
        sim = Simulation(;
            dim = 2, N_cells = (2, 2), x_bounds = ((-1.0, 1.0), (-1.0, 1.0)),
            Nv = (14, 12, 12), v_bounds = ((-4.5, 6.7), (-4.5, 4.5), (-4.5, 4.5)),
            P = 2, Pv = 2, FT = Float32, stepper = :boris_strang,
        )
        @test_throws ArgumentError boris_rotation_step!(
            sim.phase[1], sim.fields, sim.basis_v, sim.grid, 0.01;
            interp = :invalid_interp,
        )

        function vel_moments_bx(sim_obj)
            patch = first(values(sim_obj.phase[1].patches))
            g = sim_obj.grid
            ξ = sim_obj.basis_v.ξ; w = sim_obj.basis_v.w
            jac = Float64(g.dv[1] * g.dv[2] * g.dv[3]) * 0.125
            n = 0.0; px = 0.0; py = 0.0; pz = 0.0; e2 = 0.0
            c = patch.block_coords
            for b in 1:patch.n_active
                c[1, b] == 0 && c[2, b] == 0 || continue
                ivx, ivy, ivz = Int(c[4, b]), Int(c[5, b]), Int(c[6, b])
                for δ in 1:2, γ in 1:2, β in 1:2
                    wt = Float64(w[β] * w[γ] * w[δ]) * jac
                    fv = Float64(patch.f[β, γ, δ, 1, b])
                    vx = g.vmin[1] + g.dv[1] * ((ivx - 1) + 0.5 * (Float64(ξ[β]) + 1))
                    vy = g.vmin[2] + g.dv[2] * ((ivy - 1) + 0.5 * (Float64(ξ[γ]) + 1))
                    vz = g.vmin[3] + g.dv[3] * ((ivz - 1) + 0.5 * (Float64(ξ[δ]) + 1))
                    n += wt * fv; px += wt * fv * vx; py += wt * fv * vy; pz += wt * fv * vz
                    e2 += wt * fv * (vx^2 + vy^2 + vz^2)
                end
            end
            ux, uy, uz = px / n, py / n, pz / n
            return (n = n, ux = ux, uy = uy, uz = uz, T = (e2 / n - (ux^2 + uy^2 + uz^2)) / 3.0)
        end

        # 1. B = 0 exact identity
        init_maxwellian!(sim; u_fn = (x, y, z) -> (3.5, 0.0, 0.0), vth = sqrt(0.125))
        AMReX.set_val!(sim.fields.Bx[1], 0.0); AMReX.set_val!(sim.fields.By[1], 0.0); AMReX.set_val!(sim.fields.Bz[1], 0.0)
        f_ref = copy(first(values(sim.phase[1].patches)).f)
        boris_rotation_step!(
            sim.phase[1], sim.fields, sim.basis_v, sim.grid, 0.018;
            conserve_mass = true, interp = :qmsl_bspline,
        )
        @test first(values(sim.phase[1].patches)).f == f_ref

        # 2. Uniform solar-wind Maxwellian over transit (240 steps, dt = 0.018)
        function _set_mf_all!(mf, val::Float64)
            AMReX.each_fab(mf) do _, _, arr
                arr .= val
            end
        end
        function run_rot_sw_bx!(interp_mode)
            init_maxwellian!(sim; u_fn = (x, y, z) -> (3.5, 0.0, 0.0), B_fn = (x, y, z) -> (0.0, -1.0, 0.0), vth = sqrt(0.125))
            _set_mf_all!(sim.fields.Ez[1], 3.5)
            m0 = vel_moments_bx(sim)
            for _ in 1:240
                boris_rotation_step!(
                    sim.phase[1], sim.fields, sim.basis_v, sim.grid, 0.018;
                    use_exb = true, vE_cap = 5.0, conserve_mass = true, interp = interp_mode,
                )
            end
            return m0, vel_moments_bx(sim), minimum(first(values(sim.phase[1].patches)).f)
        end
        m0_sw, m_qmsl, fmin_q = run_rot_sw_bx!(:qmsl_bspline)
        _, m_gll, _ = run_rot_sw_bx!(:gll)
        @test fmin_q >= 0.0f0
        @test abs(m_qmsl.n - m0_sw.n) / m0_sw.n < 1.0e-5
        @test abs(m_qmsl.ux - 3.5) < 0.02
        @test m_qmsl.T < 1.3 * 0.125
        @test m_qmsl.T < 0.35 * m_gll.T

        # 3. Off-center gyrating beam over 1 quarter gyroperiod (|B| = 2.5, 35 steps)
        dt_q = pi / (2 * 2.5 * 35)
        function run_beam_bx!(interp_mode)
            init_maxwellian!(sim; u_fn = (x, y, z) -> (1.0, 0.0, 1.5), B_fn = (x, y, z) -> (0.0, -2.5, 0.0), vth = sqrt(0.5))
            _set_mf_all!(sim.fields.Ex[1], 0.0)
            _set_mf_all!(sim.fields.Ey[1], 0.0)
            _set_mf_all!(sim.fields.Ez[1], 2.5)
            for _ in 1:35
                boris_rotation_step!(
                    sim.phase[1], sim.fields, sim.basis_v, sim.grid, dt_q;
                    use_exb = true, vE_cap = 5.0, conserve_mass = true, interp = interp_mode,
                )
            end
            return vel_moments_bx(sim)
        end
        mb_qmsl = run_beam_bx!(:qmsl_bspline)
        mb_gll = run_beam_bx!(:gll)
        du_q = (mb_qmsl.ux - 1.0, mb_qmsl.uz)
        du_g = (mb_gll.ux - 1.0, mb_gll.uz)
        @test du_q[1] * du_g[1] + du_q[2] * du_g[2] > 0.0
        @test abs(mb_qmsl.ux - 1.0) > 1.0
        @test mb_qmsl.T < 0.6 * mb_gll.T
    end
end
