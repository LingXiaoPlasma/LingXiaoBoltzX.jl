using Test
using AMReX
using LingXiaoXDG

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

        # Dynamic regrid via AMReX.on_error_est! shifting refined region
        regrid_simulation!(sim, (lev, tags, time) -> begin
            AMReX.each_fab(tags) do _, vbx, tarr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    tarr[i, j, k, 1] = (i <= 3) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
                end
            end
        end)
        @test n_levels(sim.grid) == 2
        d_post = compute_diagnostics(sim; lev = 0)
        @test abs(d_post.mass - d1.mass) / d1.mass < 1.0e-10
        step!(sim; dt = dt)
        d2 = compute_diagnostics(sim; lev = 0)
        @test abs(d2.mass - d_post.mass) / d_post.mass < 1.0e-3
    end
end
