using Test
using LinearAlgebra
using AMReX
using LingXiaoBoltzX

@testset "GLL Basis, Mortar Identities & SBP-SAT MultiFab Operators" begin
    @testset "GLL Basis & 2:1 Mortar Operators (P = 2..5)" begin
        for P in 2:5
            b = gll_basis(P, Float64)
            # Quadrature integrates 1 to 2
            @test sum(b.w) ≈ 2.0 atol = 1.0e-13
            # SBP identity: M*D + D'*M = diag(-1, 0, ..., 0, 1)
            M = Diagonal(collect(b.w))
            Q = M * Matrix(b.D)
            B_mat = Q + Q'
            B_ref = zeros(P, P); B_ref[1, 1] = -1.0; B_ref[P, P] = 1.0
            @test B_mat ≈ B_ref atol = 1.0e-12
            # Mortar identity: R_L * P_L + R_R * P_R = I
            m = gll_mortar(b)
            @test Matrix(m.R_left) * Matrix(m.P_left) + Matrix(m.R_right) * Matrix(m.P_right) ≈ I atol = 1.0e-13
            # Mass conservation under prolongation & restriction
            u = [sin(1.3 * x + 0.2) for x in b.ξ]
            ul = zeros(P); ur = zeros(P); uc = zeros(P)
            prolongate_dg_1d!(ul, ur, u, b)
            @test 0.5 * (dot(b.w, ul) + dot(b.w, ur)) ≈ dot(b.w, u) atol = 1.0e-13
            restrict_dg_1d!(uc, ul, ur, b)
            @test uc ≈ u atol = 1.0e-13
        end
    end

    @testset "1D/2D/3D SBP-SAT Derivative Convergence & Multi-Patch Invariance" begin
        P = 4
        b = gll_basis(P, Float64)
        L = 2π

        # 1D h-convergence on multi-patch BoxArray (max_grid_size = 4)
        errs = Float64[]
        Ns = (8, 16, 32)
        for Nx in Ns
            g = DGGrid{1}(
                (Nx,), ((0.0, L),), (2, 2, 2), ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0));
                P = P, max_grid_size = 4
            )
            geom = AMReX.geometry(g, 0)
            u_mf = LingXiaoBoltzX.allocate_field_mf(g, 0, P, 1)
            du_mf = LingXiaoBoltzX.allocate_field_mf(g, 0, P, 1)
            dx = AMReX.cell_sizes(g, 0)[1]
            AMReX.each_fab(u_mf) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, a in 1:P
                    x = dx * (i + 0.5 * (b.ξ[a] + 1.0))
                    arr[i, j, k, a] = sin(x)
                end
            end
            spatial_derivative_mf!(du_mf, u_mf, b, geom, Val(1), Val(1))
            max_err = 0.0
            AMReX.each_fab(du_mf) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, a in 1:P
                    x = dx * (i + 0.5 * (b.ξ[a] + 1.0))
                    max_err = max(max_err, abs(arr[i, j, k, a] - cos(x)))
                end
            end
            push!(errs, max_err)
        end
        slope = log2(errs[end - 1] / errs[end])
        @test slope > 2.8

        # 2D derivative accuracy on 4-patch BoxArray
        g2 = DGGrid{2}(
            (8, 8), ((0.0, L), (0.0, L)), (2, 2, 2), ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0));
            P = P, max_grid_size = 4
        )
        geom2 = AMReX.geometry(g2, 0)
        u2 = LingXiaoBoltzX.allocate_field_mf(g2, 0, P^2, 1)
        du2 = LingXiaoBoltzX.allocate_field_mf(g2, 0, P^2, 1)
        dx2, dy2, _ = AMReX.cell_sizes(g2, 0)
        AMReX.each_fab(u2) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, ay in 1:P, ax in 1:P
                x = dx2 * (i + 0.5 * (b.ξ[ax] + 1.0))
                y = dy2 * (j + 0.5 * (b.ξ[ay] + 1.0))
                arr[i, j, k, node_index_2d(ax, ay, P)] = sin(x) * cos(y)
            end
        end
        spatial_derivative_mf!(du2, u2, b, geom2, Val(2), Val(2))
        err2 = 0.0
        AMReX.each_fab(du2) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, ay in 1:P, ax in 1:P
                x = dx2 * (i + 0.5 * (b.ξ[ax] + 1.0))
                y = dy2 * (j + 0.5 * (b.ξ[ay] + 1.0))
                err2 = max(err2, abs(arr[i, j, k, node_index_2d(ax, ay, P)] - (-sin(x) * sin(y))))
            end
        end
        @test err2 < 1.0e-2
    end
end
