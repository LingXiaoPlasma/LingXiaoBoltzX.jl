using Test
using AMReX
using LingXiaoBoltzX

@testset "Native AMReX Plotfile I/O" begin
    sim = Simulation(;
        dim = 2, N_cells = (8, 4), x_bounds = ((0.0, 10.0), (0.0, 5.0)),
        Nv = (2, 2, 2), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        P = 3, Pv = 2, FT = Float64, max_grid_size = 4,
    )
    init_alfven_wave_2d!(sim; dB = 0.1, vth = 0.5)
    step!(sim; dt = 0.01)

    mktempdir() do tmpdir
        plt_path = joinpath(tmpdir, "plt00001")
        write_dg_plotfile(plt_path, sim)
        @test isdir(plt_path)
        @test isfile(joinpath(plt_path, "Header"))
        @test isdir(joinpath(plt_path, "Level_0"))
    end
end
