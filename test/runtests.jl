using Test
using AMReX
using Exosphere
using IonosphereElectrodynamics: IonosphereElectrodynamics,
    AbstractConductanceModel, AuroralConductance, CustomConductance,
    IonosphereConfig, IonosphereSolver, MoenBrekkeEUVConductance,
    SolarEUVConductance, UniformConductance, cross_polar_cap_potential,
    dipole_B0, eval_ionosphere_E, eval_ionosphere_u_exb,
    ionosphere_field_view, reset_ionosphere!, solve_ionosphere!
using JLD2
using Krylov
using WriteVTK
using LingXiaoBoltzX
using LingXiaoTest

if !AMReX.amrex_initialized()
    AMReX.is_gpu_build() ? AMReX.amrex_init(; arena_init_size = 2 * 1024^3) : AMReX.amrex_init(false)
end

try
    @testset "LingXiaoBoltzX.jl Full Test Suite" begin
        @testset "Package Hygiene" begin
            run_hygiene_checks(
                LingXiaoBoltzX;
                check_explicit_imports = false,
                piracies = false,
            )
        end
        include("test_basis_and_operators.jl")
        include("test_closures_and_fields.jl")
        include("test_additional_physics.jl")
        include("test_limiters_and_cfl.jl")
        include("test_sldg.jl")
        include("test_checkpoint_and_vdf.jl")
        include("test_physics_decks.jl")
        include("test_1d3v_hybrid.jl")
        include("test_2d3v_3d3v_hybrid.jl")
        include("test_magnetosphere_bcs.jl")
        include("test_amr.jl")
        include("test_io.jl")
        if AMReX.is_gpu_build() || haskey(ENV, "LINGXIAO_GPU_PARITY_OUT")
            include("test_gpu_backend.jl")
        end
    end
finally
    AMReX.amrex_finalize()
end
