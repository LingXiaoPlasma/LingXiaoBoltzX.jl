# ==============================================================================
# Advisory JET type-stability check for LingXiaoBoltzX
#
# Run locally with:
#   julia --project -e 'using Pkg; Pkg.add("JET")'
#   julia --project test/jet_check.jl
# ==============================================================================

using LingXiaoBoltzX
using JET
using Test

function _make_sim(dim::Int; stepper::Symbol = :ssprk3)
    if dim == 1
        return Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            Nv = (4, 4, 4), P = 4, v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            stepper = stepper,
        )
    elseif dim == 2
        return Simulation(;
            dim = 2, N_cells = (4, 4), x_bounds = ((0.0, 2π), (0.0, 2π)),
            Nv = (2, 2, 2), P = 3, v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            stepper = stepper,
        )
    else
        return Simulation(;
            dim = 3, N_cells = (2, 2, 2), x_bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
            Nv = (2, 2, 2), P = 3, v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            stepper = stepper,
        )
    end
end

function _make_amr_sim(dim::Int)
    if dim == 1
        return Simulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 8.0),),
            Nv = (2, 2, 2), P = 3, v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            max_level = 1, refine_boxes = [(2.0, 0.0, 0.0, 6.0, 1.0, 1.0)],
        )
    elseif dim == 2
        return Simulation(;
            dim = 2, N_cells = (4, 4), x_bounds = ((0.0, 4.0), (0.0, 4.0)),
            Nv = (2, 2, 2), P = 2, v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            max_level = 1, refine_boxes = [(1.0, 1.0, 0.0, 3.0, 3.0, 1.0)],
        )
    else
        return Simulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 4.0), (0.0, 4.0), (0.0, 4.0)),
            Nv = (2, 2, 2), P = 2, v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            max_level = 1, refine_boxes = [(1.0, 1.0, 1.0, 3.0, 3.0, 3.0)],
        )
    end
end

_check_step(sim) = step!(sim; dt = 1.0e-5)
_check_vsu(sim) = vlasov_stage_update!(sim.phase[1], sim.fields, sim.basis_x, sim.basis_v, sim.grid, 0.0, 1.0, 1.0e-5)
_check_mom(sim) = compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid)
_check_lim(sim) = zhang_shu_limiter!(sim.phase[1], sim.basis_x, sim.basis_v)
_check_ghost(sim) = exchange_vlasov_ghosts!(sim.phase[1], LingXiaoBoltzX.AMReX.geometry(sim.grid, 0), sim.grid)
_check_ohm(sim) = compute_ohm_electric_field!(sim.fields, sim.basis_f64, sim.grid, 0)
_check_faraday(sim) = faraday_glm_rhs!(sim.fields, sim.basis_f64, sim.grid, 0)
_check_sub(sim) = solve_fields_subcycled!(sim.fields, sim.basis_f64, sim.grid, 1.0e-5; n_sub = 2)
_check_nsub(sim) = compute_faraday_nsub(sim, 1.0e-5)
_check_diag(sim) = compute_diagnostics(sim)
_check_pe(sim) = advance_electron_pressure_pe!(sim.fields, sim.basis_f64, sim.grid, 1.0e-5, 0)
_check_mortar_plan(sim) = build_amr_mortar_plan(sim.grid, 1)

function main()
    @testset "LingXiaoBoltzX JET type-stability" begin
        for dim in (1, 2, 3)
            for stepper in (:ssprk3, :lowstorage_rk2, :boris_strang, :lts)
                sim = _make_sim(dim; stepper = stepper)
                JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_step(sim)
            end
            sim_amr = _make_amr_sim(dim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_mortar_plan(sim_amr)
        end

        s1 = _make_sim(1)
        s2 = _make_sim(2)
        s3 = _make_sim(3)
        for sim in (s1, s2, s3)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_vsu(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_mom(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_lim(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_ghost(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_ohm(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_faraday(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_sub(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_nsub(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_diag(sim)
            JET.@test_opt target_modules = (LingXiaoBoltzX,) _check_pe(sim)
        end
    end
    return nothing
end

main()
