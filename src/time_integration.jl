# ==============================================================================
# MPI-Safe CFL Time Step & Coupled Hybrid Vlasov-Maxwell Time Integration
# ==============================================================================

"""
    compute_vlasov_dt(sim; c_cfl=sim.cfl) -> Float64

Compute the global MPI-consistent explicit CFL time step across all AMR levels:
`Δt = [C_cfl / (2p + 1)] / [∑ (v_max / Δx_d) + ∑ (a_max / Δv_d)]`.
"""
function compute_vlasov_dt(sim; c_cfl::Real = sim.cfl)::Float64
    grid = sim.grid
    ND = ndim_spatial(grid)
    p = max(grid.P, grid.Pv) - 1
    v_abs_max = max(
        abs(grid.vmin[1]), abs(grid.vmax[1]),
        abs(grid.vmin[2]), abs(grid.vmax[2]),
        abs(grid.vmin[3]), abs(grid.vmax[3]),
    )

    # Finest level sets the smallest Δx
    lev_max = finest_level(grid)
    inv_dx = AMReX.inv_cell_sizes(grid, lev_max)

    loc_emax = 0.0
    loc_bmax = 0.0
    nn = sim.fields.n_nodes
    for lev in 0:lev_max
        L = lev + 1
        for mf in (sim.fields.Ex[L], sim.fields.Ey[L], sim.fields.Ez[L])
            for c in 0:(nn - 1)
                loc_emax = max(loc_emax, Float64(AMReX.norm0(mf, Int32(c), Int32(0))))
            end
        end
        for mf in (sim.fields.Bx[L], sim.fields.By[L], sim.fields.Bz[L])
            for c in 0:(nn - 1)
                loc_bmax = max(loc_bmax, Float64(AMReX.norm0(mf, Int32(c), Int32(0))))
            end
        end
    end

    emax = Float64(AMReX.parallel_reduce_max_real(loc_emax))
    bmax = Float64(AMReX.parallel_reduce_max_real(loc_bmax))
    a_max = abs(grid.qm) * (emax + v_abs_max * bmax)

    rate_x = 0.0
    for d in 1:ND
        rate_x += v_abs_max * inv_dx[d]
    end
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = max(rate_x + rate_v, 1.0e-12)
    return (Float64(c_cfl) / (2 * p + 1)) / denom
end

function _copy_patch_field!(ps::PhaseSpaceLevel, dst_sym::Symbol, src_sym::Symbol)
    for patch in values(ps.patches)
        n_act = patch.n_active
        n_act == 0 && continue
        dst = getfield(patch, dst_sym)
        src = getfield(patch, src_sym)
        stride = length(dst) ÷ size(dst, 5)
        copyto!(dst, 1, src, 1, stride * n_act)
    end
    return nothing
end

function _exchange_all_vlasov_ghosts!(sim)
    grid = sim.grid
    nlev = n_levels(grid)
    for lev in 0:(nlev - 1)
        geom = AMReX.geometry(grid, lev)
        exchange_vlasov_ghosts!(sim.phase[lev + 1], geom, grid; bc_type = sim.bc_type)
        if lev > 0
            fill_coarse_fine_mortar_vlasov!(sim.phase[lev + 1], sim.phase[lev], sim.basis_x, grid)
        end
    end
    return nothing
end

function _sync_amr_levels!(sim)
    grid = sim.grid
    nlev = n_levels(grid)
    nlev <= 1 && return nothing
    for lev in (nlev - 1):-1:1
        for fv in (sim.fields.Bx, sim.fields.By, sim.fields.Bz, sim.fields.psi,
                   sim.fields.Ex, sim.fields.Ey, sim.fields.Ez,
                   sim.fields.n, sim.fields.ux, sim.fields.uy, sim.fields.uz, sim.fields.Pe)
            average_down_dg_fields!(fv[lev], fv[lev + 1], sim.basis_f64, grid, lev - 1)
        end
        average_down_dg_vlasov!(sim.phase[lev], sim.phase[lev + 1], sim.basis_x, grid)
    end
    for lev in 1:(nlev - 1)
        for fv in (sim.fields.Bx, sim.fields.By, sim.fields.Bz, sim.fields.psi,
                   sim.fields.Ex, sim.fields.Ey, sim.fields.Ez,
                   sim.fields.n, sim.fields.ux, sim.fields.uy, sim.fields.uz, sim.fields.Pe)
            fill_coarse_fine_mortar_fields!(fv[lev + 1], fv[lev], sim.basis_f64, grid, lev)
        end
    end
    return nothing
end

function _advance_fields_half!(sim, dt_half::Float64, n_half::Int)
    grid = sim.grid
    nlev = n_levels(grid)
    kw = (;
        Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
        electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
        eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
        n_floor = sim.n_floor,
    )
    for lev in 0:(nlev - 1)
        if sim.field_solver === :implicit_midpoint
            solve_fields_implicit_midpoint!(sim.fields, sim.basis_f64, grid, dt_half, lev; kw...)
        else
            solve_fields_subcycled!(sim.fields, sim.basis_f64, grid, dt_half, lev; n_sub = n_half, kw...)
        end
        if sim.electron_model === :pe
            advance_electron_pressure_pe!(sim.fields, sim.basis_f64, grid, dt_half, lev; gamma_e = sim.gamma_e, n_floor = sim.n_floor)
        elseif sim.electron_model === :cgl
            advance_electron_pressure_cgl!(sim.fields, sim.basis_f64, grid, dt_half, lev; n_floor = sim.n_floor, isotropization_rate = sim.cgl_isotropization_rate)
        end
    end
    return nothing
end

function _refresh_ohm!(sim)
    grid = sim.grid
    nlev = n_levels(grid)
    for lev in 0:(nlev - 1)
        compute_ohm_electric_field!(
            sim.fields, sim.basis_f64, grid, lev;
            Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
            electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
            eta = sim.eta, n_floor = sim.n_floor,
        )
    end
    return nothing
end

function ssp_rk3_hybrid_step!(sim, dt::Real)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))

    # 1. First Faraday half-step (B^n -> B^{n+1/2})
    @timeit sim.timer "Field Subcycle" _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    _sync_amr_levels!(sim)

    # Save f0 = f^n on all levels
    for lev in 0:(nlev - 1)
        _copy_patch_field!(sim.phase[lev + 1], :f0, :f)
    end

    # 2. Full 3-stage SSP-RK3 Vlasov step
    for (cb, cs, cdt) in ((0.0, 1.0, dt_f), (0.75, 0.25, 0.25 * dt_f), (1.0 / 3.0, 2.0 / 3.0, (2.0 / 3.0) * dt_f))
        @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
        @timeit sim.timer "Vlasov Stage Update" begin
            for lev in 0:(nlev - 1)
                vlasov_stage_update!(
                    sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                    cb, cs, cdt; dest_field = :rhs, src_field = :f, base_field = :f0,
                )
                _copy_patch_field!(sim.phase[lev + 1], :f, :rhs)
                if sim.use_limiter
                    zhang_shu_limiter!(sim.phase[lev + 1], sim.basis_x, sim.basis_v)
                end
            end
        end
        @timeit sim.timer "Moments" begin
            for lev in 0:(nlev - 1)
                compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, grid; n_floor = sim.n_floor)
            end
            _refresh_ohm!(sim)
        end
        _sync_amr_levels!(sim)
    end

    # 3. Second Faraday half-step (B^{n+1/2} -> B^{n+1})
    @timeit sim.timer "Field Subcycle" _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    _sync_amr_levels!(sim)
    return nothing
end

function ssp_rk2_lowstorage_hybrid_step!(sim, dt::Real)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))

    @timeit sim.timer "Field Subcycle" _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    _sync_amr_levels!(sim)

    @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
    @timeit sim.timer "Vlasov Stage Update" begin
        for lev in 0:(nlev - 1)
            vlasov_stage_update!(
                sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 1.0, dt_f; dest_field = :f0, src_field = :f, base_field = :f,
            )
        end
    end
    for lev in 0:(nlev - 1)
        for patch in values(sim.phase[lev + 1].patches)
            patch.f, patch.f0 = patch.f0, patch.f
        end
        if sim.use_limiter
            zhang_shu_limiter!(sim.phase[lev + 1], sim.basis_x, sim.basis_v)
        end
        compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, grid; n_floor = sim.n_floor)
    end
    _refresh_ohm!(sim)
    _sync_amr_levels!(sim)

    @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
    @timeit sim.timer "Vlasov Stage Update" begin
        for lev in 0:(nlev - 1)
            vlasov_stage_update!(
                sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                0.5, 0.5, 0.5 * dt_f; dest_field = :f0, src_field = :f, base_field = :f0,
            )
        end
    end
    for lev in 0:(nlev - 1)
        for patch in values(sim.phase[lev + 1].patches)
            patch.f, patch.f0 = patch.f0, patch.f
        end
        if sim.use_limiter
            zhang_shu_limiter!(sim.phase[lev + 1], sim.basis_x, sim.basis_v)
        end
        compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, grid; n_floor = sim.n_floor)
    end
    _sync_amr_levels!(sim)

    @timeit sim.timer "Field Subcycle" _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    _sync_amr_levels!(sim)
    return nothing
end

"""
    electrostatic_rk2_step!(sim, dt; mode=:poisson)

2-stage SSP-RK2 electrostatic Vlasov-Poisson (`mode = :poisson`) or periodic E-region
quasineutral (`mode = :quasineutral`) time step.
"""
function electrostatic_rk2_step!(sim, dt::Real; mode::Symbol = :poisson)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)

    function solve_E!()
        for lev in 0:(nlev - 1)
            if mode === :poisson
                solve_poisson!(sim.fields, sim.basis_f64, grid, lev; n_bg = sim.n_bg, method = sim.poisson_method)
            else
                solve_quasineutral!(
                    sim.fields, sim.basis_f64, grid, lev;
                    Te = sim.Te, nu_en = sim.nu_en, electron_mass = sim.electron_mass,
                    E0 = sim.E0, un = sim.un, n_floor = sim.n_floor,
                )
            end
        end
    end

    # Stage 1
    _exchange_all_vlasov_ghosts!(sim)
    for lev in 0:(nlev - 1)
        vlasov_stage_update!(
            sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
            0.0, 1.0, dt_f; dest_field = :f0, src_field = :f, base_field = :f,
        )
        for patch in values(sim.phase[lev + 1].patches)
            patch.f, patch.f0 = patch.f0, patch.f
        end
        sim.use_limiter && zhang_shu_limiter!(sim.phase[lev + 1], sim.basis_x, sim.basis_v)
        compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, grid; n_floor = sim.n_floor)
    end
    solve_E!()

    # Stage 2
    _exchange_all_vlasov_ghosts!(sim)
    for lev in 0:(nlev - 1)
        vlasov_stage_update!(
            sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
            0.5, 0.5, 0.5 * dt_f; dest_field = :f0, src_field = :f, base_field = :f0,
        )
        for patch in values(sim.phase[lev + 1].patches)
            patch.f, patch.f0 = patch.f0, patch.f
        end
        sim.use_limiter && zhang_shu_limiter!(sim.phase[lev + 1], sim.basis_x, sim.basis_v)
        compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, grid; n_floor = sim.n_floor)
    end
    solve_E!()
    return nothing
end
