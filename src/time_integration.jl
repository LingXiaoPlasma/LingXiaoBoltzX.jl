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

"""
    ssp_rk3_hybrid_step!(sim, dt)

Advance the coupled Vlasov-Maxwell hybrid system by `dt` using symmetric Strang
splitting: `dt/2` subcycled SSP-RK3 Faraday-GLM -> full 3-stage SSP-RK3 Vlasov
update (with moments and Ohm's Law refreshed at every stage) -> `dt/2` subcycled
SSP-RK3 Faraday-GLM.
"""
function ssp_rk3_hybrid_step!(sim, dt::Real)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_half = max(1, cld(sim.n_subcycles, 2))

    # 1. First Faraday half-step (B^n -> B^{n+1/2})
    @timeit sim.timer "Field Subcycle" begin
        for lev in 0:(nlev - 1)
            solve_fields_subcycled!(
                sim.fields, sim.basis_f64, grid, 0.5 * dt_f, lev;
                n_sub = n_half, Te = sim.Te, gamma_e = sim.gamma_e,
                electron_model = sim.electron_model, eta = sim.eta, n_floor = sim.n_floor,
            )
        end
    end
    _sync_amr_levels!(sim)

    # Save f0 = f^n on all levels
    for lev in 0:(nlev - 1)
        _copy_patch_field!(sim.phase[lev + 1], :f0, :f)
    end

    # 2. Full 3-stage SSP-RK3 Vlasov step
    # --- Stage 1: f^(1) = f^n + dt * L(f^n) ---
    @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
    @timeit sim.timer "Vlasov Stage Update" begin
        for lev in 0:(nlev - 1)
            vlasov_stage_update!(
                sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 1.0, dt_f; dest_field = :rhs, src_field = :f, base_field = :f0,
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
            compute_ohm_electric_field!(
                sim.fields, sim.basis_f64, grid, lev;
                Te = sim.Te, gamma_e = sim.gamma_e,
                electron_model = sim.electron_model, eta = sim.eta, n_floor = sim.n_floor,
            )
        end
    end
    _sync_amr_levels!(sim)

    # --- Stage 2: f^(2) = 3/4 f^n + 1/4 f^(1) + 1/4 dt * L(f^(1)) ---
    @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
    @timeit sim.timer "Vlasov Stage Update" begin
        for lev in 0:(nlev - 1)
            vlasov_stage_update!(
                sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                0.75, 0.25, 0.25 * dt_f; dest_field = :rhs, src_field = :f, base_field = :f0,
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
            compute_ohm_electric_field!(
                sim.fields, sim.basis_f64, grid, lev;
                Te = sim.Te, gamma_e = sim.gamma_e,
                electron_model = sim.electron_model, eta = sim.eta, n_floor = sim.n_floor,
            )
        end
    end
    _sync_amr_levels!(sim)

    # --- Stage 3: f^(n+1) = 1/3 f^n + 2/3 f^(2) + 2/3 dt * L(f^(2)) ---
    @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
    @timeit sim.timer "Vlasov Stage Update" begin
        for lev in 0:(nlev - 1)
            vlasov_stage_update!(
                sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                1.0 / 3.0, 2.0 / 3.0, (2.0 / 3.0) * dt_f;
                dest_field = :rhs, src_field = :f, base_field = :f0,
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
    end
    _sync_amr_levels!(sim)

    # 3. Second Faraday half-step (B^{n+1/2} -> B^{n+1})
    @timeit sim.timer "Field Subcycle" begin
        for lev in 0:(nlev - 1)
            solve_fields_subcycled!(
                sim.fields, sim.basis_f64, grid, 0.5 * dt_f, lev;
                n_sub = n_half, Te = sim.Te, gamma_e = sim.gamma_e,
                electron_model = sim.electron_model, eta = sim.eta, n_floor = sim.n_floor,
            )
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end

"""
    ssp_rk2_lowstorage_hybrid_step!(sim, dt)

Advance the coupled Vlasov-Maxwell hybrid system by `dt` using symmetric Strang
splitting with 2-register SSP-RK2 (Heun's method) for `f`.
"""
function ssp_rk2_lowstorage_hybrid_step!(sim, dt::Real)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_half = max(1, cld(sim.n_subcycles, 2))

    # 1. First Faraday half-step
    @timeit sim.timer "Field Subcycle" begin
        for lev in 0:(nlev - 1)
            solve_fields_subcycled!(
                sim.fields, sim.basis_f64, grid, 0.5 * dt_f, lev;
                n_sub = n_half, Te = sim.Te, gamma_e = sim.gamma_e,
                electron_model = sim.electron_model, eta = sim.eta, n_floor = sim.n_floor,
            )
        end
    end
    _sync_amr_levels!(sim)

    # 2. Stage 1: f0 = f^n + dt * L(f^n), then swap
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
        compute_ohm_electric_field!(
            sim.fields, sim.basis_f64, grid, lev;
            Te = sim.Te, gamma_e = sim.gamma_e,
            electron_model = sim.electron_model, eta = sim.eta, n_floor = sim.n_floor,
        )
    end
    _sync_amr_levels!(sim)

    # 3. Stage 2: f_next = 0.5 f^n + 0.5 f^(1) + 0.5 dt * L(f^(1))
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

    # 4. Second Faraday half-step
    @timeit sim.timer "Field Subcycle" begin
        for lev in 0:(nlev - 1)
            solve_fields_subcycled!(
                sim.fields, sim.basis_f64, grid, 0.5 * dt_f, lev;
                n_sub = n_half, Te = sim.Te, gamma_e = sim.gamma_e,
                electron_model = sim.electron_model, eta = sim.eta, n_floor = sim.n_floor,
            )
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end
