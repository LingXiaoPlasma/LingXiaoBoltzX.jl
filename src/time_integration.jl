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
    loc_bmax = ND == 1 ? abs(grid.Bx0) : 0.0
    nn = sim.fields.n_nodes
    has_B0 = sim.fields.has_B0
    if grid.is_gpu
        loc_emax, loc_bmax = _gpu_vlasov_dt_field_bounds(sim)
    else
        masks = sim.obstacle_masks
        for lev in 0:lev_max
            L = lev + 1
            if masks === nothing && !has_B0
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
            else
                has_mask = masks !== nothing
                mask_mf = has_mask ? masks[L] : nothing
                AMReX.each_fab(sim.fields.Bx[L]) do mfi, vbx, bx
                    by = AMReX.array4(sim.fields.By[L], mfi)
                    bz = AMReX.array4(sim.fields.Bz[L], mfi)
                    ex = AMReX.array4(sim.fields.Ex[L], mfi)
                    ey = AMReX.array4(sim.fields.Ey[L], mfi)
                    ez = AMReX.array4(sim.fields.Ez[L], mfi)
                    b0x = has_B0 ? AMReX.array4(sim.fields.B0x[L], mfi) : bx
                    b0y = has_B0 ? AMReX.array4(sim.fields.B0y[L], mfi) : by
                    b0z = has_B0 ? AMReX.array4(sim.fields.B0z[L], mfi) : bz
                    ct_a = has_mask ? AMReX.iarray4(mask_mf, mfi) : nothing
                    rx, ry, rz = AMReX.bounds(vbx)
                    emax_f = loc_emax
                    bmax_f = loc_bmax
                    @inbounds for k in rz, j in ry, i in rx
                        has_mask && ct_a[i, j, k, 1] == Int32(2) && continue
                        for c in 1:nn
                            emax_f = max(emax_f, abs(ex[i, j, k, c]), abs(ey[i, j, k, c]), abs(ez[i, j, k, c]))
                            if has_B0
                                bt2 = (bx[i, j, k, c] + b0x[i, j, k, c])^2 +
                                    (by[i, j, k, c] + b0y[i, j, k, c])^2 +
                                    (bz[i, j, k, c] + b0z[i, j, k, c])^2
                                bmax_f = max(bmax_f, sqrt(bt2))
                            else
                                bmax_f = max(bmax_f, abs(bx[i, j, k, c]), abs(by[i, j, k, c]), abs(bz[i, j, k, c]))
                            end
                        end
                    end
                    loc_emax = emax_f
                    loc_bmax = bmax_f
                end
            end
        end
    end

    emax = Float64(AMReX.parallel_reduce_max_real(loc_emax))
    bmax = Float64(AMReX.parallel_reduce_max_real(loc_bmax))
    qm_max = sim.multispecies !== nothing ?
        maximum(sp -> abs(sp.qm), sim.multispecies.species) : abs(grid.qm)
    a_max = qm_max * (emax + v_abs_max * bmax)

    rate_x = 0.0
    for d in 1:ND
        rate_x += v_abs_max * inv_dx[d]
    end
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = max(rate_x + rate_v, 1.0e-12)
    return (Float64(c_cfl) / (2 * p + 1)) / denom
end

function _copy_patch_f_to_f0!(ps::PhaseSpaceLevel)
    for patch in values(ps.patches)
        n_act = patch.n_active
        n_act == 0 && continue
        dst = patch.f0
        src = patch.f
        stride = length(dst) ÷ size(dst, 5)
        copyto!(dst, 1, src, 1, stride * n_act)
    end
    return nothing
end

function _swap_patch_f_rhs!(ps::PhaseSpaceLevel)
    for patch in values(ps.patches)
        patch.f, patch.rhs = patch.rhs, patch.f
    end
    return nothing
end

@inline function _has_strang_collisions(sim)::Bool
    return (sim.collisions !== nothing && !(sim.collisions isa BGKCollisionOperator)) || sim.ion_source !== nothing
end

@inline function _use_bgk_etd2rk(sim)::Bool
    return sim.collisions isa BGKCollisionOperator && sim.collisions.nu > 0.0
end

function _recompute_all_moments!(sim)
    grid = sim.grid
    nlev = n_levels(grid)
    ms = sim.multispecies
    for lev in 0:(nlev - 1)
        if ms !== nothing
            compute_multispecies_moments!(sim.fields, ms, sim.basis_v, grid, lev; n_floor = sim.n_floor)
        else
            compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, grid; n_floor = sim.n_floor)
        end
    end
    return nothing
end

function _apply_collisions_and_sources!(sim, dt_sub::Float64; include_bgk::Bool = true)::Bool
    grid = sim.grid
    nlev = n_levels(grid)
    changed = false
    if sim.collisions !== nothing
        if sim.collisions isa BGKCollisionOperator
            if include_bgk && sim.collisions.nu > 0.0
                for lev in 0:(nlev - 1)
                    if sim.multispecies !== nothing
                        for s in 1:length(sim.multispecies.species)
                            bgk_collision_step!(sim.multispecies.phases[s][lev + 1], sim.collisions, sim.basis_v, grid, dt_sub)
                        end
                    else
                        bgk_collision_step!(sim.phase[lev + 1], sim.collisions, sim.basis_v, grid, dt_sub)
                    end
                end
                changed = true
            end
        elseif sim.collisions isa DoughertyCollisionOperator
            if sim.collisions.nu > 0.0
                for lev in 0:(nlev - 1)
                    if sim.multispecies !== nothing
                        for s in 1:length(sim.multispecies.species)
                            dougherty_collision_step!(sim.multispecies.phases[s][lev + 1], sim.collisions, sim.basis_v, grid, dt_sub)
                        end
                    else
                        dougherty_collision_step!(sim.phase[lev + 1], sim.collisions, sim.basis_v, grid, dt_sub)
                    end
                end
                changed = true
            end
        elseif sim.collisions isa CoulombCollisionOperator && sim.multispecies !== nothing
            if sim.collisions.nu_scale > 0.0 && length(sim.multispecies.species) >= 2
                for lev in 0:(nlev - 1)
                    coulomb_collision_step!(sim.multispecies, sim.collisions, sim.basis_v, grid, dt_sub, lev)
                end
                changed = true
            end
        end
    end
    if sim.ion_source !== nothing
        for lev in 0:(nlev - 1)
            ion_source_step!(sim.phase[lev + 1], sim.ion_source, sim.basis_x, sim.basis_v, grid, dt_sub)
        end
        changed = true
    end
    changed && _recompute_all_moments!(sim)
    return changed
end

function _apply_boundary_hooks_after_vlasov!(sim, dt_f::Float64)
    grid = sim.grid
    nlev = n_levels(grid)
    # Obstacles & 3D Ionosphere coupling
    if sim.obstacle !== nothing && sim.obstacle_masks !== nothing
        for lev in 0:(nlev - 1)
            if sim.multispecies !== nothing
                for s in 1:length(sim.multispecies.species)
                    apply_obstacle_particles!(sim.multispecies.phases[s][lev + 1], sim.obstacle, sim.obstacle_masks[lev + 1], sim.basis_x, sim.basis_v, grid, lev)
                end
            else
                apply_obstacle_particles!(sim.phase[lev + 1], sim.obstacle, sim.obstacle_masks[lev + 1], sim.basis_x, sim.basis_v, grid, lev)
            end
            apply_obstacle_fields!(sim.fields, sim.obstacle, sim.obstacle_masks[lev + 1], sim.basis_f64, grid, lev)
        end
    end
    if sim.ionosphere !== nothing && ndim_spatial(grid) == 3
        if !sim.ionosphere.initialized || (sim.ionosphere.step_counter % sim.ionosphere.couple_every == 0)
            update_ionosphere!(sim.ionosphere, sim.fields, sim.basis_f64, grid, sim.t)
        end
        sim.ionosphere.step_counter += 1
        for lev in 0:(nlev - 1)
            if sim.multispecies !== nothing
                for s in 1:length(sim.multispecies.species)
                    apply_ionosphere_particles_3d!(sim.multispecies.phases[s][lev + 1], sim.ionosphere, sim.basis_x, sim.basis_v, grid, lev)
                end
            else
                apply_ionosphere_particles_3d!(sim.phase[lev + 1], sim.ionosphere, sim.basis_x, sim.basis_v, grid, lev)
            end
            apply_ionosphere_fields_3d!(sim.fields, sim.ionosphere, sim.basis_f64, grid, lev)
        end
    end
    if sim.bcs !== nothing
        for lev in 0:(nlev - 1)
            apply_domain_boundaries_fields!(sim.fields, grid, sim.bcs, lev)
        end
    end
    return nothing
end

function _apply_physics_hooks_after_vlasov!(sim, dt_f::Float64)
    _apply_collisions_and_sources!(sim, dt_f; include_bgk = true)
    _apply_boundary_hooks_after_vlasov!(sim, dt_f)
    return nothing
end

function _exchange_all_vlasov_ghosts!(sim)
    grid = sim.grid
    nlev = n_levels(grid)
    phase_lists = sim.multispecies !== nothing ? sim.multispecies.phases : (sim.phase,)
    for pl in phase_lists
        for lev in 0:(nlev - 1)
            geom = AMReX.geometry(grid, lev)
            exchange_vlasov_ghosts!(pl[lev + 1], geom, grid; bc_type = sim.bc_type)
            if sim.bcs !== nothing
                apply_domain_boundaries_vlasov!(pl[lev + 1], geom, sim.basis_v, grid, sim.bcs)
            end
            if lev > 0
                fill_coarse_fine_mortar_vlasov!(pl[lev + 1], pl[lev], sim.basis_x, grid)
            end
        end
    end
    return nothing
end

function _sync_amr_levels!(sim)
    grid = sim.grid
    nlev = n_levels(grid)
    nlev <= 1 && return nothing
    synced_vecs = _all_synced_field_vecs(sim.fields)
    phase_lists = sim.multispecies !== nothing ? sim.multispecies.phases : (sim.phase,)
    for lev in (nlev - 1):-1:1
        for fv in synced_vecs
            average_down_dg_fields!(fv[lev], fv[lev + 1], sim.basis_f64, grid, lev - 1)
        end
        for pl in phase_lists
            average_down_dg_vlasov!(pl[lev], pl[lev + 1], sim.basis_x, grid)
        end
    end
    for lev in 1:(nlev - 1)
        for fv in synced_vecs
            fill_coarse_fine_mortar_fields!(fv[lev + 1], fv[lev], sim.basis_f64, grid, lev)
        end
    end
    return nothing
end

function _sync_amr_em_fields!(sim)
    grid = sim.grid
    nlev = n_levels(grid)
    nlev <= 1 && return nothing
    em_vecs = (
        sim.fields.Bx, sim.fields.By, sim.fields.Bz, sim.fields.psi,
        sim.fields.Ex, sim.fields.Ey, sim.fields.Ez,
    )
    for lev in (nlev - 1):-1:1
        for fv in em_vecs
            average_down_dg_fields!(fv[lev], fv[lev + 1], sim.basis_f64, grid, lev - 1)
        end
    end
    for lev in 1:(nlev - 1)
        for fv in em_vecs
            fill_coarse_fine_mortar_fields!(fv[lev + 1], fv[lev], sim.basis_f64, grid, lev)
        end
    end
    return nothing
end

struct _ObstaclePostOhm{ND, O <: AbstractObstacle, B}
    fields::DGHybridFields{ND}
    obs::O
    masks::Vector{AMReX.JliMultiFabAllocated}
    basis::B
    grid::DGGrid{ND}
end
@inline (p::_ObstaclePostOhm)(l::Int) = apply_obstacle_fields!(p.fields, p.obs, p.masks[l + 1], p.basis, p.grid, l)

struct _DomainBCPreOhm{ND}
    fields::DGHybridFields{ND}
    grid::DGGrid{ND}
    bcs::DomainBoundaries
end
@inline (p::_DomainBCPreOhm)(l::Int) = apply_domain_boundaries_fields!(p.fields, p.grid, p.bcs, l)

struct _DomainBCPostOhm{ND}
    fields::DGHybridFields{ND}
    grid::DGGrid{ND}
    bcs::DomainBoundaries
end
@inline (p::_DomainBCPostOhm)(l::Int) = apply_domain_boundaries_E!(p.fields, p.grid, p.bcs, l)

struct _ComposedOhmHook{F1, F2}
    f1::F1
    f2::F2
end
@inline function (c::_ComposedOhmHook)(l::Int)
    c.f1(l)
    c.f2(l)
    return nothing
end

@inline _compose_ohm_hook(a::Nothing, b::Nothing) = nothing
@inline _compose_ohm_hook(a, ::Nothing) = a
@inline _compose_ohm_hook(::Nothing, b) = b
@inline _compose_ohm_hook(a, b) = _ComposedOhmHook(a, b)

@noinline function _advance_fields_half_obstacle!(
        sim, obs::AbstractObstacle, masks::Vector{AMReX.JliMultiFabAllocated},
        dt_half::Float64, n_half::Int;
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
    )
    grid = sim.grid
    nlev = n_levels(grid)
    post_ohm = _compose_ohm_hook(post_ohm_fn, _ObstaclePostOhm(sim.fields, obs, masks, sim.basis_f64, grid))
    if nlev > 1 && sim.field_solver !== :implicit_midpoint && n_half > 1
        dt_sub = dt_half / n_half
        for _ in 1:n_half
            for lev in 0:(nlev - 1)
                solve_fields_subcycled!(
                    sim.fields, sim.basis_f64, grid, dt_sub, lev;
                    n_sub = 1, pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm,
                    Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
                    electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
                    eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
                    n_floor = sim.n_floor,
                )
            end
            _sync_amr_em_fields!(sim)
        end
    else
        for lev in 0:(nlev - 1)
            if sim.field_solver === :implicit_midpoint
                pre_ohm_fn !== nothing && pre_ohm_fn(lev)
                solve_fields_implicit_midpoint!(
                    sim.fields, sim.basis_f64, grid, dt_half, lev;
                    Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
                    electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
                    eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
                    n_floor = sim.n_floor,
                )
                post_ohm(lev)
            else
                solve_fields_subcycled!(
                    sim.fields, sim.basis_f64, grid, dt_half, lev;
                    n_sub = n_half, pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm,
                    Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
                    electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
                    eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
                    n_floor = sim.n_floor,
                )
            end
        end
    end
    for lev in 0:(nlev - 1)
        if sim.electron_model === :pe
            advance_electron_pressure_pe!(sim.fields, sim.basis_f64, grid, dt_half, lev; gamma_e = sim.gamma_e, eta = sim.eta, n_floor = sim.n_floor)
        elseif sim.electron_model === :cgl
            advance_electron_pressure_cgl!(sim.fields, sim.basis_f64, grid, dt_half, lev; n_floor = sim.n_floor, isotropization_rate = sim.cgl_isotropization_rate, isotropization_mode = sim.cgl_isotropization_mode)
        end
    end
    return nothing
end

function _advance_fields_half!(
        sim, dt_half::Float64, n_half::Int;
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
    )
    grid = sim.grid
    bc_pre = sim.bcs !== nothing ? _DomainBCPreOhm(sim.fields, grid, sim.bcs) : nothing
    bc_post = sim.bcs !== nothing ? _DomainBCPostOhm(sim.fields, grid, sim.bcs) : nothing
    pre_eff = _compose_ohm_hook(bc_pre, pre_ohm_fn)
    post_eff = _compose_ohm_hook(bc_post, post_ohm_fn)
    obs = sim.obstacle
    masks = sim.obstacle_masks
    if obs !== nothing && masks !== nothing
        return _advance_fields_half_obstacle!(
            sim, obs, masks, dt_half, n_half;
            pre_ohm_fn = pre_eff, post_ohm_fn = post_eff,
        )
    end
    grid = sim.grid
    nlev = n_levels(grid)
    iono_fn = if sim.ionosphere !== nothing && ndim_spatial(grid) == 3
        if !sim.ionosphere.initialized
            update_ionosphere!(sim.ionosphere, sim.fields, sim.basis_f64, grid, sim.t)
        end
        l -> apply_ionosphere_fields_3d!(sim.fields, sim.ionosphere, sim.basis_f64, grid, l)
    else
        nothing
    end
    post_ohm = (iono_fn !== nothing && post_eff !== nothing) ?
        (l -> (iono_fn(l); post_eff(l))) :
        (iono_fn !== nothing ? iono_fn : post_eff)

    if nlev > 1 && sim.field_solver !== :implicit_midpoint && n_half > 1
        # Couple coarse & fine levels between each Faraday substep so mortar ghosts stay fresh
        dt_sub = dt_half / n_half
        for _ in 1:n_half
            for lev in 0:(nlev - 1)
                solve_fields_subcycled!(
                    sim.fields, sim.basis_f64, grid, dt_sub, lev;
                    n_sub = 1, pre_ohm_fn = pre_eff, post_ohm_fn = post_ohm,
                    Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
                    electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
                    eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
                    n_floor = sim.n_floor,
                )
            end
            _sync_amr_em_fields!(sim)
        end
        for lev in 0:(nlev - 1)
            if sim.electron_model === :pe
                advance_electron_pressure_pe!(sim.fields, sim.basis_f64, grid, dt_half, lev; gamma_e = sim.gamma_e, eta = sim.eta, n_floor = sim.n_floor)
            elseif sim.electron_model === :cgl
                advance_electron_pressure_cgl!(sim.fields, sim.basis_f64, grid, dt_half, lev; n_floor = sim.n_floor, isotropization_rate = sim.cgl_isotropization_rate, isotropization_mode = sim.cgl_isotropization_mode)
            end
        end
    else
        for lev in 0:(nlev - 1)
            if sim.field_solver === :implicit_midpoint
                pre_eff !== nothing && pre_eff(lev)
                solve_fields_implicit_midpoint!(
                    sim.fields, sim.basis_f64, grid, dt_half, lev;
                    Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
                    electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
                    eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
                    n_floor = sim.n_floor,
                )
                post_ohm !== nothing && post_ohm(lev)
            else
                solve_fields_subcycled!(
                    sim.fields, sim.basis_f64, grid, dt_half, lev;
                    n_sub = n_half, pre_ohm_fn = pre_eff, post_ohm_fn = post_ohm,
                    Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
                    electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
                    eta = sim.eta, eta_h = sim.eta_h, upwind_fields = sim.upwind_fields,
                    n_floor = sim.n_floor,
                )
            end
            if sim.electron_model === :pe
                advance_electron_pressure_pe!(sim.fields, sim.basis_f64, grid, dt_half, lev; gamma_e = sim.gamma_e, eta = sim.eta, n_floor = sim.n_floor)
            elseif sim.electron_model === :cgl
                advance_electron_pressure_cgl!(sim.fields, sim.basis_f64, grid, dt_half, lev; n_floor = sim.n_floor, isotropization_rate = sim.cgl_isotropization_rate, isotropization_mode = sim.cgl_isotropization_mode)
            end
        end
    end
    return nothing
end

function _refresh_ohm!(sim; pre_ohm_fn = nothing, post_ohm_fn = nothing)
    grid = sim.grid
    nlev = n_levels(grid)
    bc_pre = sim.bcs !== nothing ? _DomainBCPreOhm(sim.fields, grid, sim.bcs) : nothing
    bc_post = sim.bcs !== nothing ? _DomainBCPostOhm(sim.fields, grid, sim.bcs) : nothing
    pre_eff = _compose_ohm_hook(bc_pre, pre_ohm_fn)
    post_eff = _compose_ohm_hook(bc_post, post_ohm_fn)
    obs_post = (sim.obstacle !== nothing && sim.obstacle_masks !== nothing) ?
        _ObstaclePostOhm(sim.fields, sim.obstacle, sim.obstacle_masks, sim.basis_f64, grid) : nothing
    post_eff = _compose_ohm_hook(post_eff, obs_post)
    for lev in 0:(nlev - 1)
        pre_eff !== nothing && pre_eff(lev)
        compute_ohm_electric_field!(
            sim.fields, sim.basis_f64, grid, lev;
            Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
            electron_mass = sim.electron_mass, nu_en = sim.nu_en, un = sim.un,
            eta = sim.eta, n_floor = sim.n_floor,
        )
        post_eff !== nothing && post_eff(lev)
    end
    return nothing
end

function _solve_es_field!(sim, mode::Symbol)
    grid = sim.grid
    nlev = n_levels(grid)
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
    return nothing
end

@noinline function _vlasov_bgk_etd2rk_flow!(
        sim,
        dt_f::Float64,
        pre_ohm_fn,
        post_ohm_fn,
        pin_phase_fn,
    )
    grid = sim.grid
    nlev = n_levels(grid)
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    op = sim.collisions::BGKCollisionOperator

    for s in 1:n_sp, lev in 0:(nlev - 1)
        ps = ms === nothing ? sim.phase[lev + 1] : ms.phases[s][lev + 1]
        _copy_patch_f_to_f0!(ps)
    end

    # Stage 1: f^{(1)} = e^{-z} f^n + phi1 d_1 + ..., f0 <- f_base^{(2)}
    pin_phase_fn !== nothing && pin_phase_fn(sim.t)
    @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
    @timeit sim.timer "Vlasov Stage Update" begin
        for s in 1:n_sp
            pl = ms === nothing ? sim.phase : ms.phases[s]
            qm_s = ms === nothing ? nothing : ms.species[s].qm
            for lev in 0:(nlev - 1)
                ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
                vlasov_stage_update!(
                    pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                    0.0, 1.0, dt_f; dest_field = :rhs, src_field = :f, base_field = :f,
                    qm_override = qm_s, cell_type_imf = ct_imf,
                )
            end
            for lev in (nlev - 1):-1:1
                reflux_coarse_fine_vlasov!(
                    pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, dt_f;
                    dest_field = :rhs, src_field = :f,
                )
            end
            for lev in 0:(nlev - 1)
                ps = pl[lev + 1]
                bgk_etd2rk_stage1!(ps, op, sim.basis_v, grid, dt_f)
                sim.use_limiter && apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
            end
        end
    end
    @timeit sim.timer "Moments" begin
        _recompute_all_moments!(sim)
        _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    end
    _sync_amr_levels!(sim)

    # Stage 2: f^{n+1} = f_base^{(2)} + phi2 d_2 + ...
    pin_phase_fn !== nothing && pin_phase_fn(sim.t + dt_f)
    @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
    @timeit sim.timer "Vlasov Stage Update" begin
        for s in 1:n_sp
            pl = ms === nothing ? sim.phase : ms.phases[s]
            qm_s = ms === nothing ? nothing : ms.species[s].qm
            for lev in 0:(nlev - 1)
                ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
                vlasov_stage_update!(
                    pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                    0.0, 1.0, dt_f; dest_field = :rhs, src_field = :f, base_field = :f,
                    qm_override = qm_s, cell_type_imf = ct_imf,
                )
            end
            for lev in (nlev - 1):-1:1
                reflux_coarse_fine_vlasov!(
                    pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, dt_f;
                    dest_field = :rhs, src_field = :f,
                )
            end
            for lev in 0:(nlev - 1)
                ps = pl[lev + 1]
                bgk_etd2rk_stage2!(ps, op, sim.basis_v, grid, dt_f)
                sim.use_limiter && apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
            end
        end
    end
    @timeit sim.timer "Moments" begin
        _recompute_all_moments!(sim)
        _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    end
    _sync_amr_levels!(sim)
    return nothing
end

@noinline function _vlasov_bgk_etd2rk_es_flow!(
        sim,
        dt_f::Float64,
        mode::Symbol,
        pin_phase_fn,
    )
    grid = sim.grid
    nlev = n_levels(grid)
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    op = sim.collisions::BGKCollisionOperator

    for s in 1:n_sp, lev in 0:(nlev - 1)
        ps = ms === nothing ? sim.phase[lev + 1] : ms.phases[s][lev + 1]
        _copy_patch_f_to_f0!(ps)
    end

    # Stage 1
    pin_phase_fn !== nothing && pin_phase_fn(sim.t)
    _exchange_all_vlasov_ghosts!(sim)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
            vlasov_stage_update!(
                pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 1.0, dt_f; dest_field = :rhs, src_field = :f, base_field = :f,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
        end
        for lev in (nlev - 1):-1:1
            reflux_coarse_fine_vlasov!(
                pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, dt_f;
                dest_field = :rhs, src_field = :f,
            )
        end
        for lev in 0:(nlev - 1)
            ps = pl[lev + 1]
            bgk_etd2rk_stage1!(ps, op, sim.basis_v, grid, dt_f)
            sim.use_limiter && apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
        end
    end
    _recompute_all_moments!(sim)
    _solve_es_field!(sim, mode)
    _sync_amr_levels!(sim)

    # Stage 2
    pin_phase_fn !== nothing && pin_phase_fn(sim.t + dt_f)
    _exchange_all_vlasov_ghosts!(sim)
    for s in 1:n_sp
        pl = ms === nothing ? sim.phase : ms.phases[s]
        qm_s = ms === nothing ? nothing : ms.species[s].qm
        for lev in 0:(nlev - 1)
            ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
            vlasov_stage_update!(
                pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                0.0, 1.0, dt_f; dest_field = :rhs, src_field = :f, base_field = :f,
                qm_override = qm_s, cell_type_imf = ct_imf,
            )
        end
        for lev in (nlev - 1):-1:1
            reflux_coarse_fine_vlasov!(
                pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, dt_f;
                dest_field = :rhs, src_field = :f,
            )
        end
        for lev in 0:(nlev - 1)
            ps = pl[lev + 1]
            bgk_etd2rk_stage2!(ps, op, sim.basis_v, grid, dt_f)
            sim.use_limiter && apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
        end
    end
    _recompute_all_moments!(sim)
    _solve_es_field!(sim, mode)
    _sync_amr_levels!(sim)
    return nothing
end

"Advance `sim` by `dt` using the 3-stage strong-stability-preserving Runge–Kutta (`:ssprk3`) hybrid stepper."
function ssp_rk3_hybrid_step!(
        sim, dt::Real;
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        pin_phase_fn = nothing,
    )
    if sim.grid.is_gpu
        return AMReX.with_julia_stream(; sync_on_exit = false) do
            _ssp_rk3_hybrid_step_impl!(sim, dt, pre_ohm_fn, post_ohm_fn, pin_phase_fn)
        end
    end
    return _ssp_rk3_hybrid_step_impl!(sim, dt, pre_ohm_fn, post_ohm_fn, pin_phase_fn)
end

function _ssp_rk3_hybrid_step_impl!(
        sim, dt::Real,
        pre_ohm_fn,
        post_ohm_fn,
        pin_phase_fn,
    )
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))
    do_strang = _has_strang_collisions(sim)

    if do_strang
        if _apply_collisions_and_sources!(sim, 0.5 * dt_f; include_bgk = false)
            _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
            _sync_amr_levels!(sim)
        end
    end

    # 1. First Faraday half-step (B^n -> B^{n+1/2})
    @timeit sim.timer "Field Subcycle" _advance_fields_half!(sim, 0.5 * dt_f, n_half; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    _sync_amr_levels!(sim)

    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    if _use_bgk_etd2rk(sim)
        _vlasov_bgk_etd2rk_flow!(sim, dt_f, pre_ohm_fn, post_ohm_fn, pin_phase_fn)
    else
        # Save f0 = f^n on all levels (all species)
        for s in 1:n_sp, lev in 0:(nlev - 1)
            ps = ms === nothing ? sim.phase[lev + 1] : ms.phases[s][lev + 1]
            _copy_patch_f_to_f0!(ps)
        end

        # 2. Full 3-stage SSP-RK3 Vlasov step
        for (stage_idx, (cb, cs, cdt)) in enumerate(((0.0, 1.0, dt_f), (0.75, 0.25, 0.25 * dt_f), (1.0 / 3.0, 2.0 / 3.0, (2.0 / 3.0) * dt_f)))
            if pin_phase_fn !== nothing
                t_stage = stage_idx == 1 ? sim.t : (stage_idx == 2 ? sim.t + dt_f : sim.t + 0.5 * dt_f)
                pin_phase_fn(t_stage)
            end
            @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
            @timeit sim.timer "Vlasov Stage Update" begin
                for s in 1:n_sp
                    pl = ms === nothing ? sim.phase : ms.phases[s]
                    qm_s = ms === nothing ? nothing : ms.species[s].qm
                    for lev in 0:(nlev - 1)
                        ps = pl[lev + 1]
                        ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
                        vlasov_stage_update!(
                            ps, sim.fields, sim.basis_x, sim.basis_v, grid,
                            cb, cs, cdt; dest_field = :rhs, src_field = :f, base_field = :f0,
                            qm_override = qm_s, cell_type_imf = ct_imf,
                        )
                    end
                    # Conservative DG mortar refluxing on uncovered coarse elements before swapping rhs -> f
                    for lev in (nlev - 1):-1:1
                        reflux_coarse_fine_vlasov!(
                            pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, cdt;
                            dest_field = :rhs, src_field = :f,
                        )
                    end
                    for lev in 0:(nlev - 1)
                        ps = pl[lev + 1]
                        _swap_patch_f_rhs!(ps)
                        if sim.use_limiter
                            apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
                        end
                    end
                end
            end
            @timeit sim.timer "Moments" begin
                _recompute_all_moments!(sim)
                _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
            end
            _sync_amr_levels!(sim)
        end
    end

    # Apply obstacles, ionosphere, and outer field BCs
    _apply_boundary_hooks_after_vlasov!(sim, dt_f)
    _recompute_all_moments!(sim)

    # 3. Second Faraday half-step (B^{n+1/2} -> B^{n+1})
    @timeit sim.timer "Field Subcycle" _advance_fields_half!(sim, 0.5 * dt_f, n_half; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)

    if do_strang
        if _apply_collisions_and_sources!(sim, 0.5 * dt_f; include_bgk = false)
            _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
        end
    end

    if sim.bcs !== nothing
        for lev in 0:(nlev - 1)
            apply_domain_boundaries_fields!(sim.fields, grid, sim.bcs, lev)
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end

"Advance `sim` by `dt` using the 2-register low-storage SSP-RK2 (`:lowstorage_rk2`) hybrid stepper."
function ssp_rk2_lowstorage_hybrid_step!(
        sim, dt::Real;
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        pin_phase_fn = nothing,
    )
    if sim.grid.is_gpu
        return AMReX.with_julia_stream(; sync_on_exit = false) do
            _ssp_rk2_lowstorage_hybrid_step_impl!(sim, dt, pre_ohm_fn, post_ohm_fn, pin_phase_fn)
        end
    end
    return _ssp_rk2_lowstorage_hybrid_step_impl!(sim, dt, pre_ohm_fn, post_ohm_fn, pin_phase_fn)
end

function _ssp_rk2_lowstorage_hybrid_step_impl!(
        sim, dt::Real,
        pre_ohm_fn,
        post_ohm_fn,
        pin_phase_fn,
    )
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    do_strang = _has_strang_collisions(sim)

    if do_strang
        if _apply_collisions_and_sources!(sim, 0.5 * dt_f; include_bgk = false)
            _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
            _sync_amr_levels!(sim)
        end
    end

    @timeit sim.timer "Field Subcycle" _advance_fields_half!(sim, 0.5 * dt_f, n_half; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
    _sync_amr_levels!(sim)

    if _use_bgk_etd2rk(sim)
        _vlasov_bgk_etd2rk_flow!(sim, dt_f, pre_ohm_fn, post_ohm_fn, pin_phase_fn)
    else
        pin_phase_fn !== nothing && pin_phase_fn(sim.t)
        @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
        @timeit sim.timer "Vlasov Stage Update" begin
            for s in 1:n_sp
                pl = ms === nothing ? sim.phase : ms.phases[s]
                qm_s = ms === nothing ? nothing : ms.species[s].qm
                for lev in 0:(nlev - 1)
                    ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
                    vlasov_stage_update!(
                        pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                        0.0, 1.0, dt_f; dest_field = :f0, src_field = :f, base_field = :f,
                        qm_override = qm_s, cell_type_imf = ct_imf,
                    )
                end
                for lev in (nlev - 1):-1:1
                    reflux_coarse_fine_vlasov!(
                        pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, dt_f;
                        dest_field = :f0, src_field = :f,
                    )
                end
                for lev in 0:(nlev - 1)
                    ps = pl[lev + 1]
                    for patch in values(ps.patches)
                        patch.f, patch.f0 = patch.f0, patch.f
                    end
                    if sim.use_limiter
                        apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
                    end
                end
            end
        end
        _recompute_all_moments!(sim)
        _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
        _sync_amr_levels!(sim)

        pin_phase_fn !== nothing && pin_phase_fn(sim.t + dt_f)
        @timeit sim.timer "Vlasov Ghost Exchange" _exchange_all_vlasov_ghosts!(sim)
        @timeit sim.timer "Vlasov Stage Update" begin
            for s in 1:n_sp
                pl = ms === nothing ? sim.phase : ms.phases[s]
                qm_s = ms === nothing ? nothing : ms.species[s].qm
                for lev in 0:(nlev - 1)
                    ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
                    vlasov_stage_update!(
                        pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                        0.5, 0.5, 0.5 * dt_f; dest_field = :f0, src_field = :f, base_field = :f0,
                        qm_override = qm_s, cell_type_imf = ct_imf,
                    )
                end
                for lev in (nlev - 1):-1:1
                    reflux_coarse_fine_vlasov!(
                        pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, 0.5 * dt_f;
                        dest_field = :f0, src_field = :f,
                    )
                end
                for lev in 0:(nlev - 1)
                    ps = pl[lev + 1]
                    for patch in values(ps.patches)
                        patch.f, patch.f0 = patch.f0, patch.f
                    end
                    if sim.use_limiter
                        apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
                    end
                end
            end
        end
        _recompute_all_moments!(sim)
        _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
        _sync_amr_levels!(sim)
    end

    _apply_boundary_hooks_after_vlasov!(sim, dt_f)
    _recompute_all_moments!(sim)

    @timeit sim.timer "Field Subcycle" _advance_fields_half!(sim, 0.5 * dt_f, n_half; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)

    if do_strang
        if _apply_collisions_and_sources!(sim, 0.5 * dt_f; include_bgk = false)
            _refresh_ohm!(sim; pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn)
        end
    end

    if sim.bcs !== nothing
        for lev in 0:(nlev - 1)
            apply_domain_boundaries_fields!(sim.fields, grid, sim.bcs, lev)
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end

"""
    electrostatic_rk2_step!(sim, dt; mode=:poisson, pin_phase_fn=nothing)

2-stage SSP-RK2 electrostatic Vlasov-Poisson (`mode = :poisson`) or periodic E-region
quasineutral (`mode = :quasineutral`) time step.
"""
function electrostatic_rk2_step!(sim, dt::Real; mode::Symbol = :poisson, pin_phase_fn = nothing)
    if sim.grid.is_gpu
        return AMReX.with_julia_stream(; sync_on_exit = false) do
            _electrostatic_rk2_step_impl!(sim, dt, mode, pin_phase_fn)
        end
    end
    return _electrostatic_rk2_step_impl!(sim, dt, mode, pin_phase_fn)
end

function _electrostatic_rk2_step_impl!(sim, dt::Real, mode::Symbol, pin_phase_fn)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    ms = sim.multispecies
    n_sp = ms === nothing ? 1 : length(ms.species)
    do_strang = _has_strang_collisions(sim)

    if do_strang
        if _apply_collisions_and_sources!(sim, 0.5 * dt_f; include_bgk = false)
            _solve_es_field!(sim, mode)
            _sync_amr_levels!(sim)
        end
    end

    if _use_bgk_etd2rk(sim)
        _vlasov_bgk_etd2rk_es_flow!(sim, dt_f, mode, pin_phase_fn)
    else
        # Stage 1
        pin_phase_fn !== nothing && pin_phase_fn(sim.t)
        _exchange_all_vlasov_ghosts!(sim)
        for s in 1:n_sp
            pl = ms === nothing ? sim.phase : ms.phases[s]
            qm_s = ms === nothing ? nothing : ms.species[s].qm
            for lev in 0:(nlev - 1)
                ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
                vlasov_stage_update!(
                    pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                    0.0, 1.0, dt_f; dest_field = :f0, src_field = :f, base_field = :f,
                    qm_override = qm_s, cell_type_imf = ct_imf,
                )
            end
            for lev in (nlev - 1):-1:1
                reflux_coarse_fine_vlasov!(
                    pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, dt_f;
                    dest_field = :f0, src_field = :f,
                )
            end
            for lev in 0:(nlev - 1)
                ps = pl[lev + 1]
                for patch in values(ps.patches)
                    patch.f, patch.f0 = patch.f0, patch.f
                end
                sim.use_limiter && apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
            end
        end
        _recompute_all_moments!(sim)
        _solve_es_field!(sim, mode)
        _sync_amr_levels!(sim)

        # Stage 2
        pin_phase_fn !== nothing && pin_phase_fn(sim.t + dt_f)
        _exchange_all_vlasov_ghosts!(sim)
        for s in 1:n_sp
            pl = ms === nothing ? sim.phase : ms.phases[s]
            qm_s = ms === nothing ? nothing : ms.species[s].qm
            for lev in 0:(nlev - 1)
                ct_imf = sim.obstacle_masks === nothing ? nothing : sim.obstacle_masks[lev + 1]
                vlasov_stage_update!(
                    pl[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid,
                    0.5, 0.5, 0.5 * dt_f; dest_field = :f0, src_field = :f, base_field = :f0,
                    qm_override = qm_s, cell_type_imf = ct_imf,
                )
            end
            for lev in (nlev - 1):-1:1
                reflux_coarse_fine_vlasov!(
                    pl[lev], pl[lev + 1], sim.basis_x, sim.basis_v, grid, 0.5 * dt_f;
                    dest_field = :f0, src_field = :f,
                )
            end
            for lev in 0:(nlev - 1)
                ps = pl[lev + 1]
                for patch in values(ps.patches)
                    patch.f, patch.f0 = patch.f0, patch.f
                end
                sim.use_limiter && apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
            end
        end
        _recompute_all_moments!(sim)
    end

    _apply_boundary_hooks_after_vlasov!(sim, dt_f)
    if do_strang
        _apply_collisions_and_sources!(sim, 0.5 * dt_f; include_bgk = false)
    end
    _recompute_all_moments!(sim)
    _solve_es_field!(sim, mode)
    _sync_amr_levels!(sim)
    return nothing
end
