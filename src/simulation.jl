# ==============================================================================
# High-Level Simulation Driver & Standard Initializers
# ==============================================================================

"Compile-time mode descriptor encoding `stepper`, `field_solver`, `electron_model`, `limiter_mode`, `amr_subcycle`, `has_amr` (`grid.max_level > 0`), and `sparse` so unused solvers are dead-code-eliminated."
struct _SimMode{ST, FS, EM, LM, SUB, AMR, SPARSE} end

@inline _mode_stepper(::_SimMode{ST}) where {ST} = ST
@inline _mode_field_solver(::_SimMode{ST, FS}) where {ST, FS} = FS
@inline _mode_electron_model(::_SimMode{ST, FS, EM}) where {ST, FS, EM} = EM
@inline _mode_limiter_mode(::_SimMode{ST, FS, EM, LM}) where {ST, FS, EM, LM} = LM
@inline _mode_amr_subcycle(::_SimMode{ST, FS, EM, LM, SUB}) where {ST, FS, EM, LM, SUB} = SUB
@inline _mode_has_amr(::_SimMode{ST, FS, EM, LM, SUB, AMR}) where {ST, FS, EM, LM, SUB, AMR} = AMR
@inline _mode_sparse(::_SimMode{ST, FS, EM, LM, SUB, AMR, SPARSE}) where {ST, FS, EM, LM, SUB, AMR, SPARSE} = SPARSE
@inline _has_amr(s) = _mode_has_amr(getfield(s, :mode))

"""
    Simulation{ND, FT, P, Pv}

User-facing simulation container for `LingXiaoBoltzX`, bundling the AMReX-backed
`DGGrid`, `GLLBasis`, `DGHybridFields`, per-level `PhaseSpaceLevel`s, time-stepping
parameters, and `TimerOutput`.
"""
mutable struct Simulation{ND, FT <: AbstractFloat, P, Pv, Mx, Mv, M64, U <: AbstractUnitSystem, BG, BCs, Obs, Coll, Src, Iono, MS, B, PS <: PhaseSpaceLevel{ND, FT}, GPU, Mode <: _SimMode} <: AbstractPlasmaSimulation
    const grid::DGGrid{ND, GPU}
    const basis_x::GLLBasis{P, FT, Mx}
    const basis_v::GLLBasis{Pv, FT, Mv}
    const basis_f64::GLLBasis{P, Float64, M64}
    const units::U
    const fields::DGHybridFields{ND}
    const phase::Vector{PS}
    t::Float64
    step::Int
    dt::Float64
    const cfl::Float64
    const n_subcycles::Int
    const mode::Mode
    const use_limiter::Bool
    const r_core::Float64
    const Te::Float64
    const gamma_e::Float64
    const electron_mass::Float64
    const nu_en::Float64
    const un::NTuple{3, Float64}
    const E0::NTuple{3, Float64}
    const cgl_isotropization_rate::Float64
    const cgl_isotropization_mode::Symbol
    const eta::Float64
    const eta_h::Float64
    const upwind_fields::Bool
    const upwind_alpha::Float64
    const upwind_mode::Symbol
    const upwind_floor::Float64
    const upwind_alpha_w::Float64
    const n_floor::Float64
    const n_bg::Float64
    const poisson_method::Symbol
    const background_field::BG
    const bc_type::Symbol
    const bcs::BCs
    const obstacle::Obs
    obstacle_masks::Union{Nothing, Vector{AMReX.JliMultiFabAllocated}}
    const collisions::Coll
    const ion_source::Src
    const ionosphere::Iono
    const multispecies::MS
    const adapt_sparse::Bool
    const f_spawn::Float64
    const f_prune::Float64
    const chunk_v::Int
    const max_blocks_per_cell::Int
    const sparse_growth_factor::Float64
    const amr_mortar_plans::Dict{Int, AMRMortarPlan}
    const sldg_ws::Dict{Int, SLDGLevelWorkspace{ND, FT, Array{FT, 6}}}
    const backend::B
    const timer::TimerOutput
end

@inline function Base.getproperty(s::Simulation, name::Symbol)
    if name === :stepper
        return _mode_stepper(getfield(s, :mode))
    elseif name === :field_solver
        return _mode_field_solver(getfield(s, :mode))
    elseif name === :electron_model
        return _mode_electron_model(getfield(s, :mode))
    elseif name === :limiter_mode
        return _mode_limiter_mode(getfield(s, :mode))
    elseif name === :amr_subcycle
        return _mode_amr_subcycle(getfield(s, :mode))
    elseif name === :sparse
        return _mode_sparse(getfield(s, :mode))
    end
    return getfield(s, name)
end

function Base.propertynames(s::Simulation, private::Bool = false)
    return (fieldnames(typeof(s))..., :stepper, :field_solver, :electron_model, :limiter_mode, :amr_subcycle, :sparse)
end

@inline LingXiaoBase.simulation_time(s::Simulation) = s.t
@inline LingXiaoBase.simulation_step(s::Simulation) = s.step
@inline LingXiaoBase.grid(s::Simulation) = s.grid
@inline LingXiaoBase.units(s::Simulation) = s.units

function Simulation(;
        dim::Int = 1,
        N_cells::Union{Int, Tuple} = (dim == 1 ? (16,) : dim == 2 ? (8, 8) : (4, 4, 4)),
        x_bounds::Union{Tuple{Real, Real}, Tuple} = (
            dim == 1 ? ((0.0, 2π),) :
                dim == 2 ? ((0.0, 2π), (0.0, 2π)) :
                ((0.0, 2π), (0.0, 2π), (0.0, 2π))
        ),
        Nv::Union{Int, NTuple{3, Int}} = (8, 8, 8),
        v_bounds::Union{Tuple{Real, Real}, NTuple{3, Tuple{Real, Real}}} = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        P::Int = 4,
        Pv::Int = P,
        FT::Type{<:AbstractFloat} = Float64,
        max_grid_size::Union{Int, NTuple{3, Int}} = 16,
        max_level::Int = 0,
        periodic = nothing,
        periodic_v::Bool = false,
        qm::Real = 1.0,
        Bx0 = nothing,
        ch = nothing,
        cp::Real = 0.1,
        cfl::Real = 0.35,
        n_subcycles::Int = 4,
        stepper::Symbol = :ssprk3,
        field_solver::Symbol = :explicit_rk3,
        use_limiter::Bool = true,
        limiter_mode::Symbol = :zhang_shu,
        r_core::Real = 1.5,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        cgl_isotropization_rate::Real = 0.0,
        cgl_isotropization_mode::Symbol = :marginal,
        eta::Real = 0.0,
        eta_h::Real = 0.0,
        upwind_fields::Bool = false,
        upwind_alpha::Real = 0.5,
        upwind_mode::Symbol = :isotropic,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        n_floor::Real = 1.0e-4,
        n_bg::Real = 1.0,
        poisson_method::Symbol = :auto,
        background_field::Union{Nothing, AbstractBackgroundField} = nothing,
        bc_type::Symbol = :outflow,
        bcs::Union{Nothing, DomainBoundaries} = nothing,
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        collisions::Union{Nothing, AbstractCollisionOperator} = nothing,
        ion_source::Union{Nothing, IonNeutralSource} = nothing,
        ionosphere = nothing,
        species::Union{Nothing, Vector{IonSpecies}} = nothing,
        sparse::Bool = false,
        adapt_sparse::Bool = false,
        f_spawn::Real = 1.0e-7,
        f_prune::Real = 1.0e-9,
        chunk_v::Int = 8,
        max_blocks_per_cell::Int = 0,
        sparse_growth_factor::Real = 1.5,
        amr_subcycle::Bool = false,
        refine_boxes::Vector{NTuple{6, Float64}} = NTuple{6, Float64}[],
        units::AbstractUnitSystem = NormalizedUnits(),
        grid_override::Union{Nothing, DGGrid} = nothing,
        backend = nothing,
    )
    dim in (1, 2, 3) || throw(ArgumentError("Unsupported spatial dimension dim = $dim; expected 1, 2, or 3"))
    P >= 2 || throw(ArgumentError("Spatial polynomial order P must be >= 2 (got $P)"))
    Pv >= 2 || throw(ArgumentError("Velocity polynomial order Pv must be >= 2 (got $Pv)"))
    cfl > 0 || throw(ArgumentError("CFL number must be positive (got $cfl)"))
    stepper in (:ssprk3, :lowstorage_rk2, :poisson_rk2, :quasineutral, :imex_ark2, :lts, :boris_strang, :sldg) ||
        throw(ArgumentError("Unsupported stepper :$stepper"))
    limiter_mode in (:zhang_shu, :subcell, :moment_preserving) ||
        throw(ArgumentError("Unsupported limiter_mode :$limiter_mode"))
    field_solver in (:explicit_rk3, :implicit_midpoint) ||
        throw(ArgumentError("Unsupported field_solver :$field_solver"))
    electron_model in (:isothermal, :adiabatic, :pe, :cgl, :inertial) ||
        throw(ArgumentError("Unsupported electron_model :$electron_model"))
    cgl_isotropization_mode in (:marginal, :isotropic) ||
        throw(ArgumentError("Unsupported cgl_isotropization_mode :$cgl_isotropization_mode"))
    bc_type in (:outflow, :reflect, :reflect_odd) ||
        throw(ArgumentError("Unsupported bc_type :$bc_type"))
    adapt_sparse && !sparse &&
        throw(ArgumentError("adapt_sparse = true requires sparse = true"))
    max_blocks_per_cell >= 0 ||
        throw(ArgumentError("max_blocks_per_cell must be >= 0 (got $max_blocks_per_cell)"))
    gf = Float64(sparse_growth_factor)
    gf > 1.0 || throw(ArgumentError("sparse_growth_factor must be > 1.0 (got $sparse_growth_factor)"))
    ua = Float64(upwind_alpha)
    ua >= 0.0 || throw(ArgumentError("upwind_alpha must be >= 0 (got $upwind_alpha)"))
    upwind_mode in (:isotropic, :sensor) ||
        throw(ArgumentError("Unsupported upwind_mode :$upwind_mode; expected :isotropic or :sensor"))
    uf = Float64(upwind_floor)
    (uf >= 0.0 && uf <= 1.0) ||
        throw(ArgumentError("upwind_floor must be in [0, 1] (got $upwind_floor)"))
    uaw = Float64(upwind_alpha_w)
    uaw >= 0.0 || throw(ArgumentError("upwind_alpha_w must be >= 0 (got $upwind_alpha_w)"))

    grid = if grid_override !== nothing
        grid_override::DGGrid{dim}
    else
        n_sp = N_cells isa Int ? ntuple(_ -> N_cells, Val(dim)) : NTuple{dim, Int}(N_cells)
        xb = if x_bounds isa Tuple{Real, Real}
            ntuple(_ -> x_bounds, Val(dim))
        else
            NTuple{dim, Tuple{Real, Real}}(x_bounds)
        end
        nv3 = Nv isa Int ? (Nv, Nv, Nv) : Nv
        vb3 = v_bounds isa Tuple{Real, Real} ? (v_bounds, v_bounds, v_bounds) : v_bounds
        per = if periodic === nothing
            ntuple(_ -> true, Val(dim))
        elseif periodic isa Bool
            ntuple(_ -> periodic, Val(dim))
        else
            NTuple{dim, Bool}(periodic)
        end

        bx0_val = Bx0 === nothing ? (dim == 1 ? 1.0 : 0.0) : Float64(Bx0)
        ch_val = ch === nothing ? (dim >= 2 ? 1.0 : 0.0) : Float64(ch)

        DGGrid{dim}(
            n_sp, xb, nv3, vb3;
            P = P, Pv = Pv, is_periodic = per, periodic_v = periodic_v,
            max_level = max_level, max_grid_size = max_grid_size,
            qm = qm, Bx0 = bx0_val, ch = ch_val, cp = cp,
            refine_boxes = refine_boxes,
        )
    end

    if stepper === :sldg && grid.is_gpu
        throw(
            ArgumentError(
                "stepper = :sldg is not yet implemented for GPU backends; use CPU or stepper = :boris_strang",
            ),
        )
    end

    Pg = grid.P
    Pvg = grid.Pv
    mode = _SimMode{stepper, field_solver, electron_model, limiter_mode, amr_subcycle, grid.max_level > 0, sparse}()
    ionosphere_eff = _wrap_ionosphere_cfg(ionosphere)
    if ionosphere_eff !== nothing
        dim == 3 || throw(ArgumentError("Ionosphere coupling requires dim = 3"))
        obstacle === nothing || throw(ArgumentError("Cannot specify both `obstacle` and `ionosphere` simultaneously"))
    end
    be = backend === nothing ? (grid.is_gpu ? cuda_backend() : HostBackend()) : backend

    return _build_simulation(
        grid, Val(Pg), Val(Pvg), FT, mode,
        Float64(cfl), n_subcycles, use_limiter, Float64(r_core),
        Float64(Te), Float64(gamma_e), Float64(electron_mass), Float64(nu_en),
        (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        (Float64(E0[1]), Float64(E0[2]), Float64(E0[3])),
        Float64(cgl_isotropization_rate), cgl_isotropization_mode,
        Float64(eta), Float64(eta_h), upwind_fields, ua, upwind_mode, uf, uaw, Float64(n_floor), Float64(n_bg),
        poisson_method, background_field, bc_type, bcs, obstacle, collisions, ion_source,
        ionosphere_eff, species, adapt_sparse, Float64(f_spawn), Float64(f_prune),
        chunk_v, max_blocks_per_cell, gf, units, be,
    )
end

function _build_simulation(
        grid::DGGrid{ND, GPU},
        ::Val{Pg},
        ::Val{Pvg},
        ::Type{FT},
        mode::Mode,
        cfl::Float64,
        n_subcycles::Int,
        use_limiter::Bool,
        r_core::Float64,
        Te::Float64,
        gamma_e::Float64,
        electron_mass::Float64,
        nu_en::Float64,
        un::NTuple{3, Float64},
        E0::NTuple{3, Float64},
        cgl_isotropization_rate::Float64,
        cgl_isotropization_mode::Symbol,
        eta::Float64,
        eta_h::Float64,
        upwind_fields::Bool,
        upwind_alpha::Float64,
        upwind_mode::Symbol,
        upwind_floor::Float64,
        upwind_alpha_w::Float64,
        n_floor::Float64,
        n_bg::Float64,
        poisson_method::Symbol,
        background_field::BG,
        bc_type::Symbol,
        bcs::BCs,
        obstacle::Obs,
        collisions::Coll,
        ion_source::Src,
        ionosphere_eff::Iono,
        species::Union{Nothing, Vector{IonSpecies}},
        adapt_sparse::Bool,
        f_spawn::Float64,
        f_prune::Float64,
        chunk_v::Int,
        max_blocks_per_cell::Int,
        gf::Float64,
        units::U,
        be::B,
    ) where {ND, GPU, Pg, Pvg, FT <: AbstractFloat, Mode <: _SimMode, U <: AbstractUnitSystem, BG, BCs, Obs, Coll, Src, Iono, B}
    bx_ft = gll_basis(Val(Pg), FT)
    bv_ft = gll_basis(Val(Pvg), FT)
    bx_f64 = gll_basis(Val(Pg), Float64)
    em = _mode_electron_model(mode)
    stepper = _mode_stepper(mode)
    sparse = _mode_sparse(mode)
    fields = DGHybridFields(grid; has_B0 = (background_field !== nothing), has_cgl = (em === :cgl))
    if background_field !== nothing
        fill_background_field!(fields, background_field, bx_f64, grid)
    end

    nlev = n_levels(grid)
    low_st = (stepper in (:lowstorage_rk2, :poisson_rk2, :quasineutral)) && collisions === nothing
    ms_state = species === nothing ? nothing : MultiSpeciesState(
            FT, species, grid;
            sparse = sparse, max_blocks_per_cell = max_blocks_per_cell,
            sparse_growth_factor = gf, low_storage = low_st, chunk_v = chunk_v, backend = be,
        )
    phase = ms_state !== nothing ? ms_state.phases[1] : [
            PhaseSpaceLevel(
                FT, grid, lev;
                sparse = sparse, max_blocks_per_cell = max_blocks_per_cell,
                sparse_growth_factor = gf, low_storage = low_st, chunk_v = chunk_v, backend = be,
            )
            for lev in 0:(nlev - 1)
        ]
    obs_masks = obstacle === nothing ? nothing : build_obstacle_masks(obstacle, bx_f64, grid)

    return Simulation{
        ND, FT, Pg, Pvg, typeof(bx_ft.D), typeof(bv_ft.D), typeof(bx_f64.D),
        U, BG, BCs, Obs, Coll, Src, Iono, typeof(ms_state), B, eltype(phase), GPU, Mode,
    }(
        grid, bx_ft, bv_ft, bx_f64, units, fields, phase,
        0.0, 0, 0.0, cfl, n_subcycles, mode, use_limiter, r_core,
        Te, gamma_e, electron_mass, nu_en, un, E0,
        cgl_isotropization_rate, cgl_isotropization_mode,
        eta, eta_h, upwind_fields, upwind_alpha, upwind_mode, upwind_floor, upwind_alpha_w, n_floor, n_bg,
        poisson_method, background_field, bc_type, bcs, obstacle, obs_masks, collisions, ion_source,
        ionosphere_eff, ms_state, adapt_sparse, f_spawn, f_prune,
        chunk_v, max_blocks_per_cell, gf, Dict{Int, AMRMortarPlan}(),
        Dict{Int, SLDGLevelWorkspace{ND, FT, Array{FT, 6}}}(), be, TimerOutput(),
    )
end

@inline function _compute_stepper_dt(sim::Simulation)::Float64
    if _has_amr(sim) && sim.amr_subcycle && n_levels(sim.grid) > 1 && sim.stepper === :ssprk3
        return compute_subcycle_dt(sim)
    elseif sim.stepper === :sldg
        return compute_sldg_dt(sim)
    elseif sim.stepper === :boris_strang
        return compute_boris_dt(sim)
    else
        return compute_vlasov_dt(sim)
    end
end

"""
    step!(sim::Simulation; dt=nothing)

Advance `sim` by one time step (`dt` computed from `compute_vlasov_dt(sim)`,
`compute_boris_dt(sim)` for `:boris_strang`, `compute_sldg_dt(sim)` for `:sldg`,
or `compute_subcycle_dt(sim)` when `sim.amr_subcycle` is enabled) using the
configured `sim.stepper`, updating `sim.t` and `sim.step`.
"""
function LingXiaoBase.step!(
        sim::Simulation;
        dt::Union{Nothing, Real} = nothing,
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        pin_phase_fn = nothing,
    )
    use_subcycle = _has_amr(sim) && sim.amr_subcycle && n_levels(sim.grid) > 1 && sim.stepper === :ssprk3
    dt_val = dt === nothing ? _compute_stepper_dt(sim) : Float64(dt)
    sim.dt = dt_val

    if use_subcycle
        subcycle_amr_step!(
            sim, dt_val;
            pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn, pin_phase_fn = pin_phase_fn,
        )
    elseif sim.stepper === :ssprk3
        ssp_rk3_hybrid_step!(
            sim, dt_val;
            pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn, pin_phase_fn = pin_phase_fn,
        )
    elseif sim.stepper === :lowstorage_rk2
        ssp_rk2_lowstorage_hybrid_step!(
            sim, dt_val;
            pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn, pin_phase_fn = pin_phase_fn,
        )
    elseif sim.stepper === :poisson_rk2
        electrostatic_rk2_step!(sim, dt_val; mode = :poisson, pin_phase_fn = pin_phase_fn)
    elseif sim.stepper === :quasineutral
        electrostatic_rk2_step!(sim, dt_val; mode = :quasineutral, pin_phase_fn = pin_phase_fn)
    elseif sim.stepper === :imex_ark2
        imex_ark2_hybrid_step!(sim, dt_val)
    elseif sim.stepper === :lts
        lts_hybrid_step!(sim, dt_val; r_core = sim.r_core)
    elseif sim.stepper === :boris_strang
        boris_strang_hybrid_step!(
            sim, dt_val;
            pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn, pin_phase_fn = pin_phase_fn,
        )
    elseif sim.stepper === :sldg
        sldg_hybrid_step!(
            sim, dt_val;
            pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn, pin_phase_fn = pin_phase_fn,
        )
    end

    if sim.sparse && sim.adapt_sparse
        phase_lists = sim.multispecies !== nothing ? sim.multispecies.phases : (sim.phase,)
        for pl in phase_lists, lev in 0:finest_level(sim.grid)
            activate_halo_blocks!(pl[lev + 1], sim.grid; f_spawn = sim.f_spawn)
            prune_empty_blocks!(pl[lev + 1], sim.grid; f_prune = sim.f_prune)
        end
    end

    sim.t += dt_val
    sim.step += 1
    return sim
end

"""
    reallocate_fields!(sim::Simulation)

Rebuild `sim.grid.geoms` and all per-level field, moment, phase-space, multispecies,
and obstacle-mask containers on `sim` to match the current `sim.grid.amr` hierarchy
(e.g. after an external shared-`AmrCore` regrid). Existing state is cleared; callers
preserving state across regrid should snapshot prior to regridding and restore overlaps
afterward.
"""
function LingXiaoBase.reallocate_fields!(sim::Simulation{ND, FT}) where {ND, FT}
    grid = sim.grid
    empty!(grid.geoms)
    append!(grid.geoms, cache_level_geometries(grid.amr))
    nlev = n_levels(grid)
    nn = sim.fields.n_nodes
    low_st = (sim.stepper in (:lowstorage_rk2, :poisson_rk2, :quasineutral)) && sim.collisions === nothing

    for fv in _all_field_vecs(sim.fields)
        resize!(fv, nlev)
        for lev in 0:(nlev - 1)
            fv[lev + 1] = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
        end
    end
    for lev in 0:(nlev - 1)
        AMReX.set_val!(sim.fields.n[lev + 1], 1.0)
        if ND == 1
            AMReX.set_val!(sim.fields.Bx[lev + 1], grid.Bx0)
        end
    end

    ms = sim.multispecies
    phase_lists = ms !== nothing ? ms.phases : (sim.phase,)
    for pl in phase_lists
        resize!(pl, nlev)
        for lev in 0:(nlev - 1)
            pl[lev + 1] = PhaseSpaceLevel(
                FT, grid, lev;
                sparse = sim.sparse,
                max_blocks_per_cell = sim.max_blocks_per_cell,
                sparse_growth_factor = sim.sparse_growth_factor,
                low_storage = low_st, chunk_v = sim.chunk_v, backend = sim.backend,
            )
        end
    end
    empty!(sim.amr_mortar_plans)
    empty!(sim.sldg_ws)
    empty!(sim.fields.closure_ws.slots)
    empty!(sim.fields.closure_ws.obstacle_laplace)
    if ms !== nothing
        for s in 1:length(ms.species)
            for sv in (ms.n_s[s], ms.ux_s[s], ms.uy_s[s], ms.uz_s[s])
                resize!(sv, nlev)
                for lev in 0:(nlev - 1)
                    sv[lev + 1] = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
                end
            end
        end
    end
    if sim.background_field !== nothing
        fill_background_field!(sim.fields, sim.background_field, sim.basis_f64, grid)
    end
    if sim.obstacle !== nothing
        sim.obstacle_masks = build_obstacle_masks(sim.obstacle, sim.basis_f64, grid)
    end
    return sim
end

"""
    run_simulation!(sim; t_end, dt=nothing, max_steps=100_000)

Advance `sim` until `sim.t >= t_end` (or `max_steps` steps).
"""
function run_simulation!(
        sim::Simulation;
        t_end::Real,
        dt::Union{Nothing, Real} = nothing,
        max_steps::Int = 100_000,
        callbacks::AbstractVector{<:AbstractCallback} = AbstractCallback[],
    )
    t_target = Float64(t_end)
    n = 0
    while sim.t < t_target - 1.0e-12 && n < max_steps
        dt_step = dt === nothing ? _compute_stepper_dt(sim) : Float64(dt)
        dt_step = min(dt_step, t_target - sim.t)
        step!(sim; dt = dt_step)
        n += 1
        for cb in callbacks
            cb(sim)
        end
    end
    return sim
end

# ==============================================================================
# Standard Initializers (Maxwellian & Circularly Polarized Alfvén Waves)
# ==============================================================================

function _seed_patch_from_fn!(
        patch::PhasePatch{ND, FT},
        f_fn::F,
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        grid::DGGrid{ND},
        geom::AMReX.JlGeometry;
        f_thresh::Real = 1.0e-7,
    ) where {ND, FT, P, Pv, F}
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = basis_x.ξ
    ξv = basis_v.ξ
    nvx, nvy, nvz = grid.Nv
    rx, ry, rz = patch.rx, patch.ry, patch.rz
    is_gpu = _is_gpu_patch(patch)

    if !patch.sparse
        n_act = patch.n_active
        coords_h = is_gpu ? Array(@view(patch.block_coords[:, 1:n_act])) : patch.block_coords
        f_h = is_gpu ? zeros(FT, Pv, Pv, Pv, P^ND, n_act) : patch.f
        f0_h = is_gpu ? f_h : patch.f0
        @inbounds for b in 1:n_act
            ci, cj, ck = Int(coords_h[1, b]), Int(coords_h[2, b]), Int(coords_h[3, b])
            ivx, ivy, ivz = Int(coords_h[4, b]), Int(coords_h[5, b]), Int(coords_h[6, b])
            for sp in 1:(P^ND)
                x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(ND))
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                    val = FT(f_fn(x, y, z, vx, vy, vz))
                    f_h[β, γ, δ, sp, b] = val
                    if !is_gpu
                        f0_h[β, γ, δ, sp, b] = val
                    end
                end
            end
        end
        if is_gpu && n_act > 0
            copyto!(@view(patch.f[:, :, :, :, 1:n_act]), f_h)
            copyto!(@view(patch.f0[:, :, :, :, 1:n_act]), f_h)
        end
    else
        # Sparse seeding: activate blocks exceeding f_thresh plus a 1-block velocity halo
        thresh = Float64(f_thresh)
        active = Set{NTuple{6, Int}}()
        for k in rz, j in ry, i in rx
            xc = plo[1] + (i + 0.5) * dx[1]
            yc = ND >= 2 ? plo[2] + (j + 0.5) * dx[2] : 0.0
            zc = ND >= 3 ? plo[3] + (k + 0.5) * dx[3] : 0.0
            core_v = Set{NTuple{3, Int}}()
            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                vxc = grid.vmin[1] + (ivx - 0.5) * grid.dv[1]
                vyc = grid.vmin[2] + (ivy - 0.5) * grid.dv[2]
                vzc = grid.vmin[3] + (ivz - 0.5) * grid.dv[3]
                if f_fn(xc, yc, zc, vxc, vyc, vzc) >= thresh
                    push!(core_v, (ivx, ivy, ivz))
                end
            end
            for (ivx, ivy, ivz) in core_v
                push!(active, (i, j, k, ivx, ivy, ivz))
                ivx < nvx && push!(active, (i, j, k, ivx + 1, ivy, ivz))
                ivx > 1   && push!(active, (i, j, k, ivx - 1, ivy, ivz))
                ivy < nvy && push!(active, (i, j, k, ivx, ivy + 1, ivz))
                ivy > 1   && push!(active, (i, j, k, ivx, ivy - 1, ivz))
                ivz < nvz && push!(active, (i, j, k, ivx, ivy, ivz + 1))
                ivz > 1   && push!(active, (i, j, k, ivx, ivy, ivz - 1))
            end
        end
        alist = sort!(collect(active))
        n_act = length(alist)
        ensure_patch_capacity!(patch, n_act)
        patch.n_active = n_act
        coords_h = is_gpu ? zeros(Int32, 6, n_act) : patch.block_coords
        f_h = is_gpu ? zeros(FT, Pv, Pv, Pv, P^ND, n_act) : patch.f
        @inbounds for (b, t) in enumerate(alist)
            ci, cj, ck, ivx, ivy, ivz = t
            coords_h[1, b] = Int32(ci); coords_h[2, b] = Int32(cj); coords_h[3, b] = Int32(ck)
            coords_h[4, b] = Int32(ivx); coords_h[5, b] = Int32(ivy); coords_h[6, b] = Int32(ivz)
            for sp in 1:(P^ND)
                x, y, z = _spatial_coords_of_node(ci, cj, ck, sp, P, ξx, plo, dx, Val(ND))
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                    val = FT(f_fn(x, y, z, vx, vy, vz))
                    f_h[β, γ, δ, sp, b] = val
                    if !is_gpu
                        patch.f0[β, γ, δ, sp, b] = val
                    end
                end
            end
        end
        if is_gpu && n_act > 0
            copyto!(@view(patch.block_coords[:, 1:n_act]), coords_h)
            copyto!(@view(patch.f[:, :, :, :, 1:n_act]), f_h)
            copyto!(@view(patch.f0[:, :, :, :, 1:n_act]), f_h)
        end
        _build_patch_neighbors!(patch, grid.periodic_v)
    end
    return nothing
end

@inline function _spatial_coords_of_node(ci::Int, cj::Int, ck::Int, sp::Int, P::Int, ξx, plo, dx, ::Val{1})
    x = plo[1] + dx[1] * (ci + (Float64(ξx[sp]) + 1.0) * 0.5)
    return (x, 0.0, 0.0)
end

@inline function _spatial_coords_of_node(ci::Int, cj::Int, ck::Int, sp::Int, P::Int, ξx, plo, dx, ::Val{2})
    ax = (sp - 1) % P + 1
    ay = (sp - 1) ÷ P + 1
    x = plo[1] + dx[1] * (ci + (Float64(ξx[ax]) + 1.0) * 0.5)
    y = plo[2] + dx[2] * (cj + (Float64(ξx[ay]) + 1.0) * 0.5)
    return (x, y, 0.0)
end

@inline function _spatial_coords_of_node(ci::Int, cj::Int, ck::Int, sp::Int, P::Int, ξx, plo, dx, ::Val{3})
    ax = (sp - 1) % P + 1
    rem1 = (sp - 1) ÷ P
    ay = rem1 % P + 1
    az = rem1 ÷ P + 1
    x = plo[1] + dx[1] * (ci + (Float64(ξx[ax]) + 1.0) * 0.5)
    y = plo[2] + dx[2] * (cj + (Float64(ξx[ay]) + 1.0) * 0.5)
    z = plo[3] + dx[3] * (ck + (Float64(ξx[az]) + 1.0) * 0.5)
    return (x, y, z)
end

function _fill_B_mf_from_fn!(
        bx_mf, by_mf, bz_mf, B_fn::F, P::Int, nn::Int, ξx, plo, dx, ::Val{ND},
    ) where {ND, F}
    AMReX.each_fab(bx_mf) do mfi, vbx, bx_arr
        by_arr = AMReX.array4(by_mf, mfi)
        bz_arr = AMReX.array4(bz_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            for sp in 1:nn
                x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                bx, by, bz = B_fn(x, y, z)
                bx_arr[i, j, k, sp] = bx
                by_arr[i, j, k, sp] = by
                bz_arr[i, j, k, sp] = bz
            end
        end
    end
    return nothing
end

@noinline function _post_init_moments_and_fields!(sim::Simulation{ND}) where {ND}
    grid = sim.grid
    for lev in 0:finest_level(grid)
        L = lev + 1
        compute_moments!(sim.fields, sim.phase[L], sim.basis_v, grid; n_floor = sim.n_floor)
        if sim.Te > 0.0
            initialize_electron_pressure!(
                sim.fields, grid, sim.Te;
                gamma_e = sim.gamma_e, electron_model = sim.electron_model, n_floor = sim.n_floor,
            )
        end
        if sim.stepper === :poisson_rk2
            solve_poisson!(sim.fields, sim.basis_f64, grid, lev; n_bg = sim.n_bg, method = sim.poisson_method)
        elseif sim.stepper === :quasineutral
            solve_quasineutral!(
                sim.fields, sim.basis_f64, grid, lev;
                Te = sim.Te, nu_en = sim.nu_en, electron_mass = sim.electron_mass,
                E0 = sim.E0, un = sim.un, n_floor = sim.n_floor,
            )
        else
            _compute_ohm_electric_field!(
                sim.fields, sim.basis_f64, grid, lev, Val(sim.electron_model),
                sim.Te, sim.gamma_e, sim.electron_mass, sim.nu_en, sim.un,
                sim.eta, sim.n_floor,
            )
        end
    end
    _sync_amr_levels!(sim)
    return nothing
end

"""
    init_maxwellian!(sim; n_fn=(x,y,z)->1.0, u_fn=(x,y,z)->(0.0,0.0,0.0),
                     B_fn=(x,y,z)->(sim.grid.Bx0, 0.0, 0.0), vth=0.5, f_thresh=1e-7)

Initialize all AMR levels of `sim` with a locally shifted Maxwellian ion distribution
and magnetic field `B_fn(x, y, z)`, then compute consistent moments and electric field.
"""
function init_maxwellian!(
        sim::Simulation{ND};
        n_fn = (x, y, z) -> 1.0,
        u_fn = (x, y, z) -> (0.0, 0.0, 0.0),
        B_fn = (x, y, z) -> (sim.grid.Bx0, 0.0, 0.0),
        vth::Real = 0.5,
        f_thresh::Real = 1.0e-7,
    ) where {ND}
    grid = sim.grid
    P = grid.P
    nn = P^ND
    inv_2vth2 = 1.0 / (2.0 * Float64(vth)^2)
    ξv = sim.basis_v.ξ
    wv = sim.basis_v.w
    nv = grid.Nv
    vmin = grid.vmin
    dv = grid.dv

    last_x = Ref(NaN)
    last_y = Ref(NaN)
    last_z = Ref(NaN)
    last_amp = Ref(0.0)
    last_ux = Ref(0.0)
    last_uy = Ref(0.0)
    last_uz = Ref(0.0)

    f_fn(x, y, z, vx, vy, vz) = begin
        xf = Float64(x)
        yf = Float64(y)
        zf = Float64(z)
        if xf !== last_x[] || yf !== last_y[] || zf !== last_z[]
            nv_dens = Float64(n_fn(x, y, z))
            ux, uy, uz = u_fn(x, y, z)
            uxf, uyf, uzf = Float64(ux), Float64(uy), Float64(uz)
            qx = _discrete_maxwellian_q1d(uxf, inv_2vth2, vmin[1], dv[1], nv[1], ξv, wv)
            qy = _discrete_maxwellian_q1d(uyf, inv_2vth2, vmin[2], dv[2], nv[2], ξv, wv)
            qz = _discrete_maxwellian_q1d(uzf, inv_2vth2, vmin[3], dv[3], nv[3], ξv, wv)
            last_x[] = xf
            last_y[] = yf
            last_z[] = zf
            last_ux[] = uxf
            last_uy[] = uyf
            last_uz[] = uzf
            last_amp[] = nv_dens / max(1.0e-30, qx * qy * qz)
        end
        last_amp[] * exp(-((vx - last_ux[])^2 + (vy - last_uy[])^2 + (vz - last_uz[])^2) * inv_2vth2)
    end

    _with_gpu_stream(grid; sync_on_exit = true) do
        for lev in 0:finest_level(grid)
            L = lev + 1
            geom = AMReX.geometry(grid, lev)
            plo = AMReX.prob_lo_tuple(geom)
            dx = AMReX.cell_sizes(geom)
            ξx = sim.basis_f64.ξ

            if grid.is_gpu
                bx_h = AMReX.pinned_multifab(sim.fields.Bx[L])
                by_h = AMReX.pinned_multifab(sim.fields.By[L])
                bz_h = AMReX.pinned_multifab(sim.fields.Bz[L])
                _fill_B_mf_from_fn!(bx_h, by_h, bz_h, B_fn, P, nn, ξx, plo, dx, Val(ND))
                AMReX.copy_mf_to_device!(sim.fields.Bx[L], bx_h; nghost = Int32(0))
                AMReX.copy_mf_to_device!(sim.fields.By[L], by_h; nghost = Int32(0))
                AMReX.copy_mf_to_device!(sim.fields.Bz[L], bz_h; nghost = Int32(0))
            else
                _fill_B_mf_from_fn!(sim.fields.Bx[L], sim.fields.By[L], sim.fields.Bz[L], B_fn, P, nn, ξx, plo, dx, Val(ND))
            end
            AMReX.set_val!(sim.fields.psi[L], 0.0)

            for patch in values(sim.phase[L].patches)
                _seed_patch_from_fn!(patch, f_fn, sim.basis_x, sim.basis_v, grid, geom; f_thresh = f_thresh)
            end
        end
        _post_init_moments_and_fields!(sim)
    end
    return sim
end

function _init_alfven_wave!(sim::Simulation, dB::Real, vth::Real, Bx0::Real, k, f_thresh::Real)
    Lx = sim.grid.prob_hi[1] - sim.grid.prob_lo[1]
    kw = k === nothing ? (2π / Lx) : Float64(k)
    dBf = Float64(dB)
    Bx0f = Float64(Bx0)
    return init_maxwellian!(
        sim;
        n_fn = (x, y, z) -> 1.0,
        u_fn = (x, y, z) -> (0.0, -dBf * cos(kw * x), -dBf * sin(kw * x)),
        B_fn = (x, y, z) -> (Bx0f, dBf * cos(kw * x), dBf * sin(kw * x)),
        vth = vth,
        f_thresh = f_thresh,
    )
end

"""
    init_alfven_wave_1d!(sim; dB=0.1, vth=0.5, k=nothing, f_thresh=1e-7)

Initialize a forward-propagating circularly polarized Alfvén wave in 1D3V:
`By = dB cos(kx)`, `Bz = dB sin(kx)`, `uy = -dB cos(kx)`, `uz = -dB sin(kx)`.
"""
init_alfven_wave_1d!(sim::Simulation{1}; dB::Real = 0.1, vth::Real = 0.5, k = nothing, f_thresh::Real = 1.0e-7) =
    _init_alfven_wave!(sim, dB, vth, sim.grid.Bx0, k, f_thresh)

"""
    init_alfven_wave_2d!(sim; dB=0.1, vth=0.5, Bx0=1.0, k=nothing, f_thresh=1e-7)

Initialize a 2D3V circularly polarized Alfvén wave propagating along `x` with guide field `Bx0`.
"""
init_alfven_wave_2d!(sim::Simulation{2}; dB::Real = 0.1, vth::Real = 0.5, Bx0::Real = 1.0, k = nothing, f_thresh::Real = 1.0e-7) =
    _init_alfven_wave!(sim, dB, vth, Bx0, k, f_thresh)

"""
    init_alfven_wave_3d!(sim; dB=0.1, vth=0.5, Bx0=1.0, k=nothing, f_thresh=1e-7)

Initialize a 3D3V circularly polarized Alfvén wave propagating along `x` with guide field `Bx0`.
"""
init_alfven_wave_3d!(sim::Simulation{3}; dB::Real = 0.1, vth::Real = 0.5, Bx0::Real = 1.0, k = nothing, f_thresh::Real = 1.0e-7) =
    _init_alfven_wave!(sim, dB, vth, Bx0, k, f_thresh)
