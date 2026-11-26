# ==============================================================================
# CFL Alleviation Steppers: :imex_ark2, :lts (Velocity-Shell LTS), :boris_strang
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. Exact Rodrigues Rotation & Lagrange Evaluation (for :boris_strang)
# ------------------------------------------------------------------------------

"Apply exact Boris/Rodrigues velocity rotation around `B` for `qm_dt = (q/m) dt`."
@inline function rodrigues_rotate(v::SVector{3, Float64}, B::SVector{3, Float64}, qm_dt::Float64)::SVector{3, Float64}
    bmag = norm(B)
    bmag < 1.0e-15 && return v
    # Boris / exact Rodrigues rotation around b̂ by angle θ = -qm * |B| * dt
    t = (0.5 * qm_dt) .* B
    s = (2.0 / (1.0 + dot(t, t))) .* t
    v_prime = v + cross(v, t)
    return v + cross(v_prime, s)
end

@inline function _lagrange_eval_1d(vals, ξ_nodes::SVector{P, FT}, x::Float64) where {P, FT}
    res = 0.0
    @inbounds for j in 1:P
        xj = Float64(ξ_nodes[j])
        lj = 1.0
        for k in 1:P
            k == j && continue
            xk = Float64(ξ_nodes[k])
            lj *= (x - xk) / (xj - xk)
        end
        res += Float64(vals[j]) * lj
    end
    return res
end

"""
    boris_rotation_step!(ps, fields, basis_v, grid, dt)

Exact semi-Lagrangian Boris/Rodrigues velocity-space gyro-rotation `f(x, v) <- f(x, R(-dt) v)`
via 3D tensor-product GLL Lagrange interpolation per spatial node. Eliminates the
`Ω_ci Δt` velocity-space gyro-CFL constraint.
"""
function boris_rotation_step!(
        ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        dt::Real,
    ) where {ND, FT, Pv}
    L = ps.lev + 1
    dt_f = Float64(dt)
    qm_dt = grid.qm * dt_f
    ξv = basis_v.ξ
    nvx, nvy, nvz = grid.Nv
    nn = grid.P^ND
    has_B0 = fields.has_B0

    AMReX.each_fab(fields.Bx[L]) do mfi, vbx, bx_a
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        patch.n_active == 0 && return
        by_a = AMReX.array4(fields.By[L], mfi)
        bz_a = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx_a
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by_a
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz_a

        coords = patch.block_coords
        f = patch.f
        f_tmp = copy(f)

        # Lookup (ci, cj, ck, ivx, ivy, ivz) => b
        bmap = Dict{NTuple{6, Int32}, Int}()
        sizehint!(bmap, patch.n_active)
        @inbounds for b in 1:patch.n_active
            bmap[(coords[1, b], coords[2, b], coords[3, b], coords[4, b], coords[5, b], coords[6, b])] = b
        end

        @inbounds for b in 1:patch.n_active
            ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for sp in 1:nn
                B = SVector{3, Float64}(
                    bx_a[ci, cj, ck, sp] + (has_B0 ? b0x[ci, cj, ck, sp] : 0.0),
                    by_a[ci, cj, ck, sp] + (has_B0 ? b0y[ci, cj, ck, sp] : 0.0),
                    bz_a[ci, cj, ck, sp] + (has_B0 ? b0z[ci, cj, ck, sp] : 0.0),
                )
                norm(B) < 1.0e-15 && continue
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    v = SVector{3, Float64}(
                        grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5),
                        grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5),
                        grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5),
                    )
                    # Back-trace characteristic by -dt
                    v_src = rodrigues_rotate(v, B, -qm_dt)
                    fx = (v_src[1] - grid.vmin[1]) * grid.dv_inv[1]
                    fy = (v_src[2] - grid.vmin[2]) * grid.dv_inv[2]
                    fz = (v_src[3] - grid.vmin[3]) * grid.dv_inv[3]
                    ix_s = floor(Int, fx) + 1
                    iy_s = floor(Int, fy) + 1
                    iz_s = floor(Int, fz) + 1
                    if !(1 <= ix_s <= nvx && 1 <= iy_s <= nvy && 1 <= iz_s <= nvz)
                        f[β, γ, δ, sp, b] = zero(FT)
                        continue
                    end
                    bs = get(bmap, (Int32(ci), Int32(cj), Int32(ck), Int32(ix_s), Int32(iy_s), Int32(iz_s)), 0)
                    if bs == 0
                        f[β, γ, δ, sp, b] = zero(FT)
                        continue
                    end
                    ξ1 = 2.0 * (fx - (ix_s - 1)) - 1.0
                    ξ2 = 2.0 * (fy - (iy_s - 1)) - 1.0
                    ξ3 = 2.0 * (fz - (iz_s - 1)) - 1.0
                    # 3D tensor-product Lagrange interpolation
                    w1 = ntuple(
                        j -> begin
                            xj = Float64(ξv[j]); lj = 1.0
                            for k in 1:Pv
                                k == j && continue; lj *= (ξ1 - Float64(ξv[k])) / (xj - Float64(ξv[k]))
                            end
                            lj
                        end, Val(Pv)
                    )
                    w2 = ntuple(
                        j -> begin
                            xj = Float64(ξv[j]); lj = 1.0
                            for k in 1:Pv
                                k == j && continue; lj *= (ξ2 - Float64(ξv[k])) / (xj - Float64(ξv[k]))
                            end
                            lj
                        end, Val(Pv)
                    )
                    w3 = ntuple(
                        j -> begin
                            xj = Float64(ξv[j]); lj = 1.0
                            for k in 1:Pv
                                k == j && continue; lj *= (ξ3 - Float64(ξv[k])) / (xj - Float64(ξv[k]))
                            end
                            lj
                        end, Val(Pv)
                    )
                    val = 0.0
                    for k3 in 1:Pv
                        s2 = 0.0
                        for k2 in 1:Pv
                            s1 = 0.0
                            for k1 in 1:Pv
                                s1 += w1[k1] * Float64(f_tmp[k1, k2, k3, sp, bs])
                            end
                            s2 += w2[k2] * s1
                        end
                        val += w3[k3] * s2
                    end
                    f[β, γ, δ, sp, b] = FT(val)
                end
            end
        end
    end
    return nothing
end

"""
    boris_strang_hybrid_step!(sim, dt)

Strang-split Boris-rotation hybrid step:
`B(dt/2)` -> `BorisRotate(dt/2)` -> `Explicit Vlasov (x + E-only, dt)` -> `BorisRotate(dt/2)` -> `B(dt/2)`.
"""
function boris_strang_hybrid_step!(sim, dt::Real)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))

    _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    for lev in 0:(nlev - 1)
        boris_rotation_step!(sim.phase[lev + 1], sim.fields, sim.basis_v, grid, 0.5 * dt_f)
    end

    # Zero B temporarily during the spatial + E-only Vlasov RK2 step
    saved_B = [(copy_mf(sim.fields.Bx[l], grid, l - 1), copy_mf(sim.fields.By[l], grid, l - 1), copy_mf(sim.fields.Bz[l], grid, l - 1)) for l in 1:nlev]
    saved_has_B0 = sim.fields.has_B0
    sim.fields.has_B0 = false
    for l in 1:nlev
        AMReX.set_val!(sim.fields.Bx[l], 0.0); AMReX.set_val!(sim.fields.By[l], 0.0); AMReX.set_val!(sim.fields.Bz[l], 0.0)
    end

    # 2-stage SSP-RK2 on spatial advection + E acceleration
    for lev in 0:(nlev - 1)
        _copy_patch_field!(sim.phase[lev + 1], :f0, :f)
    end
    _exchange_all_vlasov_ghosts!(sim)
    for lev in 0:(nlev - 1)
        vlasov_stage_update!(sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid, 0.0, 1.0, dt_f; dest_field = :rhs, src_field = :f, base_field = :f0)
        _copy_patch_field!(sim.phase[lev + 1], :f, :rhs)
        sim.use_limiter && apply_limiter!(sim.phase[lev + 1], sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
    end
    _exchange_all_vlasov_ghosts!(sim)
    for lev in 0:(nlev - 1)
        vlasov_stage_update!(sim.phase[lev + 1], sim.fields, sim.basis_x, sim.basis_v, grid, 0.5, 0.5, 0.5 * dt_f; dest_field = :rhs, src_field = :f, base_field = :f0)
        _copy_patch_field!(sim.phase[lev + 1], :f, :rhs)
        sim.use_limiter && apply_limiter!(sim.phase[lev + 1], sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
    end

    # Restore B and apply second Boris half-rotation + Faraday half-step
    nn = sim.fields.n_nodes
    for l in 1:nlev
        AMReX.copy!(sim.fields.Bx[l], saved_B[l][1], 0, 0, nn, 0)
        AMReX.copy!(sim.fields.By[l], saved_B[l][2], 0, 0, nn, 0)
        AMReX.copy!(sim.fields.Bz[l], saved_B[l][3], 0, 0, nn, 0)
    end
    sim.fields.has_B0 = saved_has_B0

    for lev in 0:(nlev - 1)
        boris_rotation_step!(sim.phase[lev + 1], sim.fields, sim.basis_v, grid, 0.5 * dt_f)
        sim.use_limiter && apply_limiter!(sim.phase[lev + 1], sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
        compute_moments!(sim.fields, sim.phase[lev + 1], sim.basis_v, grid; n_floor = sim.n_floor)
    end
    _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    return nothing
end

function copy_mf(src::AMReX.JlMultiFab, grid::DGGrid{ND}, lev::Int) where {ND}
    nn = Int(AMReX.n_comp(src))
    dst = allocate_field_mf(grid, lev, nn, 1)
    AMReX.copy!(dst, src, 0, 0, nn, 0)
    return dst
end

# ------------------------------------------------------------------------------
# 2. Velocity-Shell Local Time Stepping (:lts)
# ------------------------------------------------------------------------------

"Partition of active phase-space blocks into slow-core and fast-tail velocity shells for `:lts`."
struct VelocityShells
    r_core::Float64
    core_blocks::Dict{Int, Vector{Int}}
    tail_blocks::Dict{Int, Vector{Int}}
end

"Classify active blocks in `ps` into core (`|v| <= r_core`) and tail (`|v| > r_core`) velocity shells."
function classify_velocity_shells(ps::PhaseSpaceLevel{ND}, grid::DGGrid{ND}; r_core::Real = 1.5)::VelocityShells where {ND}
    r2 = Float64(r_core)^2
    core = Dict{Int, Vector{Int}}()
    tail = Dict{Int, Vector{Int}}()
    for (gid, patch) in ps.patches
        cb = Int[]; tb = Int[]
        coords = patch.block_coords
        @inbounds for b in 1:patch.n_active
            vx = grid.vmin[1] + grid.dv[1] * (Int(coords[4, b]) - 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (Int(coords[5, b]) - 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (Int(coords[6, b]) - 0.5)
            if vx * vx + vy * vy + vz * vz <= r2
                push!(cb, b)
            else
                push!(tb, b)
            end
        end
        core[gid] = cb; tail[gid] = tb
    end
    return VelocityShells(Float64(r_core), core, tail)
end

"""
    lts_hybrid_step!(sim, dt; r_core=sim.r_core)

Velocity-shell Local Time Stepping: advances high-velocity tail blocks (`|v| > r_core`)
with two substeps of `dt/2` and thermal core blocks (`|v| <= r_core`) with one macro
step of `dt`, coupled via Strang-split Faraday subcycling.
"""
function lts_hybrid_step!(sim, dt::Real; r_core::Real = sim.r_core)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))

    _advance_fields_half!(sim, 0.5 * dt_f, n_half)

    for lev in 0:(nlev - 1)
        ps = sim.phase[lev + 1]
        shells = classify_velocity_shells(ps, grid; r_core = r_core)
        _copy_patch_field!(ps, :f0, :f)

        # Save core blocks and run 2 substeps of dt/2 on tail + 1 macro step of dt on core
        _exchange_all_vlasov_ghosts!(sim)
        vlasov_stage_update!(ps, sim.fields, sim.basis_x, sim.basis_v, grid, 0.0, 1.0, dt_f; dest_field = :rhs, src_field = :f, base_field = :f0)
        # Keep core macro update in a temporary copy
        core_next = Dict{Int, Array{eltype(ps.patches[first(keys(ps.patches))].f), 5}}()
        for (gid, patch) in ps.patches
            core_next[gid] = copy(patch.rhs)
        end

        # Substep 1 (dt/2) for tail blocks
        vlasov_stage_update!(ps, sim.fields, sim.basis_x, sim.basis_v, grid, 0.0, 1.0, 0.5 * dt_f; dest_field = :rhs, src_field = :f, base_field = :f0)
        for (gid, patch) in ps.patches
            for b in shells.tail_blocks[gid]
                patch.f[:, :, :, :, b] .= @view patch.rhs[:, :, :, :, b]
            end
        end
        # Substep 2 (dt/2) for tail blocks
        _exchange_all_vlasov_ghosts!(sim)
        vlasov_stage_update!(ps, sim.fields, sim.basis_x, sim.basis_v, grid, 0.0, 1.0, 0.5 * dt_f; dest_field = :rhs, src_field = :f, base_field = :f)
        for (gid, patch) in ps.patches
            for b in shells.tail_blocks[gid]
                patch.f[:, :, :, :, b] .= @view patch.rhs[:, :, :, :, b]
            end
            for b in shells.core_blocks[gid]
                patch.f[:, :, :, :, b] .= @view core_next[gid][:, :, :, :, b]
            end
        end

        sim.use_limiter && apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
        compute_moments!(sim.fields, ps, sim.basis_v, grid; n_floor = sim.n_floor)
    end
    _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    return nothing
end

# ------------------------------------------------------------------------------
# 3. IMEX-ARK2 Stepper (:imex_ark2, ARS(2,2,2))
# ------------------------------------------------------------------------------

"""
    imex_ark2_hybrid_step!(sim, dt; rtol=1e-7)

2nd-order L-stable ARS(2,2,2) IMEX-ARK hybrid stepper:
- Explicit spatial advection (`-v · ∇_x f`)
- Implicit velocity-space Lorentz acceleration (`-a · ∇_v f`) solved matrix-free
  per patch via `Krylov.gmres`, alleviating stiff gyro-frequency CFL limits.
"""
function imex_ark2_hybrid_step!(sim, dt::Real; rtol::Real = 1.0e-7)
    dt_f = Float64(dt)
    grid = sim.grid
    nlev = n_levels(grid)
    n_sub = sim.n_subcycles > 0 ? sim.n_subcycles : compute_faraday_nsub(sim, dt_f)
    n_half = max(1, cld(n_sub, 2))
    γ = 1.0 - 1.0 / sqrt(2.0)

    _advance_fields_half!(sim, 0.5 * dt_f, n_half)

    # Evaluate explicit spatial-only RHS (setting qm_override = 0.0!) and implicit velocity-only RHS
    for lev in 0:(nlev - 1)
        ps = sim.phase[lev + 1]
        _copy_patch_field!(ps, :f0, :f)
        _exchange_all_vlasov_ghosts!(sim)

        # Explicit spatial advection Euler predictor: f_exp = f^n + dt * L_x(f^n)
        vlasov_stage_update!(ps, sim.fields, sim.basis_x, sim.basis_v, grid, 0.0, 1.0, dt_f; dest_field = :rhs, src_field = :f, base_field = :f0, qm_override = 0.0)

        # Solve (I - γ dt L_v) f_next = f_exp via matrix-free GMRES (2-stage ARS(2,2,2) / implicit-velocity solve)
        _solve_implicit_velocity_level!(ps, sim.fields, sim.basis_x, sim.basis_v, grid, γ * dt_f; rtol = rtol)
        # Second explicit spatial correction + implicit velocity stage
        _exchange_all_vlasov_ghosts!(sim)
        vlasov_stage_update!(ps, sim.fields, sim.basis_x, sim.basis_v, grid, 0.5, 0.5, 0.5 * dt_f; dest_field = :rhs, src_field = :f, base_field = :f0, qm_override = 0.0)
        _solve_implicit_velocity_level!(ps, sim.fields, sim.basis_x, sim.basis_v, grid, (1.0 - γ) * dt_f; rtol = rtol)

        sim.use_limiter && apply_limiter!(ps, sim.basis_x, sim.basis_v, grid; mode = sim.limiter_mode)
        compute_moments!(sim.fields, ps, sim.basis_v, grid; n_floor = sim.n_floor)
    end

    _advance_fields_half!(sim, 0.5 * dt_f, n_half)
    return nothing
end

function _solve_implicit_velocity_level!(
        ps::PhaseSpaceLevel{ND, FT},
        fields::DGHybridFields{ND},
        basis_x::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        alpha_dt::Float64;
        rtol::Real = 1.0e-7,
    ) where {ND, FT, P, Pv}
    L = ps.lev + 1
    inv_dx_zero = (0.0, 0.0, 0.0)
    vmin = SVector{3, FT}(grid.vmin); dv = SVector{3, FT}(grid.dv); dvinv = SVector{3, FT}(grid.dv_inv)
    qm = FT(grid.qm)
    has_B0 = fields.has_B0

    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_arr
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        n_act = patch.n_active
        n_act == 0 && return

        ey_arr = AMReX.array4(fields.Ey[L], mfi)
        ez_arr = AMReX.array4(fields.Ez[L], mfi)
        bx_arr = AMReX.array4(fields.Bx[L], mfi)
        by_arr = AMReX.array4(fields.By[L], mfi)
        bz_arr = AMReX.array4(fields.Bz[L], mfi)
        if has_B0
            b0x = AMReX.array4(fields.B0x[L], mfi); b0y = AMReX.array4(fields.B0y[L], mfi); b0z = AMReX.array4(fields.B0z[L], mfi)
            bx_t = copy(bx_arr); by_t = copy(by_arr); bz_t = copy(bz_arr)
            @. bx_t += b0x; @. by_t += b0y; @. bz_t += b0z
        else
            bx_t = bx_arr; by_t = by_arr; bz_t = bz_arr
        end

        stride = length(patch.f) ÷ size(patch.f, 5)
        n_tot = stride * n_act
        rhs_v = Float64.(vec(@view patch.rhs[:, :, :, :, 1:n_act]))
        f_trial = zeros(FT, size(patch.f)...)
        f_out = zeros(FT, size(patch.f)...)

        function matvec!(y, x)
            @inbounds for i in 1:n_tot
                f_trial[i] = FT(x[i])
            end
            # Evaluate (I - alpha_dt * L_v) x using inv_dx = 0 (spatial terms disabled)
            _vlasov_patch_stage!(
                f_out, f_trial, f_trial, zero(FT), one(FT), FT(-alpha_dt),
                ex_arr, ey_arr, ez_arr, bx_t, by_t, bz_t,
                patch, basis_x, basis_v, inv_dx_zero, vmin, dv, dvinv, qm,
                Val(ND), Val(P), Val(Pv), nothing,
            )
            @inbounds for i in 1:n_tot
                y[i] = Float64(f_out[i])
            end
            return y
        end

        op = _MatrixFreeOp(n_tot, matvec!)
        sol, _ = Krylov.gmres(op, rhs_v; rtol = rtol, atol = 1.0e-12, itmax = 60)
        @inbounds for i in 1:n_tot
            patch.f[i] = FT(sol[i])
        end
    end
    return nothing
end
