# ==============================================================================
# PrecompileTools Workload (AMReX-Free Pure-Julia Hot Kernels)
# ==============================================================================
# Precompiles the core Vlasov, moment, SBP-SAT field, Ohm's law, limiter, AMR,
# and physics-helper kernels using exact runtime OffsetArray / PhasePatch types
# without calling `AMReX.amrex_init()` during package precompilation.

function _make_precompile_patch(::Val{ND}, P::Int, Pv::Int, ::Type{FT}) where {ND, FT}
    nn = P^ND
    f = fill(FT(0.5), Pv, Pv, Pv, nn, 1)
    f0 = copy(f)
    rhs = zeros(FT, Pv, Pv, Pv, nn, 1)
    coords = zeros(Int32, 6, 1)
    coords[4, 1] = Int32(1); coords[5, 1] = Int32(1); coords[6, 1] = Int32(1)
    nbrs = zeros(Int32, 2 * (ND + 3), 1)
    n_face_nodes = ND == 1 ? 1 : P^(ND - 1)
    f_bc = [fill(FT(0.5), Pv, Pv, Pv, n_face_nodes, 1, 1) for _ in 1:(2 * ND)]
    bblocks = [[1] for _ in 1:(2 * ND)]
    return PhasePatch{ND, FT}(
        0, 0:0, 0:0, 0:0, P, Pv, (1, 1, 1), false, 1, 1, 1.5,
        f, f0, rhs, coords, nbrs, f_bc, bblocks, [1, 2], [1],
    )
end

function _precompile_dim(::Val{ND}, ::Val{P}, ::Val{Pv}) where {ND, P, Pv}
    FT = Float64
    bx = gll_basis(Val(P), FT)
    bv = gll_basis(Val(Pv), FT)
    nn = P^ND
    patch = _make_precompile_patch(Val(ND), P, Pv, FT)

    rx = 0:0; ry = 0:0; rz = 0:0
    nx_g = 3
    ny_g = ND >= 2 ? 3 : 1
    nz_g = ND >= 3 ? 3 : 1
    rgx = -1:1
    rgy = ND >= 2 ? (-1:1) : (0:0)
    rgz = ND >= 3 ? (-1:1) : (0:0)

    bufs = Vector{Vector{Float64}}()
    function mk_arr(val = 0.0)
        b = fill(FT(val), nx_g * ny_g * nz_g * nn)
        push!(bufs, b)
        return AMReX.Array4View{FT}(pointer(b), (first(rgx), first(rgy), first(rgz)), (nx_g, ny_g, nz_g, nn))
    end
    ex = mk_arr(0.01); ey = mk_arr(-0.01); ez = mk_arr(0.0)
    bx_a = mk_arr(1.0); by_a = mk_arr(0.1); bz_a = mk_arr(-0.1)
    n_a = mk_arr(1.0); ux_a = mk_arr(0.0); uy_a = mk_arr(0.0); uz_a = mk_arr(0.0)
    jx_a = mk_arr(0.0); jy_a = mk_arr(0.0); jz_a = mk_arr(0.0)
    du_a = mk_arr(0.0)

    inv_dx = (1.0, 1.0, 1.0)
    vmin = SVector{3, FT}(-2.0, -2.0, -2.0)
    dv = SVector{3, FT}(4.0, 4.0, 4.0)
    dv_inv = inv.(dv)

    GC.@preserve bufs begin
        # 1. Fused Vlasov DG stage update
        _vlasov_patch_stage!(
            patch.rhs, patch.f, patch.f0, 0.0, 1.0, 0.01,
            ex, ey, ez, bx_a, by_a, bz_a,
            patch, bx, bv, inv_dx, vmin, dv, dv_inv, 1.0,
            Val(ND), Val(P), Val(Pv), nothing,
        )

        # 2. Dense velocity-moment reduction
        _compute_moments_dense_patch!(
            n_a, ux_a, uy_a, uz_a,
            patch, bv.ξ, bv.w, vmin, dv, 8.0, 1.0e-4, nn, Val(Pv),
        )

        # 3. SBP-SAT spatial derivatives along every active axis
        for ax in 1:ND
            _sbp_fab_loop!(du_a, by_a, rx, ry, rz, bx.D, bx.w_inv[1], bx.w_inv[P], 2.0, Val(ND), Val(ax), Val(P))
        end

        # 4. Generalized Ohm's Law FAB loop
        _ohm_fab_loop!(
            ex, ey, ez, bx_a, by_a, bz_a, bx_a, by_a, bz_a,
            n_a, ux_a, uy_a, uz_a, jx_a, jy_a, jz_a,
            du_a, du_a, du_a, rx, ry, rz, nn,
            1.0e-4, 0.01, 1.0, 0.0, 0.0, 0.0, 0.0, false, false,
        )
    end

    # 5. Positivity limiters (trigger negative-node branch as well)
    patch.f[1, 1, 1, 1, 1] = -0.05
    _zhang_shu_patch!(patch, bx.w, bv.w, 1.0e-12, 1.0 / (2.0^(ND + 3)), nn)
    patch.f[1, 1, 1, 1, 1] = -0.05
    _subcell_patch!(patch, bx.w, bv.w, 1.0e-12)
    patch.f[1, 1, 1, 1, 1] = -0.05
    s_dv, c0 = _mp_normalize_dv2(dv, FT)
    _moment_preserving_patch!(patch, bx.w, bv.ξ, bv.w, s_dv, c0, 1.0e-12)
    return nothing
end

@setup_workload begin
    @compile_workload begin
        # Basis lookup & normalization
        for P in (2, 3, 4, 5)
            _ = gll_basis(Val(P), Float64)
        end
        u = HybridUnits()
        _ = to_normalized_velocity(to_si_velocity(1.0, u), u)
        _ = to_normalized_length(to_si_length(1.0, u), u)
        _ = to_normalized_time(to_si_time(1.0, u), u)
        _ = to_normalized_B(to_si_B(1.0, u), u)
        _ = to_normalized_E(to_si_E(1.0, u), u)
        _ = to_normalized_density(to_si_density(1.0, u), u)

        # Core 1D3V / 2D3V / 3D3V DG Vlasov + Field + Limiter kernels
        _precompile_dim(Val(1), Val(4), Val(4))
        _precompile_dim(Val(2), Val(4), Val(4))
        _precompile_dim(Val(2), Val(3), Val(3))
        _precompile_dim(Val(3), Val(4), Val(4))

        # 1D & 2D exact GLL AMR prolongation & restriction
        b4 = gll_basis(Val(4), Float64)
        u1 = ones(Float64, 4); u1l = zeros(Float64, 4); u1r = zeros(Float64, 4)
        prolongate_dg_1d!(u1l, u1r, u1, b4)
        restrict_dg_1d!(u1, u1l, u1r, b4)
        u2 = ones(Float64, 16)
        u00 = zeros(Float64, 16); u10 = zeros(Float64, 16); u01 = zeros(Float64, 16); u11 = zeros(Float64, 16)
        prolongate_dg_2d!(u00, u10, u01, u11, u2, b4)
        restrict_dg_2d!(u2, u00, u10, u01, u11, b4)

        # Physics helpers: Rodrigues rotation, mobility tensor, background fields, obstacles, exosphere
        _ = rodrigues_rotate(SVector(1.0, 0.2, -0.3), SVector(0.0, 0.0, 1.0), 0.1)
        _ = electron_mobility_tensor(0.0, 0.0, 1.0, 0.1)
        _ = evaluate_background_field(UniformBackgroundField(1.0, 0.0, 0.0), 0.5, 0.5, 0.5)
        _ = evaluate_background_field(DipoleField(), 1.5, 0.2, -0.3)
        _ = evaluate_background_field(LineDipole2D(), 1.5, 0.2, 0.0)
        for obs in (SphericalObstacle(), CylindricalObstacle(), EllipsoidalObstacle())
            _ = is_inside_obstacle(obs, 0.5, 0.5, 0.0)
            _ = obstacle_distance(obs, 1.5, 0.5, 0.0)
            _ = obstacle_normal(obs, 1.5, 0.5, 0.0)
        end
        exo = exosphere_profile()
        _ = exo(2.0)
        _ = exo(2.0, 0.5)
        _ = exo(2.0, 0.5, 0.0)

        # Signature-only precompilation for AMReX-backed high-level drivers
        # (compiles Julia methods & closures without calling AMReX.amrex_init)
        precompile(Simulation, ())
        for (ND, P, Pv) in ((1, 4, 4), (2, 4, 4), (2, 3, 3), (3, 4, 4))
            Mx = SMatrix{P, P, Float64, P * P}
            Mv = SMatrix{Pv, Pv, Float64, Pv * Pv}
            PP = PhasePatch{ND, Float64, KernelAbstractions.CPU, Array{Float64, 5}, Array{Float64, 6}, Matrix{Int32}, Vector{Int}}
            PS = PhaseSpaceLevel{ND, Float64, PP, Nothing}
            SimT = Simulation{ND, Float64, P, Pv, Mx, Mv, Mx, NormalizedUnits, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, KernelAbstractions.CPU, PS}
            precompile(DGGrid{ND}, (NTuple{ND, Int}, NTuple{ND, Tuple{Float64, Float64}}, NTuple{3, Int}, NTuple{3, Tuple{Float64, Float64}}))
            precompile(DGHybridFields, (DGGrid{ND},))
            precompile(PhaseSpaceLevel, (Type{Float64}, DGGrid{ND}, Int))
            precompile(
                Core.kwcall, (
                    NamedTuple{
                        (:dim, :N_cells, :x_bounds, :Nv, :v_bounds, :P),
                        Tuple{Int, NTuple{ND, Int}, NTuple{ND, Tuple{Float64, Float64}}, NTuple{3, Int}, NTuple{3, Tuple{Float64, Float64}}, Int},
                    },
                    Type{Simulation},
                )
            )
            precompile(step!, (SimT,))
            precompile(Core.kwcall, (NamedTuple{(:dt,), Tuple{Float64}}, typeof(step!), SimT))
            precompile(ssp_rk3_hybrid_step!, (SimT, Float64))
            precompile(ssp_rk2_lowstorage_hybrid_step!, (SimT, Float64))
            precompile(compute_vlasov_dt, (SimT,))
            precompile(compute_diagnostics, (SimT,))
            precompile(init_maxwellian!, (SimT,))
            precompile(
                vlasov_stage_update!, (
                    PhaseSpaceLevel{ND, Float64}, DGHybridFields{ND},
                    GLLBasis{P, Float64, Mx},
                    GLLBasis{Pv, Float64, Mv},
                    DGGrid{ND}, Float64, Float64, Float64,
                )
            )
            precompile(
                compute_moments!, (
                    DGHybridFields{ND}, PhaseSpaceLevel{ND, Float64},
                    GLLBasis{Pv, Float64, Mv},
                    DGGrid{ND},
                )
            )
            precompile(
                compute_ohm_electric_field!, (
                    DGHybridFields{ND}, GLLBasis{P, Float64, Mx},
                    DGGrid{ND}, Int,
                )
            )
            precompile(
                solve_fields_subcycled!, (
                    DGHybridFields{ND}, GLLBasis{P, Float64, Mx},
                    DGGrid{ND}, Float64, Int,
                )
            )
            precompile(
                faraday_glm_rhs!, (
                    DGHybridFields{ND}, GLLBasis{P, Float64, Mx},
                    DGGrid{ND}, Int,
                )
            )
            precompile(
                exchange_vlasov_ghosts!, (
                    PhaseSpaceLevel{ND, Float64}, AMReX.JlGeometry, DGGrid{ND},
                )
            )
        end
        M4 = SMatrix{4, 4, Float64, 16}
        M3 = SMatrix{3, 3, Float64, 9}
        PP1 = PhasePatch{1, Float64, KernelAbstractions.CPU, Array{Float64, 5}, Array{Float64, 6}, Matrix{Int32}, Vector{Int}}
        PP2 = PhasePatch{2, Float64, KernelAbstractions.CPU, Array{Float64, 5}, Array{Float64, 6}, Matrix{Int32}, Vector{Int}}
        PP3 = PhasePatch{3, Float64, KernelAbstractions.CPU, Array{Float64, 5}, Array{Float64, 6}, Matrix{Int32}, Vector{Int}}
        precompile(init_alfven_wave_1d!, (Simulation{1, Float64, 4, 4, M4, M4, M4, NormalizedUnits, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, KernelAbstractions.CPU, PhaseSpaceLevel{1, Float64, PP1, Nothing}},))
        precompile(init_alfven_wave_2d!, (Simulation{2, Float64, 4, 4, M4, M4, M4, NormalizedUnits, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, KernelAbstractions.CPU, PhaseSpaceLevel{2, Float64, PP2, Nothing}},))
        precompile(init_alfven_wave_2d!, (Simulation{2, Float64, 3, 3, M3, M3, M3, NormalizedUnits, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, KernelAbstractions.CPU, PhaseSpaceLevel{2, Float64, PP2, Nothing}},))
        precompile(init_alfven_wave_3d!, (Simulation{3, Float64, 4, 4, M4, M4, M4, NormalizedUnits, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, Nothing, KernelAbstractions.CPU, PhaseSpaceLevel{3, Float64, PP3, Nothing}},))
    end
end
