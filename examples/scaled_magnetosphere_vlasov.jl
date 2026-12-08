# Scaled 2D Global Magnetosphere Benchmark (AMReX DG Hybrid-Vlasov)
#
# Matches the dimensionless geometry, plasma beta, Mach numbers, shielded 2D line dipole,
# inner/outer boundary conditions, and binary snapshot schema of
# `LingXiaoFluid.jl/examples/_magnetosphere_common.jl` and
# `LingXiaoPIC.jl/examples/scaled_magnetosphere_hybrid.jl` using `LingXiaoBoltzX`'s
# nodal GLL Discontinuous Galerkin Hybrid-Vlasov solver (kinetic H+ ions, fluid
# adiabatic electrons, Hall Ohm's law, Faraday-GLM, and `:boris_strang` gyro-CFL
# alleviation).
#
# Run standalone:
#   OMP_NUM_THREADS=1 julia -t 4 --project=LingXiaoBoltzX.jl LingXiaoBoltzX.jl/examples/scaled_magnetosphere_vlasov.jl

using AMReX
using LingXiaoBoltzX
using Printf
using StaticArrays

function _parse_bool_env(key::String, default::Bool)
    val = lowercase(strip(get(ENV, key, default ? "true" : "false")))
    return val in ("1", "true", "yes", "on")
end

function _shielded_delta_B(
        x::Real, y::Real, z::Real, m_dip::Real, B_imf_vec::NTuple{3, Float64}, r1::Real, r2::Real,
    )
    xf = Float64(x)
    yf = Float64(y)
    r = hypot(xf, yf)
    if r <= r1 || r < 1.0e-12
        return B_imf_vec
    end
    r2_inv = 1.0 / (r * r)
    r4_inv = r2_inv * r2_inv
    Az = Float64(m_dip) * xf * r2_inv
    b0x = -2.0 * Float64(m_dip) * xf * yf * r4_inv
    b0y = Float64(m_dip) * (xf * xf - yf * yf) * r4_inv
    if r >= r2
        w = -1.0
        dg_dr = 0.0
    else
        s = (r - r1) / (r2 - r1)
        g = 1.0 - s^3 * (10.0 - 15.0 * s + 6.0 * s^2)
        w = g - 1.0
        dg_dr = -30.0 * s^2 * (1.0 - s)^2 / (r2 - r1)
    end
    coeff = Az * dg_dr / r
    return (
        B_imf_vec[1] + w * b0x + coeff * yf,
        B_imf_vec[2] + w * b0y - coeff * xf,
        B_imf_vec[3],
    )
end

@inline function _sw_taper(x::Float64, y::Float64, R_mp_init::Float64, tanh_width::Float64)
    return 0.5 * (1.0 + tanh((hypot(x, y) - R_mp_init) / tanh_width))
end

function _extract_level0_cell_avg_2d(sim::Simulation{2}, mf_vec)
    grid = sim.grid
    P = grid.P
    nn = P * P
    wx = sim.basis_f64.w
    w_avg = Vector{Float64}(undef, nn)
    for ay in 1:P, ax in 1:P
        w_avg[node_index_2d(ax, ay, P)] = wx[ax] * wx[ay] * 0.25
    end

    geom = AMReX.geometry(grid, 0)
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    ilo, jlo, k0 = first(drx), first(dry), first(drz)
    nx = length(drx)
    ny = length(dry)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    xr = Float64[plo[1] + (ilo + i - 0.5) * dx[1] for i in 1:nx]
    yr = Float64[plo[2] + (jlo + j - 0.5) * dx[2] for j in 1:ny]
    mat = zeros(Float64, nx, ny)

    mf = mf_vec[1]
    if grid.is_gpu
        AMReX.sync_julia_stream!()
        mf_h = AMReX.pinned_multifab(mf)
        AMReX.copy_mf_to_host!(mf_h, mf; nghost = Int32(0))
        AMReX.each_fab(mf_h; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            k0 in rz || return
            @inbounds for j in ry, i in rx
                s = 0.0
                for sp in 1:nn
                    s += w_avg[sp] * Float64(arr[i, j, k0, sp])
                end
                mat[i - ilo + 1, j - jlo + 1] = s
            end
        end
    else
        AMReX.each_fab(mf; tiling = false) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            k0 in rz || return
            @inbounds for j in ry, i in rx
                s = 0.0
                for sp in 1:nn
                    s += w_avg[sp] * Float64(arr[i, j, k0, sp])
                end
                mat[i - ilo + 1, j - jlo + 1] = s
            end
        end
    end
    return xr, yr, mat
end

function _compute_subsolar_metrics(
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64}, ux::Matrix{Float64}, by_tot::Matrix{Float64},
        R_body::Float64, imf_sign::Float64, u_sw::Float64,
    )
    abs_y = abs.(yr)
    min_ay = minimum(abs_y)
    j_rows = findall(v -> abs(v - min_ay) <= 1.0e-9 + 1.0e-6, abs_y)
    nx = length(xr)

    x_bs = NaN
    x_mp = NaN
    prev_by = NaN
    prev_x = NaN

    for i in 1:nx
        x = xr[i]
        x >= -R_body && break
        ni_c = sum(@view ni_norm[i, j_rows]) / length(j_rows)
        ux_c = sum(@view ux[i, j_rows]) / length(j_rows)
        by_c = sum(@view by_tot[i, j_rows]) / length(j_rows)

        if isnan(x_bs) && ni_c >= 1.5
            x_bs = x
        end
        if imf_sign < 0.0
            if !isnan(prev_by) && prev_by <= 0.0 && by_c > 0.0
                alpha = abs(prev_by) / max(1.0e-30, abs(prev_by) + abs(by_c))
                x_mp = prev_x + alpha * (x - prev_x)
            end
        elseif isnan(x_mp) && !isnan(x_bs) && ux_c <= 0.25 * u_sw
            x_mp = x
        end
        prev_by = by_c
        prev_x = x
    end
    return x_bs, x_mp
end

function _write_magnetosphere_snapshot_bin(
        path::String,
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64}, ne_norm::Matrix{Float64},
        rhoq_norm::Matrix{Float64}, epar_norm::Matrix{Float64},
        bx::Matrix{Float64}, by::Matrix{Float64}, bz::Matrix{Float64},
        ex::Matrix{Float64}, ey::Matrix{Float64}, ez::Matrix{Float64},
        R_body::Float64, R_collar::Float64,
    )
    nx, ny = size(ni_norm)
    open(path, "w") do io
        write(
            io,
            Float64(nx), Float64(ny),
            Float64(first(xr)), Float64(last(xr)),
            Float64(first(yr)), Float64(last(yr)),
            R_body, R_collar,
        )
        write(io, Matrix{Float64}(ni_norm))
        write(io, Matrix{Float64}(ne_norm))
        write(io, Matrix{Float64}(rhoq_norm))
        write(io, Matrix{Float64}(epar_norm))
        write(io, Matrix{Float64}(bx))
        write(io, Matrix{Float64}(by))
        write(io, Matrix{Float64}(bz))
        write(io, Matrix{Float64}(ex))
        write(io, Matrix{Float64}(ey))
        write(io, Matrix{Float64}(ez))
    end
    return path
end

function _compute_boltzx_diagnostics(sim::Simulation{2}, p)
    xr, yr, ni_norm = _extract_level0_cell_avg_2d(sim, sim.fields.n)
    _, _, ux = _extract_level0_cell_avg_2d(sim, sim.fields.ux)
    _, _, bx1 = _extract_level0_cell_avg_2d(sim, sim.fields.Bx)
    _, _, by1 = _extract_level0_cell_avg_2d(sim, sim.fields.By)
    _, _, bz = _extract_level0_cell_avg_2d(sim, sim.fields.Bz)
    _, _, ex = _extract_level0_cell_avg_2d(sim, sim.fields.Ex)
    _, _, ey = _extract_level0_cell_avg_2d(sim, sim.fields.Ey)
    _, _, ez = _extract_level0_cell_avg_2d(sim, sim.fields.Ez)

    if sim.fields.has_B0
        _, _, b0x = _extract_level0_cell_avg_2d(sim, sim.fields.B0x)
        _, _, b0y = _extract_level0_cell_avg_2d(sim, sim.fields.B0y)
        bx = bx1 .+ b0x
        by = by1 .+ b0y
    else
        bx = bx1
        by = by1
    end

    nx, ny = size(ni_norm)
    ne_norm = copy(ni_norm)
    rhoq_norm = zeros(Float64, nx, ny)
    epar_norm = zeros(Float64, nx, ny)
    r_shell_hi = p.R_body + 3.0 * p.dx
    inv_E_sw = 1.0 / max(1.0e-30, abs(p.E_sw_z))

    max_ni_norm = 0.0
    epar_shell_sq = 0.0
    epar_shell_max = 0.0
    n_shell = 0
    eb_sum = 0.0
    dx2 = p.dx * p.dx
    @inbounds for j in 1:ny, i in 1:nx
        r = hypot(xr[i], yr[j])
        bmag = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        ep = bmag > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bmag : 0.0
        ep_n = ep * inv_E_sw
        epar_norm[i, j] = ep_n
        if r > p.R_body
            ni_norm[i, j] > max_ni_norm && (max_ni_norm = ni_norm[i, j])
            eb_sum += 0.5 * (bx1[i, j]^2 + by1[i, j]^2 + bz[i, j]^2) * dx2
        end
        if p.R_body < r <= r_shell_hi
            n_shell += 1
            epar_shell_sq += ep_n * ep_n
            abs(ep_n) > epar_shell_max && (epar_shell_max = abs(ep_n))
        end
    end
    rms_Epar_shell = n_shell > 0 ? sqrt(epar_shell_sq / n_shell) : 0.0
    x_bs, x_mp = _compute_subsolar_metrics(
        xr, yr, ni_norm, ux, by, p.R_body, p.imf_sign, p.u_sw,
    )

    return (
        xr = xr, yr = yr,
        ni_norm = ni_norm, ne_norm = ne_norm, rhoq_norm = rhoq_norm,
        epar_norm = epar_norm,
        bx = bx, by = by, bz = bz, ex = ex, ey = ey, ez = ez,
        max_ni_norm = max_ni_norm,
        rms_Epar_shell = rms_Epar_shell,
        max_Epar_shell = epar_shell_max,
        x_bs = x_bs, x_mp = x_mp,
        E_B = eb_sum,
    )
end

function _enable_ftz_all_threads!()
    set_zero_subnormals(true)
    Threads.@threads :static for _ in 1:Threads.nthreads()
        set_zero_subnormals(true)
    end
    return nothing
end

function run_magnetosphere_vlasov()
    imf_sign = parse(Float64, get(ENV, "IMF_SIGN", "-1.0"))
    beta_i = parse(Float64, get(ENV, "BETA_I", "0.25"))
    beta_e = parse(Float64, get(ENV, "BETA_E", "0.75"))
    p_i_sw = 0.5 * beta_i
    p_e_sw = 0.5 * beta_e
    vth_i = sqrt(p_i_sw)
    u_sw = 3.5
    B_imf_vec = (0.0, imf_sign, 0.0)
    E_sw_z = -imf_sign * u_sw
    E_sw_vec = (0.0, 0.0, E_sw_z)

    R_mp_init = parse(Float64, get(ENV, "R_MP", "10.0"))
    scale = R_mp_init / 10.0
    R_body = 3.2 * scale
    R_collar = 5.6 * scale
    m_dip = 400.0 * scale * scale
    r_shield_1 = 6.5 * scale
    r_shield_2 = 17.5 * scale
    tanh_width = 1.5 * scale

    dx = parse(Float64, get(ENV, "DX", string(2.0 * scale)))
    x_lo = parse(Float64, get(ENV, "X_LO", string(-36.0 * scale)))
    x_hi = parse(Float64, get(ENV, "X_HI", string(44.0 * scale)))
    y_half = parse(Float64, get(ENV, "Y_HALF", string(32.0 * scale)))
    nx = round(Int, (x_hi - x_lo) / dx)
    ny = round(Int, (2.0 * y_half) / dx)
    y_bc = lowercase(strip(get(ENV, "Y_BC", "open")))
    y_bc in ("open", "outflow", "inflow") ||
        throw(ArgumentError("Unsupported Y_BC=$y_bc (expected open, outflow, or inflow)"))

    P = parse(Int, get(ENV, "P", "2"))
    Pv = parse(Int, get(ENV, "PV", "2"))
    default_nv = (14, 14, 14)
    Nv = if haskey(ENV, "NV")
        n = parse(Int, ENV["NV"])
        (n, n, n)
    else
        (
            parse(Int, get(ENV, "NVX", string(default_nv[1]))),
            parse(Int, get(ENV, "NVY", string(default_nv[2]))),
            parse(Int, get(ENV, "NVZ", string(default_nv[3]))),
        )
    end
    v_bounds = ((-5.25, 7.00), (-5.25, 5.25), (-5.25, 5.25))
    ft_str = uppercase(strip(get(ENV, "FT", "Float32")))
    FT = ft_str == "FLOAT64" ? Float64 : Float32
    FT === Float32 && _enable_ftz_all_threads!()
    stepper = Symbol(strip(get(ENV, "STEPPER", "boris_strang")))
    field_solver = Symbol(strip(get(ENV, "FIELD_SOLVER", "explicit_rk3")))
    electron_model = Symbol(strip(get(ENV, "ELECTRON_MODEL", "adiabatic")))
    cfl = parse(Float64, get(ENV, "CFL", "0.45"))
    n_sub = parse(Int, get(ENV, "N_SUB", "0"))
    eta = parse(Float64, get(ENV, "ETA", "0.005"))
    n_floor = parse(Float64, get(ENV, "N_FLOOR", "0.05"))
    sparse = _parse_bool_env("SPARSE", false)
    use_limiter = _parse_bool_env("USE_LIMITER", true)

    t_end = parse(Float64, get(ENV, "T_END", "11.52"))
    diag_every_t = parse(Float64, get(ENV, "DIAG_EVERY_T", "0.36"))
    snap_every_t = parse(Float64, get(ENV, "SNAP_EVERY_T", "0.0"))
    max_steps = parse(Int, get(ENV, "MAX_STEPS", "0"))
    rho_body_frac = parse(Float64, get(ENV, "RHO_BODY_FRAC", "0.35"))
    t_body_frac = parse(Float64, get(ENV, "T_BODY_FRAC", "0.5"))
    case_tag = strip(get(ENV, "CASE_TAG", String(stepper)))
    out_dir = get(ENV, "OUT_DIR", joinpath(@__DIR__, "output_magnetosphere"))
    mkpath(out_dir)

    p = (
        imf_sign = imf_sign, u_sw = u_sw, E_sw_z = E_sw_z,
        R_body = R_body, R_collar = R_collar, dx = dx,
    )

    bg = LineDipole2D(; center = (0.0, 0.0), moment = m_dip, core_radius = 0.5 * R_body)
    obs = SphericalObstacle(
        ;
        center = (0.0, 0.0, 0.0),
        radius = R_body,
        particle_bc = :reservoir,
        field_bc = :conducting,
        reservoir_n = rho_body_frac,
        reservoir_T = t_body_frac * p_i_sw,
        reservoir_r_max = 4.8 * scale,
        line_tied_B1 = true,
    )

    x_lo_bc = FaceBC(
        :inflow;
        n_sw = 1.0, u_sw = (u_sw, 0.0, 0.0), vth_sw = vth_i,
        B_sw = B_imf_vec, E_sw = E_sw_vec, shield_B0 = true,
    )
    x_hi_bc = FaceBC(:outflow)
    y_face_bc = if y_bc == "inflow"
        x_lo_bc
    elseif y_bc == "outflow"
        FaceBC(:outflow)
    else
        FaceBC(
            :inflow;
            n_sw = 1.0, u_sw = (u_sw, 0.0, 0.0), vth_sw = vth_i,
            B_sw = B_imf_vec, E_sw = E_sw_vec, shield_B0 = false, field_kind = :outflow,
        )
    end
    bcs = DomainBoundaries2D(; x_lo = x_lo_bc, x_hi = x_hi_bc, y_lo = y_face_bc, y_hi = y_face_bc)

    sim = Simulation(
        ;
        dim = 2,
        N_cells = (nx, ny),
        x_bounds = ((x_lo, x_hi), (-y_half, y_half)),
        Nv = Nv,
        v_bounds = v_bounds,
        P = P,
        Pv = Pv,
        FT = FT,
        max_grid_size = 64,
        periodic = (false, false),
        cfl = cfl,
        n_subcycles = n_sub,
        stepper = stepper,
        field_solver = field_solver,
        use_limiter = use_limiter,
        limiter_mode = :zhang_shu,
        Te = p_e_sw,
        gamma_e = 5.0 / 3.0,
        electron_model = electron_model,
        eta = eta,
        upwind_fields = true,
        n_floor = n_floor,
        background_field = bg,
        bcs = bcs,
        obstacle = obs,
        sparse = sparse,
        adapt_sparse = false,
    )

    init_maxwellian!(
        sim;
        n_fn = (x, y, z) -> begin
            f = _sw_taper(Float64(x), Float64(y), R_mp_init, tanh_width)
            return rho_body_frac + (1.0 - rho_body_frac) * f
        end,
        u_fn = (x, y, z) -> begin
            f = _sw_taper(Float64(x), Float64(y), R_mp_init, tanh_width)
            return (u_sw * f, 0.0, 0.0)
        end,
        B_fn = (x, y, z) -> _shielded_delta_B(
            x, y, z, m_dip, B_imf_vec, r_shield_1, r_shield_2,
        ),
        vth = vth_i,
    )
    apply_obstacle_particles!(sim.phase[1], obs, sim.obstacle_masks[1], sim.basis_x, sim.basis_v, sim.grid, 0)
    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, sim.grid; n_floor = sim.n_floor)
    apply_domain_boundaries_fields!(sim.fields, sim.grid, bcs, 0)
    compute_ohm_electric_field!(
        sim.fields, sim.basis_f64, sim.grid, 0;
        Te = sim.Te, gamma_e = sim.gamma_e, electron_model = sim.electron_model,
        eta = sim.eta, n_floor = sim.n_floor,
    )
    apply_domain_boundaries_E!(sim.fields, sim.grid, bcs, 0)
    apply_obstacle_fields!(sim.fields, obs, sim.obstacle_masks[1], sim.basis_f64, sim.grid, 0)

    @printf("=== Scaled 2D Global Magnetosphere (LingXiaoBoltzX Hybrid-Vlasov) ===\n")
    @printf(
        "Grid %dx%d (dx=%.2f, P=%d), Nv=%s (Pv=%d, %s), stepper=%s, field_solver=%s, electron=%s, t_end=%.2f, y_bc=%s\n",
        nx, ny, dx, P, string(Nv), Pv, string(FT), string(stepper), string(field_solver),
        string(electron_model), t_end, y_bc,
    )
    @printf("Output directory: %s\n\n", out_dir)

    tag = "boltzx_$(case_tag)"
    csv_path = joinpath(out_dir, "timeseries_$(tag).csv")
    snap_path = joinpath(out_dir, "snapshot_$(tag).bin")
    frame_dir = snap_every_t > 0.0 ? joinpath(out_dir, "frames_$(tag)") : ""
    !isempty(frame_dir) && mkpath(frame_dir)

    io_csv = open(csv_path, "w")
    println(
        io_csv,
        "step,t,dt,max_ni_norm,rms_Epar_shell,max_Epar_shell,x_bs,x_mp,E_B,wall_s",
    )

    step_times = Float64[]
    rows = NamedTuple[]
    last_diag = nothing
    next_diag_t = diag_every_t
    next_snap_t = snap_every_t > 0.0 ? snap_every_t : Inf
    snap_idx = 0

    function _record!(wall_s::Float64)
        diag = _compute_boltzx_diagnostics(sim, p)
        last_diag = diag
        row = (
            step = sim.step,
            t = sim.t,
            dt = sim.dt,
            max_ni_norm = diag.max_ni_norm,
            rms_Epar_shell = diag.rms_Epar_shell,
            max_Epar_shell = diag.max_Epar_shell,
            x_bs = diag.x_bs,
            x_mp = diag.x_mp,
            E_B = diag.E_B,
            wall_s = wall_s,
        )
        push!(rows, row)
        @printf(
            io_csv,
            "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.4f,%.4f,%.8e,%.4f\n",
            row.step, row.t, row.dt, row.max_ni_norm, row.rms_Epar_shell,
            row.max_Epar_shell, row.x_bs, row.x_mp, row.E_B, row.wall_s,
        )
        flush(io_csv)
        return row
    end

    r0 = _record!(0.0)
    if !isempty(frame_dir)
        _write_magnetosphere_snapshot_bin(
            joinpath(frame_dir, @sprintf("snap_%04d.bin", snap_idx)),
            last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
            last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
            last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
            R_body, R_collar,
        )
        snap_idx += 1
    end
    @printf(
        "[%s] step %4d (t=%.3f): max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f\n",
        tag, r0.step, r0.t, r0.max_ni_norm, r0.rms_Epar_shell, r0.x_bs, r0.x_mp,
    )
    flush(stdout)

    while sim.t < t_end - 1.0e-12 && (max_steps <= 0 || sim.step < max_steps)
        dt_auto = stepper === :boris_strang ? compute_boris_dt(sim) : compute_vlasov_dt(sim)
        dt_step = min(dt_auto, t_end - sim.t)
        t0 = time()
        step!(sim; dt = dt_step)
        dt_wall = time() - t0
        push!(step_times, dt_wall)

        diag_chk = _compute_boltzx_diagnostics(sim, p)
        if !isfinite(diag_chk.max_ni_norm) || !isfinite(diag_chk.E_B)
            @printf("[%s] ABORTED at step %d: non-finite state\n", tag, sim.step)
            break
        end

        at_end = sim.t >= t_end - 1.0e-12 || (max_steps > 0 && sim.step >= max_steps)
        do_diag = at_end || (sim.t >= next_diag_t - 1.0e-12)
        do_snap = !isempty(frame_dir) && (at_end || sim.t >= next_snap_t - 1.0e-12)

        if do_diag
            last_diag = diag_chk
            rk = (
                step = sim.step, t = sim.t, dt = sim.dt,
                max_ni_norm = diag_chk.max_ni_norm,
                rms_Epar_shell = diag_chk.rms_Epar_shell,
                max_Epar_shell = diag_chk.max_Epar_shell,
                x_bs = diag_chk.x_bs, x_mp = diag_chk.x_mp,
                E_B = diag_chk.E_B, wall_s = dt_wall,
            )
            push!(rows, rk)
            @printf(
                io_csv,
                "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.4f,%.4f,%.8e,%.4f\n",
                rk.step, rk.t, rk.dt, rk.max_ni_norm, rk.rms_Epar_shell,
                rk.max_Epar_shell, rk.x_bs, rk.x_mp, rk.E_B, rk.wall_s,
            )
            flush(io_csv)
            while next_diag_t <= sim.t + 1.0e-12
                next_diag_t += diag_every_t
            end
            @printf(
                "[%s] step %4d (t=%.3f, dt=%.3e): max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f (%.3fs)\n",
                tag, rk.step, rk.t, rk.dt, rk.max_ni_norm, rk.rms_Epar_shell,
                rk.x_bs, rk.x_mp, dt_wall,
            )
            flush(stdout)
        elseif do_snap
            last_diag = diag_chk
        end

        if do_snap
            _write_magnetosphere_snapshot_bin(
                joinpath(frame_dir, @sprintf("snap_%04d.bin", snap_idx)),
                last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
                last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
                last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
                R_body, R_collar,
            )
            snap_idx += 1
            while next_snap_t <= sim.t + 1.0e-12
                next_snap_t += snap_every_t
            end
        end
    end

    close(io_csv)
    if last_diag !== nothing
        _write_magnetosphere_snapshot_bin(
            snap_path, last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
            last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
            last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
            R_body, R_collar,
        )
    end
    steady_s = length(step_times) > 1 ?
        sum(@view step_times[2:end]) / (length(step_times) - 1) :
        (isempty(step_times) ? 0.0 : step_times[1])
    @printf(
        "\n=== Summary (%s) ===\nsteps=%d t_end=%.3f steady=%.3fs/step max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f\n",
        tag, length(step_times), sim.t, steady_s,
        rows[end].max_ni_norm, rows[end].rms_Epar_shell, rows[end].x_bs, rows[end].x_mp,
    )
    return nothing
end

function main()
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        run_magnetosphere_vlasov()
    finally
        GC.gc()
        AMReX.amrex_finalize()
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
