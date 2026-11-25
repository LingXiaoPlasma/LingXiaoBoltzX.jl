# LingXiaoBoltzX.jl Demonstration 5: Ion Acoustic Wave (Unmagnetized Hybrid)
# Ported from LingXiaoBoltz.jl/examples/demo_iaw.jl (FLEKS / Hybrid-VPIC deck)
#
# Physics: Standing ion acoustic wave (B = 0, Te = 1, Ti = 1/3, kd = 2π/16,
# c_s / v_thi = √3 ≈ 1.732) damped by collisionless ion Landau damping.
# Reference: ω_r = 0.5968, γ = -0.0932.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoBoltzX

function setup_iaw_demo(;
        Nx::Integer = 16,
        Nv::NTuple{3, Integer} = (24, 2, 2),
        P::Integer = 4,
        Te::Real = 1.0,
        Ti::Real = 1 / 3,
        kd::Real = 2π / 16,
        amp::Real = 0.02,
        standing::Bool = true,
        FT::Type = Float64,
    )
    L = 2π / Float64(kd)
    sim = Simulation(;
        dim = 1,
        N_cells = (Int(Nx),),
        x_bounds = ((-L / 2, L / 2),),
        Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])),
        v_bounds = ((-3.0, 3.0), (-2.5, 2.5), (-2.5, 2.5)),
        P = Int(P), Pv = Int(P),
        FT = FT,
        max_grid_size = 8,
        Bx0 = 0.0,
        Te = Te,
        electron_model = :isothermal,
        n_subcycles = 2,
        use_limiter = false,
    )

    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = sim.basis_x.ξ
    ξv = sim.basis_v.ξ
    wv = sim.basis_v.w
    tt = Float64(Ti)
    cs = sqrt(Float64(Te))
    vol_v = grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125

    # Exact discrete velocity-space normalization
    norm_v = 0.0
    for ivz in 1:grid.Nv[3], ivy in 1:grid.Nv[2], ivx in 1:grid.Nv[1]
        for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
            norm_v += Float64(wv[β] * wv[γ] * wv[δ]) * exp(-(vx^2 + vy^2 + vz^2) / (2.0 * tt))
        end
    end
    norm_v *= vol_v

    for patch in values(sim.phase[1].patches)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b])
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for ax in 1:grid.P
                x = plo[1] + dx[1] * (ci + 0.5 * (Float64(ξx[ax]) + 1.0))
                n_loc = standing ? (1.0 + Float64(amp) * sin(Float64(kd) * x)) : (1.0 + Float64(amp) * cos(Float64(kd) * x))
                u_loc = standing ? 0.0 : cs * Float64(amp) * cos(Float64(kd) * x)
                for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                    fval = FT((n_loc / norm_v) * exp(-((vx - u_loc)^2 + vy^2 + vz^2) / (2.0 * tt)))
                    f[β, γ, δ, ax, b] = fval
                    patch.f0[β, γ, δ, ax, b] = fval
                end
            end
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    compute_ohm_electric_field!(sim.fields, sim.basis_f64, grid, 0; Te = sim.Te, electron_model = :isothermal, n_floor = sim.n_floor)
    return sim
end

function _rel_l2_1d(mf::AMReX.JlMultiFab, basis::GLLBasis{P, Float64}, grid::DGGrid{1}) where {P}
    L = grid.prob_hi[1] - grid.prob_lo[1]
    dx = AMReX.cell_sizes(grid, 0)[1]
    w = basis.w
    mean_n = 0.0
    AMReX.each_fab(mf) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        for i in rx, a in 1:P
            mean_n += 0.5 * dx * w[a] * arr[i, 0, 0, a]
        end
    end
    mean_n /= L
    var_n = 0.0
    AMReX.each_fab(mf) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        for i in rx, a in 1:P
            var_n += 0.5 * dx * w[a] * ((arr[i, 0, 0, a] - mean_n) / mean_n)^2
        end
    end
    return sqrt(var_n / L)
end

function _logfit(t, y)
    m = length(t)
    tm = sum(t) / m
    ym = sum(log.(y)) / m
    sxx = sum((t .- tm) .^ 2)
    b = sum((t .- tm) .* (log.(y) .- ym)) / sxx
    return (; rate = b, amplitude = exp(ym - b * tm))
end

function _envelope_peaks(t, y; fit_from::Real = 4.0)
    peaks = Int[]
    for i in 2:(length(y) - 1)
        t[i] >= fit_from || continue
        if y[i] > y[i - 1] && y[i] >= y[i + 1]
            push!(peaks, i)
        end
    end
    return peaks
end

function run_demo_iaw(;
        n_steps::Integer = example_steps(3000),
        dt::Real = 0.015,
        frame_every::Integer = 25,
        fit_from::Real = 4.0,
        kwargs...,
    )
    sim = setup_iaw_demo(; kwargs...)
    xs, n0 = extract_1d_field(sim.fields.n[1], sim.basis_f64, sim.grid)

    times = Float64[0.0]
    l2 = Float64[_rel_l2_1d(sim.fields.n[1], sim.basis_f64, sim.grid)]
    frames = Vector{Vector{Float64}}([n0])
    frame_times = Float64[0.0]

    for s in 1:n_steps
        step!(sim; dt = dt)
        push!(times, sim.t)
        push!(l2, _rel_l2_1d(sim.fields.n[1], sim.basis_f64, sim.grid))
        if s % frame_every == 0
            _, n_now = extract_1d_field(sim.fields.n[1], sim.basis_f64, sim.grid)
            push!(frames, n_now)
            push!(frame_times, sim.t)
        end
    end

    peaks = _envelope_peaks(times, l2; fit_from = fit_from)
    fit = length(peaks) >= 2 ? _logfit(times[peaks], l2[peaks]) : (; rate = NaN, amplitude = NaN)
    omega_fit = length(peaks) >= 2 ? π * (length(peaks) - 1) / (times[peaks[end]] - times[peaks[1]]) : NaN

    return (;
        sim = sim, x = xs, t = frame_times, dn = frames,
        times = times, l2 = l2,
        peak_times = times[peaks], peak_l2 = l2[peaks],
        gamma_fit = fit.rate, A_fit = fit.amplitude, omega_fit = omega_fit,
        gamma_ref = -0.0932, omega_ref = 0.5968, t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_iaw()
        println("IAW demo finished at t = $(round(res.t_final, digits = 2)): ω_fit = $(round(res.omega_fit, digits = 4)) (ref $(res.omega_ref)), γ_fit = $(round(res.gamma_fit, digits = 4)) (ref $(res.gamma_ref)).")
    finally
        AMReX.amrex_finalize()
    end
end
