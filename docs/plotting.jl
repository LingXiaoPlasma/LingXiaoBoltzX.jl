# CairoMakie plotting recipes for LingXiaoBoltzX.jl documentation figures
# Ported from LingXiaoBoltz.jl/docs/plotting.jl & plotting_decks.jl

module PlottingRecipes

using CairoMakie
using Statistics: mean

const SET2 = Makie.to_colormap(:Set2_8)

export plot_demo_velocity_rotation, plot_demo_alfven_wave,
    plot_demo_landau_damping, plot_demo_two_stream,
    plot_demo_iaw, plot_demo_pcai, plot_demo_amr_regrid

function _edges(v)
    n = length(v)
    n >= 2 || return [v[1] - 0.5, v[1] + 0.5]
    e = Vector{Float64}(undef, n + 1)
    e[1] = v[1] - (v[2] - v[1]) / 2
    for i in 2:n
        e[i] = (v[i - 1] + v[i]) / 2
    end
    e[n + 1] = v[n] + (v[n] - v[n - 1]) / 2
    return e
end

function plot_demo_velocity_rotation(res, output_png::String)
    fig = Figure(size = (1260, 370), fontsize = 17)
    vx, vy = res.vx, res.vy
    r_orbit = res.u0
    theta = range(0, 2π, length = 100)
    xc = r_orbit .* cos.(theta)
    yc = r_orbit .* sin.(theta)
    max_f = maximum(res.f0)

    ax1 = Axis(fig[1, 1], title = L"(a) $t = 0.00\,\tau_{ci}$", xlabel = L"v_x", ylabel = L"v_y", xlabelsize = 20, ylabelsize = 20, aspect = DataAspect())
    heatmap!(ax1, vx, vy, res.f0, colormap = :thermal, colorrange = (0.0, max_f))
    lines!(ax1, xc, yc, color = :white, linestyle = :dash, linewidth = 1.5)

    ax2 = Axis(fig[1, 2], title = L"(b) $t = 0.25\,\tau_{ci}$", xlabel = L"v_x", ylabel = L"v_y", xlabelsize = 20, ylabelsize = 20, aspect = DataAspect())
    heatmap!(ax2, vx, vy, res.f1, colormap = :thermal, colorrange = (0.0, max_f))
    lines!(ax2, xc, yc, color = :white, linestyle = :dash, linewidth = 1.5)

    ax3 = Axis(fig[1, 3], title = L"(c) $t = 0.50\,\tau_{ci}$", xlabel = L"v_x", ylabel = L"v_y", xlabelsize = 20, ylabelsize = 20, aspect = DataAspect())
    heatmap!(ax3, vx, vy, res.f2, colormap = :thermal, colorrange = (0.0, max_f))
    lines!(ax3, xc, yc, color = :white, linestyle = :dash, linewidth = 1.5)

    ax4 = Axis(fig[1, 4], title = L"(d) $t = 1.00\,\tau_{ci}$ (Full Orbit)", xlabel = L"v_x", ylabel = L"v_y", xlabelsize = 20, ylabelsize = 20, aspect = DataAspect())
    hm4 = heatmap!(ax4, vx, vy, res.f3, colormap = :thermal, colorrange = (0.0, max_f))
    lines!(ax4, xc, yc, color = :white, linestyle = :dash, linewidth = 1.5)
    Colorbar(fig[1, 5], hm4, label = L"f(v_x, v_y)", labelsize = 19)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_alfven_wave(res, output_png::String)
    fig = Figure(size = (1100, 340), fontsize = 14)
    x = res.x

    ax1 = Axis(fig[1, 1], title = L"(a) Transverse Field $B_y(x)$", xlabel = L"x / d_i", ylabel = L"B_y / B_0")
    lines!(ax1, x, res.By0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = L"t = 0")
    lines!(ax1, x, res.By, color = SET2[2], linewidth = 2.6, label = L"t = %$(round(res.t_final, digits = 2))")
    axislegend(ax1, position = :rt, backgroundcolor = (:white, 0.75))

    ax2 = Axis(fig[1, 2], title = L"(b) Transverse Field $B_z(x)$", xlabel = L"x / d_i", ylabel = L"B_z / B_0")
    lines!(ax2, x, res.Bz0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = L"t = 0")
    lines!(ax2, x, res.Bz, color = SET2[3], linewidth = 2.6, label = L"t = %$(round(res.t_final, digits = 2))")
    axislegend(ax2, position = :rt, backgroundcolor = (:white, 0.75))

    ax3 = Axis(fig[1, 3], title = L"(c) Transverse Hodogram $(B_y, B_z)$", xlabel = L"B_y / B_0", ylabel = L"B_z / B_0", aspect = DataAspect())
    lines!(ax3, res.By0, res.Bz0, color = :gray50, linestyle = :dash, linewidth = 1.5, label = L"t = 0")
    lines!(ax3, res.By, res.Bz, color = SET2[1], linewidth = 2.6, label = "Final Helix")
    axislegend(ax3, position = :lt, backgroundcolor = (:white, 0.75))

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_landau_damping(res, output_png::String)
    fig = Figure(size = (1260, 400), fontsize = 16)

    ax1 = Axis(
        fig[1, 1], title = L"(a) Landau Damping $|E_x(t)|$",
        xlabel = L"Time $t / \omega_{p}^{-1}$", ylabel = L"|E_x(t)|", yscale = log10
    )
    lines!(ax1, res.times, max.(res.E_history, 1.0e-10), color = SET2[3], linewidth = 2.6, label = "LingXiaoBoltzX")
    theory_line = [res.E_history[1] * exp(-res.gamma_theory * t) for t in res.times]
    lines!(ax1, res.times, theory_line, color = SET2[2], linestyle = :dash, linewidth = 2.2, label = L"Theory ($\gamma_L = %$(res.gamma_theory)$)")
    axislegend(ax1, position = :rt, backgroundcolor = (:white, 0.75))

    ax2 = Axis(
        fig[1, 2], title = L"(b) Kinetic Phase Space $f(x, v_x)$",
        xlabel = L"x", ylabel = L"v_x / v_{\mathrm{th}}"
    )
    hm2 = heatmap!(ax2, res.x, res.vx, res.f_phase, colormap = :thermal)
    Colorbar(fig[1, 3], hm2, label = L"f(x, v_x)")

    ax3 = Axis(
        fig[1, 4], title = L"(c) Electrostatic Wave $E_x(x)$",
        xlabel = L"x", ylabel = L"E_x"
    )
    lines!(ax3, res.x, res.E_initial, color = (:gray, 0.7), linestyle = :dash, label = L"$t = 0$ (Initial)")
    mid_idx = div(length(res.times), 2)
    lines!(ax3, res.x, res.E_mid, color = SET2[2], linewidth = 2.2, label = L"t = %$(round(res.times[mid_idx], digits = 1))")
    lines!(ax3, res.x, res.E_final, color = SET2[4], linewidth = 2.6, label = L"$t = %$(round(res.t_final, digits = 1))$ (Damped)")
    axislegend(ax3, position = :rt, backgroundcolor = (:white, 0.75))

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_two_stream(res, output_png::String)
    fig = Figure(size = (1260, 400), fontsize = 16)

    ax1 = Axis(
        fig[1, 1], title = L"(a) Phase-Space Vortex $f(x, v_x)$",
        xlabel = L"x", ylabel = L"v_x / v_{\mathrm{th}}"
    )
    hm1 = heatmap!(ax1, res.x, res.vx, res.f_phase, colormap = :thermal)
    Colorbar(fig[1, 2], hm1, label = L"f(x, v_x)")

    ax2 = Axis(
        fig[1, 3], title = L"(b) Field Energy $W_E(t)$",
        xlabel = L"Time $t / \omega_{p}^{-1}$", ylabel = L"W_E(t)", yscale = log10
    )
    lines!(ax2, res.times, max.(res.WE_history, 1.0e-12), color = SET2[4], linewidth = 2.6, label = L"Field Energy $W_E$")
    axislegend(ax2, position = :rb, backgroundcolor = (:white, 0.75))

    ax3 = Axis(
        fig[1, 4], title = L"(c) Final Density $n(x)$",
        xlabel = L"x", ylabel = L"n / n_0"
    )
    lines!(ax3, res.x, res.n_final, color = SET2[1], linewidth = 2.6, label = L"t = %$(round(res.t_final, digits = 1))")
    axislegend(ax3, position = :rt, backgroundcolor = (:white, 0.75))

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_iaw(res, output_png::String)
    fig = Figure(size = (1000, 600), fontsize = 14)

    field = hcat(res.dn...)
    pert = similar(field)
    for k in axes(field, 2)
        m = mean(@view field[:, k])
        pert[:, k] .= (@view(field[:, k]) .- m) ./ m
    end

    ax1 = Axis(
        fig[1, 1], title = L"(a) Ion density perturbation $\delta n / n_0(x, t)$",
        xlabel = L"Time $t \; [\Omega_{ci}^{-1}]$", ylabel = L"x \; [d_i]", xlabelsize = 17, ylabelsize = 17
    )
    hm = heatmap!(
        ax1, _edges(res.t), _edges(res.x), transpose(pert),
        colormap = Reverse(:RdBu), colorrange = (-0.02, 0.02)
    )
    Colorbar(fig[1, 2], hm, label = L"\delta n / n_0", labelsize = 16)

    ax2 = Axis(
        fig[2, 1], title = L"(b) Relative density perturbation $\|\delta n / n_0\|_2$ (standing-wave Landau damping)",
        xlabel = L"Time $t \; [\Omega_{ci}^{-1}]$", ylabel = L"\|\delta n / n_0\|_2", yscale = log10,
        xlabelsize = 17, ylabelsize = 17
    )
    ylims!(ax2, 1.5e-5, 3.0e-2)
    lines!(
        ax2, res.times, max.(res.l2, 1.0e-6), color = SET2[3], linewidth = 2.2,
        label = L"LingXiaoBoltzX $\|\delta n / n_0\|_2$"
    )
    if !isempty(res.peak_times)
        scatter!(
            ax2, res.peak_times, res.peak_l2, color = SET2[3], markersize = 8,
            label = L"envelope peaks ($\omega_r \approx %$(round(res.omega_fit, digits = 3))$)"
        )
        t0 = res.peak_times[1]
        a0 = res.peak_l2[1]
        tt = range(0.0, res.times[end], length = 200)
        lines!(
            ax2, tt, res.A_fit .* exp.(res.gamma_fit .* tt), color = SET2[1], linestyle = :dash, linewidth = 2.2,
            label = L"envelope fit: $\gamma = %$(round(res.gamma_fit, digits = 4))$"
        )
        lines!(
            ax2, tt, a0 .* exp.(res.gamma_ref .* (tt .- t0)), color = SET2[2], linestyle = :dot, linewidth = 2.4,
            label = L"FLEKS/Hybrid-VPIC: $\gamma = %$(res.gamma_ref)$"
        )
    end
    axislegend(ax2, position = :rt, framevisible = true)

    fig[0, :] = Label(
        fig, L"Ion acoustic wave, $B = 0$: electron pressure gradient restoring force & ion Landau damping",
        fontsize = 15, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function _linear_overlay!(ax, t, y, gamma; label = "")
    theory = y[1] .* exp.(gamma .* t)
    cap = 3 * maximum(y)
    idx = findall(<=(cap), theory)
    isempty(idx) && return nothing
    mask = t .<= t[idx[end]]
    lines!(ax, t[mask], theory[mask], color = :black, linestyle = :dash, linewidth = 1.8, label = label)
    return nothing
end

function plot_demo_pcai(res, output_png::String)
    fig = Figure(size = (1120, 860), fontsize = 16)

    ax1 = Axis(
        fig[1, 1], title = L"(a) Ion velocity $u_y(x, t)$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"x \; [d_i]"
    )
    uy = hcat(res.uy...)
    lim = max(maximum(abs, uy), 1.0e-6)
    hm = heatmap!(
        ax1, _edges(res.t), _edges(res.x), transpose(uy),
        colormap = Reverse(:RdBu), colorrange = (-lim, lim)
    )
    Colorbar(fig[1, 2], hm, label = L"u_y / v_A")

    ax2 = Axis(
        fig[1, 3], title = L"(b) Ion velocity $|\delta U_i|$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"|\delta U_i| / v_A", yscale = log10
    )
    lines!(ax2, res.t, max.(res.dU, 1.0e-8), color = SET2[3], linewidth = 2.4, label = "LingXiaoBoltzX")
    _linear_overlay!(ax2, res.t, res.dU, res.gamma_ref; label = L"linear theory: $\gamma = %$(res.gamma_ref)$")
    axislegend(ax2, position = :rb, backgroundcolor = (:white, 0.78))

    ax3 = Axis(
        fig[2, 1], title = "(c) Pressure anisotropy relaxation",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"P_\perp / P_\parallel"
    )
    lines!(ax3, res.t, res.aniso, color = SET2[2], linewidth = 2.6, label = L"P_\perp / P_\parallel")
    hlines!(ax3, [3.0], color = :black, linestyle = :dot, linewidth = 1.2, label = "initial 3.0")
    hlines!(ax3, [1.8], color = :gray, linestyle = :dash, linewidth = 1.2, label = "marginal 1.80 (PlasmaBO)")
    axislegend(ax3, position = :lb, framevisible = true, backgroundcolor = (:white, 0.78))

    ax4 = Axis(
        fig[2, 3], title = L"(d) Transverse magnetic field $|\delta B_\perp|$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"|\delta B_\perp| / B_0", yscale = log10
    )
    lines!(ax4, res.t, max.(res.dB, 1.0e-8), color = SET2[1], linewidth = 2.4, label = "LingXiaoBoltzX")
    _linear_overlay!(ax4, res.t, res.dB, res.gamma_ref; label = L"linear theory: $\gamma = %$(res.gamma_ref)$")
    axislegend(ax4, position = :rb, backgroundcolor = (:white, 0.78))

    fig[0, :] = Label(
        fig, L"Proton cyclotron anisotropy instability: $\beta_\parallel = 1$, $T_\perp / T_\parallel = 3$, $k d_i = 2\pi/10.5$",
        fontsize = 18, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_amr_regrid(res, output_png::String)
    fig = Figure(size = (960, 380), fontsize = 15)

    ax1 = Axis(
        fig[1, 1], title = "(a) 2-Level AmrCore Solution After Dynamic Regrid",
        xlabel = L"x / d_i", ylabel = L"B_y / B_0"
    )
    lines!(ax1, res.x0, res.by0, color = SET2[3], linewidth = 2.4, label = "Level 0 (Coarse)")
    scatter!(ax1, res.x1, res.by1, color = SET2[2], markersize = 7, label = "Level 1 (Refined)")
    axislegend(ax1, position = :rt, backgroundcolor = (:white, 0.8))

    ax2 = Axis(
        fig[1, 2], title = "(b) Relative Mass Conservation Across Dynamic Regrid",
        xlabel = L"Time $t \; [\Omega_{ci}^{-1}]$", ylabel = L"|M(t) - M(0)| / M(0)"
    )
    lines!(ax2, res.ts, res.rel_mass_err, color = SET2[1], linewidth = 2.4, label = "Level 0 mass error")
    vlines!(ax2, [res.t_regrid], color = :darkorange, linestyle = :dash, linewidth = 1.8, label = "regrid_simulation!")
    axislegend(ax2, position = :lt, backgroundcolor = (:white, 0.8))

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

end # module PlottingRecipes
