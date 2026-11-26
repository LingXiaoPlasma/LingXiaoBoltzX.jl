# LingXiaoBoltzX.jl Demonstration 6: Proton Cyclotron Anisotropy Instability (PCAI)
# Ported from LingXiaoBoltz.jl/examples/demo_pcai.jl (FLEKS `tests/pcai` deck)
#
# Physics: Bi-Maxwellian proton plasma (β∥ = 1, T⊥/T∥ = 3, kd = 2π/10.5) in
# guide field B0 x̂. Left-hand electromagnetic ion-cyclotron mode grows at
# γ/Ω_ci = 0.1621 and relaxes T⊥/T∥ toward the marginal stability threshold ~1.8.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoBoltzX

function setup_pcai_demo(;
        Nx::Integer = 8,
        Nv::NTuple{3, Integer} = (12, 8, 8),
        P::Integer = 4,
        beta_par::Real = 1.0,
        anisotropy::Real = 3.0,
        kd::Real = 2π / 10.5,
        amp::Real = 1.0e-4,
        handedness::Int = 1,
        counter_propagating::Bool = true,
        FT::Type = Float64,
    )
    L = 2π / Float64(kd)
    t_par = 0.5 * Float64(beta_par)
    t_perp = t_par * Float64(anisotropy)

    sim = Simulation(;
        dim = 1,
        N_cells = (Int(Nx),),
        x_bounds = ((0.0, L),),
        Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])),
        v_bounds = ((-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0)),
        P = Int(P), Pv = Int(P),
        FT = FT,
        max_grid_size = 8,
        Bx0 = 1.0,
        Te = 0.0,
        n_subcycles = 4,
        use_limiter = false,
    )

    grid = sim.grid
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    ξx = sim.basis_x.ξ
    ξv = sim.basis_v.ξ
    wv = sim.basis_v.w
    vol_v = grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125

    shape(vx, vy, vz) = exp(-(vx^2 / (2.0 * t_par) + (vy^2 + vz^2) / (2.0 * t_perp)))
    norm_v = 0.0
    for ivz in 1:grid.Nv[3], ivy in 1:grid.Nv[2], ivx in 1:grid.Nv[1]
        for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
            norm_v += Float64(wv[β] * wv[γ] * wv[δ]) * shape(vx, vy, vz)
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
                if counter_propagating
                    uy = 0.0
                    uz = -sqrt(2.0) * handedness * Float64(amp) * sin(Float64(kd) * x)
                else
                    uy = -Float64(amp) * cos(Float64(kd) * x)
                    uz = -handedness * Float64(amp) * sin(Float64(kd) * x)
                end
                for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (Float64(ξv[β]) + 1.0))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (Float64(ξv[γ]) + 1.0))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (Float64(ξv[δ]) + 1.0))
                    fval = FT((1.0 / norm_v) * exp(-(vx^2 / (2.0 * t_par) + ((vy - uy)^2 + (vz - uz)^2) / (2.0 * t_perp))))
                    f[β, γ, δ, ax, b] = fval
                    patch.f0[β, γ, δ, ax, b] = fval
                end
            end
        end
    end

    AMReX.each_fab(sim.fields.By[1]) do mfi, vbx, by_a
        bz_a = AMReX.array4(sim.fields.Bz[1], mfi)
        bx_a = AMReX.array4(sim.fields.Bx[1], mfi)
        rx, _, _ = AMReX.bounds(vbx)
        for i in rx, a in 1:grid.P
            x = plo[1] + dx[1] * (i + 0.5 * (Float64(ξx[a]) + 1.0))
            bx_a[i, 0, 0, a] = 1.0
            if counter_propagating
                by_a[i, 0, 0, a] = sqrt(2.0) * Float64(amp) * cos(Float64(kd) * x)
                bz_a[i, 0, 0, a] = 0.0
            else
                by_a[i, 0, 0, a] = Float64(amp) * cos(Float64(kd) * x)
                bz_a[i, 0, 0, a] = handedness * Float64(amp) * sin(Float64(kd) * x)
            end
        end
    end

    compute_moments!(sim.fields, sim.phase[1], sim.basis_v, grid; n_floor = sim.n_floor)
    compute_ohm_electric_field!(sim.fields, sim.basis_f64, grid, 0; Te = 0.0, n_floor = sim.n_floor)
    return sim
end

function _rms_1d(mf::AMReX.JlMultiFab, basis::GLLBasis{P, Float64}, grid::DGGrid{1}) where {P}
    L = grid.prob_hi[1] - grid.prob_lo[1]
    dx = AMReX.cell_sizes(grid, 0)[1]
    w = basis.w
    acc = 0.0
    AMReX.each_fab(mf) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        for i in rx, a in 1:P
            acc += 0.5 * dx * w[a] * arr[i, 0, 0, a]^2
        end
    end
    return sqrt(acc / L)
end

function _temperatures_1d(sim::Simulation{1})
    grid = sim.grid
    bx = sim.basis_f64
    bv = sim.basis_v
    dx = AMReX.cell_sizes(grid, 0)[1]
    vol_v = grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125
    m0 = 0.0; qpar = 0.0; qperp = 0.0

    AMReX.each_fab(sim.fields.ux[1]) do mfi, vbx, ux_a
        gid = Int(AMReX.index(mfi))
        patch = sim.phase[1].patches[gid]
        uy_a = AMReX.array4(sim.fields.uy[1], mfi)
        uz_a = AMReX.array4(sim.fields.uz[1], mfi)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b])
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for ax in 1:grid.P
                wx = 0.5 * dx * bx.w[ax]
                ux = ux_a[ci, 0, 0, ax]; uy = uy_a[ci, 0, 0, ax]; uz = uz_a[ci, 0, 0, ax]
                for δ in 1:grid.Pv, γ in 1:grid.Pv, β in 1:grid.Pv
                    wt = wx * Float64(bv.w[β] * bv.w[γ] * bv.w[δ]) * vol_v
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (Float64(bv.ξ[β]) + 1.0))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (Float64(bv.ξ[γ]) + 1.0))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (Float64(bv.ξ[δ]) + 1.0))
                    fv = Float64(f[β, γ, δ, ax, b])
                    m0 += wt * fv
                    qpar += wt * fv * (vx - ux)^2
                    qperp += 0.5 * wt * fv * ((vy - uy)^2 + (vz - uz)^2)
                end
            end
        end
    end
    return (; T_par = qpar / m0, T_perp = qperp / m0)
end

function run_demo_pcai(;
        n_steps::Integer = example_steps(4500),
        dt::Real = 0.02,
        sample_every::Integer = 50,
        kwargs...,
    )
    sim = setup_pcai_demo(; kwargs...)
    xs, _ = extract_1d_field(sim.fields.uy[1], sim.basis_f64, sim.grid)

    function sample()
        _, uy_prof = extract_1d_field(sim.fields.uy[1], sim.basis_f64, sim.grid)
        dux = _rms_1d(sim.fields.ux[1], sim.basis_f64, sim.grid)
        duy = _rms_1d(sim.fields.uy[1], sim.basis_f64, sim.grid)
        duz = _rms_1d(sim.fields.uz[1], sim.basis_f64, sim.grid)
        dU = sqrt(dux^2 + duy^2 + duz^2)
        temps = _temperatures_1d(sim)
        dBy = _rms_1d(sim.fields.By[1], sim.basis_f64, sim.grid)
        dBz = _rms_1d(sim.fields.Bz[1], sim.basis_f64, sim.grid)
        return (; uy = uy_prof, dU = dU, aniso = temps.T_perp / temps.T_par, dB = hypot(dBy, dBz))
    end

    s0 = sample()
    times = Float64[0.0]
    uy_profile = Vector{Vector{Float64}}([s0.uy])
    dU_hist = Float64[s0.dU]
    aniso = Float64[s0.aniso]
    dB_hist = Float64[s0.dB]

    for s in 1:n_steps
        step!(sim; dt = dt)
        if s % sample_every == 0
            push!(times, sim.t)
            sm = sample()
            push!(uy_profile, sm.uy)
            push!(dU_hist, sm.dU)
            push!(aniso, sm.aniso)
            push!(dB_hist, sm.dB)
        end
    end

    return (;
        sim = sim, x = xs, t = times, uy = uy_profile,
        dU = dU_hist, aniso = aniso, dB = dB_hist,
        gamma_ref = 0.1621, omega_ref = 0.5805, t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_pcai()
        println("PCAI demo finished at t = $(round(res.t_final, digits = 1)): |δB⊥| $(round(res.dB[1], sigdigits = 3)) -> $(round(maximum(res.dB), sigdigits = 3)), T⊥/T∥ $(round(res.aniso[1], digits = 2)) -> $(round(res.aniso[end], digits = 2)).")
    finally
        AMReX.amrex_finalize()
    end
end
