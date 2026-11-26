# Automated figure generation pipeline for LingXiaoBoltzX.jl documentation
# Executes the ported LingXiaoBoltz.jl verification demos + AMReX spatial AMR demo
# and renders publication-quality figures with CairoMakie.
#
# Run from LingXiaoBoltzX.jl/:
#   julia --threads=auto --project=docs docs/generate_figures.jl

using AMReX
using LingXiaoBoltzX
using CairoMakie

include(joinpath(@__DIR__, "plotting.jl"))
using .PlottingRecipes

const FIGS_DIR = joinpath(@__DIR__, "src", "assets", "figures")
mkpath(FIGS_DIR)

const _OWN_AMREX = !AMReX.amrex_initialized()
_OWN_AMREX && AMReX.amrex_init(false)

try
    println("="^75)
    println("LingXiaoBoltzX.jl Documentation Figure Generation Pipeline")
    println("Target output directory: ", FIGS_DIR)
    println("="^75)

    println("\n[1/7] Running Demo 1: Velocity Space Gyration...")
    include(joinpath(@__DIR__, "..", "examples", "demo_velocity_rotation.jl"))
    res_rot = run_demo_velocity_rotation()
    plot_demo_velocity_rotation(res_rot, joinpath(FIGS_DIR, "fig_demo_velocity_rotation.png"))
    println("  ✓ fig_demo_velocity_rotation.png")

    println("\n[2/7] Running Demo 2: Circularly Polarized Alfvén Wave...")
    include(joinpath(@__DIR__, "..", "examples", "demo_alfven_wave.jl"))
    res_alf = run_demo_alfven_wave(; t_end = 0.2, dt = 0.0035)
    plot_demo_alfven_wave(res_alf, joinpath(FIGS_DIR, "fig_demo_alfven_wave.png"))
    println("  ✓ fig_demo_alfven_wave.png")

    println("\n[3/7] Running Demo 3: Collisionless Kinetic Landau Damping...")
    include(joinpath(@__DIR__, "..", "examples", "demo_landau_damping.jl"))
    res_ld = run_demo_landau_damping(; t_end = 10.0)
    plot_demo_landau_damping(res_ld, joinpath(FIGS_DIR, "fig_demo_landau_damping.png"))
    println("  ✓ fig_demo_landau_damping.png")

    println("\n[4/7] Running Demo 4: Counter-Streaming Beam (Two-Stream) Instability...")
    include(joinpath(@__DIR__, "..", "examples", "demo_two_stream.jl"))
    res_ts = run_demo_two_stream(; t_end = 13.8)
    plot_demo_two_stream(res_ts, joinpath(FIGS_DIR, "fig_demo_two_stream.png"))
    println("  ✓ fig_demo_two_stream.png")

    println("\n[5/7] Running Demo 5: Ion Acoustic Wave (FLEKS/Hybrid-VPIC Deck)...")
    include(joinpath(@__DIR__, "..", "examples", "demo_iaw.jl"))
    res_iaw = run_demo_iaw()
    println("  ω_fit = $(round(res_iaw.omega_fit, digits = 4)) (ref $(res_iaw.omega_ref)), γ_fit = $(round(res_iaw.gamma_fit, digits = 4)) (ref $(res_iaw.gamma_ref))")
    plot_demo_iaw(res_iaw, joinpath(FIGS_DIR, "fig_demo_iaw.png"))
    println("  ✓ fig_demo_iaw.png")

    println("\n[6/7] Running Demo 6: Proton Cyclotron Anisotropy Instability (PCAI)...")
    include(joinpath(@__DIR__, "..", "examples", "demo_pcai.jl"))
    res_pcai = run_demo_pcai()
    println("  |δB⊥| peak = $(round(maximum(res_pcai.dB), sigdigits = 3)), T⊥/T∥: $(round(res_pcai.aniso[1], digits = 2)) -> $(round(res_pcai.aniso[end], digits = 2))")
    plot_demo_pcai(res_pcai, joinpath(FIGS_DIR, "fig_demo_pcai.png"))
    println("  ✓ fig_demo_pcai.png")

    println("\n[7/7] Running Demo 7: 2-Level Spatial AMR & Dynamic Regrid...")
    include(joinpath(@__DIR__, "..", "examples", "demo_amr_regrid.jl"))
    res_amr = run_demo_amr_regrid()
    plot_demo_amr_regrid(res_amr, joinpath(FIGS_DIR, "fig_demo_amr_regrid.png"))
    println("  ✓ fig_demo_amr_regrid.png")

    println("\nAll 7 LingXiaoBoltzX.jl verification figures generated successfully!")
finally
    GC.gc()
    if _OWN_AMREX && AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
