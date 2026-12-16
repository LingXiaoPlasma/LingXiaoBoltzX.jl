using Documenter
using DocumenterVitepress
using AMReX
using LingXiaoBoltzX

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

if get(ENV, "GENERATE_DOCS_FIGURES", "false") == "true"
    @info "GENERATE_DOCS_FIGURES=true: regenerating documentation figures with CairoMakie..."
    include(joinpath(@__DIR__, "generate_figures.jl"))
end

figures_dir = joinpath(@__DIR__, "src", "assets", "figures")
if !isdir(figures_dir) || isempty(readdir(figures_dir))
    @warn "docs/src/assets/figures is empty; run `julia --project=docs docs/generate_figures.jl` to generate figures."
end

DocMeta.setdocmeta!(LingXiaoBoltzX, :DocTestSetup, :(using AMReX, LingXiaoBoltzX); recursive = true)

try
    makedocs(;
        modules = [LingXiaoBoltzX],
        authors = "Hongyang Zhou <hyzhou@umich.edu> and contributors",
        repo = Remotes.GitHub("LingXiaoPlasma", "LingXiaoBoltzX.jl"),
        sitename = "LingXiaoBoltzX.jl",
        format = DocumenterVitepress.MarkdownVitepress(
            repo = "github.com/LingXiaoPlasma/LingXiaoBoltzX.jl",
            devbranch = "main",
            devurl = "dev",
            build_vitepress = get(ENV, "BUILD_VITEPRESS", "true") == "true",
        ),
        pages = [
            "Home" => "index.md",
            "User Guide" => [
                "Getting Started" => "getting_started.md",
                "Support Matrix" => "support_matrix.md",
                "Mathematical Formulation & AMReX Architecture" => "mathematical_formulation.md",
                "Degree, Basis & Limiters" => "degree_and_basis.md",
            ],
            "Physics & Numerics" => [
                "Spatial AMR (AmrCore & Mortars)" => "spatial_amr.md",
                "Electron Closures & Collisions" => "electron_and_collisions.md",
                "CFL Alleviation & Steppers" => "cfl_alleviation.md",
                "Space Physics, Obstacles & Multi-Species" => "space_physics_obstacles.md",
            ],
            "Tutorials & Verification Demos" => [
                "Velocity Space Gyration" => "demos/velocity_rotation.md",
                "Circularly Polarized Alfvén Wave" => "demos/alfven_wave.md",
                "Electrostatic Landau Damping" => "demos/landau_damping.md",
                "Two-Stream Instability" => "demos/two_stream.md",
                "Ion Acoustic Wave (Hybrid)" => "demos/iaw.md",
                "Proton Cyclotron Anisotropy (PCAI)" => "demos/pcai.md",
                "2-Level Spatial AMR & Dynamic Regrid" => "demos/amr_regrid.md",
            ],
            "Execution & I/O" => [
                "Distributed MPI & Multi-Patch Execution" => "distributed_mpi.md",
                "Visualization, Checkpoints & I/O" => "visualization.md",
                "Computational Performance" => "performance.md",
            ],
            "API Reference" => "api.md",
        ],
        warnonly = [:missing_docs, :cross_references],
    )

    DocumenterVitepress.deploydocs(;
        repo = "github.com/LingXiaoPlasma/LingXiaoBoltzX.jl",
        target = joinpath(@__DIR__, "build"),
        branch = "gh-pages",
        devbranch = "main",
        push_preview = true,
    )
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
