# Getting Started with LingXiaoBoltzX.jl

This guide covers installing `LingXiaoBoltzX.jl` alongside `AMReX.jl`, managing the AMReX runtime lifecycle, running your first hybrid Vlasov simulation, and inspecting outputs.

---

## Installation

`LingXiaoBoltzX.jl` depends on `AMReX.jl` (which wraps the `AMReX_jll` C++ library via `CxxWrap.jl`). In a local workspace containing both `AMReX.jl` and `LingXiaoBoltzX.jl`:

```julia
using Pkg
Pkg.develop(path = "/path/to/AMReX.jl")
Pkg.develop(path = "/path/to/LingXiaoBoltzX.jl")
```

To verify the installation, run the unit test suite:

```bash
julia --project=LingXiaoBoltzX.jl -e 'using Pkg; Pkg.test()'
```

---

## AMReX Runtime Lifecycle

Because `LingXiaoBoltzX.jl` stores spatial grids and macroscopic fields in AMReX `AmrCore` and `MultiFab` objects, AMReX must be initialized before creating a `Simulation` and finalized cleanly before exiting:

```julia
using AMReX
using LingXiaoBoltzX

!AMReX.amrex_initialized() && AMReX.amrex_init(false)
try
    # Create and run Simulation instances here
finally
    GC.gc()
    AMReX.amrex_initialized() && AMReX.amrex_finalize()
end
```

> [!TIP]
> `DGGrid` automatically calls `AMReX.amrex_init(false)` if AMReX has not yet been initialized, so interactive REPL sessions work out of the box. Calling `AMReX.amrex_finalize()` in a `finally` block (after `GC.gc()`) is still recommended for scripts and MPI jobs.

---

## Basic Simulation Workflow

Running a simulation in `LingXiaoBoltzX.jl` follows four steps:

### 1. Configure `Simulation`

Choose the spatial dimension (`dim ∈ {1, 2, 3}`), element counts (`N_cells`), velocity resolution (`Nv`), polynomial node counts (`P`, `Pv`), AMReX patch size (`max_grid_size`), and optional AMR levels (`max_level`, `refine_boxes`):

```julia
sim = Simulation(;
    dim = 1,
    N_cells = (16,),
    x_bounds = ((0.0, 2π),),
    Nv = (6, 6, 6),
    v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
    P = 4,
    Pv = 4,
    FT = Float64,
    max_grid_size = 8,     # Splits 16 elements into 2 AMReX patches
    Bx0 = 1.0,
    cfl = 0.35,
    n_subcycles = 4,
    stepper = :ssprk3,
    use_limiter = true,
    limiter_mode = :zhang_shu,
)
```

### 2. Initialize Phase Space and Fields

Use a built-in initializer (`init_maxwellian!`, `init_alfven_wave_1d!`, `init_alfven_wave_2d!`, `init_alfven_wave_3d!`):

```julia
init_alfven_wave_1d!(sim; dB = 0.15, vth = 0.4)
```

Or initialize a custom shifted Maxwellian with arbitrary density, bulk velocity, and magnetic field closures:

```julia
init_maxwellian!(
    sim;
    n_fn = (x, y, z) -> 1.0 + 0.05 * cos(x),
    u_fn = (x, y, z) -> (0.0, 0.0, 0.0),
    B_fn = (x, y, z) -> (1.0, 0.0, 0.0),
    vth = 0.5,
)
```

### 3. Advance in Time with Callbacks

Use `step!` for single steps or `run_simulation!` with callbacks (`SummaryCallback`, `PlotfileCallback`, `CheckpointCallback`):

```julia
summary_cb = SummaryCallback(5)
run_simulation!(sim; t_end = 1.0, dt = 0.02, callbacks = [summary_cb])
```

### 4. Inspect Diagnostics, Plotfiles & VDFs

```julia
diag = compute_diagnostics(sim)
@show diag.mass diag.kinetic_energy diag.magnetic_energy diag.f_min

write_dg_plotfile("plt_alfven_00050", sim)           # Native AMReX plotfile (VisIt/ParaView/yt)
write_vtk_vdf("vdf_cell0", sim; cell = (0, 0, 0))    # 3D VDF .vtr for ParaView
save_checkpoint("chk_00050", sim)                    # VisMF + JLD2 exact restart
```

---

## Normalization (`HybridUnits`)

`LingXiaoBoltzX.jl` evolves the equations in Alfvénic ion-scale units ($d_i = 1$, $\Omega_{ci}^{-1} = 1$, $v_A = 1$). Use `HybridUnits` to convert between SI and normalized units:

```julia
u = HybridUnits(; B0 = 5e-9, n0 = 5e6) # 5 nT, 5 cm⁻³ solar wind
v_norm = to_normalized_velocity(400e3, u)
x_si   = to_si_length(10.0, u)
```
