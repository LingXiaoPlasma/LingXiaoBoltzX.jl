# Head-to-head performance & parity benchmark: LingXiaoBoltzX.jl (AMReX) vs LingXiaoBoltz.jl (pure Julia)
# Run from LingXiaoBoltz-amrex:
#   julia --project=. benchmark/compare_lingxiaoboltz.jl

using Printf
using TimerOutputs
using AMReX
using LingXiaoBoltzX

if !AMReX.amrex_initialized()
    AMReX.amrex_init(false)
end

function bench_xdg_1d(; Nx = 16, Nv = (6, 6, 6), P = 4, n_steps = 10, max_grid_size = 16)
    sim = Simulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, 10.0),),
        Nv = Nv, v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        P = P, FT = Float64, max_grid_size = max_grid_size, Bx0 = 1.0,
        n_subcycles = 4, use_limiter = true,
    )
    init_alfven_wave_1d!(sim; dB = 0.1, vth = 0.5)
    # Warmup
    step!(sim; dt = 0.01)
    reset_timer!(sim.timer)

    t0 = time_ns()
    alloc = @allocated begin
        for _ in 1:n_steps
            step!(sim; dt = 0.01)
        end
    end
    elapsed_ms = (time_ns() - t0) / 1.0e6
    diag = compute_diagnostics(sim)
    return (ms_per_step = elapsed_ms / n_steps, alloc_kb_per_step = alloc / (1024.0 * n_steps), diag = diag, timer = sim.timer)
end

function bench_xdg_2d(; Nx = 8, Ny = 8, Nv = (4, 4, 4), P = 3, n_steps = 5, max_grid_size = 8)
    sim = Simulation(;
        dim = 2, N_cells = (Nx, Ny), x_bounds = ((0.0, 10.0), (0.0, 10.0)),
        Nv = Nv, v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        P = P, Pv = P, FT = Float64, max_grid_size = max_grid_size,
        ch = 1.0, cp = 0.2, n_subcycles = 4, use_limiter = true,
    )
    init_alfven_wave_2d!(sim; dB = 0.1, vth = 0.5, Bx0 = 1.0)
    step!(sim; dt = 0.01)
    reset_timer!(sim.timer)

    t0 = time_ns()
    alloc = @allocated begin
        for _ in 1:n_steps
            step!(sim; dt = 0.01)
        end
    end
    elapsed_ms = (time_ns() - t0) / 1.0e6
    diag = compute_diagnostics(sim)
    return (ms_per_step = elapsed_ms / n_steps, alloc_kb_per_step = alloc / (1024.0 * n_steps), diag = diag, timer = sim.timer)
end

try
    println("=== LingXiaoBoltzX.jl (AMReX.jl) Benchmark (Threads = $(Threads.nthreads())) ===")
    r1_1p = bench_xdg_1d(; max_grid_size = 16)
    @printf(
        "1D3V (16x6^3, P=4, 1-patch):  %8.2f ms/step | %8.1f KiB/step | E_mag=%.6f\n",
        r1_1p.ms_per_step, r1_1p.alloc_kb_per_step, r1_1p.diag.magnetic_energy
    )
    print_timer(r1_1p.timer); println()

    r1_4p = bench_xdg_1d(; max_grid_size = 4)
    @printf(
        "1D3V (16x6^3, P=4, 4-patch):  %8.2f ms/step | %8.1f KiB/step | E_mag=%.6f\n",
        r1_4p.ms_per_step, r1_4p.alloc_kb_per_step, r1_4p.diag.magnetic_energy
    )

    r2_1p = bench_xdg_2d(; max_grid_size = 8)
    @printf(
        "2D3V (8x8x4^3, P=3, 1-patch): %8.2f ms/step | %8.1f KiB/step | E_mag=%.6f\n",
        r2_1p.ms_per_step, r2_1p.alloc_kb_per_step, r2_1p.diag.magnetic_energy
    )
    print_timer(r2_1p.timer); println()

    r2_4p = bench_xdg_2d(; max_grid_size = 4)
    @printf(
        "2D3V (8x8x4^3, P=3, 4-patch): %8.2f ms/step | %8.1f KiB/step | E_mag=%.6f\n",
        r2_4p.ms_per_step, r2_4p.alloc_kb_per_step, r2_4p.diag.magnetic_energy
    )
finally
    AMReX.amrex_finalize()
end
