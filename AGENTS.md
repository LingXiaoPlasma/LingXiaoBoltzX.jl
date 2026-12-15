See [README.md](./README.md) for the package overview, [docs/src/api.md](./docs/src/api.md) for the public API, [docs/src/support_matrix.md](./docs/src/support_matrix.md) for validated capabilities, and [docs/src/mathematical_formulation.md](./docs/src/mathematical_formulation.md) for the DG formulation and AMReX architecture.

# Code, invariants, and commits
- Format Julia code with [Runic.jl](https://github.com/fredrikekre/Runic.jl) (92-char limit; checked by [`.github/workflows/CI.yml`](./.github/workflows/CI.yml)).
- Avoid `Any` in function signatures, use an explicit `;` before keyword arguments in calls, and prefer explicit imports (`using Pkg: sym`) in `src/`.
- Delegate shared GLL basis/mortar operators, obstacle SDFs, unit systems, and CPU/CUDA helpers to `LingXiaoBase` (and neutral/ionosphere/I/O models to `Exosphere`, `IonosphereElectrodynamics`, `LingXiaoIO`) rather than duplicating them.
- Keep hot-path Vlasov/field/AMR kernels type-stable and avoid unnecessary `Array4View` copies or heap allocations; wrap AMReX sessions cleanly with `AMReX.amrex_init`, `GC.gc()`, and `AMReX.amrex_finalize()`.
- Verify smooth convergence and linear wave/instability decks without positivity limiters masking numerical instability; keep [docs/src/support_matrix.md](./docs/src/support_matrix.md), [docs/src/api.md](./docs/src/api.md), and [src/precompile.jl](./src/precompile.jl) in sync with code and API changes.
- Commit titles follow `<type>(scope): brief summary` (e.g., `feat:`, `fix(vlasov):`, `perf:`, `refactor:`, `docs:`); link external issues/PRs as `owner/repo#123`.
- Respect manual user edits to code you wrote; explain concerns and ask before reintroducing modified or deleted code.

# Dependencies and environments
- Never edit `Manifest.toml` manually. Manage dependencies with `Pkg.add` and `Pkg.rm`; edit [Project.toml](./Project.toml) directly only for `[compat]` (keep `run_hygiene_checks` passing; minimum supported Julia version is `1.13`).
- [docs/Project.toml](./docs/Project.toml) wires the root package via `[sources]`. Keep test-only packages (`LingXiaoTest`, `Test`, `Printf`) in `[extras]`/`[targets]`.

# Testing, docs, and benchmarks
- Full single-rank test suite (hygiene, basis/operators, closures/fields, physics decks, 1D3V/2D3V/3D3V hybrid, AMR, and I/O): `julia --project=. -e 'using Pkg; Pkg.test()'`
- 2-rank MPI parity suite ([test/test_mpi_parity.jl](./test/test_mpi_parity.jl), matching [`.github/workflows/mpi.yml`](./.github/workflows/mpi.yml)):
  `julia --project=. -e 'using AMReX; mpi = getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary)); run(`$(mpi.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=. test/test_mpi_parity.jl`)'`
- Docs build (set `BUILD_VITEPRESS=false` to skip VitePress; set `GENERATE_DOCS_FIGURES=true` or run `julia --project=docs docs/generate_figures.jl` to regenerate figures): `julia --project=docs docs/make.jl`.
- Cross-solver comparison benchmark: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia -t 4 --project=. benchmark/compare_lingxiaoboltz.jl`.
- **Threading, OpenMP, and memory discipline:** Always launch solver/benchmark runs with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and explicit `-t <N>` (e.g., `-t 4`, keeping `N_ranks × N_threads <= physical_cores`; avoid `--threads=auto`). Although `LingXiaoBoltzX.__init__()` calls `omp_set_num_threads(1)` when `OMP_NUM_THREADS` is unset, exporting `OMP_NUM_THREADS=1` prevents `jlamrex_jll` / `AMReX` OpenMP oversubscription even when `AMReX` is loaded first. Never use `Threads.@threads` inside hot kernels alongside `Polyester.@batch` (`@_cpu_batch`), and on WSL/workstation hosts run one heavy Julia process at a time with `JULIA_NUM_PRECOMPILE_TASKS=2 --heap-size-hint=4G`.
