# Spatial AMR (`AmrCore`, Mortars, Refluxing & Subcycling)

A defining capability of `LingXiaoBoltzX.jl` over pure-Julia `LingXiaoBoltz.jl` is **MPI-parallel, block-structured 2:1 spatial Adaptive Mesh Refinement (AMR)** in **1D3V, 2D3V, and 3D3V** powered by `AMReX.AmrCore`, paired with:

- Exact high-order GLL prolongation and conservative $L^2$ restriction (1D/2D/3D)
- MPI-safe coarse–fine mortar coupling (`AMReX.coarsened_multifab` + `AMReX.parallel_copy!` for fields; non-blocking MPI face transfers for Vlasov)
- Conservative SBP-SAT DG mortar refluxing (`reflux_coarse_fine_vlasov!`) with machine-precision composite mass conservation ($< 10^{-12}$)
- Recursive Berger–Colella temporal subcycling (`amr_subcycle = true`) with linear time interpolation of coarse–fine mortars
- Fine-preserving dynamic regridding (`regrid_simulation!`), physics-driven refinement taggers, and `RegridCallback`

---

## 1. Enabling Multi-Level Spatial AMR

Pass `max_level >= 1` and optional initial physical refinement regions via `refine_boxes = [(xlo, ylo, zlo, xhi, yhi, zhi), ...]` to `Simulation`:

```julia
sim = Simulation(;
    dim = 2,
    N_cells = (16, 8),
    x_bounds = ((0.0, 10.0), (0.0, 5.0)),
    Nv = (4, 4, 4),
    v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
    P = 3, Pv = 3,
    max_level = 1,
    amr_subcycle = true, # optional Berger–Colella temporal subcycling
    refine_boxes = [(2.5, 0.0, 0.0, 7.5, 2.5, 1.0)],
)
n_levels(sim.grid)   # => 2 (Level 0 coarse + Level 1 fine)
```

Each AMR level owns:
- Its own `AMReX.Geometry`, `BoxArray`, and `DistributionMapping` inside `DGGrid`.
- Its own set of `MultiFab`s inside `DGHybridFields` (`sim.fields.Bx[lev + 1]`, etc.).
- Its own `PhaseSpaceLevel` (`sim.phase[lev + 1]`) containing per-patch `PhasePatch` buffers for all local FABs on that level.

---

## 2. Exact High-Order GLL Prolongation & $L^2$ Restriction (1D/2D/3D)

On a 2:1 refined element hierarchy, `GLLBasis{P, FT}` precomputes exact polynomial transfer operators:

- **Prolongation (`prolongate_dg_1d!`, `prolongate_dg_2d!`, `prolongate_dg_3d!`, `prolongate_dg_child!`)**: Evaluates the coarse degree-$(P-1)$ Lagrange polynomial at the GLL nodes of each child element (`[-1, 0]` and `[0, 1]` in 1D; 4 children in 2D; 8 tensor-product children in 3D).
- **Conservative $L^2$ Restriction (`restrict_dg_1d!`, `restrict_dg_2d!`, `restrict_dg_3d!`)**: Projects child polynomials back onto the parent coarse element via the $L^2$-orthogonal matrices $R_L, R_R$:

$$R_L P_L + R_R P_R = I$$

This guarantees both **exact polynomial reproduction** up to degree $P-1$ and **machine-precision integral conservation** across levels. All field transfers (`average_down_dg_fields!`, `prolongate_dg_fields!`, `fill_coarse_fine_mortar_fields!`) use `AMReX.coarsened_multifab`, `AMReX.parallel_copy!`, and `AMReX.contains_cell` for zero-`Dict`, fully MPI-safe execution.

---

## 3. Coarse–Fine Synchronization & Conservative DG Mortar Refluxing

During each RK stage, `LingXiaoBoltzX.jl` couples levels via:

1. **`fill_coarse_fine_mortar_fields!`**: Prolongates coarse-level field traces into fine-level guard cells adjacent to the coarse–fine boundary (refreshed between Faraday substeps as well).
2. **`fill_coarse_fine_mortar_vlasov!`**: Prolongates coarse-level phase-space face traces (point trace in 1D, 1D Lagrange in 2D, 2D tensor-product Lagrange in 3D) into fine-level `patch.f_bc` buffers across arbitrary MPI decompositions.
3. **`reflux_coarse_fine_vlasov!`**: Projects fine-side upwind numerical face fluxes back onto adjacent uncovered coarse faces via exact $L^2$ restriction ($R_L, R_R$) and corrects the coarse face SAT nodes in-place before swapping RK stages—achieving **machine-precision ($< 10^{-12}$) composite mass conservation**.
4. **`average_down_dg_fields!` & `average_down_dg_vlasov!`**: Conservatively restricts fine-level fields and Vlasov distributions back onto covered coarse-level elements.

---

## 4. Berger–Colella Recursive Temporal Subcycling

Set `amr_subcycle = true` in `Simulation` (or call `subcycle_amr_step!(sim, dt_coarse)` with `compute_subcycle_dt(sim)`) to advance each level at its own CFL time step ($\Delta t_{\ell} = \Delta t_0 / r^\ell$):

- Coarse states are snapshotted before advancing level $\ell$, and fine substeps linearly interpolate coarse–fine field and Vlasov mortar traces to each RK stage time ($\theta = (t_{\text{stage}} - t_c) / \Delta t_c$).
- Exact Shu–Osher stage-weighted fluxes (`(1/6, 1/6, 2/3) * dt`) are accumulated across coarse and fine substeps in `SubcycleVlasovFluxReg` and refluxed at synchronization, preserving machine-precision composite mass conservation under subcycling in both single-rank and MPI runs.

---

## 5. Fine-Preserving Dynamic Regridding & Physics-Driven Taggers

`regrid_simulation!(sim, tag_callback)` hooks into `AMReX.on_error_est!`, rebuilds fine levels, prolongates newly refined regions from coarse, and **preserves existing fine-scale fields and Vlasov distribution $f$ on overlapping regions** via `AMReX.parallel_copy!` and `copy_vlasov_overlap!` (also updating multi-species phases, `Phi`, CGL pressures, `B0`, and `obstacle_masks`).

Built-in MPI-safe physics taggers and scheduled regridding via `RegridCallback`:

- **`tag_by_current!(sim, lev, tags; threshold, relative=false)`**: Tags cells where max nodal $|\mathbf{J}| = |\nabla \times \mathbf{B}|$ exceeds `threshold`.
- **`tag_by_density_gradient!(sim, lev, tags; threshold, relative=false)`**: Tags cells where $|\nabla n| / \max(n, n_{\text{floor}})$ exceeds `threshold`.
- **`tag_by_modal_sensor!(sim, lev, tags; field=:n, threshold=1e-2)`**: Persson–Peraire DG spectral modal-decay sensor measuring the highest-mode $L^2$ energy fraction.
- **`RegridCallback(tag_fn; interval=10)`**: Triggers `regrid_simulation!` automatically every `interval` steps inside `run_simulation!`.

```julia
cb = RegridCallback(
    (s, lev, tags, t) -> begin
        tag_by_current!(s, lev, tags; threshold = 0.5, relative = true)
        tag_by_modal_sensor!(s, lev, tags; field = :n, threshold = 1.0e-3)
    end;
    interval = 10,
)
run_simulation!(sim; t_end = 1.0, callbacks = [cb])
```

See the [2-Level Spatial AMR & Dynamic Regrid Demo](demos/amr_regrid.md) for a complete worked example with mass-conservation diagnostics.
