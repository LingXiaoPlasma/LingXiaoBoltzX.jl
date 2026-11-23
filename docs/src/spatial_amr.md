# Spatial AMR (`AmrCore` & High-Order Mortars)

A defining capability of `LingXiaoXDG.jl` over pure-Julia `LingXiaoDG.jl` is **block-structured 2:1 spatial Adaptive Mesh Refinement (AMR)** powered by `AMReX.AmrCore`, paired with exact high-order GLL prolongation, conservative $L^2$ restriction, and coarse–fine mortar coupling.

---

## 1. Enabling Multi-Level Spatial AMR

Pass `max_level >= 1` and physical refinement regions via `refine_boxes = [(xlo, ylo, zlo, xhi, yhi, zhi), ...]` to `Simulation`:

```julia
sim = Simulation(;
    dim = 1,
    N_cells = (8,),
    x_bounds = ((0.0, 10.0),),
    Nv = (4, 4, 4),
    v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
    P = 3, Pv = 3,
    max_level = 1,
    refine_boxes = [(2.5, 0.0, 0.0, 7.5, 1.0, 1.0)],
)
n_levels(sim.grid)   # => 2 (Level 0 coarse + Level 1 fine)
```

Each AMR level owns:
- Its own `AMReX.Geometry`, `BoxArray`, and `DistributionMapping` inside `DGGrid`.
- Its own set of `MultiFab`s inside `DGHybridFields` (`sim.fields.Bx[lev + 1]`, etc.).
- Its own `PhaseSpaceLevel` (`sim.phase[lev + 1]`) containing per-patch `PhasePatch` buffers for all local FABs on that level.

---

## 2. Exact High-Order GLL Prolongation & $L^2$ Restriction

On a 2:1 refined element hierarchy, `GLLBasis{P, FT}` precomputes exact polynomial transfer operators:

- **Prolongation (`prolongate_dg_1d!`, `prolongate_dg_2d!`)**: Evaluates the coarse degree-$(P-1)$ Lagrange polynomial at the GLL nodes of each child element (`[-1, 0]` and `[0, 1]` in 1D; 4 tensor-product children in 2D).
- **Conservative $L^2$ Restriction (`restrict_dg_1d!`, `restrict_dg_2d!`)**: Projects child polynomials back onto the parent coarse element via the $L^2$-orthogonal matrices $R_L, R_R$:

$$R_L P_L + R_R P_R = I$$

This guarantees both **exact polynomial reproduction** up to degree $P-1$ and **machine-precision integral conservation** of mass and field fluxes across levels.

---

## 3. Coarse–Fine Synchronization During Time Stepping

During each RK step, `LingXiaoXDG.jl` automatically synchronizes levels via:

1. **`fill_coarse_fine_mortar_fields!`**: Prolongates coarse-level field traces into fine-level guard cells adjacent to the coarse–fine boundary.
2. **`fill_coarse_fine_mortar_vlasov!`**: Prolongates coarse-level phase-space face traces into fine-level `patch.f_bc` buffers at coarse–fine interfaces.
3. **`average_down_dg_fields!` & `average_down_dg_vlasov!`**: Conservatively restricts fine-level fields and phase-space distributions back onto covered coarse-level elements after each step.

---

## 4. Dynamic Regridding (`regrid_simulation!`)

You can dynamically move or reshape refined regions at runtime using `regrid_simulation!(sim, tag_callback)`, which hooks into `AMReX.on_error_est!`, rebuilds the fine-level `BoxArray` and `PhaseSpaceLevel`, and transfers fields and $f$ conservatively via exact GLL prolongation and restriction:

```julia
regrid_simulation!(sim, (lev, tags, time) -> begin
    AMReX.each_fab(tags) do _, vbx, tarr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            tarr[i, j, k, 1] = (i <= 3) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
        end
    end
end)
```

See the [2-Level Spatial AMR & Dynamic Regrid Demo](demos/amr_regrid.md) for a complete worked example with mass-conservation diagnostics.
