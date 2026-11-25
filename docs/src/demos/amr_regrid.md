# Demo: 2-Level Spatial AMR & Dynamic Regrid

This demonstration highlights `LingXiaoBoltzX.jl`'s multi-level 2:1 spatial Adaptive Mesh Refinement (AMR) built on `AMReX.AmrCore`:
1. Initializing a 2-level hierarchy (`max_level = 1`) with exact GLL prolongation and conservative $L^2$ restriction.
2. Advancing a 1D3V hybrid Alfvén wave with automatic coarse–fine mortar coupling and averaging-down.
3. Dynamically regridding mid-run via `regrid_simulation!` with zero mass jump across the regrid event.

---

## 1. Running the Demo

The full runnable script is located at `examples/demo_amr_regrid.jl`:

```bash
julia --threads=auto --project=LingXiaoBoltzX.jl examples/demo_amr_regrid.jl
```

```julia
include("examples/demo_amr_regrid.jl")
res = run_demo_amr_regrid()
```

---

## 2. Verification Output

![2-Level AmrCore Solution and Mass Conservation Across Regrid](../assets/figures/fig_demo_amr_regrid.png)

- **(a)** Level 0 (coarse) and Level 1 (refined) $B_y$ profiles agree seamlessly after `regrid_simulation!`.
- **(b)** Relative mass error stays below $2 \times 10^{-4}$ with no discontinuity at the dynamic regrid step ($t = 0.1\,\Omega_{ci}^{-1}$).
