# Visualization, Checkpoints & I/O

`LingXiaoBoltzX.jl` leverages AMReX's native I/O ecosystem alongside `JLD2.jl` and `WriteVTK.jl` for visualization, diagnostics, and bit-exact restart checkpoints.

---

## 1. Global Diagnostics (`SimulationDiagnostics`)

`compute_diagnostics(sim; lev = 0)` returns a `SimulationDiagnostics` struct containing domain-integrated (MPI-reduced) quantities:
- `t`, `step`, `dt`
- `mass`: total ion mass $\int n\, dV$
- `kinetic_energy`: $\frac{1}{2} \int v^2 f\, d^3v\, dV$
- `magnetic_energy`: $\frac{1}{2} \int |\mathbf{B}|^2\, dV$
- `electric_energy`: $\frac{1}{2} \int |\mathbf{E}|^2\, dV$
- `max_div_B`: $\max |\nabla \cdot \mathbf{B}|$
- `f_min`: global minimum of $f$
- `active_ratio`: fraction of active phase-space blocks (for `sparse = true`)

---

## 2. Native AMReX Plotfiles (`write_dg_plotfile`)

Export element-averaged macroscopic fields and moments (`Bx, By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, psi`) across all AMR levels as a native AMReX plotfile readable directly by **ParaView**, **VisIt**, and **yt**:

```julia
write_dg_plotfile("plt_00050", sim)
write_dg_plotfile("plt_00050.h5", sim; hdf5 = true)  # Optional HDF5 format
```

---

## 3. Exact Restart Checkpoints (`save_checkpoint`, `load_checkpoint!`)

`save_checkpoint(dir, sim)` writes:
- All AMReX field `MultiFab`s per level via native AMReX `VisMF`.
- Per-patch phase-space arrays (`f`, `block_coords`, `n_active`) and simulation metadata (`t`, `step`, `dt`) via `JLD2.jl`.

Restore into a matching `Simulation` instance with:

```julia
save_checkpoint("chk_00050", sim)
# ... later ...
load_checkpoint!("chk_00050", sim2)
```

---

## 4. 3D Velocity Distribution Function Export (`write_vtk_vdf`)

Extract the full 3D velocity distribution $f(v_x, v_y, v_z)$ at any 0-based AMReX spatial cell and GLL node to a rectilinear VTK `.vtr` file for 3D isosurface / slice inspection in ParaView:

```julia
write_vtk_vdf("vdf_origin", sim; cell = (0, 0, 0), sp_node = 1, lev = 0)
```

---

## 5. Callbacks in `run_simulation!`

Pass any combination of `AbstractCallback`s to `run_simulation!`:

```julia
cbs = [
    SummaryCallback(10),
    PlotfileCallback("output/plt", 50),
    CheckpointCallback("output/chk", 100),
]
run_simulation!(sim; t_end = 5.0, callbacks = cbs)
```
