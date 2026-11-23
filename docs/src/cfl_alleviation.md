# CFL Alleviation & Time Steppers

High-order hybrid Vlasov simulations face three distinct stiffness constraints:
1. **Hall-Whistler dispersion** ($\Delta t \propto \Delta x^2$): handled via magnetic subcycling (`solve_fields_subcycled!`, `compute_faraday_nsub`) or matrix-free implicit midpoint (`field_solver = :implicit_midpoint`).
2. **Ion gyro-motion** ($\Omega_{ci} \Delta t \lesssim \text{CFL}$): alleviated via `:boris_strang` or `:imex_ark2`.
3. **High-velocity tail advection** ($v_{\max} \Delta t / \Delta x$): alleviated via velocity-shell Local Time Stepping (`:lts`).

---

## 1. Available Time Steppers (`stepper`)

| Stepper | Function | Use Case |
| :--- | :--- | :--- |
| `:ssprk3` | `ssp_rk3_hybrid_step!` | Default 3-stage SSP-RK3 hybrid solver; highest temporal accuracy. |
| `:lowstorage_rk2` | `ssp_rk2_lowstorage_hybrid_step!` | 2-register SSP-RK2; omits the `rhs` array to reduce 6D memory usage by ~33%. |
| `:poisson_rk2` | `electrostatic_rk2_step!(...; mode=:poisson)` | Electrostatic Vlasov–Poisson solver (exact 1D DG integral or AMReX `MLPoisson`). |
| `:quasineutral` | `electrostatic_rk2_step!(...; mode=:quasineutral)` | Collisional magnetized quasineutral solver (E-region / ionospheric instabilities). |
| `:boris_strang` | `boris_strang_hybrid_step!` | Strang-split semi-Lagrangian exact Rodrigues/Boris velocity rotation (`boris_rotation_step!`) eliminating the $\Omega_{ci} \Delta t$ velocity CFL. |
| `:lts` | `lts_hybrid_step!` | Velocity-shell Local Time Stepping partitioning active blocks into core ($|\mathbf{v}| \le r_{\text{core}}$) and subcycled tail ($|\mathbf{v}| > r_{\text{core}}$) shells (`VelocityShells`, `classify_velocity_shells`). |
| `:imex_ark2` | `imex_ark2_hybrid_step!` | Implicit–Explicit ARK2 treating stiff velocity-space $\mathbf{v}\times\mathbf{B}$ gyro-rotation implicitly while advancing spatial advection explicitly. |

---

## 2. Magnetic Field Solvers (`field_solver`)

- **`:explicit_rk3` (default)**: Subcycles the Faraday–GLM equations `n_subcycles` times per Vlasov stage using `solve_fields_subcycled!`. Pass `n_subcycles = 0` to compute the required subcycle count automatically via `compute_faraday_nsub`.
- **`:implicit_midpoint`**: Advances the Hall–Faraday–GLM system unconditionally stably with a matrix-free `Krylov.gmres` implicit midpoint step (`solve_fields_implicit_midpoint!`), ideal for strong-Hall or finely refined AMR runs.

```julia
sim = Simulation(;
    dim = 1, N_cells = (16,), Nv = (6, 6, 6), P = 4,
    stepper = :boris_strang,
    field_solver = :implicit_midpoint,
    upwind_fields = true,
)
```
