# Demo: Velocity Space Gyration

This demonstration verifies the velocity-space Lorentz operator $(\mathbf{v} \times \mathbf{B}) \cdot \nabla_{\mathbf{v}} f$ on a high-order nodal GLL grid. An off-center Maxwellian ion beam centered at $(v_x, v_y, v_z) = (u_0, 0, 0)$ gyrates rigidly in a uniform perpendicular magnetic field $\mathbf{B} = (0, 0, B_0)$ at the ion cyclotron frequency $\Omega_{ci} = (q/m) B_0$ with period $\tau_{ci} = 2\pi / \Omega_{ci}$.

---

## 1. Running the Demo

The full runnable script is located at `examples/demo_velocity_rotation.jl`:

```bash
julia --threads=auto --project=LingXiaoBoltzX.jl examples/demo_velocity_rotation.jl
```

```julia
include("examples/demo_velocity_rotation.jl")
res = run_demo_velocity_rotation(; t_end = 2π, u0 = 1.5, vth = 0.6, B0 = 1.0)
```

---

## 2. Verification Output

![Velocity Space Gyration Over One Full Gyroperiod](../assets/figures/fig_demo_velocity_rotation.png)

Over one complete gyroperiod ($t = 0, 0.25, 0.50, 1.00\,\tau_{ci}$), the off-center Maxwellian distribution rotates rigidly along the analytical circular orbit $v_x^2 + v_y^2 = u_0^2$ (white dashed circle) and returns cleanly to its initial phase-space location.
