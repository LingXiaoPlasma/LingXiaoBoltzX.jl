# Demo: Electrostatic Landau Damping

Linear Landau damping in the 1D1V/1D3V electrostatic Vlasov–Poisson system (`stepper = :poisson_rk2`, `k = 0.5`, `vth = 1.0`, `alpha = 0.05`) is a classic benchmark for collisionless wave–particle resonant damping. Linear kinetic theory predicts $\omega_r \approx 1.4156$ and $\gamma_L \approx -0.1533$.

---

## 1. Running the Demo

The full runnable script is located at `examples/demo_landau_damping.jl`:

```bash
julia --threads=auto --project=LingXiaoBoltzX.jl examples/demo_landau_damping.jl
```

```julia
include("examples/demo_landau_damping.jl")
res = run_demo_landau_damping(; t_end = 10.0)
```

---

## 2. Verification Output

![1D3V Electrostatic Landau Damping](../assets/figures/fig_demo_landau_damping.png)

- **(a)** The oscillating peak electric field $|E_x(t)|$ matches the analytical linear Landau damping envelope $\exp(-\gamma_L t)$ with $\gamma_L = 0.1533$ over multiple Langmuir periods.
- **(b)** Smooth, noise-free phase-space distribution $f(x, v_x)$ on the nodal GLL grid.
- **(c)** Spatial electric field profiles $E_x(x)$ at $t = 0$, $t = 5.0$, and $t = 10.0$.
