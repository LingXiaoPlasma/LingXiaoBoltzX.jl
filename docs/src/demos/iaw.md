# Demo: Ion Acoustic Wave (Unmagnetized Hybrid)

This benchmark reproduces the FLEKS / Hybrid-VPIC unmagnetized ($B = 0$) standing ion acoustic wave deck (`Te = 1.0`, `Ti = 1/3`, $c_s / v_{\text{thi}} = \sqrt{3} \approx 1.732$, $k d_i = 2\pi / 16$, $\delta n / n_0 = 0.02$). With $B = 0$, the only restoring force in Generalized Ohm's Law is the electron pressure gradient $\mathbf{E} = -(T_e / n)\nabla n$, while kinetic ions provide collisionless ion Landau damping.

---

## 1. Running the Demo

The full runnable script is located at `examples/demo_iaw.jl`:

```bash
julia --threads=auto --project=LingXiaoBoltzX.jl examples/demo_iaw.jl
```

```julia
include("examples/demo_iaw.jl")
res = run_demo_iaw()
```

---

## 2. Verification Output

![Ion Acoustic Wave Space-Time Evolution and Landau Damping Rate](../assets/figures/fig_demo_iaw.png)

- **(a)** Space-time evolution of the standing density perturbation $\delta n / n_0(x, t)$.
- **(b)** Relative density $L^2$ norm $\|\delta n / n_0\|_2$: the fitted frequency $\omega_r = 0.594$ and damping rate $\gamma = -0.0938$ agree to within $< 0.7\%$ of the analytical / FLEKS / Hybrid-VPIC reference ($\omega_r = 0.5968$, $\gamma = -0.0932$).
