# Demo: Counter-Streaming Beam (Two-Stream) Instability

Two symmetric counter-streaming beams ($v_0 = \pm 1.3$, $v_{\text{th}} = 0.35$, $k = 0.5$) in the 1D1V/1D3V electrostatic Vlasov–Poisson system (`stepper = :poisson_rk2`) drive an exponential electrostatic instability that saturates nonlinearly via particle trapping, rolling up into an iconic phase-space BGK vortex hole.

---

## 1. Running the Demo

The full runnable script is located at `examples/demo_two_stream.jl`:

```bash
julia --threads=auto --project=LingXiaoBoltzX.jl examples/demo_two_stream.jl
```

```julia
include("examples/demo_two_stream.jl")
res = run_demo_two_stream(; t_end = 13.8)
```

---

## 2. Verification Output

![Two-Stream Instability Phase-Space Vortex and Field Energy](../assets/figures/fig_demo_two_stream.png)

- **(a)** Sharp, noise-free phase-space vortex (BGK hole) in $f(x, v_x)$ at $t = 13.8$.
- **(b)** Exponential growth and nonlinear saturation of electrostatic field energy $W_E(t) = \frac{1}{2}\int E_x^2\, dx$.
- **(c)** Strong nonlinear density bunching $n(x)$ at saturation.
