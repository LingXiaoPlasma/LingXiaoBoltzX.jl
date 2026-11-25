# Demo: Proton Cyclotron Anisotropy Instability (PCAI)

This benchmark reproduces the FLEKS `tests/pcai` electromagnetic kinetic instability deck: a Bi-Maxwellian proton plasma with $\beta_\parallel = 1$, $T_\perp / T_\parallel = 3$, and $k d_i = 2\pi / 10.5$ in a guide field $\mathbf{B}_0 = B_0 \hat{\mathbf{x}}$. Counter-propagating ($\pm k$) left-hand ion-cyclotron eigenmodes are seeded at $|\delta B_\perp|/B_0 = 10^{-4}$ and grow exponentially at $\gamma / \Omega_{ci} = 0.1621$, scattering resonant ions and relaxing $T_\perp / T_\parallel$ down toward the marginal stability threshold $\sim 1.80$.

---

## 1. Running the Demo

The full runnable script is located at `examples/demo_pcai.jl`:

```bash
julia --threads=auto --project=LingXiaoBoltzX.jl examples/demo_pcai.jl
```

```julia
include("examples/demo_pcai.jl")
res = run_demo_pcai()
```

---

## 2. Verification Output

![Proton Cyclotron Anisotropy Instability 4-Panel Diagnostics](../assets/figures/fig_demo_pcai.png)

- **(a)** Space-time evolution of transverse ion bulk velocity $u_y(x, t)$.
- **(b) & (d)** Exponential growth of $|\delta U_i|$ and $|\delta B_\perp|$ over more than 3 orders of magnitude matching the linear kinetic dispersion rate $\gamma = 0.1621$, followed by nonlinear saturation around $t \approx 52\,\Omega_{ci}^{-1}$.
- **(c)** Pitch-angle scattering relaxes the global temperature anisotropy $P_\perp / P_\parallel$ from $3.0$ down to the marginal-stability threshold $\approx 1.80$ (PlasmaBO reference).
