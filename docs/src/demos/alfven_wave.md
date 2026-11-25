# Demo: Circularly Polarized Alfvén Wave

Circularly polarized shear Alfvén waves are exact non-linear solutions of ideal and Hall MHD with spatially uniform magnetic pressure $|\mathbf{B}|^2 = B_0^2 + \delta B^2$. This demo runs a 1D3V finite-amplitude Alfvén wave ($\delta B / B_0 = 0.2$) across a multi-patch AMReX grid (`max_grid_size = 8`).

---

## 1. Running the Demo

The full runnable script is located at `examples/demo_alfven_wave.jl`:

```bash
julia --threads=auto --project=LingXiaoBoltzX.jl examples/demo_alfven_wave.jl
```

```julia
include("examples/demo_alfven_wave.jl")
res = run_demo_alfven_wave(; t_end = 0.2, dt = 0.0035)
```

---

## 2. Verification Output

![1D3V Circularly Polarized Alfvén Wave and Hodogram](../assets/figures/fig_demo_alfven_wave.png)

The transverse magnetic fields $B_y(x)$ and $B_z(x)$ propagate smoothly across the AMReX patch boundary at $x = \pi$, and the transverse hodogram $(B_y, B_z)$ preserves circular polarization.
