# Degree, Basis & Positivity Limiters

`LingXiaoBoltzX.jl` is parameterized at compile time by the spatial GLL node count `P` and velocity GLL node count `Pv`, allowing arbitrary trade-offs between spectral accuracy and memory footprint.

---

## 1. Nodal GLL Basis (`GLLBasis{P, FT}`)

`gll_basis(Val(P), FT)` returns a precomputed, statically sized `GLLBasis{P, FT}` (cached for `P ∈ {2, 3, 4, 5}` in both `Float64` and `Float32`) containing:

- `ξ`, `w`, `w_inv`: GLL nodes on `[-1, 1]`, quadrature weights, and reciprocals.
- `D`, `D_weak`: strong-form and weak-form ($-M^{-1} D^T M$) differentiation matrices.
- `M_int`: exact nodal antiderivative matrix used in 1D DG Poisson solves.
- `modal_hi`: normalized highest-degree Legendre mode $L_{P-1}(\xi)$ for modal subcell filtering.

2:1 AMR mortar prolongation and restriction matrices live in the companion `GLLMortar{P, FT}` struct returned by `gll_mortar(b)` (or `gll_mortar(Val(P), FT)`):

- `P_left`, `P_right`: exact $P \times P$ Lagrange prolongation matrices onto 2:1 AMR child elements `[-1, 0]` and `[0, 1]`.
- `R_left`, `R_right`: exact conservative $L^2$ restriction matrices satisfying $R_L P_L + R_R P_R = I$.

```julia
b = gll_basis(4, Float64)
m = gll_mortar(b)
b.ξ         # 4 GLL nodes in [-1, 1]
m.P_left    # 4×4 exact AMR prolongation to left child
m.R_left    # 4×4 exact conservative L² restriction from left child
```

---

## 2. Decoupled Velocity Degree & Mixed Precision

Because 6D phase-space memory scales as $N_x N_y N_z P^{N_D} N_{v_x} N_{v_y} N_{v_z} P_v^3$, `Simulation` supports:

- **Decoupled `(P, Pv)`**: e.g., `P = 4, Pv = 2` keeps 4th-order spatial accuracy while reducing velocity storage by $8\times$.
- **Mixed Precision (`FT = Float32`)**: stores `PhasePatch` arrays (`f, f0, rhs, f_bc`) in `Float32` while keeping macroscopic AMReX `MultiFab` fields in `Float64` (`basis_f64`) for clean divergence and Ohm's law accuracy.
- **Block-Sparse Velocity Space (`sparse = true`)**: activates only velocity blocks with $f \ge f_{\text{thresh}}$ plus a 1-block velocity halo, with optional dynamic adaptation (`adapt_sparse = true`, `activate_halo_blocks!`, `prune_empty_blocks!`).

---

## 3. Positivity-Preserving Limiters

High-order DG advection can produce small negative undershoots in $f$ near sharp gradients or vacuum tails. Enable limiting with `use_limiter = true` and select one of three modes via `limiter_mode`:

| Mode | Function | Description |
| :--- | :--- | :--- |
| `:zhang_shu` (default) | `zhang_shu_limiter!` | Conservative linear scaling toward the element mean $\bar{f}$ whenever $\min f < 0$; preserves element mass and high-order accuracy in smooth regions. |
| `:subcell` | `subcell_limiter!` | Projects out 50% of the highest Legendre mode along $v_x$ on elements with negative undershoots (conserving cell mean), followed by Zhang–Shu scaling. |
| `:moment_preserving` | `moment_preserving_limiter!` | Clamps negative nodes and applies a $5 \times 5$ Lagrange-multiplier correction on positive nodes to preserve exact discrete mass, momentum, and kinetic energy $(n, n\mathbf{u}, E_{\text{kin}})$ at every spatial node. |

```julia
sim = Simulation(;
    dim = 1, N_cells = (16,), Nv = (8, 8, 8), P = 4, Pv = 4,
    use_limiter = true,
    limiter_mode = :moment_preserving,
)
```
