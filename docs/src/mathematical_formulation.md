# Mathematical Formulation & AMReX Architecture

`LingXiaoBoltzX.jl` solves the coupled hybrid kinetic-ion / fluid-electron Vlasov–Maxwell system (as well as electrostatic Vlasov–Poisson and collisional quasineutral regimes) using high-order nodal Gauss–Lobatto–Legendre (GLL) Discontinuous Galerkin (DG) elements built on `AMReX.jl`.

---

## 1. Governing Equations (Alfvénic Normalization)

In dimensionless ion-scale units ($d_i = 1$, $\Omega_{ci}^{-1} = 1$, $v_A = 1$, $q_i/m_i = 1$):

### Kinetic Ion Vlasov Equation

Each ion species $s$ with charge-to-mass ratio $(q/m)_s$ obeys the 3D3V Vlasov equation in phase space $(\mathbf{x}, \mathbf{v})$:

$$\frac{\partial f_s}{\partial t} + \mathbf{v} \cdot \nabla_{\mathbf{x}} f_s + \left(\frac{q}{m}\right)_s (\mathbf{E} + \mathbf{v} \times \mathbf{B}_{\text{tot}}) \cdot \nabla_{\mathbf{v}} f_s = \mathcal{C}(f_s) + \mathcal{S}_s$$

where $\mathbf{B}_{\text{tot}} = \mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)$ allows static curl-free background field splitting, $\mathcal{C}(f_s)$ is an optional collision operator (BGK, Dougherty, or Coulomb), and $\mathcal{S}_s$ represents photoionization / charge-exchange sources.

Macroscopic ion charge density and charge-weighted bulk velocity are obtained by exact GLL velocity quadrature:

$$n(\mathbf{x}, t) = \sum_s Z_s \int f_s(\mathbf{x}, \mathbf{v}, t)\, d^3v, \qquad n\mathbf{u}(\mathbf{x}, t) = \sum_s Z_s \int \mathbf{v}\, f_s(\mathbf{x}, \mathbf{v}, t)\, d^3v$$

### Generalized Ohm's Law

The electric field is determined algebraically from the inertialess (or finite-$m_e$ screened) electron momentum equation:

$$\mathbf{E} = -\mathbf{u} \times \mathbf{B}_{\text{tot}} + \frac{\mathbf{J} \times \mathbf{B}_{\text{tot}} - \nabla P_e}{n} + \eta \mathbf{J} - \eta_h \nabla^2 \mathbf{J} - \alpha_e (\mathbf{u}_e - \mathbf{u}_n)$$

with Darwin current density $\mathbf{J} = \nabla \times \mathbf{B}_1$, electron bulk velocity $\mathbf{u}_e = \mathbf{u} - \mathbf{J}/n$, and optional electron-neutral drag $\alpha_e = (m_e/m_i)\nu_{en}$. When `electron_model = :inertial`, finite electron inertia applies the Helmholtz screening operator $(1 - m_e \nabla \cdot (n^{-1}\nabla)) \mathbf{E}_{\text{scr}} = \mathbf{E}$.

### Faraday's Law with Dedner Hyperbolic GLM Cleaning

In 2D3V and 3D3V, magnetic induction is coupled to a scalar divergence-cleaning field $\psi$:

$$\frac{\partial \mathbf{B}_1}{\partial t} + \nabla \times \mathbf{E} + \nabla \psi = 0, \qquad \frac{\partial \psi}{\partial t} + c_h^2 \nabla \cdot \mathbf{B}_1 = -\frac{c_h^2}{c_p^2} \psi$$

---

## 2. Nodal GLL SBP-SAT Discretization

Every AMReX spatial cell $(i, j, k)$ represents **one DG spectral element** containing $P^{N_D}$ spatial GLL nodes, and every velocity element $(i_{v_x}, i_{v_y}, i_{v_z})$ contains $P_v^3$ velocity GLL nodes.

- **Fields (`field_solver.jl`)**: Spatial derivatives $\partial U / \partial x_d$ use the strong-form Summation-By-Parts (SBP) differentiation matrix $D$ with Simultaneous Approximation Term (SAT) central (or Lax–Friedrichs upwind) interface penalties, reading adjacent element traces directly from the `nghost = 1` AMReX `MultiFab` guard layer.
- **Vlasov (`vlasov_kernels.jl`)**: Weak-form DG volume integrals (`D_weak`) with exact characteristic upwind numerical fluxes at every spatial and velocity element face.

---

## 3. Hybrid AMReX + Julia Data Layout

`LingXiaoBoltzX.jl` combines AMReX's C++ block-structured mesh engine with Julia's zero-overhead multidimensional arrays:

```
DGGrid{ND} (wraps AMReX.AmrCore, SPACEDIM = 3)
 ├── DGHybridFields{ND}
 │    └── AMReX MultiFab per field per AMR level
 │        • ncomp  = P^ND  (all GLL nodes of an element packed as components)
 │        • nghost = 1     (1 guard element for SBP-SAT interface traces)
 │        • Accessed via zero-copy OffsetArray views (`AMReX.array4`)
 │
 └── PhaseSpaceLevel{ND, FT} (one per AMR level)
      ├── patches::Dict{Int, PhasePatch{ND, FT}}  (one per local AMReX FAB)
      │    • f, f0, rhs :: Array{FT, 5} of shape (Pv, Pv, Pv, P^ND, max_blocks)
      │    • β (vx) is stride-1 for SIMD vectorization
      │    • f_bc :: Vector{Array{FT, 6}} exterior face traces on patch boundaries
      │
      └── trace_mf :: AMReX.MultiFab (velocity-chunked inter-patch/MPI face exchange)
```

### Fast Halo Exchange

- **Fields**: `fill_field_ghosts!` calls `AMReX.fill_boundary!(mf, geom)` (handling intra-rank multi-patch, periodic, and MPI halo exchange in one call), followed by physical domain BC filling for non-periodic faces.
- **Vlasov Face Traces**: `exchange_vlasov_ghosts!` uses **direct intra-rank memory copy** between co-located patches on the same MPI rank and falls back to the velocity-chunked AMReX `trace_mf` + `AMReX.fill_boundary!` for cross-rank MPI faces.
