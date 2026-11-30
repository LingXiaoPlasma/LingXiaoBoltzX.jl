# Electron Closures, Collisions & Ion-Neutral Sources

`LingXiaoBoltzX.jl` provides five fluid-electron pressure/inertia closures, collisional electron-neutral drag, three kinetic ion collision operators, and radial neutral exosphere / photoionization / charge-exchange sources.

---

## 1. Electron Closures (`electron_model`)

Select the electron closure via `electron_model` in `Simulation`:

| Model | Keyword | Governing Equation / Behavior |
| :--- | :--- | :--- |
| Isothermal | `:isothermal` | $P_e = n T_e$ (constant $T_e$, $\gamma_e = 1$) |
| Adiabatic (Polytropic) | `:adiabatic` | $P_e = T_e n^{\gamma_e}$ (default $\gamma_e = 5/3$) |
| Dynamic Scalar Pressure | `:pe` | Evolves $\partial_t P_e + \mathbf{u}_e \cdot \nabla P_e + \gamma_e P_e \nabla \cdot \mathbf{u}_e = 0$ via `advance_electron_pressure_pe!` |
| Double-Adiabatic CGL | `:cgl` | Evolves parallel/perpendicular pressures $(P_{e,\parallel}, P_{e,\perp})$ via `advance_electron_pressure_cgl!` with optional firehose/mirror isotropization (`cgl_isotropization_rate`) and anisotropic divergence `cgl_pressure_divergence!` |
| Finite Electron Inertia | `:inertial` | Applies Helmholtz screening $(1 - m_e \nabla \cdot (n^{-1} \nabla)) \mathbf{E}_{\text{scr}} = \mathbf{E}$ via `apply_inertial_screening!` (`electron_mass > 0`), downshifting short-wavelength Hall-Whistler modes to $\omega = k^2 / (1 + m_e k^2)$ |

Additional resistive & collisional terms in Generalized Ohm's Law:
- `eta`: Ohmic resistivity ($\eta \mathbf{J}$).
- `eta_h`: Hyper-resistivity ($-\eta_h \nabla^2 \mathbf{J}$) for sub-grid whistler damping.
- `nu_en`, `un`, `electron_mass`: Electron-neutral drag $-\alpha_e (\mathbf{u}_e - \mathbf{u}_n)$ with $\alpha_e = (m_e/m_i)\nu_{en}$ and analytic 3D mobility tensor `electron_mobility_tensor(Bx, By, Bz, alpha_e)`.

---

## 2. Kinetic Ion Collision Operators

Attach any `AbstractCollisionOperator` to `Simulation(; collisions = op)`:

### Fixed-Neutral BGK (`BGKCollisionOperator`)
Exact stiff-safe exponential relaxation toward a fixed neutral Maxwellian $M_n(\mathbf{u}_n, T_n)$ normalized on the discrete GLL velocity grid so local ion density is conserved to machine precision:

```julia
op = BGKCollisionOperator(; nu = 0.5, Tn = 0.25, un = (0.0, 0.0, 0.0))
```

### Conservative Dougherty Self-Collisions (`DoughertyCollisionOperator`)
Relaxes $f$ toward the local discrete Maxwellian $M_{\text{eq}}(n, \mathbf{u}, T)$ while conserving discrete mass, momentum, and kinetic energy:

```julia
op = DoughertyCollisionOperator(; nu = 0.05)
```

### Cross-Species Coulomb Relaxation (`CoulombCollisionOperator`)
For multi-species simulations (`species = [Proton(), Alpha()]`), relaxes species drifts and temperatures toward the mass-weighted equilibrium $(\mathbf{u}^*, T^*)$ via `coulomb_collision_step!`:

```julia
op = CoulombCollisionOperator(; nu_0 = 0.1)
```

---

## 3. Neutral Exosphere & Ion-Neutral Sources

Model planetary exospheres with `exosphere_profile` and inject newborn pickup ions via `IonNeutralSource`:

```julia
exo = exosphere_profile(; n0 = 1.0, r0 = 1.0, H = 0.5, center = (0.0, 0.0, 0.0), power = 2.0)
src = IonNeutralSource(;
    photoionization_rate = (x, y, z) -> 0.01 * exo(x, y, z),
    charge_exchange_rate = (x, y, z) -> 0.02 * exo(x, y, z),
    Tn = 0.05,
    un = (0.0, 0.0, 0.0),
)
```
