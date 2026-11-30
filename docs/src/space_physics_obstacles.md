# Space Physics, Obstacles, Multi-Species & MI Coupling

`LingXiaoBoltzX.jl` includes the space-physics building blocks needed for planetary magnetospheres, lunar wakes, and ionospheric electrodynamics on AMReX meshes.

---

## 1. Static Background Magnetic Field Splitting

For planetary dipoles where $|\mathbf{B}_0| \gg |\mathbf{B}_1|$, pass `background_field` to `Simulation` to split $\mathbf{B}_{\text{tot}} = \mathbf{B}_0 + \mathbf{B}_1$:

- `UniformBackgroundField(Bx, By, Bz)`
- `DipoleField(; center = (0,0,0), moment = (0,0,-1), core_radius = 1.0)`
- `LineDipole2D(; center = (0,0), moment = 1.0, core_radius = 0.5)`

`fill_background_field!` populates `fields.B0x, B0y, B0z` across all AMR levels once at initialization. $\mathbf{B}_0$ enters Generalized Ohm's Law and the ion Lorentz force while Faraday's Law evolves only the curl-bearing perturbation $\mathbf{B}_1$.

---

## 2. Domain Boundary Conditions (`DomainBoundaries`)

Configure per-face boundary conditions (`:periodic`, `:outflow`, `:inflow`, `:reflecting`, `:conducting_wall`) via `FaceBC` and `BoundaryCondition1D` / `DomainBoundaries2D` / `DomainBoundaries3D`:

```julia
bcs = DomainBoundaries2D(;
    x_lo = FaceBC(:inflow; n_sw = 1.0, u_sw = (2.0, 0.0, 0.0), vth_sw = 0.5, B_sw = (0.0, 0.0, 1.0)),
    x_hi = FaceBC(:outflow),
    y_lo = FaceBC(:periodic),
    y_hi = FaceBC(:periodic),
)
```

---

## 3. Immersed AMReX `iMultiFab` Obstacles

Attach a `SphericalObstacle`, `CylindricalObstacle`, or `EllipsoidalObstacle` to `Simulation(; obstacle = obs)`:

```julia
obs = SphericalObstacle(;
    center = (5.0, 5.0, 5.0),
    radius = 1.2,
    particle_bc = :absorbing,   # :absorbing, :specular, or :thermal
    field_bc = :conducting,     # :conducting, :superconducting, :dielectric, :insulating
)
```

`build_obstacle_masks` classifies every spatial element across all AMR levels into an AMReX `iMultiFab` (`0` = fluid, `1` = cut element with sub-cell FV switching, `2` = solid interior).

---

## 4. Multi-Species Kinetic Ions

Evolve multiple kinetic ion species simultaneously by passing `species = [Proton(), Alpha()]` (or `Oxygen()`, or custom `IonSpecies(name, qm, charge, mass)`):

```julia
sim = Simulation(;
    dim = 1, N_cells = (8,), Nv = (4, 4, 4), P = 3,
    species = [Proton(), Alpha()],
    collisions = CoulombCollisionOperator(; nu_0 = 0.05),
)
```

`MultiSpeciesState` allocates per-species `PhaseSpaceLevel` hierarchies and moment `MultiFab`s, aggregating total charge density $n_e = \sum_s Z_s n_s$ and charge-weighted ion velocity $\mathbf{u}_i = (\sum_s Z_s n_s \mathbf{u}_s)/n_e$ into `sim.fields`.

---

## 5. 3D Magnetosphere–Ionosphere Coupling (`IonosphereCoupler`)

In 3D3V simulations, `IonosphereCoupler` solves the thin-shell electrostatic current-continuity equation on a spherical $(\theta, \phi)$ ionospheric grid using `Krylov.gmres`:

$$\nabla_\perp \cdot (\boldsymbol{\Sigma} \cdot \nabla_\perp \Phi) = J_\parallel$$

with `UniformConductance`, `SolarEUVConductance`, or `CustomConductance`, mapping $\mathbf{E} = -\nabla_\perp \Phi$ back onto the inner magnetospheric boundary (`apply_ionosphere_fields_3d!`) and exposing `cross_polar_cap_potential`.
