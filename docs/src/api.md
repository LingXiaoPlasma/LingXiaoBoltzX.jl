# API Reference

Complete reference for all exported types and functions in `LingXiaoBoltzX.jl`.

## Entry Points & Simulation Driver

```@docs
LingXiaoBoltzX
Simulation
step!
run_simulation!
init_maxwellian!
init_alfven_wave_1d!
init_alfven_wave_2d!
init_alfven_wave_3d!
```

## Basis & Normalization

```@docs
GLLBasis
gll_basis
HybridUnits
to_normalized_velocity
to_si_velocity
to_normalized_length
to_si_length
to_normalized_time
to_si_time
to_normalized_B
to_si_B
to_normalized_E
to_si_E
to_normalized_density
to_si_density
```

## AMReX Grid, Fields & Phase Space

```@docs
DGGrid
ndim_spatial
finest_level
n_levels
total_spatial_cells
DGHybridFields
fill_field_ghosts!
node_index_1d
node_index_2d
node_index_3d
PhasePatch
PhaseSpaceLevel
exchange_vlasov_ghosts!
active_block_ratio
activate_halo_blocks!
prune_empty_blocks!
```

## Vlasov Kernels, Moments, Limiters & GPU

```@docs
vlasov_stage_update!
compute_moments!
zhang_shu_limiter!
subcell_limiter!
moment_preserving_limiter!
apply_limiter!
ka_vlasov_stage_update_1d!
cuda_backend
```

## Field Solvers, Electron Closures & Poisson

```@docs
spatial_derivative_mf!
compute_current_density!
compute_ohm_electric_field!
faraday_glm_rhs!
solve_fields_subcycled!
solve_fields_implicit_midpoint!
compute_faraday_nsub
electron_mobility_tensor
initialize_electron_pressure!
advance_electron_pressure_pe!
advance_electron_pressure_cgl!
cgl_pressure_divergence!
apply_inertial_screening!
solve_poisson_1d!
solve_poisson_amrex!
solve_poisson!
solve_quasineutral!
```

## Spatial AMR & Mortars

```@docs
prolongate_dg_1d!
restrict_dg_1d!
prolongate_dg_2d!
restrict_dg_2d!
average_down_dg_fields!
average_down_dg_vlasov!
fill_coarse_fine_mortar_fields!
fill_coarse_fine_mortar_vlasov!
regrid_simulation!
```

## Time Integration & CFL Alleviation

```@docs
compute_vlasov_dt
ssp_rk3_hybrid_step!
ssp_rk2_lowstorage_hybrid_step!
electrostatic_rk2_step!
VelocityShells
classify_velocity_shells
rodrigues_rotate
boris_rotation_step!
boris_strang_hybrid_step!
lts_hybrid_step!
imex_ark2_hybrid_step!
SLDGBasis
sldg_basis
sldg_shift_matrices
sldg_spatial_sweep_axis!
sldg_velocity_E_sweep!
sldg_hybrid_step!
compute_sldg_dt
```

## Boundaries, Background Fields & Obstacles

```@docs
AbstractBackgroundField
UniformBackgroundField
DipoleField
LineDipole2D
evaluate_background_field
fill_background_field!
FaceBC
DomainBoundaries
BoundaryCondition1D
DomainBoundaries2D
DomainBoundaries3D
apply_domain_boundaries_fields!
apply_domain_boundaries_vlasov!
AbstractObstacle
SphericalObstacle
CylindricalObstacle
EllipsoidalObstacle
is_inside_obstacle
obstacle_distance
obstacle_normal
build_obstacle_masks
apply_obstacle_fields!
apply_obstacle_particles!
```

## Collisions, Multi-Species & Ionosphere Coupling

```@docs
AbstractCollisionOperator
BGKCollisionOperator
bgk_collision_step!
DoughertyCollisionOperator
dougherty_collision_step!
CoulombCollisionOperator
coulomb_collision_step!
ExosphereProfile
exosphere_profile
IonNeutralSource
ion_source_step!
IonSpecies
Proton
Alpha
Oxygen
MultiSpeciesState
compute_multispecies_moments!
AbstractConductanceModel
UniformConductance
SolarEUVConductance
CustomConductance
IonosphereCoupler
update_ionosphere!
apply_ionosphere_fields_3d!
cross_polar_cap_potential
```

## Diagnostics, I/O & Callbacks

```@docs
SimulationDiagnostics
compute_diagnostics
write_dg_plotfile
save_checkpoint
load_checkpoint!
write_vtk_vdf
AbstractCallback
SummaryCallback
PlotfileCallback
CheckpointCallback
```
