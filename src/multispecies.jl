# ==============================================================================
# Multi-Species Kinetic Ions on AMReX MultiFabs & Per-Species PhaseSpaceLevels
# ==============================================================================

"Kinetic ion species descriptor with `name`, charge-to-mass ratio `qm`, `charge`, and `mass`."
struct IonSpecies <: AbstractPlasmaSpecies
    name::Symbol
    qm::Float64
    charge::Float64
    mass::Float64
end

"Standard proton ion species (`q = 1, m = 1, q/m = 1`)."
Proton() = IonSpecies(:proton, 1.0, 1.0, 1.0)
"Standard alpha particle (`He²⁺`) ion species (`q = 2, m = 4, q/m = 0.5`)."
Alpha() = IonSpecies(:alpha, 0.5, 2.0, 4.0)
"Standard singly ionized oxygen (`O⁺`) ion species (`q = 1, m = 16, q/m = 1/16`)."
Oxygen() = IonSpecies(:oxygen, 1.0 / 16.0, 1.0, 16.0)

"""
    MultiSpeciesState{ND, FT}

Stores per-species `PhaseSpaceLevel` hierarchies and per-species moment `MultiFab`s
(`n_s, ux_s, uy_s, uz_s`) across AMR levels.
"""
mutable struct MultiSpeciesState{ND, FT <: AbstractFloat}
    species::Vector{IonSpecies}
    phases::Vector{Vector{PhaseSpaceLevel{ND, FT}}}
    n_s::Vector{Vector{AMReX.JlMultiFabAllocated}}
    ux_s::Vector{Vector{AMReX.JlMultiFabAllocated}}
    uy_s::Vector{Vector{AMReX.JlMultiFabAllocated}}
    uz_s::Vector{Vector{AMReX.JlMultiFabAllocated}}
end

function MultiSpeciesState(
        ::Type{FT},
        species::Vector{IonSpecies},
        grid::DGGrid{ND};
        sparse::Bool = false,
        low_storage::Bool = false,
        chunk_v::Int = 8,
    ) where {ND, FT <: AbstractFloat}
    ns = length(species)
    nlev = n_levels(grid)
    nn = grid.P^ND
    phases = [
        [PhaseSpaceLevel(FT, grid, lev; sparse = sparse, low_storage = low_storage, chunk_v = chunk_v) for lev in 0:(nlev - 1)]
            for _ in 1:ns
    ]
    alloc_s() = [[allocate_field_mf(grid, lev, nn, 1; init_val = 0.0) for lev in 0:(nlev - 1)] for _ in 1:ns]
    return MultiSpeciesState{ND, FT}(species, phases, alloc_s(), alloc_s(), alloc_s(), alloc_s())
end

"""
    compute_multispecies_moments!(fields, ms::MultiSpeciesState, basis_v, grid, lev=0; n_floor=1e-4)

Compute per-species moments `(n_s, u_s)` and aggregate total charge density
`n_e = ∑ Z_s n_s` and charge-weighted current velocity `u_i = (∑ Z_s n_s u_s) / n_e`
directly into `fields.n, ux, uy, uz`.
"""
function compute_multispecies_moments!(
        fields::DGHybridFields{ND},
        ms::MultiSpeciesState{ND, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        lev::Int = 0;
        n_floor::Real = 1.0e-4,
    ) where {ND, FT, Pv}
    L = lev + 1
    nn = fields.n_nodes
    nf = Float64(n_floor)

    AMReX.set_val!(fields.n[L], 0.0)
    AMReX.set_val!(fields.ux[L], 0.0)
    AMReX.set_val!(fields.uy[L], 0.0)
    AMReX.set_val!(fields.uz[L], 0.0)

    # Temporarily compute each species' moments into fields, copy to n_s/u_s, accumulate weighted sum
    n_tot = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
    ux_tot = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
    uy_tot = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)
    uz_tot = allocate_field_mf(grid, lev, nn, 1; init_val = 0.0)

    for (s, sp_info) in enumerate(ms.species)
        compute_moments!(fields, ms.phases[s][L], basis_v, grid; n_floor = nf)
        AMReX.copy!(ms.n_s[s][L], fields.n[L], 0, 0, nn, 0)
        AMReX.copy!(ms.ux_s[s][L], fields.ux[L], 0, 0, nn, 0)
        AMReX.copy!(ms.uy_s[s][L], fields.uy[L], 0, 0, nn, 0)
        AMReX.copy!(ms.uz_s[s][L], fields.uz[L], 0, 0, nn, 0)
        Zs = sp_info.charge
        AMReX.each_fab(n_tot) do mfi, vbx, nt
            uxt = AMReX.array4(ux_tot, mfi); uyt = AMReX.array4(uy_tot, mfi); uzt = AMReX.array4(uz_tot, mfi)
            ns_a = AMReX.array4(ms.n_s[s][L], mfi)
            uxs = AMReX.array4(ms.ux_s[s][L], mfi); uys = AMReX.array4(ms.uy_s[s][L], mfi); uzs = AMReX.array4(ms.uz_s[s][L], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                zn = Zs * ns_a[i, j, k, c]
                nt[i, j, k, c] += zn
                uxt[i, j, k, c] += zn * uxs[i, j, k, c]
                uyt[i, j, k, c] += zn * uys[i, j, k, c]
                uzt[i, j, k, c] += zn * uzs[i, j, k, c]
            end
        end
    end

    AMReX.each_fab(fields.n[L]) do mfi, vbx, na
        uxa = AMReX.array4(fields.ux[L], mfi); uya = AMReX.array4(fields.uy[L], mfi); uza = AMReX.array4(fields.uz[L], mfi)
        nt = AMReX.array4(n_tot, mfi)
        uxt = AMReX.array4(ux_tot, mfi); uyt = AMReX.array4(uy_tot, mfi); uzt = AMReX.array4(uz_tot, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            nv = nt[i, j, k, c]
            inv_n = inv(max(nv, nf))
            na[i, j, k, c] = nv
            uxa[i, j, k, c] = uxt[i, j, k, c] * inv_n
            uya[i, j, k, c] = uyt[i, j, k, c] * inv_n
            uza[i, j, k, c] = uzt[i, j, k, c] * inv_n
        end
    end
    return nothing
end
