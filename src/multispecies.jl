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
struct MultiSpeciesState{ND, FT <: AbstractFloat, PS <: PhaseSpaceLevel{ND, FT}}
    species::Vector{IonSpecies}
    phases::Vector{Vector{PS}}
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
        max_blocks_per_cell::Int = 0,
        sparse_growth_factor::Real = 1.5,
        low_storage::Bool = false,
        chunk_v::Int = 8,
        backend::KernelAbstractions.Backend = KernelAbstractions.CPU(),
    ) where {ND, FT <: AbstractFloat}
    ns = length(species)
    nlev = n_levels(grid)
    nn = grid.P^ND
    phases = [
        [
            PhaseSpaceLevel(
                FT, grid, lev;
                sparse = sparse, max_blocks_per_cell = max_blocks_per_cell,
                sparse_growth_factor = sparse_growth_factor,
                low_storage = low_storage, chunk_v = chunk_v, backend = backend,
            ) for lev in 0:(nlev - 1)
        ] for _ in 1:ns
    ]
    alloc_s() = [[allocate_field_mf(grid, lev, nn, 1; init_val = 0.0) for lev in 0:(nlev - 1)] for _ in 1:ns]
    return MultiSpeciesState{ND, FT, eltype(eltype(phases))}(
        species, phases, alloc_s(), alloc_s(), alloc_s(), alloc_s(),
    )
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
    if grid.is_gpu || _is_gpu_ps(ms.phases[1][L])
        return _gpu_compute_multispecies_moments!(fields, ms, basis_v, grid, lev; n_floor = n_floor)
    end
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

function _accum_phase_mass_second_moments!(
        rho_mf::AMReX.JlMultiFab,
        mx_mf::AMReX.JlMultiFab,
        my_mf::AMReX.JlMultiFab,
        mz_mf::AMReX.JlMultiFab,
        pxx_mf::AMReX.JlMultiFab,
        pyy_mf::AMReX.JlMultiFab,
        pzz_mf::AMReX.JlMultiFab,
        pxy_mf::AMReX.JlMultiFab,
        pxz_mf::AMReX.JlMultiFab,
        pyz_mf::AMReX.JlMultiFab,
        ps::PhaseSpaceLevel{ND, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        mass::Float64,
    ) where {ND, FT, Pv}
    nn = grid.P^ND
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    mv_w = mass * vol_v
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    wv = SVector{Pv, Float64}(basis_v.w)
    vmin = grid.vmin
    dv = grid.dv

    AMReX.each_fab(rho_mf) do mfi, _, rho_arr
        gid = Int(AMReX.index(mfi))
        patch = ps.patches[gid]
        mx_arr = AMReX.array4(mx_mf, mfi)
        my_arr = AMReX.array4(my_mf, mfi)
        mz_arr = AMReX.array4(mz_mf, mfi)
        sxx_arr = AMReX.array4(pxx_mf, mfi)
        syy_arr = AMReX.array4(pyy_mf, mfi)
        szz_arr = AMReX.array4(pzz_mf, mfi)
        sxy_arr = AMReX.array4(pxy_mf, mfi)
        sxz_arr = AMReX.array4(pxz_mf, mfi)
        syz_arr = AMReX.array4(pyz_mf, mfi)

        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ci = Int(coords[1, b]); cj = Int(coords[2, b]); ck = Int(coords[3, b])
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
            vx = SVector{Pv, Float64}(ntuple(β -> vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5), Val(Pv)))
            vy = SVector{Pv, Float64}(ntuple(γ -> vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5), Val(Pv)))
            vz = SVector{Pv, Float64}(ntuple(δ -> vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5), Val(Pv)))

            for sp in 1:nn
                m0 = 0.0; m1x = 0.0; m1y = 0.0; m1z = 0.0
                m2xx = 0.0; m2yy = 0.0; m2zz = 0.0
                m2xy = 0.0; m2xz = 0.0; m2yz = 0.0
                for δ in 1:Pv
                    wδ = wv[δ]; vzδ = vz[δ]
                    for γ in 1:Pv
                        wγδ = wv[γ] * wδ; vyγ = vy[γ]
                        t0 = 0.0; tx = 0.0; txx = 0.0
                        for β in 1:Pv
                            wβ = Float64(f[β, γ, δ, sp, b]) * wv[β]
                            vxβ = vx[β]
                            t0 += wβ
                            tx += wβ * vxβ
                            txx += wβ * vxβ * vxβ
                        end
                        m0 += wγδ * t0
                        m1x += wγδ * tx
                        m1y += wγδ * vyγ * t0
                        m1z += wγδ * vzδ * t0
                        m2xx += wγδ * txx
                        m2yy += wγδ * vyγ * vyγ * t0
                        m2zz += wγδ * vzδ * vzδ * t0
                        m2xy += wγδ * vyγ * tx
                        m2xz += wγδ * vzδ * tx
                        m2yz += wγδ * vyγ * vzδ * t0
                    end
                end
                rho_arr[ci, cj, ck, sp] += mv_w * m0
                mx_arr[ci, cj, ck, sp] += mv_w * m1x
                my_arr[ci, cj, ck, sp] += mv_w * m1y
                mz_arr[ci, cj, ck, sp] += mv_w * m1z
                sxx_arr[ci, cj, ck, sp] += mv_w * m2xx
                syy_arr[ci, cj, ck, sp] += mv_w * m2yy
                szz_arr[ci, cj, ck, sp] += mv_w * m2zz
                sxy_arr[ci, cj, ck, sp] += mv_w * m2xy
                sxz_arr[ci, cj, ck, sp] += mv_w * m2xz
                syz_arr[ci, cj, ck, sp] += mv_w * m2yz
            end
        end
    end
    return nothing
end

"""
    compute_pressure_moments!(
        rho_mf, mx_mf, my_mf, mz_mf,
        pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf,
        sim, lev=0; n_floor=sim.n_floor
    )

Compute mass-weighted total density `ρ = ∑_s m_s n_s`, momentum `M = ∑_s m_s n_s u_s`,
and symmetric center-of-mass ion pressure tensor `P_ij = ∑_s m_s ∫ (v_i - u_i)(v_j - u_j) f_s d³v`
at all spatial GLL nodes on AMR level `lev`.
"""
function compute_pressure_moments!(
        rho_mf::AMReX.JlMultiFab,
        mx_mf::AMReX.JlMultiFab,
        my_mf::AMReX.JlMultiFab,
        mz_mf::AMReX.JlMultiFab,
        pxx_mf::AMReX.JlMultiFab,
        pyy_mf::AMReX.JlMultiFab,
        pzz_mf::AMReX.JlMultiFab,
        pxy_mf::AMReX.JlMultiFab,
        pxz_mf::AMReX.JlMultiFab,
        pyz_mf::AMReX.JlMultiFab,
        sim,
        lev::Int = 0;
        n_floor::Real = sim.n_floor,
    )
    L = lev + 1
    grid = sim.grid
    ps_check = sim.multispecies !== nothing ? sim.multispecies.phases[1][L] : sim.phase[L]
    if grid.is_gpu || _is_gpu_ps(ps_check)
        return _gpu_compute_pressure_moments!(
            rho_mf, mx_mf, my_mf, mz_mf, pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf,
            sim, lev; n_floor = n_floor,
        )
    end
    nn = grid.P^ndim_spatial(grid)
    nf = Float64(n_floor)

    for mf in (rho_mf, mx_mf, my_mf, mz_mf, pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf)
        AMReX.set_val!(mf, 0.0)
    end

    ms = sim.multispecies
    if ms !== nothing
        for (s, sp_info) in enumerate(ms.species)
            _accum_phase_mass_second_moments!(
                rho_mf, mx_mf, my_mf, mz_mf, pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf,
                ms.phases[s][L], sim.basis_v, grid, sp_info.mass,
            )
        end
    else
        _accum_phase_mass_second_moments!(
            rho_mf, mx_mf, my_mf, mz_mf, pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf,
            sim.phase[L], sim.basis_v, grid, 1.0,
        )
    end

    AMReX.each_fab(rho_mf) do mfi, vbx, rho_arr
        mx_arr = AMReX.array4(mx_mf, mfi)
        my_arr = AMReX.array4(my_mf, mfi)
        mz_arr = AMReX.array4(mz_mf, mfi)
        pxx_arr = AMReX.array4(pxx_mf, mfi)
        pyy_arr = AMReX.array4(pyy_mf, mfi)
        pzz_arr = AMReX.array4(pzz_mf, mfi)
        pxy_arr = AMReX.array4(pxy_mf, mfi)
        pxz_arr = AMReX.array4(pxz_mf, mfi)
        pyz_arr = AMReX.array4(pyz_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            r = rho_arr[i, j, k, c]
            inv_r = r > nf ? inv(r) : 0.0
            mx = mx_arr[i, j, k, c]; my = my_arr[i, j, k, c]; mz = mz_arr[i, j, k, c]
            pxx_arr[i, j, k, c] = max(0.0, pxx_arr[i, j, k, c] - mx * mx * inv_r)
            pyy_arr[i, j, k, c] = max(0.0, pyy_arr[i, j, k, c] - my * my * inv_r)
            pzz_arr[i, j, k, c] = max(0.0, pzz_arr[i, j, k, c] - mz * mz * inv_r)
            pxy_arr[i, j, k, c] = pxy_arr[i, j, k, c] - mx * my * inv_r
            pxz_arr[i, j, k, c] = pxz_arr[i, j, k, c] - mx * mz * inv_r
            pyz_arr[i, j, k, c] = pyz_arr[i, j, k, c] - my * mz * inv_r
        end
    end
    return nothing
end
