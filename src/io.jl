# ==============================================================================
# MPI-Reduced Global Diagnostics & Native AMReX Plotfile I/O
# ==============================================================================

"""
    SimulationDiagnostics

Global MPI-reduced conservation and energy diagnostics on level 0.
"""
struct SimulationDiagnostics
    t::Float64
    step::Int
    mass::Float64
    momentum::NTuple{3, Float64}
    kinetic_energy::Float64
    magnetic_energy::Float64
    electric_energy::Float64
    f_min::Float64
    f_max::Float64
end

"""
    compute_diagnostics(sim; lev=0) -> SimulationDiagnostics

Compute global MPI-reduced total mass, momentum, kinetic energy, magnetic energy,
electric energy, and extrema of `f` on AMR level `lev`.
"""
function compute_diagnostics(sim; lev::Int = 0)::SimulationDiagnostics
    grid = sim.grid
    ND = ndim_spatial(grid)
    P, Pv = grid.P, grid.Pv
    L = lev + 1
    dx = AMReX.cell_sizes(grid, lev)
    vol_x = prod(d -> dx[d] * 0.5, 1:ND)
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125

    wx = SVector{P, Float64}(sim.basis_f64.ξ .* 0.0 .+ sim.basis_f64.w)
    wv = SVector{Pv, Float64}(sim.basis_v.w)
    ξv = SVector{Pv, Float64}(sim.basis_v.ξ)
    nn = P^ND

    w_sp = Vector{Float64}(undef, nn)
    if ND == 1
        for ax in 1:P; w_sp[ax] = wx[ax]; end
    elseif ND == 2
        for ay in 1:P, ax in 1:P; w_sp[node_index_2d(ax, ay, P)] = wx[ax] * wx[ay]; end
    else
        for az in 1:P, ay in 1:P, ax in 1:P; w_sp[node_index_3d(ax, ay, az, P)] = wx[ax] * wx[ay] * wx[az]; end
    end

    loc_mass = 0.0
    loc_px = 0.0; loc_py = 0.0; loc_pz = 0.0
    loc_ke = 0.0
    loc_fmin = Inf
    loc_fmax = -Inf

    ps = sim.phase[L]
    for patch in values(ps.patches)
        coords = patch.block_coords
        f = patch.f
        @inbounds for b in 1:patch.n_active
            ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
            vx = SVector{Pv, Float64}(ntuple(β -> grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5), Val(Pv)))
            vy = SVector{Pv, Float64}(ntuple(γ -> grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5), Val(Pv)))
            vz = SVector{Pv, Float64}(ntuple(δ -> grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5), Val(Pv)))

            for sp in 1:nn
                ws = w_sp[sp] * vol_x * vol_v
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    fv = Float64(f[β, γ, δ, sp, b])
                    loc_fmin = min(loc_fmin, fv)
                    loc_fmax = max(loc_fmax, fv)
                    wt = fv * wv[β] * wv[γ] * wv[δ] * ws
                    loc_mass += wt
                    loc_px += wt * vx[β]
                    loc_py += wt * vy[γ]
                    loc_pz += wt * vz[δ]
                    loc_ke += 0.5 * wt * (vx[β]^2 + vy[γ]^2 + vz[δ]^2)
                end
            end
        end
    end

    loc_me = 0.0
    loc_ee = 0.0
    AMReX.each_fab(sim.fields.Bx[L]) do mfi, vbx, bx_arr
        by_arr = AMReX.array4(sim.fields.By[L], mfi)
        bz_arr = AMReX.array4(sim.fields.Bz[L], mfi)
        ex_arr = AMReX.array4(sim.fields.Ex[L], mfi)
        ey_arr = AMReX.array4(sim.fields.Ey[L], mfi)
        ez_arr = AMReX.array4(sim.fields.Ez[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            for sp in 1:nn
                wt = 0.5 * w_sp[sp] * vol_x
                loc_me += wt * (bx_arr[i, j, k, sp]^2 + by_arr[i, j, k, sp]^2 + bz_arr[i, j, k, sp]^2)
                loc_ee += wt * (ex_arr[i, j, k, sp]^2 + ey_arr[i, j, k, sp]^2 + ez_arr[i, j, k, sp]^2)
            end
        end
    end

    return SimulationDiagnostics(
        sim.t,
        sim.step,
        Float64(AMReX.parallel_reduce_sum_real(loc_mass)),
        (
            Float64(AMReX.parallel_reduce_sum_real(loc_px)),
            Float64(AMReX.parallel_reduce_sum_real(loc_py)),
            Float64(AMReX.parallel_reduce_sum_real(loc_pz)),
        ),
        Float64(AMReX.parallel_reduce_sum_real(loc_ke)),
        Float64(AMReX.parallel_reduce_sum_real(loc_me)),
        Float64(AMReX.parallel_reduce_sum_real(loc_ee)),
        Float64(AMReX.parallel_reduce_min_real(loc_fmin)),
        Float64(AMReX.parallel_reduce_max_real(loc_fmax)),
    )
end

"""
    write_dg_plotfile(filename::AbstractString, sim; hdf5::Bool=false)

Project the GLL nodal electromagnetic fields and ion moments (`Bx, By, Bz, Ex, Ey, Ez,
n, ux, uy, uz`) to cell averages in a 10-component `MultiFab` on every AMR level and
export a native AMReX plotfile (viewable in ParaView, VisIt, and `yt`).
"""
function write_dg_plotfile(filename::AbstractString, sim; hdf5::Bool = false)
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    nn = P^ND
    nlev = n_levels(grid)

    wx = sim.basis_f64.w
    inv_vol_ref = 1.0 / (2.0^ND)
    w_avg = Vector{Float64}(undef, nn)
    if ND == 1
        for ax in 1:P; w_avg[ax] = wx[ax] * inv_vol_ref; end
    elseif ND == 2
        for ay in 1:P, ax in 1:P; w_avg[node_index_2d(ax, ay, P)] = wx[ax] * wx[ay] * inv_vol_ref; end
    else
        for az in 1:P, ay in 1:P, ax in 1:P; w_avg[node_index_3d(ax, ay, az, P)] = wx[ax] * wx[ay] * wx[az] * inv_vol_ref; end
    end

    varnames = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "n", "ux", "uy", "uz"]
    mfs = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    geoms = Vector{AMReX.JlGeometryAllocated}(undef, nlev)

    for lev in 0:(nlev - 1)
        L = lev + 1
        geoms[L] = AMReX.geometry(grid, lev)
        mf = AMReX.MultiFab(AMReX.box_array(grid, lev), AMReX.dist_map(grid, lev), 10, 0)
        AMReX.set_val!(mf, 0.0)
        src_mfs = (
            sim.fields.Bx[L], sim.fields.By[L], sim.fields.Bz[L],
            sim.fields.Ex[L], sim.fields.Ey[L], sim.fields.Ez[L],
            sim.fields.n[L], sim.fields.ux[L], sim.fields.uy[L], sim.fields.uz[L],
        )
        AMReX.each_fab(mf) do mfi, vbx, dst
            rx, ry, rz = AMReX.bounds(vbx)
            for (comp, smf) in enumerate(src_mfs)
                src = AMReX.array4(smf, mfi)
                @inbounds for k in rz, j in ry, i in rx
                    s = 0.0
                    for sp in 1:nn
                        s += w_avg[sp] * src[i, j, k, sp]
                    end
                    dst[i, j, k, comp] = s
                end
            end
        end
        mfs[L] = mf
    end

    rr = (2, ND >= 2 ? 2 : 1, ND >= 3 ? 2 : 1)
    if hdf5
        AMReX.write_plotfile_hdf5(String(filename), mfs, geoms; varnames = varnames, time = sim.t, step = sim.step, ref_ratio = rr)
    else
        AMReX.write_plotfile(String(filename), mfs, geoms; varnames = varnames, time = sim.t, step = sim.step, ref_ratio = rr)
    end
    return filename
end
