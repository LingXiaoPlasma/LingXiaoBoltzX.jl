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
function _diag_phase_patch(
        patch::PhasePatch{ND, FT},
        w_sp::SVector{NN, Float64},
        wv::SVector{Pv, Float64},
        ξv::SVector{Pv, Float64},
        vmin::SVector{3, Float64},
        dv::SVector{3, Float64},
        vol_x::Float64,
        vol_v::Float64,
        ::Val{Pv},
    ) where {ND, FT, NN, Pv}
    coords = patch.block_coords
    f = patch.f
    loc_mass = 0.0
    loc_px = 0.0; loc_py = 0.0; loc_pz = 0.0
    loc_ke = 0.0
    loc_fmin = Inf
    loc_fmax = -Inf
    n_act = patch.n_active
    @inbounds for b in 1:n_act
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        vx = ntuple(β -> vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5), Val(Pv))
        vy = ntuple(γ -> vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5), Val(Pv))
        vz = ntuple(δ -> vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5), Val(Pv))

        for sp in 1:NN
            ws = w_sp[sp] * vol_x * vol_v
            for δ in 1:Pv
                vz_d = vz[δ]
                vz2 = vz_d * vz_d
                w_d = wv[δ] * ws
                for γ in 1:Pv
                    vy_g = vy[γ]
                    vyz2 = vy_g * vy_g + vz2
                    w_gd = wv[γ] * w_d
                    for β in 1:Pv
                        fv = Float64(f[β, γ, δ, sp, b])
                        loc_fmin = ifelse(fv < loc_fmin, fv, loc_fmin)
                        loc_fmax = ifelse(fv > loc_fmax, fv, loc_fmax)
                        wt = fv * wv[β] * w_gd
                        vx_b = vx[β]
                        loc_mass += wt
                        loc_px += wt * vx_b
                        loc_py += wt * vy_g
                        loc_pz += wt * vz_d
                        loc_ke += 0.5 * wt * (vx_b * vx_b + vyz2)
                    end
                end
            end
        end
    end
    return loc_mass, loc_px, loc_py, loc_pz, loc_ke, loc_fmin, loc_fmax
end

function compute_diagnostics(sim; lev::Int = 0)::SimulationDiagnostics
    return _compute_diagnostics_typed(sim, sim.grid, sim.basis_f64, sim.basis_v, lev)
end

function _compute_diagnostics_typed(
        sim,
        grid::DGGrid{ND},
        basis_f64::GLLBasis{P, Float64},
        basis_v::GLLBasis{Pv, FT},
        lev::Int,
    )::SimulationDiagnostics where {ND, P, Pv, FT}
    if grid.is_gpu || _is_gpu_ps(sim.phase[lev + 1])
        return _gpu_compute_diagnostics_typed(sim, grid, basis_f64, basis_v, lev)
    end
    L = lev + 1
    dx = AMReX.cell_sizes(grid, lev)
    vol_x = prod(d -> dx[d] * 0.5, 1:ND)
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125

    wx = basis_f64.w
    wv = SVector{Pv, Float64}(basis_v.w)
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    NN = P^ND

    w_sp = if ND == 1
        SVector{NN, Float64}(wx)
    elseif ND == 2
        SVector{NN, Float64}(ntuple(s -> wx[(s - 1) % P + 1] * wx[(s - 1) ÷ P + 1], Val(NN)))
    else
        SVector{NN, Float64}(
            ntuple(
                s -> begin
                    ax = (s - 1) % P + 1
                    rem = (s - 1) ÷ P
                    ay = rem % P + 1
                    az = rem ÷ P + 1
                    wx[ax] * wx[ay] * wx[az]
                end, Val(NN)
            )
        )
    end

    loc_mass = 0.0
    loc_px = 0.0; loc_py = 0.0; loc_pz = 0.0
    loc_ke = 0.0
    loc_fmin = Inf
    loc_fmax = -Inf

    ps = sim.phase[L]
    for patch in values(ps.patches)
        pm, ppx, ppy, ppz, pke, pfmin, pfmax = _diag_phase_patch(
            patch, w_sp, wv, ξv, grid.vmin, grid.dv, vol_x, vol_v, Val(Pv),
        )
        loc_mass += pm
        loc_px += ppx; loc_py += ppy; loc_pz += ppz
        loc_ke += pke
        loc_fmin = min(loc_fmin, pfmin)
        loc_fmax = max(loc_fmax, pfmax)
    end

    loc_me = Ref(0.0)
    loc_ee = Ref(0.0)
    AMReX.each_fab(sim.fields.Bx[L]) do mfi, vbx, bx_arr
        by_arr = AMReX.array4(sim.fields.By[L], mfi)
        bz_arr = AMReX.array4(sim.fields.Bz[L], mfi)
        ex_arr = AMReX.array4(sim.fields.Ex[L], mfi)
        ey_arr = AMReX.array4(sim.fields.Ey[L], mfi)
        ez_arr = AMReX.array4(sim.fields.Ez[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        me_f = loc_me[]
        ee_f = loc_ee[]
        @inbounds for k in rz, j in ry, i in rx
            for sp in 1:NN
                wt = 0.5 * w_sp[sp] * vol_x
                me_f += wt * (bx_arr[i, j, k, sp]^2 + by_arr[i, j, k, sp]^2 + bz_arr[i, j, k, sp]^2)
                ee_f += wt * (ex_arr[i, j, k, sp]^2 + ey_arr[i, j, k, sp]^2 + ez_arr[i, j, k, sp]^2)
            end
        end
        loc_me[] = me_f
        loc_ee[] = ee_f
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
        Float64(AMReX.parallel_reduce_sum_real(loc_me[])),
        Float64(AMReX.parallel_reduce_sum_real(loc_ee[])),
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
    sim.grid.is_gpu && return _gpu_write_dg_plotfile!(filename, sim; hdf5 = hdf5)
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    nn = P^ND
    nlev = n_levels(grid)

    wx = sim.basis_f64.w
    inv_vol_ref = 1.0 / (2.0^ND)
    w_avg = Vector{Float64}(undef, nn)
    if ND == 1
        for ax in 1:P
            w_avg[ax] = wx[ax] * inv_vol_ref
        end
    elseif ND == 2
        for ay in 1:P, ax in 1:P
            w_avg[node_index_2d(ax, ay, P)] = wx[ax] * wx[ay] * inv_vol_ref
        end
    else
        for az in 1:P, ay in 1:P, ax in 1:P
            w_avg[node_index_3d(ax, ay, az, P)] = wx[ax] * wx[ay] * wx[az] * inv_vol_ref
        end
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

    rrs = fill(2, max(0, nlev - 1))
    if hdf5
        LingXiaoIO.write_amrex_plotfile_hdf5(
            String(filename), mfs, geoms;
            varnames = varnames, time = sim.t, step = sim.step, ref_ratios = rrs,
        )
    else
        LingXiaoIO.write_amrex_plotfile(
            String(filename), mfs, geoms;
            varnames = varnames, time = sim.t, step = sim.step, ref_ratios = rrs,
        )
    end
    return filename
end

# ==============================================================================
# Native AMReX VisMF + JLD2 Checkpoint / Restart (Rank-Independent)
# ==============================================================================

function _pack_phase_patch_dict(p::PhasePatch)
    na = p.n_active
    _is_gpu_patch(p) && _sync_backend(p.backend)
    return Dict{String, Any}(
        "n_active" => na,
        "f" => Array(@view(p.f[:, :, :, :, 1:na])),
        "block_coords" => Array(@view(p.block_coords[:, 1:na])),
    )
end

function _unpack_phase_patch!(patch::PhasePatch{ND, FT}, data::AbstractDict, periodic_v::Bool) where {ND, FT}
    na = Int(data["n_active"])
    ensure_patch_capacity!(patch, na)
    patch.n_active = na
    if na > 0
        if _is_gpu_patch(patch)
            copyto!(@view(patch.f[:, :, :, :, 1:na]), FT.(data["f"]))
            copyto!(@view(patch.f0[:, :, :, :, 1:na]), FT.(data["f"]))
            copyto!(@view(patch.block_coords[:, 1:na]), Int32.(data["block_coords"]))
        else
            patch.f[:, :, :, :, 1:na] .= data["f"]
            patch.f0[:, :, :, :, 1:na] .= data["f"]
            patch.block_coords[:, 1:na] .= data["block_coords"]
        end
    end
    _build_patch_neighbors!(patch, periodic_v)
    return patch
end

"""
    save_checkpoint(dir::AbstractString, sim)

Save a rank-independent full restart checkpoint to `dir`:
- `AMRHierarchy` serialized via `LingXiaoIO.save_amr_hierarchy`.
- Macroscopic field `MultiFab`s (`Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe`) written
  via `LingXiaoIO.write_level_mfs!` (AMReX VisMF).
- Per-box `PhasePatch` arrays (`phase_box_<gid>.jld2`) and metadata (`meta.jld2`) saved
  atomically via `LingXiaoIO.save_checkpoint`.
"""
function save_checkpoint(dir::AbstractString, sim)
    d = String(dir)
    nlev = n_levels(sim.grid)
    LingXiaoIO.save_amr_hierarchy(d, sim.grid.amr; n_levels = nlev)

    field_names = (:Bx, :By, :Bz, :psi, :Ex, :Ey, :Ez, :n, :ux, :uy, :uz, :Pe)
    for fn in field_names
        LingXiaoIO.write_level_mfs!(d, getfield(sim.fields, fn), String(fn))
    end

    ms = sim.multispecies
    if ms === nothing
        for lev in 0:(nlev - 1)
            ldir = joinpath(d, "Level_$(lev)")
            mkpath(ldir)
            for (gid, p) in sim.phase[lev + 1].patches
                LingXiaoIO.save_checkpoint(
                    joinpath(ldir, "phase_box_$(gid).jld2"),
                    _pack_phase_patch_dict(p),
                )
            end
        end
    else
        for s in 1:length(ms.species), lev in 0:(nlev - 1)
            ldir = joinpath(d, "Level_$(lev)")
            mkpath(ldir)
            for (gid, p) in ms.phases[s][lev + 1].patches
                LingXiaoIO.save_checkpoint(
                    joinpath(ldir, "phase_sp$(s)_box_$(gid).jld2"),
                    _pack_phase_patch_dict(p),
                )
            end
        end
    end

    if AMReX.parallel_ioprocessor()
        LingXiaoIO.save_checkpoint(
            joinpath(d, "meta.jld2"),
            "t" => sim.t,
            "step" => sim.step,
            "dt" => sim.dt,
            "n_levels" => nlev,
            "has_multispecies" => (ms !== nothing),
            "n_species" => (ms === nothing ? 1 : length(ms.species)),
        )
    end
    AMReX.parallel_barrier()
    return dir
end

"""
    load_checkpoint!(dir::AbstractString, sim; restore_hierarchy = true)

Restore AMR hierarchy (when present and `restore_hierarchy = true`), field `MultiFab`s via
`LingXiaoIO.read_level_mfs!`, per-box `PhasePatch` arrays, and metadata into `sim`. Supports
restarting across different MPI rank counts.
"""
function load_checkpoint!(dir::AbstractString, sim; restore_hierarchy::Bool = true)
    d = String(dir)
    meta_path = joinpath(d, "meta.jld2")
    field_names = (:Bx, :By, :Bz, :psi, :Ex, :Ey, :Ez, :n, :ux, :uy, :uz, :Pe)

    if isfile(meta_path)
        meta = LingXiaoIO.load_checkpoint(meta_path)
        saved_nlev = Int(meta["n_levels"])
        if isfile(joinpath(d, "AMRHierarchy"))
            if restore_hierarchy
                restored_nlev = LingXiaoIO.restore_amr_hierarchy!(sim.grid.amr, d)
                restored_nlev == saved_nlev || throw(
                    ArgumentError("Restored n_levels=$restored_nlev != meta n_levels=$saved_nlev"),
                )
            end
            reallocate_fields!(sim)
        end
        nlev = n_levels(sim.grid)
        nlev == saved_nlev || throw(ArgumentError("Checkpoint n_levels=$saved_nlev != grid n_levels=$nlev"))

        for fn in field_names
            LingXiaoIO.read_level_mfs!(getfield(sim.fields, fn), d, String(fn))
        end

        sim.t = Float64(meta["t"])
        sim.step = Int(meta["step"])
        sim.dt = Float64(meta["dt"])

        ms = sim.multispecies
        if ms === nothing
            for lev in 0:(nlev - 1)
                ps = sim.phase[lev + 1]
                for (gid, patch) in ps.patches
                    box_path = joinpath(d, "Level_$(lev)", "phase_box_$(gid).jld2")
                    isfile(box_path) || throw(ArgumentError("Missing phase box checkpoint: $box_path"))
                    pdata = LingXiaoIO.load_checkpoint(box_path)
                    _unpack_phase_patch!(patch, pdata, sim.grid.periodic_v)
                end
            end
        else
            for s in 1:length(ms.species), lev in 0:(nlev - 1)
                ps = ms.phases[s][lev + 1]
                for (gid, patch) in ps.patches
                    box_path = joinpath(d, "Level_$(lev)", "phase_sp$(s)_box_$(gid).jld2")
                    isfile(box_path) || throw(ArgumentError("Missing phase box checkpoint: $box_path"))
                    pdata = LingXiaoIO.load_checkpoint(box_path)
                    _unpack_phase_patch!(patch, pdata, sim.grid.periodic_v)
                end
            end
        end
        return sim
    end

    # Legacy per-rank checkpoint fallback
    nlev = n_levels(sim.grid)
    for fn in field_names
        LingXiaoIO.read_level_mfs!(getfield(sim.fields, fn), d, String(fn))
    end
    rank = Int(AMReX.parallel_myproc())
    data = LingXiaoIO.load_checkpoint(joinpath(d, "phase_rank_$(rank).jld2"))
    sim.t = Float64(data["t"])
    sim.step = Int(data["step"])
    sim.dt = Float64(data["dt"])
    patch_data = data["patch_data"]
    for lev in 0:(nlev - 1)
        ps = sim.phase[lev + 1]
        FT = eltype(ps.patch_list[1].f)
        is_gpu = _is_gpu_ps(ps)
        for (gid, pdata) in patch_data[lev + 1]
            patch = ps.patches[gid]
            na = Int(pdata.n_active)
            ensure_patch_capacity!(patch, na)
            patch.n_active = na
            if na > 0
                if is_gpu
                    copyto!(@view(patch.f[:, :, :, :, 1:na]), FT.(pdata.f))
                    copyto!(@view(patch.f0[:, :, :, :, 1:na]), FT.(pdata.f))
                    copyto!(@view(patch.block_coords[:, 1:na]), Int32.(pdata.block_coords))
                else
                    patch.f[:, :, :, :, 1:na] .= pdata.f
                    patch.f0[:, :, :, :, 1:na] .= pdata.f
                    patch.block_coords[:, 1:na] .= pdata.block_coords
                end
            end
            _build_patch_neighbors!(patch, sim.grid.periodic_v)
        end
    end
    return sim
end

# ==============================================================================
# 3D Velocity Distribution Function (VDF) ParaView .vtr Export
# ==============================================================================

"""
    write_vtk_vdf(filename::AbstractString, sim; cell=(0, 0, 0), sp_node=1, lev=0)

Export the 3D velocity distribution `f(vx, vy, vz)` at 0-based AMReX spatial cell
`cell` and GLL node `sp_node` to a rectilinear VTK file (`filename.vtr`) for ParaView.
"""
function write_vtk_vdf(filename::AbstractString, sim; cell::NTuple{3, Int} = (0, 0, 0), sp_node::Int = 1, lev::Int = 0)
    grid = sim.grid
    Pv = grid.Pv
    nvx, nvy, nvz = grid.Nv
    ξv = sim.basis_v.ξ

    vx_coords = [grid.vmin[1] + grid.dv[1] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) for iv in 1:nvx for a in 1:Pv]
    vy_coords = [grid.vmin[2] + grid.dv[2] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) for iv in 1:nvy for a in 1:Pv]
    vz_coords = [grid.vmin[3] + grid.dv[3] * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5) for iv in 1:nvz for a in 1:Pv]

    vdf = zeros(Float64, nvx * Pv, nvy * Pv, nvz * Pv)
    ci, cj, ck = Int32(cell[1]), Int32(cell[2]), Int32(cell[3])
    for patch in values(sim.phase[lev + 1].patches)
        na = patch.n_active
        na == 0 && continue
        is_gpu = _is_gpu_patch(patch)
        is_gpu && _sync_backend(patch.backend)
        coords = is_gpu ? Array(@view(patch.block_coords[:, 1:na])) : patch.block_coords
        f_arr = is_gpu ? Array(@view(patch.f[:, :, :, sp_node, 1:na])) : @view(patch.f[:, :, :, sp_node, 1:na])
        @inbounds for b in 1:na
            (coords[1, b] == ci && coords[2, b] == cj && coords[3, b] == ck) || continue
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                vdf[(ivx - 1) * Pv + β, (ivy - 1) * Pv + γ, (ivz - 1) * Pv + δ] = Float64(f_arr[β, γ, δ, b])
            end
        end
    end

    out = LingXiaoIO.write_vtk_rectilinear(String(filename), (vx_coords, vy_coords, vz_coords), ["f" => vdf])
    return first(out)
end

# ==============================================================================
# Simulation Callbacks (Summary, Plotfile, Checkpoint, Regrid; LingXiaoIO EventSchedule)
# ==============================================================================

"Callback recording `SimulationDiagnostics` into `history` according to `schedule`."
struct SummaryCallback <: AbstractCallback
    schedule::LingXiaoIO.EventSchedule
    history::Vector{SimulationDiagnostics}
end

SummaryCallback(
    interval::Int = 10;
    schedule::LingXiaoIO.EventSchedule = LingXiaoIO.EventSchedule(; dn = interval),
) = SummaryCallback(schedule, SimulationDiagnostics[])

function (cb::SummaryCallback)(sim; force::Bool = false)
    if LingXiaoIO.should_trigger!(cb.schedule, sim.step, sim.t; force = force)
        push!(cb.history, compute_diagnostics(sim))
    end
    return nothing
end

"Callback writing an AMReX plotfile (`prefix_NNNNN`) according to `schedule`."
struct PlotfileCallback <: AbstractCallback
    prefix::String
    schedule::LingXiaoIO.EventSchedule
    hdf5::Bool
end

PlotfileCallback(
    prefix::AbstractString,
    interval::Int = 10;
    hdf5::Bool = false,
    schedule::LingXiaoIO.EventSchedule = LingXiaoIO.EventSchedule(; dn = interval),
) = PlotfileCallback(String(prefix), schedule, hdf5)

function (cb::PlotfileCallback)(sim; force::Bool = false)
    if LingXiaoIO.should_trigger!(cb.schedule, sim.step, sim.t; force = force)
        write_dg_plotfile("$(cb.prefix)_$(lpad(sim.step, 5, '0'))", sim; hdf5 = cb.hdf5)
    end
    return nothing
end

"Callback writing a rank-independent VisMF + JLD2 restart checkpoint (`prefix_NNNNN`) according to `schedule`."
struct CheckpointCallback <: AbstractCallback
    prefix::String
    schedule::LingXiaoIO.EventSchedule
end

CheckpointCallback(
    prefix::AbstractString,
    interval::Int = 50;
    schedule::LingXiaoIO.EventSchedule = LingXiaoIO.EventSchedule(; dn = interval),
) = CheckpointCallback(String(prefix), schedule)

function (cb::CheckpointCallback)(sim; force::Bool = false)
    if LingXiaoIO.should_trigger!(cb.schedule, sim.step, sim.t; force = force)
        save_checkpoint("$(cb.prefix)_$(lpad(sim.step, 5, '0'))", sim)
    end
    return nothing
end

"""
    RegridCallback(tag_fn; interval=10, pass_sim=true, schedule=EventSchedule(dn=interval))

`AbstractCallback` for `run_simulation!` that invokes `regrid_simulation!` according to
`schedule` when `sim.grid.max_level >= 1`. When `pass_sim = true` (default),
`tag_fn` is called as `tag_fn(sim, lev, tags, time)`; otherwise as `tag_fn(lev, tags, time)`.
"""
struct RegridCallback{F} <: AbstractCallback
    tag_fn::F
    schedule::LingXiaoIO.EventSchedule
    pass_sim::Bool
end

RegridCallback(
    tag_fn::F;
    interval::Int = 10,
    pass_sim::Bool = true,
    schedule::LingXiaoIO.EventSchedule = LingXiaoIO.EventSchedule(; dn = interval),
) where {F} = RegridCallback{F}(tag_fn, schedule, pass_sim)

function (cb::RegridCallback)(sim; force::Bool = false)
    if sim.grid.max_level >= 1 && LingXiaoIO.should_trigger!(cb.schedule, sim.step, sim.t; force = force)
        if cb.pass_sim
            regrid_simulation!(sim, (lev, tags, t) -> cb.tag_fn(sim, lev, tags, t))
        else
            regrid_simulation!(sim, cb.tag_fn)
        end
    end
    return nothing
end
