using Test
using AMReX
using KernelAbstractions
using Serialization
using LingXiaoBoltzX

if AMReX.is_gpu_build() && !haskey(ENV, "LINGXIAO_GPU_PARITY_OUT")
    const _CUDA_MOD = Base.require(Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"))
    _CUDA_MOD.allowscalar(false)
end

if !AMReX.amrex_initialized()
    if AMReX.is_gpu_build()
        AMReX.amrex_init(; arena_init_size = 2 * 1024^3)
    else
        AMReX.amrex_init(false)
    end
end

function _gpu_dump_sim_state(sim; lev::Int = 0, check_species::Int = 1)
    sim.grid.is_gpu && AMReX.sync_julia_stream!()
    L = lev + 1
    out = Dict{String, Any}()
    for (name, mf) in (
            ("Bx", sim.fields.Bx[L]), ("By", sim.fields.By[L]), ("Bz", sim.fields.Bz[L]),
            ("Ex", sim.fields.Ex[L]), ("Ey", sim.fields.Ey[L]), ("Ez", sim.fields.Ez[L]),
            ("n", sim.fields.n[L]), ("ux", sim.fields.ux[L]), ("Pe", sim.fields.Pe[L]),
        )
        hmf = if AMReX.is_device_accessible(mf)
            AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf; nghost = 0), mf; nghost = 0, sync = true)
        else
            mf
        end
        vals = Float64[]
        AMReX.each_fab(hmf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx, c in 1:sim.fields.n_nodes
                push!(vals, arr[i, j, k, c])
            end
        end
        out[name] = vals
    end
    ps = sim.multispecies === nothing ? sim.phase[L] : sim.multispecies.phases[check_species][L]
    gids = sort!(collect(keys(ps.patches)))
    n_act_tot = 0
    f_chunks = Array{Float64, 5}[]
    for gid in gids
        p = ps.patches[gid]
        na = p.n_active
        n_act_tot += na
        if na > 0
            push!(f_chunks, Float64.(Array(@view(p.f[:, :, :, :, 1:na]))))
        end
    end
    out["n_active"] = n_act_tot
    out["f"] = isempty(f_chunks) ? Array{Float64, 5}(undef, 0, 0, 0, 0, 0) : cat(f_chunks...; dims = 5)
    diag = compute_diagnostics(sim; lev = lev)
    out["diag"] = (
        diag.mass, diag.momentum[1], diag.momentum[2], diag.momentum[3],
        diag.kinetic_energy, diag.magnetic_energy, diag.electric_energy,
        diag.f_min, diag.f_max,
    )
    return out
end

function _run_parity_suite()
    res = Dict{String, Any}()
    vb3 = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
    vb4 = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))

    # 1. Core 1D3V / 2D3V / 3D3V, low-storage RK2, Float32
    s1 = Simulation(; dim = 1, N_cells = (16,), x_bounds = ((0.0, 4.0),), Nv = (6, 6, 6), P = 4, Bx0 = 1.0, max_grid_size = 8, n_subcycles = 20, use_limiter = true)
    init_alfven_wave_1d!(s1; dB = 0.1, vth = 0.5)
    step!(s1; dt = 0.01); step!(s1; dt = 0.01)
    res["1d_alfven"] = _gpu_dump_sim_state(s1)

    s1_rk2 = Simulation(; dim = 1, N_cells = (16,), x_bounds = ((0.0, 4.0),), Nv = (6, 6, 6), P = 4, Bx0 = 1.0, max_grid_size = 8, n_subcycles = 20, stepper = :lowstorage_rk2, use_limiter = true)
    init_alfven_wave_1d!(s1_rk2; dB = 0.1, vth = 0.5)
    step!(s1_rk2; dt = 0.01); step!(s1_rk2; dt = 0.01)
    res["1d_lowstorage_rk2"] = _gpu_dump_sim_state(s1_rk2)

    s1_f32 = Simulation(; dim = 1, N_cells = (12,), x_bounds = ((0.0, 4.0),), Nv = (4, 4, 4), v_bounds = vb4, P = 3, FT = Float32, Bx0 = 1.0, max_grid_size = 12, n_subcycles = 12, use_limiter = true)
    init_alfven_wave_1d!(s1_f32; dB = 0.08, vth = 0.5)
    step!(s1_f32; dt = 0.005)
    res["1d_f32"] = _gpu_dump_sim_state(s1_f32)

    s2_f32 = Simulation(; dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 3, FT = Float32, max_grid_size = 4, n_subcycles = 4, use_limiter = true)
    init_alfven_wave_2d!(s2_f32; Bx0 = 1.0, dB = 0.05, vth = 0.5)
    step!(s2_f32; dt = 0.005)
    res["2d_f32"] = _gpu_dump_sim_state(s2_f32)

    s3_f32 = Simulation(; dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 4.0), (0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 2, FT = Float32, max_grid_size = 4, n_subcycles = 2, use_limiter = true)
    init_alfven_wave_3d!(s3_f32; Bx0 = 1.0, dB = 0.05, vth = 0.5)
    step!(s3_f32; dt = 0.005)
    res["3d_f32"] = _gpu_dump_sim_state(s3_f32)

    s2_f32_sp = Simulation(; dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 2, FT = Float32, sparse = true, adapt_sparse = true, f_spawn = 1.0e-5, f_prune = 1.0e-7, limiter_mode = :moment_preserving, use_limiter = true, max_grid_size = 4, n_subcycles = 4)
    init_alfven_wave_2d!(s2_f32_sp; Bx0 = 1.0, dB = 0.05, vth = 0.5)
    step!(s2_f32_sp; dt = 0.005)
    res["2d_f32_sparse"] = _gpu_dump_sim_state(s2_f32_sp)

    s2 = Simulation(; dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 3, max_grid_size = 4, n_subcycles = 4, use_limiter = true)
    init_alfven_wave_2d!(s2; Bx0 = 1.0, dB = 0.05, vth = 0.5)
    step!(s2; dt = 0.01)
    res["2d_alfven"] = _gpu_dump_sim_state(s2)

    s3 = Simulation(; dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 4.0), (0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 2, max_grid_size = 4, n_subcycles = 2, use_limiter = true)
    init_alfven_wave_3d!(s3; Bx0 = 1.0, dB = 0.05, vth = 0.5)
    step!(s3; dt = 0.005)
    res["3d_alfven"] = _gpu_dump_sim_state(s3)

    # 2. Sparse adapt (spawn + prune), all limiters, all 5 electron closures, implicit midpoint, Poisson & QN
    for (tag, kw) in (
            ("closure_iso", (; electron_model = :isothermal, Te = 0.5)),
            ("closure_ad", (; electron_model = :adiabatic, Te = 0.5, gamma_e = 5.0 / 3.0)),
            ("closure_pe", (; electron_model = :pe, Te = 0.5)),
            ("closure_cgl", (; electron_model = :cgl, Te = 0.5, cgl_isotropization_rate = 1.0)),
            ("closure_in", (; electron_model = :inertial, electron_mass = 0.05, Te = 0.5)),
            ("impl_mid", (; field_solver = :implicit_midpoint, Te = 0.5)),
            ("lim_zs", (; limiter_mode = :zhang_shu, use_limiter = true)),
            ("lim_sub", (; limiter_mode = :subcell, use_limiter = true)),
            ("lim_mp_sparse", (; sparse = true, adapt_sparse = true, f_spawn = 1.0e-5, f_prune = 1.0e-7, limiter_mode = :moment_preserving, use_limiter = true)),
            ("poisson_1d", (; stepper = :poisson_rk2, use_limiter = true)),
            ("qn_1d", (; stepper = :quasineutral, electron_mass = 1.0e-3, nu_en = 1.0, Te = 0.5)),
        )
        s = Simulation(; dim = 1, N_cells = (8,), x_bounds = ((0.0, 4.0),), Nv = (6, 6, 6), v_bounds = vb4, P = 3, Bx0 = 1.0, max_grid_size = 8, n_subcycles = 4, kw...)
        init_alfven_wave_1d!(s; dB = 0.1, vth = 0.5)
        step!(s; dt = 0.005)
        res[tag] = _gpu_dump_sim_state(s)
    end

    # 2D Poisson solvers: amrex_mlmg and dg_krylov
    for pm in (:amrex_mlmg, :dg_krylov)
        sp2 = Simulation(; dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 3, poisson_method = pm, stepper = :poisson_rk2)
        init_maxwellian!(sp2; n_fn = (x, y, z) -> 1.0 + 0.1 * sin(2pi * x / 4.0) * cos(2pi * y / 4.0), vth = 0.5)
        step!(sp2; dt = 0.005)
        res["poisson_2d_$(pm)"] = _gpu_dump_sim_state(sp2)
    end

    # 3. Dipole background field + non-periodic inflow/outflow BCs
    bcs_np = DomainBoundaries(
        (
            FaceBC(:inflow; n_sw = 1.0, u_sw = (0.3, 0.0, 0.0), vth_sw = 0.6, B_sw = (0.0, 0.0, 0.2)),
            FaceBC(:outflow),
            FaceBC(:reflecting),
            FaceBC(:conducting_wall),
            FaceBC(:periodic),
            FaceBC(:periodic),
        )
    )
    dip2 = DipoleField(; center = (2.0, 2.0, 0.0), moment = (0.0, 0.0, -1.5), core_radius = 0.5)
    s_np = Simulation(; dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 3, periodic = (false, false), bcs = bcs_np, background_field = dip2, max_grid_size = 4, n_subcycles = 4)
    init_maxwellian!(s_np; n_fn = (x, y, z) -> 1.0, u_fn = (x, y, z) -> (0.3, 0.0, 0.0), vth = 0.6)
    step!(s_np; dt = 0.002)
    res["2d_dipole_nonper"] = _gpu_dump_sim_state(s_np)

    # 4. All 4 collision operators (BGK + ETD2RK, Dougherty, Coulomb multispecies, IonNeutralSource)
    s_bgk = Simulation(; dim = 1, N_cells = (8,), x_bounds = ((0.0, 4.0),), Nv = (6, 6, 6), v_bounds = vb4, P = 3, Bx0 = 1.0, n_subcycles = 2, collisions = BGKCollisionOperator(; nu = 4.0, Tn = 0.3, un = (0.1, 0.0, 0.0)))
    init_maxwellian!(s_bgk; u_fn = (x, y, z) -> (0.4, 0.0, 0.0), vth = 0.5)
    step!(s_bgk; dt = 0.005)
    res["col_bgk"] = _gpu_dump_sim_state(s_bgk)

    # Standalone BGK ETD2RK stages 1 & 2
    s_etd = Simulation(; dim = 1, N_cells = (4,), x_bounds = ((0.0, 2.0),), Nv = (6, 6, 6), v_bounds = vb4, P = 3)
    init_maxwellian!(s_etd; u_fn = (x, y, z) -> (0.3, 0.0, 0.0), vth = 0.5)
    op_etd = BGKCollisionOperator(; nu = 10.0, Tn = 0.25, un = (0.0, 0.0, 0.0))
    ps_e = s_etd.phase[1]; p_e = ps_e.patch_list[1]
    copyto!(p_e.f0, p_e.f); copyto!(p_e.rhs, p_e.f)
    bgk_etd2rk_stage1!(ps_e, op_etd, s_etd.basis_v, s_etd.grid, 0.05)
    bgk_etd2rk_stage2!(ps_e, op_etd, s_etd.basis_v, s_etd.grid, 0.05)
    res["col_bgk_etd2rk"] = _gpu_dump_sim_state(s_etd)

    s_dg = Simulation(; dim = 1, N_cells = (6,), x_bounds = ((0.0, 3.0),), Nv = (6, 6, 6), v_bounds = vb4, P = 3, Bx0 = 1.0, n_subcycles = 2, collisions = DoughertyCollisionOperator(; nu = 1.5, conservative = true))
    init_maxwellian!(s_dg; u_fn = (x, y, z) -> (0.2, -0.1, 0.0), vth = 0.6)
    step!(s_dg; dt = 0.005)
    res["col_dougherty"] = _gpu_dump_sim_state(s_dg)

    s_coul = Simulation(;
        dim = 1, N_cells = (4,), x_bounds = ((0.0, 2.0),), Nv = (4, 4, 4), v_bounds = vb4, P = 2,
        species = [IonSpecies(:p, 1.0, 1.0, 1.0), IonSpecies(:a, 0.5, 2.0, 4.0)],
        collisions = CoulombCollisionOperator(; nu_scale = 0.25, lnΛ = 4.0, v_cutoff = 0.5, n_sub = 1),
        n_subcycles = 2,
    )
    init_maxwellian!(s_coul; vth = 0.6)
    step!(s_coul; dt = 0.002)
    res["col_coulomb_sp1"] = _gpu_dump_sim_state(s_coul; check_species = 1)
    res["col_coulomb_sp2"] = _gpu_dump_sim_state(s_coul; check_species = 2)

    s_ion = Simulation(; dim = 1, N_cells = (6,), x_bounds = ((0.0, 3.0),), Nv = (4, 4, 4), v_bounds = vb4, P = 3, ion_source = IonNeutralSource(; photoionization_rate = 0.2, charge_exchange_rate = 0.5, Tn = 0.25), n_subcycles = 2)
    init_maxwellian!(s_ion; u_fn = (x, y, z) -> (0.2, 0.0, 0.0), vth = 0.5)
    step!(s_ion; dt = 0.005)
    res["col_ion_source"] = _gpu_dump_sim_state(s_ion)

    # 5. Obstacles (:conducting/:absorbing, :insulating/:thermal, :specular)
    obs_cond = SphericalObstacle(; center = (2.0, 2.0, 0.0), radius = 0.8, particle_bc = :absorbing, field_bc = :conducting)
    s_o1 = Simulation(; dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 3, obstacle = obs_cond, n_subcycles = 2)
    init_maxwellian!(s_o1; u_fn = (x, y, z) -> (0.2, 0.0, 0.0), vth = 0.5)
    step!(s_o1; dt = 0.002)
    res["obs_cond_abs"] = _gpu_dump_sim_state(s_o1)

    obs_ins = SphericalObstacle(; center = (2.05, 1.95, 0.0), radius = 0.8, particle_bc = :thermal, field_bc = :insulating, surface_temp = 0.3)
    s_o2 = Simulation(; dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 2, obstacle = obs_ins, n_subcycles = 2)
    init_maxwellian!(s_o2; u_fn = (x, y, z) -> (0.2, 0.0, 0.0), vth = 0.5)
    step!(s_o2; dt = 0.002)
    res["obs_ins_therm"] = _gpu_dump_sim_state(s_o2)

    obs_spec = SphericalObstacle(; center = (2.0, 2.0, 0.0), radius = 0.8, particle_bc = :specular, field_bc = :conducting)
    s_o3 = Simulation(; dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)), Nv = (4, 4, 4), v_bounds = vb3, P = 2, obstacle = obs_spec)
    init_maxwellian!(s_o3; u_fn = (x, y, z) -> (0.2, 0.0, 0.0), vth = 0.5)
    apply_obstacle_particles!(s_o3.phase[1], obs_spec, s_o3.obstacle_masks[1], s_o3.basis_x, s_o3.basis_v, s_o3.grid, 0)
    compute_moments!(s_o3.fields, s_o3.phase[1], s_o3.basis_v, s_o3.grid; n_floor = s_o3.n_floor)
    res["obs_specular"] = _gpu_dump_sim_state(s_o3)

    # 6. 3D Ionosphere Coupling (:absorbing and :ionosphere injection + fields + update_ionosphere!)
    dip_i = DipoleField(; center = (5.0, 5.0, 5.0), moment = (0.0, 0.0, -5.0), core_radius = 0.5)
    cfg_inj = IonosphereConfig(;
        center = (5.0, 5.0, 5.0), r_ib = 2.2, r_iono = 1.0, r_core = 0.5,
        dipole_moment = (0.0, 0.0, -5.0), n_theta_hem = 13, n_phi = 24,
        conductance = UniformConductance(5.0, 0.0),
        omega_corot = (0.0, 0.0, 0.08),
        particle_bc = :ionosphere, n_ib = 2.0, T_ib = 0.4,
    )
    s_iono = Simulation(; dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0)), Nv = (4, 4, 4), v_bounds = vb4, P = 3, Pv = 2, periodic = (false, false, false), background_field = dip_i, ionosphere = cfg_inj, n_subcycles = 2)
    init_maxwellian!(s_iono; vth = 0.6, B_fn = (x, y, z) -> (-0.25 * cos(0.7 * (y - 5.0)) * exp(-0.1 * ((x - 5.0)^2 + (y - 5.0)^2)), 0.0, 0.0))
    update_ionosphere!(s_iono.ionosphere, s_iono.fields, s_iono.basis_f64, s_iono.grid, 0.0)
    apply_ionosphere_particles_3d!(s_iono.phase[1], s_iono.ionosphere, s_iono.basis_x, s_iono.basis_v, s_iono.grid, 0)
    apply_ionosphere_fields_3d!(s_iono.fields, s_iono.ionosphere, s_iono.basis_f64, s_iono.grid, 0)
    compute_moments!(s_iono.fields, s_iono.phase[1], s_iono.basis_v, s_iono.grid; n_floor = s_iono.n_floor)
    res["iono_3d"] = _gpu_dump_sim_state(s_iono)

    # 7. CFL Alleviation steppers (:boris_strang, :lts, :imex_ark2 gmres)
    for (tag, st) in (("cfl_boris", :boris_strang), ("cfl_lts", :lts), ("cfl_imex", :imex_ark2))
        s_cfl = Simulation(; dim = 1, N_cells = (6,), x_bounds = ((0.0, 3.0),), Nv = (4, 4, 4), v_bounds = vb4, P = 3, Bx0 = 1.5, stepper = st, r_core = 1.5, n_subcycles = 4)
        init_alfven_wave_1d!(s_cfl; dB = 0.08, vth = 0.5)
        step!(s_cfl; dt = 0.005)
        res[tag] = _gpu_dump_sim_state(s_cfl)
    end

    # 8. 2-level AMR + subcycling + regrid
    s_amr = Simulation(;
        dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 4.0), (0.0, 4.0)),
        Nv = (4, 4, 4), v_bounds = vb3, P = 2, Pv = 2,
        max_level = 1, refine_boxes = [(1.0, 1.0, 0.0, 3.0, 3.0, 1.0)],
        amr_subcycle = true, n_subcycles = 2,
    )
    init_maxwellian!(s_amr; n_fn = (x, y, z) -> 1.0 + 0.2 * exp(-((x - 2.0)^2 + (y - 2.0)^2)), B_fn = (x, y, z) -> (0.5, 0.05 * sin(2pi * x / 4.0), 0.0), vth = 0.6)
    step!(s_amr; dt = 0.002)
    res["amr_lev0"] = _gpu_dump_sim_state(s_amr; lev = 0)
    res["amr_lev1"] = _gpu_dump_sim_state(s_amr; lev = 1)
    regrid_simulation!(s_amr, (lev, tags, t) -> tag_by_density_gradient!(s_amr, lev, tags; threshold = 0.5, relative = true))
    step!(s_amr; dt = 0.002)
    res["amr_regrid_lev0"] = _gpu_dump_sim_state(s_amr; lev = 0)

    # 9. Checkpoint / restart + Plotfile / VTK VDF I/O
    mktempdir() do tmpd
        ckpt_dir = joinpath(tmpd, "ckpt")
        save_checkpoint(ckpt_dir, s1)
        s1_re = Simulation(; dim = 1, N_cells = (16,), x_bounds = ((0.0, 4.0),), Nv = (6, 6, 6), P = 4, Bx0 = 1.0, max_grid_size = 8, n_subcycles = 20, use_limiter = true)
        load_checkpoint!(ckpt_dir, s1_re)
        res["ckpt_roundtrip"] = _gpu_dump_sim_state(s1_re)
        plt_out = write_dg_plotfile(joinpath(tmpd, "plt_0000"), s1)
        @assert isdir(plt_out)
        vtr_out = write_vtk_vdf(joinpath(tmpd, "vdf"), s1)
        @assert isfile(vtr_out)
    end

    return res
end

if haskey(ENV, "LINGXIAO_GPU_PARITY_OUT")
    out_path = ENV["LINGXIAO_GPU_PARITY_OUT"]
    res = _run_parity_suite()
    open(out_path, "w") do io
        serialize(io, res)
    end
elseif AMReX.is_gpu_build()
    @testset "LingXiaoBoltzX NVIDIA GPU vs CPU Parity" begin
        gpu_res = _run_parity_suite()
        cpu_res = if haskey(ENV, "LINGXIAO_GPU_PARITY_REF")
            open(deserialize, ENV["LINGXIAO_GPU_PARITY_REF"])
        else
            ref_file = tempname() * ".jls"
            clean_env = copy(ENV)
            for k in collect(keys(clean_env))
                if startswith(k, "PMIX_") || startswith(k, "OMPI_") || startswith(k, "PMI_") || k == "LINGXIAO_GPU_PARITY_IN"
                    delete!(clean_env, k)
                end
            end
            clean_env["LINGXIAO_GPU_PARITY_OUT"] = ref_file
            clean_env["JULIA_NUM_PRECOMPILE_TASKS"] = "2"
            clean_env["OMP_NUM_THREADS"] = "1"
            clean_env["OPENBLAS_NUM_THREADS"] = "1"
            pkg_root = dirname(@__DIR__)
            run(setenv(`$(Base.julia_cmd()) --project=$pkg_root $(@__FILE__)`, clean_env))
            res_tmp = open(deserialize, ref_file)
            rm(ref_file; force = true)
            res_tmp
        end

        for tag in sort!(collect(keys(gpu_res)))
            g = gpu_res[tag]; c = cpu_res[tag]
            is_f32 = endswith(tag, "_f32") || occursin("_f32_", tag)
            rtol_val = is_f32 ? 1.0e-5 : (startswith(tag, "cfl_imex") || tag == "iono_3d" ? 1.0e-7 : 1.0e-11)
            atol_val = is_f32 ? 1.0e-5 : (startswith(tag, "cfl_imex") || tag == "iono_3d" ? 1.0e-8 : 1.0e-12)
            @testset "$tag" begin
                @test g["n_active"] == c["n_active"]
                for k in ("Bx", "By", "Bz", "Ex", "Ey", "Ez", "n", "ux", "Pe", "f")
                    gv = g[k]; cv = c[k]
                    ok = isapprox(gv, cv; rtol = rtol_val, atol = atol_val)
                    if !ok
                        @warn "GPU/CPU mismatch" tag = tag field = k maxabs = maximum(abs.(gv .- cv))
                    end
                    @test ok
                end
                for idx in 1:9
                    @test isapprox(g["diag"][idx], c["diag"][idx]; rtol = rtol_val, atol = atol_val)
                end
            end
        end
    end
end
