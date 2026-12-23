# ==============================================================================
# Portable GPU Kernels for Fields, SBP Derivatives, Closures, Boundaries & Poisson
# ==============================================================================

@inline _gpu_backend_from_grid(grid::DGGrid) = grid.is_gpu ? cuda_backend() : KernelAbstractions.CPU()

const _MF_FLAT_OFFSETS_CACHE = WeakKeyDict{Any, Any}()

function _gpu_mf_flat_offsets(mf::AMReX.JlMultiFabAllocated, backend)
    cached = get(_MF_FLAT_OFFSETS_CACHE, mf, nothing)
    cached !== nothing && return cached::Tuple{Any, Int}
    offs = Int[]
    tot = 0
    AMReX.each_fab(mf) do _, vbx, _
        rx, ry, rz = AMReX.bounds(vbx)
        push!(offs, tot)
        tot += length(rx) * length(ry) * length(rz)
    end
    dev_offs = Adapt.adapt(backend, offs)
    val = (dev_offs, tot)
    _MF_FLAT_OFFSETS_CACHE[mf] = val
    return val
end

@kernel function _gpu_mf_to_vec_kernel!(
        v, @Const(mf_d), @Const(cell_offsets), nn::Int, comp_offset::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = mf_d.n_fabs
        if n_fabs > 0
            mnz = mf_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = mf_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    arr = e.arr
                    ic_glob = cell_offsets[fab] + (i0 - 1) + nx * ((j0 - 1) + ny * k_loc)
                    base = comp_offset + ic_glob * nn
                    for c in 1:nn
                        v[base + c] = arr[i, j, k, c]
                    end
                end
            end
        end
    end
end

@kernel function _gpu_vec_to_mf_kernel!(
        @Const(mf_d), @Const(v), @Const(cell_offsets), nn::Int, comp_offset::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = mf_d.n_fabs
        if n_fabs > 0
            mnz = mf_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = mf_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    arr = e.arr
                    ic_glob = cell_offsets[fab] + (i0 - 1) + nx * ((j0 - 1) + ny * k_loc)
                    base = comp_offset + ic_glob * nn
                    for c in 1:nn
                        arr[i, j, k, c] = v[base + c]
                    end
                end
            end
        end
    end
end

function _gpu_mf_to_vec!(v, mf::AMReX.JlMultiFabAllocated, nn::Int, backend; comp_offset::Int = 0)
    desc = _mf_desc(mf)
    n_fabs = desc.n_fabs
    n_fabs == 0 && return v
    dev_offs, _ = _gpu_mf_flat_offsets(mf, backend)
    mx, my, mz = _mf_max_fab_dims(mf)
    _gpu_mf_to_vec_kernel!(backend, _choose_wg(mx, my, mz))(
        v, desc, dev_offs, nn, comp_offset;
        ndrange = (mx, my, mz * n_fabs),
    )
    return v
end

function _gpu_vec_to_mf!(mf::AMReX.JlMultiFabAllocated, v, nn::Int, backend; comp_offset::Int = 0)
    desc = _mf_desc(mf)
    n_fabs = desc.n_fabs
    n_fabs == 0 && return mf
    dev_offs, _ = _gpu_mf_flat_offsets(mf, backend)
    mx, my, mz = _mf_max_fab_dims(mf)
    _gpu_vec_to_mf_kernel!(backend, _choose_wg(mx, my, mz))(
        desc, v, dev_offs, nn, comp_offset;
        ndrange = (mx, my, mz * n_fabs),
    )
    return mf
end

# ------------------------------------------------------------------------------
# Guard-Cell Fill & Non-Periodic Physical Ghost Reflection
# ------------------------------------------------------------------------------

@kernel function _gpu_fill_face_ghosts_kernel!(
        @Const(mf_d),
        xlo::Int, xhi::Int, ylo::Int, yhi::Int, zlo::Int, zhi::Int,
        P::Int, ::Val{ND}, is_per::NTuple{3, Bool}, sign_bc::Float64,
    ) where {ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = mf_d.n_fabs
        if n_fabs > 0
            mnz = mf_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = mf_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    arr = e.arr
                    if !is_per[1]
                        if i == xlo
                            if ND == 1
                                arr[xlo - 1, j, k, P] = sign_bc * arr[xlo, j, k, 1]
                            elseif ND == 2
                                for ay in 1:P
                                    arr[xlo - 1, j, k, node_index_2d(P, ay, P)] = sign_bc * arr[xlo, j, k, node_index_2d(1, ay, P)]
                                end
                            else
                                for az in 1:P, ay in 1:P
                                    arr[xlo - 1, j, k, node_index_3d(P, ay, az, P)] = sign_bc * arr[xlo, j, k, node_index_3d(1, ay, az, P)]
                                end
                            end
                        end
                        if i == xhi
                            if ND == 1
                                arr[xhi + 1, j, k, 1] = sign_bc * arr[xhi, j, k, P]
                            elseif ND == 2
                                for ay in 1:P
                                    arr[xhi + 1, j, k, node_index_2d(1, ay, P)] = sign_bc * arr[xhi, j, k, node_index_2d(P, ay, P)]
                                end
                            else
                                for az in 1:P, ay in 1:P
                                    arr[xhi + 1, j, k, node_index_3d(1, ay, az, P)] = sign_bc * arr[xhi, j, k, node_index_3d(P, ay, az, P)]
                                end
                            end
                        end
                    end
                    if ND >= 2 && !is_per[2]
                        if j == ylo
                            if ND == 2
                                for ax in 1:P
                                    arr[i, ylo - 1, k, node_index_2d(ax, P, P)] = sign_bc * arr[i, ylo, k, node_index_2d(ax, 1, P)]
                                end
                            else
                                for az in 1:P, ax in 1:P
                                    arr[i, ylo - 1, k, node_index_3d(ax, P, az, P)] = sign_bc * arr[i, ylo, k, node_index_3d(ax, 1, az, P)]
                                end
                            end
                        end
                        if j == yhi
                            if ND == 2
                                for ax in 1:P
                                    arr[i, yhi + 1, k, node_index_2d(ax, 1, P)] = sign_bc * arr[i, yhi, k, node_index_2d(ax, P, P)]
                                end
                            else
                                for az in 1:P, ax in 1:P
                                    arr[i, yhi + 1, k, node_index_3d(ax, 1, az, P)] = sign_bc * arr[i, yhi, k, node_index_3d(ax, P, az, P)]
                                end
                            end
                        end
                    end
                    if ND >= 3 && !is_per[3]
                        if k == zlo
                            for ay in 1:P, ax in 1:P
                                arr[i, j, zlo - 1, node_index_3d(ax, ay, P, P)] = sign_bc * arr[i, j, zlo, node_index_3d(ax, ay, 1, P)]
                            end
                        end
                        if k == zhi
                            for ay in 1:P, ax in 1:P
                                arr[i, j, zhi + 1, node_index_3d(ax, ay, 1, P)] = sign_bc * arr[i, j, zhi, node_index_3d(ax, ay, P, P)]
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_fill_field_ghosts!(
        mf::AMReX.JlMultiFab,
        geom::AMReX.JlGeometry,
        P::Int,
        ::Val{ND};
        is_periodic::NTuple{3, Bool} = (true, true, true),
        bc_type::Symbol = :outflow,
    ) where {ND}
    AMReX.with_julia_stream(; sync_on_exit = false) do
        AMReX.fill_boundary!(mf, geom)
        all_per = is_periodic[1] && (ND < 2 || is_periodic[2]) && (ND < 3 || is_periodic[3])
        all_per && return nothing

        dom = AMReX.domain(geom)
        drx, dry, drz = AMReX.bounds(dom)
        xlo, xhi = first(drx), last(drx)
        ylo, yhi = first(dry), last(dry)
        zlo, zhi = first(drz), last(drz)
        sign_bc = bc_type === :reflect_odd ? -1.0 : 1.0

        desc = _mf_desc(mf)
        n_fabs = desc.n_fabs
        n_fabs == 0 && return nothing
        mx, my, mz = _mf_max_fab_dims(mf)
        b = cuda_backend()
        _gpu_fill_face_ghosts_kernel!(b, _choose_wg(mx, my, mz))(
            desc, xlo, xhi, ylo, yhi, zlo, zhi, P, Val(ND), is_periodic, sign_bc;
            ndrange = (mx, my, mz * n_fabs),
        )
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Background Magnetic Field Evaluation (DipoleField, LineDipole2D, Uniform)
# ------------------------------------------------------------------------------

@kernel function _gpu_fill_background_field_kernel!(
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        bg, ξx::SVector{P, Float64},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        nn::Int, ::Val{ND}, ::Val{P},
    ) where {ND, P}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = b0x_d.n_fabs
        if n_fabs > 0
            mnz = b0x_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = b0x_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    b0x = e.arr
                    b0y = b0y_d.entries[fab].arr
                    b0z = b0z_d.entries[fab].arr
                    for sp in 1:nn
                        x, y, z = _spatial_coords_of_node(i, j, k, sp, P, ξx, plo, dx, Val(ND))
                        b0 = evaluate_background_field(bg, x, y, z)
                        b0x[i, j, k, sp] = b0[1]
                        b0y[i, j, k, sp] = b0[2]
                        b0z[i, j, k, sp] = b0[3]
                    end
                end
            end
        end
    end
end

function _gpu_fill_background_field!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        bg::AbstractBackgroundField,
    ) where {ND, P}
    ξx = basis.ξ
    nn = fields.n_nodes
    b = _gpu_backend_from_grid(grid)
    _with_gpu_stream(grid; sync_on_exit = true) do
        for lev in 0:finest_level(grid)
            L = lev + 1
            geom = AMReX.geometry(grid, lev)
            plo = Float64.(AMReX.prob_lo_tuple(geom))
            dx = Float64.(AMReX.cell_sizes(geom))
            b0x_d = _mf_desc(fields.B0x[L])
            n_fabs = b0x_d.n_fabs
            n_fabs == 0 && continue
            mx, my, mz = _mf_max_fab_dims(fields.B0x[L])
            _gpu_fill_background_field_kernel!(b, _choose_wg(mx, my, mz))(
                b0x_d, _mf_desc(fields.B0y[L]), _mf_desc(fields.B0z[L]),
                bg, ξx, plo, dx, nn, Val(ND), Val(P);
                ndrange = (mx, my, mz * n_fabs),
            )
        end
    end
    fields.has_B0 = true
    return fields
end

# ------------------------------------------------------------------------------
# Strong-Form SBP-SAT DG Spatial Derivative on Device MultiFabs
# ------------------------------------------------------------------------------

@kernel function _gpu_sbp_deriv_kernel!(
        @Const(d_d), @Const(u_d),
        D::SMatrix{P, P, Float64}, winv1::Float64, winvP::Float64, factor::Float64,
        ::Val{ND}, ::Val{AX}, ::Val{P},
    ) where {ND, AX, P}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = d_d.n_fabs
        if n_fabs > 0
            mnz = d_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e_d = d_d.entries[fab]
                nx = Int(e_d.valid_dims[1]); ny = Int(e_d.valid_dims[2]); nz = Int(e_d.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e_d.valid_lo[1]) + i0 - 1
                    j = Int(e_d.valid_lo[2]) + j0 - 1
                    k = Int(e_d.valid_lo[3]) + k_loc
                    d_arr = e_d.arr
                    u_arr = u_d.entries[fab].arr

                    if ND == 1
                        u1 = u_arr[i, j, k, 1]
                        uP = u_arr[i, j, k, P]
                        sat1 = -0.5 * (u_arr[i - 1, j, k, P] - u1) * winv1
                        satP = 0.5 * (u_arr[i + 1, j, k, 1] - uP) * winvP
                        for a in 1:P
                            vol = 0.0
                            for m in 1:P
                                vol += D[a, m] * u_arr[i, j, k, m]
                            end
                            sat = a == 1 ? sat1 : (a == P ? satP : 0.0)
                            d_arr[i, j, k, a] = factor * (vol + sat)
                        end
                    elseif ND == 2 && AX == 1
                        for ay in 1:P
                            base = P * (ay - 1)
                            u1 = u_arr[i, j, k, 1 + base]
                            uP = u_arr[i, j, k, P + base]
                            sat1 = -0.5 * (u_arr[i - 1, j, k, P + base] - u1) * winv1
                            satP = 0.5 * (u_arr[i + 1, j, k, 1 + base] - uP) * winvP
                            for ax in 1:P
                                vol = 0.0
                                for m in 1:P
                                    vol += D[ax, m] * u_arr[i, j, k, m + base]
                                end
                                sat = ax == 1 ? sat1 : (ax == P ? satP : 0.0)
                                d_arr[i, j, k, ax + base] = factor * (vol + sat)
                            end
                        end
                    elseif ND == 2 && AX == 2
                        for ax in 1:P
                            u1 = u_arr[i, j, k, node_index_2d(ax, 1, P)]
                            uP = u_arr[i, j, k, node_index_2d(ax, P, P)]
                            sat1 = -0.5 * (u_arr[i, j - 1, k, node_index_2d(ax, P, P)] - u1) * winv1
                            satP = 0.5 * (u_arr[i, j + 1, k, node_index_2d(ax, 1, P)] - uP) * winvP
                            for ay in 1:P
                                vol = 0.0
                                for m in 1:P
                                    vol += D[ay, m] * u_arr[i, j, k, node_index_2d(ax, m, P)]
                                end
                                sat = ay == 1 ? sat1 : (ay == P ? satP : 0.0)
                                d_arr[i, j, k, node_index_2d(ax, ay, P)] = factor * (vol + sat)
                            end
                        end
                    elseif ND == 3 && AX == 1
                        for az in 1:P, ay in 1:P
                            u1 = u_arr[i, j, k, node_index_3d(1, ay, az, P)]
                            uP = u_arr[i, j, k, node_index_3d(P, ay, az, P)]
                            sat1 = -0.5 * (u_arr[i - 1, j, k, node_index_3d(P, ay, az, P)] - u1) * winv1
                            satP = 0.5 * (u_arr[i + 1, j, k, node_index_3d(1, ay, az, P)] - uP) * winvP
                            for ax in 1:P
                                vol = 0.0
                                for m in 1:P
                                    vol += D[ax, m] * u_arr[i, j, k, node_index_3d(m, ay, az, P)]
                                end
                                sat = ax == 1 ? sat1 : (ax == P ? satP : 0.0)
                                d_arr[i, j, k, node_index_3d(ax, ay, az, P)] = factor * (vol + sat)
                            end
                        end
                    elseif ND == 3 && AX == 2
                        for az in 1:P, ax in 1:P
                            u1 = u_arr[i, j, k, node_index_3d(ax, 1, az, P)]
                            uP = u_arr[i, j, k, node_index_3d(ax, P, az, P)]
                            sat1 = -0.5 * (u_arr[i, j - 1, k, node_index_3d(ax, P, az, P)] - u1) * winv1
                            satP = 0.5 * (u_arr[i, j + 1, k, node_index_3d(ax, 1, az, P)] - uP) * winvP
                            for ay in 1:P
                                vol = 0.0
                                for m in 1:P
                                    vol += D[ay, m] * u_arr[i, j, k, node_index_3d(ax, m, az, P)]
                                end
                                sat = ay == 1 ? sat1 : (ay == P ? satP : 0.0)
                                d_arr[i, j, k, node_index_3d(ax, ay, az, P)] = factor * (vol + sat)
                            end
                        end
                    else
                        for ay in 1:P, ax in 1:P
                            u1 = u_arr[i, j, k, node_index_3d(ax, ay, 1, P)]
                            uP = u_arr[i, j, k, node_index_3d(ax, ay, P, P)]
                            sat1 = -0.5 * (u_arr[i, j, k - 1, node_index_3d(ax, ay, P, P)] - u1) * winv1
                            satP = 0.5 * (u_arr[i, j, k + 1, node_index_3d(ax, ay, 1, P)] - uP) * winvP
                            for az in 1:P
                                vol = 0.0
                                for m in 1:P
                                    vol += D[az, m] * u_arr[i, j, k, node_index_3d(ax, ay, m, P)]
                                end
                                sat = az == 1 ? sat1 : (az == P ? satP : 0.0)
                                d_arr[i, j, k, node_index_3d(ax, ay, az, P)] = factor * (vol + sat)
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_spatial_derivative_mf!(
        dU_mf::AMReX.JlMultiFab,
        U_mf::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        geom::AMReX.JlGeometry,
        ::Val{ND},
        ::Val{AX};
        is_periodic::NTuple{3, Bool} = (true, true, true),
        bc_type::Symbol = :outflow,
        fill_ghosts::Bool = true,
    ) where {ND, AX, P}
    AMReX.with_julia_stream(; sync_on_exit = false) do
        if fill_ghosts
            _gpu_fill_field_ghosts!(U_mf, geom, P, Val(ND); is_periodic = is_periodic, bc_type = bc_type)
        end
        inv_h = Float64(AMReX.inv_cell_size(geom, Int32(AX - 1)))
        factor = 2.0 * inv_h
        desc_d = _mf_desc(dU_mf)
        n_fabs = desc_d.n_fabs
        n_fabs == 0 && return nothing
        mx, my, mz = _mf_max_fab_dims(dU_mf)
        b = cuda_backend()
        _gpu_sbp_deriv_kernel!(b, _choose_wg(mx, my, mz))(
            desc_d, _mf_desc(U_mf),
            basis.D, basis.w_inv[1], basis.w_inv[P], factor,
            Val(ND), Val(AX), Val(P);
            ndrange = (mx, my, mz * n_fabs),
        )
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Generalized Ohm's Law, Upwind Dissipation, Dedner GLM & Subcycled SSP-RK3
# ------------------------------------------------------------------------------

@kernel function _gpu_barotropic_pe_kernel!(
        @Const(pe_d), @Const(n_d),
        Te_f::Float64, ge_f::Float64, nf_f::Float64,
        is_adi::Bool, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = pe_d.n_fabs
        if n_fabs > 0
            mnz = pe_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = pe_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    pe_arr = e.arr
                    n_arr = n_d.entries[fab].arr
                    for c in 1:nn
                        nv = max(n_arr[i, j, k, c], nf_f)
                        pe_arr[i, j, k, c] = is_adi ? (Te_f * nv^ge_f) : (Te_f * nv)
                    end
                end
            end
        end
    end
end

@kernel function _gpu_ohm_kernel!(
        @Const(ex_d), @Const(ey_d), @Const(ez_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(n_d), @Const(ux_d), @Const(uy_d), @Const(uz_d),
        @Const(jx_d), @Const(jy_d), @Const(jz_d),
        @Const(dpx_d), @Const(dpy_d), @Const(dpz_d),
        nn::Int, nf_f::Float64, eta_f::Float64, di_scale::Float64, alpha_e::Float64,
        unx::Float64, uny::Float64, unz::Float64,
        has_B0::Bool, has_grad_pe::Bool, use_tikhonov::Bool,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ex_d.n_fabs
        if n_fabs > 0
            mnz = ex_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ex_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    ex_arr = e.arr; ey_arr = ey_d.entries[fab].arr; ez_arr = ez_d.entries[fab].arr
                    bx_arr = bx_d.entries[fab].arr; by_arr = by_d.entries[fab].arr; bz_arr = bz_d.entries[fab].arr
                    b0x_arr = b0x_d.entries[fab].arr; b0y_arr = b0y_d.entries[fab].arr; b0z_arr = b0z_d.entries[fab].arr
                    n_arr = n_d.entries[fab].arr
                    ux_arr = ux_d.entries[fab].arr; uy_arr = uy_d.entries[fab].arr; uz_arr = uz_d.entries[fab].arr
                    jx_arr = jx_d.entries[fab].arr; jy_arr = jy_d.entries[fab].arr; jz_arr = jz_d.entries[fab].arr
                    dpx = dpx_d.entries[fab].arr; dpy = dpy_d.entries[fab].arr; dpz = dpz_d.entries[fab].arr
                    for c in 1:nn
                        nv = n_arr[i, j, k, c]
                        inv_n = use_tikhonov ? (nv > 0.0 ? nv / (nv * nv + nf_f) : 0.0) : inv(max(nv, nf_f))
                        ux = ux_arr[i, j, k, c]; uy = uy_arr[i, j, k, c]; uz = uz_arr[i, j, k, c]
                        bx = has_B0 ? (bx_arr[i, j, k, c] + b0x_arr[i, j, k, c]) : bx_arr[i, j, k, c]
                        by = has_B0 ? (by_arr[i, j, k, c] + b0y_arr[i, j, k, c]) : by_arr[i, j, k, c]
                        bz = has_B0 ? (bz_arr[i, j, k, c] + b0z_arr[i, j, k, c]) : bz_arr[i, j, k, c]
                        jx = jx_arr[i, j, k, c]; jy = jy_arr[i, j, k, c]; jz = jz_arr[i, j, k, c]
                        gx = has_grad_pe ? dpx[i, j, k, c] : 0.0
                        gy = has_grad_pe ? dpy[i, j, k, c] : 0.0
                        gz = has_grad_pe ? dpz[i, j, k, c] : 0.0
                        drag_x = alpha_e > 0.0 ? -alpha_e * ((ux - di_scale * jx * inv_n) - unx) : 0.0
                        drag_y = alpha_e > 0.0 ? -alpha_e * ((uy - di_scale * jy * inv_n) - uny) : 0.0
                        drag_z = alpha_e > 0.0 ? -alpha_e * ((uz - di_scale * jz * inv_n) - unz) : 0.0
                        ex_arr[i, j, k, c] = -(uy * bz - uz * by) + di_scale * (jy * bz - jz * by - gx) * inv_n + eta_f * jx + drag_x
                        ey_arr[i, j, k, c] = -(uz * bx - ux * bz) + di_scale * (jz * bx - jx * bz - gy) * inv_n + eta_f * jy + drag_y
                        ez_arr[i, j, k, c] = -(ux * by - uy * bx) + di_scale * (jx * by - jy * bx - gz) * inv_n + eta_f * jz + drag_z
                    end
                end
            end
        end
    end
end

function _gpu_compute_ohm_electric_field!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int,
        ::Val{EM},
        Te_f::Float64,
        ge_f::Float64,
        me_f::Float64,
        nu_en_f::Float64,
        un::NTuple{3, Float64},
        eta_f::Float64,
        nf_f::Float64,
    ) where {ND, P, EM}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = fields.n_nodes
    has_B0 = fields.has_B0
    b = cuda_backend()

    _with_gpu_stream(grid; sync_on_exit = false) do
        compute_current_density!(fields, basis, grid, lev)

        alpha_e = me_f * nu_en_f
        unx, uny, unz = un[1], un[2], un[3]

        pe_d = _mf_desc(fields.Pe[L])
        n_fabs = pe_d.n_fabs
        mx, my, mz = _mf_max_fab_dims(fields.Pe[L])
        wg = _choose_wg(mx, my, mz)
        ndr = (mx, my, mz * n_fabs)

        has_grad_pe = (EM === :cgl) || (EM === :pe) || (Te_f > 0.0)
        if EM === :cgl
            _gpu_cgl_pressure_divergence!(fields.d1[L], fields.d2[L], fields.d3[L], fields, basis, grid, lev)
        elseif has_grad_pe
            if EM !== :pe && n_fabs > 0
                is_adi = EM === :adiabatic
                _gpu_barotropic_pe_kernel!(b, wg)(
                    pe_d, _mf_desc(fields.n[L]), Te_f, ge_f, nf_f, is_adi, nn;
                    ndrange = ndr,
                )
            end
            _gpu_fill_field_ghosts!(fields.Pe[L], geom, P, Val(ND); is_periodic = per)
            _gpu_spatial_derivative_mf!(fields.d1[L], fields.Pe[L], basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
            if ND >= 2
                _gpu_spatial_derivative_mf!(fields.d2[L], fields.Pe[L], basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
            else
                AMReX.set_val!(fields.d2[L], 0.0)
            end
            if ND >= 3
                _gpu_spatial_derivative_mf!(fields.d3[L], fields.Pe[L], basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
            else
                AMReX.set_val!(fields.d3[L], 0.0)
            end
        end

        if n_fabs > 0
            bx_d = _mf_desc(fields.Bx[L]); by_d = _mf_desc(fields.By[L]); bz_d = _mf_desc(fields.Bz[L])
            b0x_d = has_B0 ? _mf_desc(fields.B0x[L]) : bx_d
            b0y_d = has_B0 ? _mf_desc(fields.B0y[L]) : by_d
            b0z_d = has_B0 ? _mf_desc(fields.B0z[L]) : bz_d
            _gpu_ohm_kernel!(b, wg)(
                _mf_desc(fields.Ex[L]), _mf_desc(fields.Ey[L]), _mf_desc(fields.Ez[L]),
                bx_d, by_d, bz_d, b0x_d, b0y_d, b0z_d,
                _mf_desc(fields.n[L]), _mf_desc(fields.ux[L]), _mf_desc(fields.uy[L]), _mf_desc(fields.uz[L]),
                _mf_desc(fields.Jx[L]), _mf_desc(fields.Jy[L]), _mf_desc(fields.Jz[L]),
                _mf_desc(fields.d1[L]), _mf_desc(fields.d2[L]), _mf_desc(fields.d3[L]),
                nn, nf_f, eta_f, grid.di_scale, alpha_e, unx, uny, unz, has_B0, has_grad_pe, ND >= 2;
                ndrange = ndr,
            )
        end

        if EM === :inertial && me_f > 0.0
            _gpu_apply_inertial_screening!(fields.Ex[L], fields.n[L], basis, grid, lev, me_f; n_floor = nf_f)
            _gpu_apply_inertial_screening!(fields.Ey[L], fields.n[L], basis, grid, lev, me_f; n_floor = nf_f)
            _gpu_apply_inertial_screening!(fields.Ez[L], fields.n[L], basis, grid, lev, me_f; n_floor = nf_f)
        end
    end
    return nothing
end

@kernel function _gpu_upwind_dissipation_kernel!(
        @Const(rb_d), @Const(b_d),
        cx::Float64, cy::Float64, cz::Float64,
        winv1::Float64, winvP::Float64, P::Int, ::Val{ND},
    ) where {ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = rb_d.n_fabs
        if n_fabs > 0
            mnz = rb_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = rb_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    rb = e.arr; ba = b_d.entries[fab].arr
                    if ND == 1
                        rb[i, j, k, 1] += cx * winv1 * (ba[i - 1, j, k, P] - ba[i, j, k, 1])
                        rb[i, j, k, P] += cx * winvP * (ba[i + 1, j, k, 1] - ba[i, j, k, P])
                    elseif ND == 2
                        for a in 1:P
                            idxL = node_index_2d(1, a, P); idxR = node_index_2d(P, a, P)
                            rb[i, j, k, idxL] += cx * winv1 * (ba[i - 1, j, k, idxR] - ba[i, j, k, idxL])
                            rb[i, j, k, idxR] += cx * winvP * (ba[i + 1, j, k, idxL] - ba[i, j, k, idxR])
                            idyL = node_index_2d(a, 1, P); idyR = node_index_2d(a, P, P)
                            rb[i, j, k, idyL] += cy * winv1 * (ba[i, j - 1, k, idyR] - ba[i, j, k, idyL])
                            rb[i, j, k, idyR] += cy * winvP * (ba[i, j + 1, k, idyL] - ba[i, j, k, idyR])
                        end
                    else
                        for b in 1:P, a in 1:P
                            ixL = node_index_3d(1, a, b, P); ixR = node_index_3d(P, a, b, P)
                            rb[i, j, k, ixL] += cx * winv1 * (ba[i - 1, j, k, ixR] - ba[i, j, k, ixL])
                            rb[i, j, k, ixR] += cx * winvP * (ba[i + 1, j, k, ixL] - ba[i, j, k, ixR])
                            iyL = node_index_3d(a, 1, b, P); iyR = node_index_3d(a, P, b, P)
                            rb[i, j, k, iyL] += cy * winv1 * (ba[i, j - 1, k, iyR] - ba[i, j, k, iyL])
                            rb[i, j, k, iyR] += cy * winvP * (ba[i, j + 1, k, iyL] - ba[i, j, k, iyR])
                            izL = node_index_3d(a, b, 1, P); izR = node_index_3d(a, b, P, P)
                            rb[i, j, k, izL] += cz * winv1 * (ba[i, j, k - 1, izR] - ba[i, j, k, izL])
                            rb[i, j, k, izR] += cz * winvP * (ba[i, j, k + 1, izL] - ba[i, j, k, izR])
                        end
                    end
                end
            end
        end
    end
end

function _gpu_add_upwind_dissipation_mf!(
        rB::AMReX.JlMultiFab,
        B::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        geom::AMReX.JlGeometry,
        ::Val{ND},
        alpha_wave::Float64,
        is_periodic::NTuple{3, Bool};
        fill_ghosts::Bool = true,
    ) where {ND, P}
    alpha_wave <= 0.0 && return nothing
    if fill_ghosts
        _gpu_fill_field_ghosts!(B, geom, P, Val(ND); is_periodic = is_periodic)
    end
    desc = _mf_desc(rB)
    desc.n_fabs == 0 && return nothing
    inv_dx = AMReX.inv_cell_sizes(geom)
    cx = alpha_wave * inv_dx[1]
    cy = ND >= 2 ? alpha_wave * inv_dx[2] : 0.0
    cz = ND >= 3 ? alpha_wave * inv_dx[3] : 0.0
    mx, my, mz = _mf_max_fab_dims(rB)
    _gpu_upwind_dissipation_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
        desc, _mf_desc(B), cx, cy, cz, basis.w_inv[1], basis.w_inv[P], P, Val(ND);
        ndrange = (mx, my, mz * desc.n_fabs),
    )
    return nothing
end

@kernel function _gpu_upwind_sensor_kernel!(
        @Const(rbx_d), @Const(rby_d), @Const(rbz_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(n_d), @Const(ux_d), @Const(uy_d), @Const(uz_d),
        @Const(jx_d), @Const(jy_d), @Const(jz_d),
        @Const(pe_d),
        w::SVector{P, Float64}, q::SVector{P, Float64},
        winv1::Float64, winvP::Float64,
        dlo::NTuple{3, Int}, dhi::NTuple{3, Int}, per::NTuple{3, Bool},
        inv_dx::NTuple{3, Float64}, di_scale::Float64,
        Te::Float64, gamma_e::Float64, is_pe::Bool,
        n_floor::Float64, phi_floor::Float64, alpha_w::Float64, has_B0::Bool,
        ::Val{P}, ::Val{ND},
    ) where {P, ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = rby_d.n_fabs
        if n_fabs > 0
            mnz = rby_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = rby_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    rbx_a = rbx_d.entries[fab].arr
                    rby_a = e.arr
                    rbz_a = rbz_d.entries[fab].arr
                    bx_a = bx_d.entries[fab].arr
                    by_a = by_d.entries[fab].arr
                    bz_a = bz_d.entries[fab].arr
                    b0x_a = b0x_d.entries[fab].arr
                    b0y_a = b0y_d.entries[fab].arr
                    b0z_a = b0z_d.entries[fab].arr
                    n_a = n_d.entries[fab].arr
                    ux_a = ux_d.entries[fab].arr
                    uy_a = uy_d.entries[fab].arr
                    uz_a = uz_d.entries[fab].arr
                    jx_a = jx_d.entries[fab].arr
                    jy_a = jy_d.entries[fab].arr
                    jz_a = jz_d.entries[fab].arr
                    pe_a = pe_d.entries[fab].arr

                    px, py, pz = per
                    a_mid = (P + 1) ÷ 2
                    fx = 2.0 * inv_dx[1]
                    invs1 = inv_dx[1]
                    x_hm = px || i > dlo[1]
                    x_hp = px || i < dhi[1]

                    if ND == 1
                        a_elem = _sensor_speed_1d_at(
                            n_a, ux_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                            i, j, k, a_mid, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                        )
                        cpy, phiy = _modal_hi_and_sensor_1d(by_a, i, j, k, w, q, phi_floor)
                        cpz, phiz = _modal_hi_and_sensor_1d(bz_a, i, j, k, w, q, phi_floor)
                        for a in 1:P
                            dby = -(fx * a_elem * phiy) * (cpy * q[a])
                            dbz = -(fx * a_elem * phiz) * (cpz * q[a])
                            if a == 1 && x_hm
                                a_loc = _sensor_speed_1d_at(
                                    n_a, ux_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                    i, j, k, 1, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                )
                                a_ext = _sensor_speed_1d_at(
                                    n_a, ux_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                    i - 1, j, k, P, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                )
                                a_face = max(a_loc, a_ext)
                                _, phiy_ext = _modal_hi_and_sensor_1d(by_a, i - 1, j, k, w, q, phi_floor)
                                _, phiz_ext = _modal_hi_and_sensor_1d(bz_a, i - 1, j, k, w, q, phi_floor)
                                dby += fx * winv1 * 0.5 * a_face * max(phiy, phiy_ext) * (by_a[i - 1, j, k, P] - by_a[i, j, k, 1])
                                dbz += fx * winv1 * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i - 1, j, k, P] - bz_a[i, j, k, 1])
                            elseif a == P && x_hp
                                a_loc = _sensor_speed_1d_at(
                                    n_a, ux_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                    i, j, k, P, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                )
                                a_ext = _sensor_speed_1d_at(
                                    n_a, ux_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                    i + 1, j, k, 1, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                )
                                a_face = max(a_loc, a_ext)
                                _, phiy_ext = _modal_hi_and_sensor_1d(by_a, i + 1, j, k, w, q, phi_floor)
                                _, phiz_ext = _modal_hi_and_sensor_1d(bz_a, i + 1, j, k, w, q, phi_floor)
                                dby += fx * winvP * 0.5 * a_face * max(phiy, phiy_ext) * (by_a[i + 1, j, k, 1] - by_a[i, j, k, P])
                                dbz += fx * winvP * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i + 1, j, k, 1] - bz_a[i, j, k, P])
                            end
                            rby_a[i, j, k, a] += dby
                            rbz_a[i, j, k, a] += dbz
                        end
                    elseif ND == 2
                        invs2 = inv_dx[2]
                        fy = 2.0 * invs2
                        y_hm = py || j > dlo[2]
                        y_hp = py || j < dhi[2]

                        for ay in 1:P
                            cmid = node_index_2d(a_mid, ay, P)
                            a_elem = _sensor_speed_nd_at(
                                n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                i, j, k, cmid, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                            )
                            cpy, phiy = _modal_hi_and_sensor_2d(by_a, i, j, k, w, q, phi_floor, ay, Val(1))
                            cpz, phiz = _modal_hi_and_sensor_2d(bz_a, i, j, k, w, q, phi_floor, ay, Val(1))
                            for ax in 1:P
                                c = node_index_2d(ax, ay, P)
                                dby = -(fx * a_elem * phiy) * (cpy * q[ax])
                                dbz = -(fx * a_elem * phiz) * (cpz * q[ax])
                                if ax == 1 && x_hm
                                    cext = node_index_2d(P, ay, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i - 1, j, k, cext, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phiy_ext = _modal_hi_and_sensor_2d(by_a, i - 1, j, k, w, q, phi_floor, ay, Val(1))
                                    _, phiz_ext = _modal_hi_and_sensor_2d(bz_a, i - 1, j, k, w, q, phi_floor, ay, Val(1))
                                    dby += fx * winv1 * 0.5 * a_face * max(phiy, phiy_ext) * (by_a[i - 1, j, k, cext] - by_a[i, j, k, c])
                                    dbz += fx * winv1 * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i - 1, j, k, cext] - bz_a[i, j, k, c])
                                elseif ax == P && x_hp
                                    cext = node_index_2d(1, ay, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i + 1, j, k, cext, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phiy_ext = _modal_hi_and_sensor_2d(by_a, i + 1, j, k, w, q, phi_floor, ay, Val(1))
                                    _, phiz_ext = _modal_hi_and_sensor_2d(bz_a, i + 1, j, k, w, q, phi_floor, ay, Val(1))
                                    dby += fx * winvP * 0.5 * a_face * max(phiy, phiy_ext) * (by_a[i + 1, j, k, cext] - by_a[i, j, k, c])
                                    dbz += fx * winvP * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i + 1, j, k, cext] - bz_a[i, j, k, c])
                                end
                                rby_a[i, j, k, c] += dby
                                rbz_a[i, j, k, c] += dbz
                            end
                        end

                        for ax in 1:P
                            cmid = node_index_2d(ax, a_mid, P)
                            a_elem = _sensor_speed_nd_at(
                                n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                i, j, k, cmid, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                            )
                            cpx, phix = _modal_hi_and_sensor_2d(bx_a, i, j, k, w, q, phi_floor, ax, Val(2))
                            cpz, phiz = _modal_hi_and_sensor_2d(bz_a, i, j, k, w, q, phi_floor, ax, Val(2))
                            for ay in 1:P
                                c = node_index_2d(ax, ay, P)
                                dbx = -(fy * a_elem * phix) * (cpx * q[ay])
                                dbz = -(fy * a_elem * phiz) * (cpz * q[ay])
                                if ay == 1 && y_hm
                                    cext = node_index_2d(ax, P, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j - 1, k, cext, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phix_ext = _modal_hi_and_sensor_2d(bx_a, i, j - 1, k, w, q, phi_floor, ax, Val(2))
                                    _, phiz_ext = _modal_hi_and_sensor_2d(bz_a, i, j - 1, k, w, q, phi_floor, ax, Val(2))
                                    dbx += fy * winv1 * 0.5 * a_face * max(phix, phix_ext) * (bx_a[i, j - 1, k, cext] - bx_a[i, j, k, c])
                                    dbz += fy * winv1 * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i, j - 1, k, cext] - bz_a[i, j, k, c])
                                elseif ay == P && y_hp
                                    cext = node_index_2d(ax, 1, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j + 1, k, cext, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phix_ext = _modal_hi_and_sensor_2d(bx_a, i, j + 1, k, w, q, phi_floor, ax, Val(2))
                                    _, phiz_ext = _modal_hi_and_sensor_2d(bz_a, i, j + 1, k, w, q, phi_floor, ax, Val(2))
                                    dbx += fy * winvP * 0.5 * a_face * max(phix, phix_ext) * (bx_a[i, j + 1, k, cext] - bx_a[i, j, k, c])
                                    dbz += fy * winvP * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i, j + 1, k, cext] - bz_a[i, j, k, c])
                                end
                                rbx_a[i, j, k, c] += dbx
                                rbz_a[i, j, k, c] += dbz
                            end
                        end
                    else
                        invs2, invs3 = inv_dx[2], inv_dx[3]
                        fy = 2.0 * invs2; fz = 2.0 * invs3
                        y_hm = py || j > dlo[2]
                        y_hp = py || j < dhi[2]
                        z_hm = pz || k > dlo[3]
                        z_hp = pz || k < dhi[3]

                        for az in 1:P, ay in 1:P
                            cmid = node_index_3d(a_mid, ay, az, P)
                            a_elem = _sensor_speed_nd_at(
                                n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                i, j, k, cmid, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                            )
                            cpy, phiy = _modal_hi_and_sensor_3d(by_a, i, j, k, w, q, phi_floor, ay, az, Val(1))
                            cpz, phiz = _modal_hi_and_sensor_3d(bz_a, i, j, k, w, q, phi_floor, ay, az, Val(1))
                            for ax in 1:P
                                c = node_index_3d(ax, ay, az, P)
                                dby = -(fx * a_elem * phiy) * (cpy * q[ax])
                                dbz = -(fx * a_elem * phiz) * (cpz * q[ax])
                                if ax == 1 && x_hm
                                    cext = node_index_3d(P, ay, az, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i - 1, j, k, cext, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phiy_ext = _modal_hi_and_sensor_3d(by_a, i - 1, j, k, w, q, phi_floor, ay, az, Val(1))
                                    _, phiz_ext = _modal_hi_and_sensor_3d(bz_a, i - 1, j, k, w, q, phi_floor, ay, az, Val(1))
                                    dby += fx * winv1 * 0.5 * a_face * max(phiy, phiy_ext) * (by_a[i - 1, j, k, cext] - by_a[i, j, k, c])
                                    dbz += fx * winv1 * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i - 1, j, k, cext] - bz_a[i, j, k, c])
                                elseif ax == P && x_hp
                                    cext = node_index_3d(1, ay, az, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, ux_a, jx_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i + 1, j, k, cext, n_floor, Te, gamma_e, di_scale, invs1, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phiy_ext = _modal_hi_and_sensor_3d(by_a, i + 1, j, k, w, q, phi_floor, ay, az, Val(1))
                                    _, phiz_ext = _modal_hi_and_sensor_3d(bz_a, i + 1, j, k, w, q, phi_floor, ay, az, Val(1))
                                    dby += fx * winvP * 0.5 * a_face * max(phiy, phiy_ext) * (by_a[i + 1, j, k, cext] - by_a[i, j, k, c])
                                    dbz += fx * winvP * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i + 1, j, k, cext] - bz_a[i, j, k, c])
                                end
                                rby_a[i, j, k, c] += dby
                                rbz_a[i, j, k, c] += dbz
                            end
                        end

                        for az in 1:P, ax in 1:P
                            cmid = node_index_3d(ax, a_mid, az, P)
                            a_elem = _sensor_speed_nd_at(
                                n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                i, j, k, cmid, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                            )
                            cpx, phix = _modal_hi_and_sensor_3d(bx_a, i, j, k, w, q, phi_floor, ax, az, Val(2))
                            cpz, phiz = _modal_hi_and_sensor_3d(bz_a, i, j, k, w, q, phi_floor, ax, az, Val(2))
                            for ay in 1:P
                                c = node_index_3d(ax, ay, az, P)
                                dbx = -(fy * a_elem * phix) * (cpx * q[ay])
                                dbz = -(fy * a_elem * phiz) * (cpz * q[ay])
                                if ay == 1 && y_hm
                                    cext = node_index_3d(ax, P, az, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j - 1, k, cext, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phix_ext = _modal_hi_and_sensor_3d(bx_a, i, j - 1, k, w, q, phi_floor, ax, az, Val(2))
                                    _, phiz_ext = _modal_hi_and_sensor_3d(bz_a, i, j - 1, k, w, q, phi_floor, ax, az, Val(2))
                                    dbx += fy * winv1 * 0.5 * a_face * max(phix, phix_ext) * (bx_a[i, j - 1, k, cext] - bx_a[i, j, k, c])
                                    dbz += fy * winv1 * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i, j - 1, k, cext] - bz_a[i, j, k, c])
                                elseif ay == P && y_hp
                                    cext = node_index_3d(ax, 1, az, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, uy_a, jy_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j + 1, k, cext, n_floor, Te, gamma_e, di_scale, invs2, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phix_ext = _modal_hi_and_sensor_3d(bx_a, i, j + 1, k, w, q, phi_floor, ax, az, Val(2))
                                    _, phiz_ext = _modal_hi_and_sensor_3d(bz_a, i, j + 1, k, w, q, phi_floor, ax, az, Val(2))
                                    dbx += fy * winvP * 0.5 * a_face * max(phix, phix_ext) * (bx_a[i, j + 1, k, cext] - bx_a[i, j, k, c])
                                    dbz += fy * winvP * 0.5 * a_face * max(phiz, phiz_ext) * (bz_a[i, j + 1, k, cext] - bz_a[i, j, k, c])
                                end
                                rbx_a[i, j, k, c] += dbx
                                rbz_a[i, j, k, c] += dbz
                            end
                        end

                        for ay in 1:P, ax in 1:P
                            cmid = node_index_3d(ax, ay, a_mid, P)
                            a_elem = _sensor_speed_nd_at(
                                n_a, uz_a, jz_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                i, j, k, cmid, n_floor, Te, gamma_e, di_scale, invs3, alpha_w, has_B0, is_pe,
                            )
                            cpx, phix = _modal_hi_and_sensor_3d(bx_a, i, j, k, w, q, phi_floor, ax, ay, Val(3))
                            cpy, phiy = _modal_hi_and_sensor_3d(by_a, i, j, k, w, q, phi_floor, ax, ay, Val(3))
                            for az in 1:P
                                c = node_index_3d(ax, ay, az, P)
                                dbx = -(fz * a_elem * phix) * (cpx * q[az])
                                dby = -(fz * a_elem * phiy) * (cpy * q[az])
                                if az == 1 && z_hm
                                    cext = node_index_3d(ax, ay, P, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, uz_a, jz_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs3, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, uz_a, jz_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k - 1, cext, n_floor, Te, gamma_e, di_scale, invs3, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phix_ext = _modal_hi_and_sensor_3d(bx_a, i, j, k - 1, w, q, phi_floor, ax, ay, Val(3))
                                    _, phiy_ext = _modal_hi_and_sensor_3d(by_a, i, j, k - 1, w, q, phi_floor, ax, ay, Val(3))
                                    dbx += fz * winv1 * 0.5 * a_face * max(phix, phix_ext) * (bx_a[i, j, k - 1, cext] - bx_a[i, j, k, c])
                                    dby += fz * winv1 * 0.5 * a_face * max(phiy, phiy_ext) * (by_a[i, j, k - 1, cext] - by_a[i, j, k, c])
                                elseif az == P && z_hp
                                    cext = node_index_3d(ax, ay, 1, P)
                                    a_loc = _sensor_speed_nd_at(
                                        n_a, uz_a, jz_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k, c, n_floor, Te, gamma_e, di_scale, invs3, alpha_w, has_B0, is_pe,
                                    )
                                    a_ext = _sensor_speed_nd_at(
                                        n_a, uz_a, jz_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
                                        i, j, k + 1, cext, n_floor, Te, gamma_e, di_scale, invs3, alpha_w, has_B0, is_pe,
                                    )
                                    a_face = max(a_loc, a_ext)
                                    _, phix_ext = _modal_hi_and_sensor_3d(bx_a, i, j, k + 1, w, q, phi_floor, ax, ay, Val(3))
                                    _, phiy_ext = _modal_hi_and_sensor_3d(by_a, i, j, k + 1, w, q, phi_floor, ax, ay, Val(3))
                                    dbx += fz * winvP * 0.5 * a_face * max(phix, phix_ext) * (bx_a[i, j, k + 1, cext] - bx_a[i, j, k, c])
                                    dby += fz * winvP * 0.5 * a_face * max(phiy, phiy_ext) * (by_a[i, j, k + 1, cext] - by_a[i, j, k, c])
                                end
                                rbx_a[i, j, k, c] += dbx
                                rby_a[i, j, k, c] += dby
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_add_upwind_sensor_mf!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int,
        Te::Float64,
        gamma_e::Float64,
        is_pe::Bool,
        n_floor::Float64,
        phi_floor::Float64,
        alpha_w::Float64;
        fill_B_ghosts::Bool = true,
        fill_static_ghosts::Bool = true,
        compute_J::Bool = true,
    ) where {ND, P}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    has_B0 = fields.has_B0

    _with_gpu_stream(grid; sync_on_exit = false) do
        if ND >= 2 && compute_J
            compute_current_density!(fields, basis, grid, lev)
        elseif fill_B_ghosts
            if ND >= 2
                AMReX.fill_boundary!(fields.Bx[L], geom)
            end
            AMReX.fill_boundary!(fields.By[L], geom)
            AMReX.fill_boundary!(fields.Bz[L], geom)
        end
        if ND >= 2
            AMReX.fill_boundary!(fields.Jx[L], geom)
            AMReX.fill_boundary!(fields.Jy[L], geom)
            if ND == 3
                AMReX.fill_boundary!(fields.Jz[L], geom)
            end
        end
        if fill_static_ghosts
            _fill_sensor_static_ghosts!(fields, geom, lev, Val(ND), is_pe)
        end

        rby_d = _mf_desc(fields.rhs_By[L])
        rby_d.n_fabs == 0 && return nothing
        rbx_d = _mf_desc(fields.rhs_Bx[L])
        rbz_d = _mf_desc(fields.rhs_Bz[L])
        bx_d = _mf_desc(fields.Bx[L])
        by_d = _mf_desc(fields.By[L])
        bz_d = _mf_desc(fields.Bz[L])
        b0x_d = has_B0 ? _mf_desc(fields.B0x[L]) : bx_d
        b0y_d = has_B0 ? _mf_desc(fields.B0y[L]) : by_d
        b0z_d = has_B0 ? _mf_desc(fields.B0z[L]) : bz_d
        n_d = _mf_desc(fields.n[L])
        ux_d = _mf_desc(fields.ux[L])
        uy_d = ND >= 2 ? _mf_desc(fields.uy[L]) : ux_d
        uz_d = ND == 3 ? _mf_desc(fields.uz[L]) : ux_d
        jx_d = ND >= 2 ? _mf_desc(fields.Jx[L]) : ux_d
        jy_d = ND >= 2 ? _mf_desc(fields.Jy[L]) : ux_d
        jz_d = ND == 3 ? _mf_desc(fields.Jz[L]) : ux_d
        pe_d = is_pe ? _mf_desc(fields.Pe[L]) : n_d

        dom = AMReX.domain(geom)
        drx, dry, drz = AMReX.bounds(dom)
        dlo = (first(drx), first(dry), first(drz))
        dhi = (last(drx), last(dry), last(drz))
        inv_dx_raw = AMReX.inv_cell_sizes(geom)
        inv_dx = (Float64(inv_dx_raw[1]), ND >= 2 ? Float64(inv_dx_raw[2]) : 0.0, ND >= 3 ? Float64(inv_dx_raw[3]) : 0.0)
        mx, my, mz = _mf_max_fab_dims(fields.rhs_By[L])
        _gpu_upwind_sensor_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
            rbx_d, rby_d, rbz_d,
            bx_d, by_d, bz_d, b0x_d, b0y_d, b0z_d,
            n_d, ux_d, uy_d, uz_d, jx_d, jy_d, jz_d, pe_d,
            basis.w, basis.modal_hi, basis.w_inv[1], basis.w_inv[P],
            dlo, dhi, grid.is_periodic, inv_dx, grid.di_scale,
            Te, gamma_e, is_pe, n_floor, phi_floor, alpha_w, has_B0,
            Val(P), Val(ND);
            ndrange = (mx, my, mz * rby_d.n_fabs),
        )
    end
    return nothing
end

@kernel function _gpu_eval_rpsi_kernel!(
        @Const(rp_d), @Const(d1_d), @Const(d2_d), @Const(d3_d), @Const(psi_d),
        nn::Int, ch2::Float64, damp::Float64, ::Val{ND},
    ) where {ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = rp_d.n_fabs
        if n_fabs > 0
            mnz = rp_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = rp_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    rp = e.arr; d1 = d1_d.entries[fab].arr; d2 = d2_d.entries[fab].arr
                    d3 = ND == 3 ? d3_d.entries[fab].arr : d2
                    pa = psi_d.entries[fab].arr
                    for c in 1:nn
                        divB = ND == 3 ? (d1[i, j, k, c] + d2[i, j, k, c] + d3[i, j, k, c]) :
                            (d1[i, j, k, c] + d2[i, j, k, c])
                        rp[i, j, k, c] = -ch2 * divB - damp * pa[i, j, k, c]
                    end
                end
            end
        end
    end
end

function _gpu_eval_rpsi_2d!(rPsi, d1, d2, psi, nn::Int, ch2::Float64, damp::Float64)
    desc = _mf_desc(rPsi)
    desc.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(rPsi)
    d2_d = _mf_desc(d2)
    _gpu_eval_rpsi_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
        desc, _mf_desc(d1), d2_d, d2_d, _mf_desc(psi), nn, ch2, damp, Val(2);
        ndrange = (mx, my, mz * desc.n_fabs),
    )
    return nothing
end

function _gpu_eval_rpsi_3d!(rPsi, d1, d2, d3, psi, nn::Int, ch2::Float64, damp::Float64)
    desc = _mf_desc(rPsi)
    desc.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(rPsi)
    _gpu_eval_rpsi_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
        desc, _mf_desc(d1), _mf_desc(d2), _mf_desc(d3), _mf_desc(psi), nn, ch2, damp, Val(3);
        ndrange = (mx, my, mz * desc.n_fabs),
    )
    return nothing
end

@kernel function _gpu_fused_field_rk_1d_kernel!(
        @Const(by_d), @Const(bz_d), @Const(by0_d), @Const(bz0_d),
        @Const(rby_d), @Const(rbz_d),
        nn::Int, stage::Int, dt_sub::Float64,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = by_d.n_fabs
        if n_fabs > 0
            mnz = by_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = by_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    by_a = e.arr; bz_a = bz_d.entries[fab].arr
                    by0_a = by0_d.entries[fab].arr; bz0_a = bz0_d.entries[fab].arr
                    rby_a = rby_d.entries[fab].arr; rbz_a = rbz_d.entries[fab].arr
                    if stage == 1
                        for c in 1:nn
                            by0 = by_a[i, j, k, c]; bz0 = bz_a[i, j, k, c]
                            by0_a[i, j, k, c] = by0; bz0_a[i, j, k, c] = bz0
                            by_a[i, j, k, c] = by0 + dt_sub * rby_a[i, j, k, c]
                            bz_a[i, j, k, c] = bz0 + dt_sub * rbz_a[i, j, k, c]
                        end
                    elseif stage == 2
                        c3 = 0.25 * dt_sub
                        for c in 1:nn
                            by_a[i, j, k, c] = 0.75 * by0_a[i, j, k, c] + 0.25 * by_a[i, j, k, c] + c3 * rby_a[i, j, k, c]
                            bz_a[i, j, k, c] = 0.75 * bz0_a[i, j, k, c] + 0.25 * bz_a[i, j, k, c] + c3 * rbz_a[i, j, k, c]
                        end
                    else
                        c1 = 1.0 / 3.0; c2 = 2.0 / 3.0; c3 = (2.0 / 3.0) * dt_sub
                        for c in 1:nn
                            by_a[i, j, k, c] = c1 * by0_a[i, j, k, c] + c2 * by_a[i, j, k, c] + c3 * rby_a[i, j, k, c]
                            bz_a[i, j, k, c] = c1 * bz0_a[i, j, k, c] + c2 * bz_a[i, j, k, c] + c3 * rbz_a[i, j, k, c]
                        end
                    end
                end
            end
        end
    end
end

@kernel function _gpu_fused_field_rk_nd_kernel!(
        @Const(bx_d), @Const(by_d), @Const(bz_d), @Const(ps_d),
        @Const(bx0_d), @Const(by0_d), @Const(bz0_d), @Const(ps0_d),
        @Const(rbx_d), @Const(rby_d), @Const(rbz_d), @Const(rps_d),
        nn::Int, stage::Int, dt_sub::Float64,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = by_d.n_fabs
        if n_fabs > 0
            mnz = by_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1
            k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = by_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1
                    j = Int(e.valid_lo[2]) + j0 - 1
                    k = Int(e.valid_lo[3]) + k_loc
                    bx_a = bx_d.entries[fab].arr; by_a = e.arr; bz_a = bz_d.entries[fab].arr; ps_a = ps_d.entries[fab].arr
                    bx0_a = bx0_d.entries[fab].arr; by0_a = by0_d.entries[fab].arr; bz0_a = bz0_d.entries[fab].arr; ps0_a = ps0_d.entries[fab].arr
                    rbx_a = rbx_d.entries[fab].arr; rby_a = rby_d.entries[fab].arr; rbz_a = rbz_d.entries[fab].arr; rps_a = rps_d.entries[fab].arr
                    if stage == 1
                        for c in 1:nn
                            bx0 = bx_a[i, j, k, c]; by0 = by_a[i, j, k, c]
                            bz0 = bz_a[i, j, k, c]; ps0 = ps_a[i, j, k, c]
                            bx0_a[i, j, k, c] = bx0; by0_a[i, j, k, c] = by0
                            bz0_a[i, j, k, c] = bz0; ps0_a[i, j, k, c] = ps0
                            bx_a[i, j, k, c] = bx0 + dt_sub * rbx_a[i, j, k, c]
                            by_a[i, j, k, c] = by0 + dt_sub * rby_a[i, j, k, c]
                            bz_a[i, j, k, c] = bz0 + dt_sub * rbz_a[i, j, k, c]
                            ps_a[i, j, k, c] = ps0 + dt_sub * rps_a[i, j, k, c]
                        end
                    elseif stage == 2
                        c3 = 0.25 * dt_sub
                        for c in 1:nn
                            bx_a[i, j, k, c] = 0.75 * bx0_a[i, j, k, c] + 0.25 * bx_a[i, j, k, c] + c3 * rbx_a[i, j, k, c]
                            by_a[i, j, k, c] = 0.75 * by0_a[i, j, k, c] + 0.25 * by_a[i, j, k, c] + c3 * rby_a[i, j, k, c]
                            bz_a[i, j, k, c] = 0.75 * bz0_a[i, j, k, c] + 0.25 * bz_a[i, j, k, c] + c3 * rbz_a[i, j, k, c]
                            ps_a[i, j, k, c] = 0.75 * ps0_a[i, j, k, c] + 0.25 * ps_a[i, j, k, c] + c3 * rps_a[i, j, k, c]
                        end
                    else
                        c1 = 1.0 / 3.0; c2 = 2.0 / 3.0; c3 = (2.0 / 3.0) * dt_sub
                        for c in 1:nn
                            bx_a[i, j, k, c] = c1 * bx0_a[i, j, k, c] + c2 * bx_a[i, j, k, c] + c3 * rbx_a[i, j, k, c]
                            by_a[i, j, k, c] = c1 * by0_a[i, j, k, c] + c2 * by_a[i, j, k, c] + c3 * rby_a[i, j, k, c]
                            bz_a[i, j, k, c] = c1 * bz0_a[i, j, k, c] + c2 * bz_a[i, j, k, c] + c3 * rbz_a[i, j, k, c]
                            ps_a[i, j, k, c] = c1 * ps0_a[i, j, k, c] + c2 * ps_a[i, j, k, c] + c3 * rps_a[i, j, k, c]
                        end
                    end
                end
            end
        end
    end
end

function _gpu_fused_field_rk_update!(
        Bx, By, Bz, psi, Bx0, By0, Bz0, psi0, rBx, rBy, rBz, rPsi,
        nn::Int, ::Val{ND}, stage::Int, dt_sub::Float64,
    ) where {ND}
    desc = _mf_desc(By)
    desc.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(By)
    wg = _choose_wg(mx, my, mz)
    ndr = (mx, my, mz * desc.n_fabs)
    b = cuda_backend()
    if ND == 1
        _gpu_fused_field_rk_1d_kernel!(b, wg)(
            desc, _mf_desc(Bz), _mf_desc(By0), _mf_desc(Bz0), _mf_desc(rBy), _mf_desc(rBz),
            nn, stage, dt_sub; ndrange = ndr,
        )
    else
        _gpu_fused_field_rk_nd_kernel!(b, wg)(
            _mf_desc(Bx), desc, _mf_desc(Bz), _mf_desc(psi),
            _mf_desc(Bx0), _mf_desc(By0), _mf_desc(Bz0), _mf_desc(psi0),
            _mf_desc(rBx), _mf_desc(rBy), _mf_desc(rBz), _mf_desc(rPsi),
            nn, stage, dt_sub; ndrange = ndr,
        )
    end
    return nothing
end

const _REDUCE_WG = 64

@kernel function _gpu_faraday_cfl_reduce_kernel!(
        out,
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(ux_d), @Const(uy_d), @Const(uz_d), @Const(n_d),
        @Const(mask_d), nn::Int, has_B0::Bool, has_mask::Bool,
    )
    tid = @index(Local)
    fab = @index(Group)
    s_b2 = @localmem Float64 _REDUCE_WG
    s_u2 = @localmem Float64 _REDUCE_WG
    s_mn = @localmem Float64 _REDUCE_WG

    @inbounds begin
        e = bx_d.entries[fab]
        nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
        ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
        ncells = nx * ny * nz
        bx = e.arr; by = by_d.entries[fab].arr; bz = bz_d.entries[fab].arr
        b0x = b0x_d.entries[fab].arr; b0y = b0y_d.entries[fab].arr; b0z = b0z_d.entries[fab].arr
        ux = ux_d.entries[fab].arr; uy = uy_d.entries[fab].arr; uz = uz_d.entries[fab].arr
        na = n_d.entries[fab].arr
        ct_a = mask_d.entries[fab].arr

        b2m = 0.0; u2m = 0.0; nmn = Inf
        ic = tid
        while ic <= ncells
            rem0 = ic - 1
            di = rem0 % nx; rem1 = rem0 ÷ nx; dj = rem1 % ny; dk = rem1 ÷ ny
            i = ilo + di; j = jlo + dj; k = klo + dk
            if !(has_mask && ct_a[i, j, k, 1] == Int32(2))
                for c in 1:nn
                    btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                    bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                    btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                    b2m = max(b2m, btx * btx + bty * bty + btz * btz)
                    u2m = max(u2m, ux[i, j, k, c]^2 + uy[i, j, k, c]^2 + uz[i, j, k, c]^2)
                    nmn = min(nmn, na[i, j, k, c])
                end
            end
            ic += _REDUCE_WG
        end
        s_b2[tid] = b2m; s_u2[tid] = u2m; s_mn[tid] = nmn
        @synchronize()
        stride = _REDUCE_WG ÷ 2
        while stride >= 1
            if tid <= stride
                s_b2[tid] = max(s_b2[tid], s_b2[tid + stride])
                s_u2[tid] = max(s_u2[tid], s_u2[tid + stride])
                s_mn[tid] = min(s_mn[tid], s_mn[tid + stride])
            end
            @synchronize()
            stride ÷= 2
        end
        if tid == 1
            out[1, fab] = sqrt(s_b2[1])
            out[2, fab] = sqrt(s_u2[1])
            out[3, fab] = s_mn[1]
        end
    end
end

function _gpu_faraday_cfl_bounds(sim)::NTuple{3, Float64}
    grid = sim.grid
    nn = sim.fields.n_nodes
    has_B0 = sim.fields.has_B0
    has_mask = sim.obstacle_masks !== nothing
    b = cuda_backend()
    loc_bmax = 0.0; loc_umax = 0.0; loc_nmin = Inf
    _with_gpu_stream(grid; sync_on_exit = true) do
        for lev in 0:finest_level(grid)
            L = lev + 1
            bx_d = _mf_desc(sim.fields.Bx[L])
            nfabs = bx_d.n_fabs
            nfabs == 0 && continue
            out_d = KernelAbstractions.allocate(b, Float64, 3, nfabs)
            b0x_d = has_B0 ? _mf_desc(sim.fields.B0x[L]) : bx_d
            b0y_d = has_B0 ? _mf_desc(sim.fields.B0y[L]) : _mf_desc(sim.fields.By[L])
            b0z_d = has_B0 ? _mf_desc(sim.fields.B0z[L]) : _mf_desc(sim.fields.Bz[L])
            mask_d = has_mask ? _mf_desc(sim.obstacle_masks[L]) : bx_d
            _gpu_faraday_cfl_reduce_kernel!(b, _REDUCE_WG)(
                out_d, bx_d, _mf_desc(sim.fields.By[L]), _mf_desc(sim.fields.Bz[L]),
                b0x_d, b0y_d, b0z_d,
                _mf_desc(sim.fields.ux[L]), _mf_desc(sim.fields.uy[L]), _mf_desc(sim.fields.uz[L]),
                _mf_desc(sim.fields.n[L]), mask_d, nn, has_B0, has_mask;
                ndrange = _REDUCE_WG * nfabs,
            )
            KernelAbstractions.synchronize(b)
            out_h = Array(out_d)
            for f in 1:nfabs
                loc_bmax = max(loc_bmax, out_h[1, f])
                loc_umax = max(loc_umax, out_h[2, f])
                loc_nmin = min(loc_nmin, out_h[3, f])
            end
        end
    end
    return (loc_bmax, loc_umax, loc_nmin)
end

function _gpu_solve_fields_implicit_midpoint!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        dt::Real,
        lev::Int = 0;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        eta::Real = 0.0,
        eta_h::Real = 0.0,
        upwind_fields::Bool = false,
        upwind_alpha::Real = 0.5,
        upwind_mode::Symbol = :isotropic,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        n_floor::Real = 1.0e-4,
        rtol::Real = 1.0e-9,
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        stage_flux_fn = nothing,
    ) where {ND, P}
    L = lev + 1
    nn = fields.n_nodes
    dt_f = Float64(dt)
    half_dt = 0.5 * dt_f
    backend = cuda_backend()
    _, ncells = _gpu_mf_flat_offsets(fields.By[L], backend)
    n1 = ncells * nn
    n_fields = ND == 1 ? 2 : 4
    n_tot = n_fields * n1

    inertial = electron_model === :inertial && Float64(electron_mass) > 0.0
    ohm_model = inertial ? :isothermal : electron_model
    ohm_kw = (;
        Te = Te, gamma_e = gamma_e, electron_model = ohm_model,
        electron_mass = electron_mass, nu_en = nu_en, un = un, eta = eta, n_floor = n_floor,
    )
    far_kw = (;
        eta_h = eta_h, upwind_fields = upwind_fields, upwind_alpha = upwind_alpha,
        upwind_mode = upwind_mode, upwind_floor = upwind_floor, upwind_alpha_w = upwind_alpha_w,
        Te = Te, gamma_e = gamma_e, electron_model = ohm_model, n_floor = n_floor,
        fill_static_ghosts = false, compute_J = false,
    )
    if upwind_fields && upwind_mode === :sensor
        geom = AMReX.geometry(grid, lev)
        _fill_sensor_static_ghosts!(fields, geom, lev, Val(ND), _is_pe_closure(ohm_model))
    end
    state_mfs = ND == 1 ? (fields.By[L], fields.Bz[L]) : (fields.Bx[L], fields.By[L], fields.Bz[L], fields.psi[L])
    rhs_mfs = ND == 1 ? (fields.rhs_By[L], fields.rhs_Bz[L]) : (fields.rhs_Bx[L], fields.rhs_By[L], fields.rhs_Bz[L], fields.rhs_psi[L])

    function pack_state(mfs)
        v = KernelAbstractions.allocate(backend, Float64, n_tot)
        for (k, mf) in enumerate(mfs)
            _gpu_mf_to_vec!(v, mf, nn, backend; comp_offset = (k - 1) * n1)
        end
        return v
    end
    function unpack_state!(mfs, v)
        for (k, mf) in enumerate(mfs)
            _gpu_vec_to_mf!(mf, v, nn, backend; comp_offset = (k - 1) * n1)
        end
        return nothing
    end
    function eval_L(v)
        unpack_state!(state_mfs, v)
        pre_ohm_fn !== nothing && pre_ohm_fn(lev)
        compute_ohm_electric_field!(fields, basis, grid, lev; ohm_kw...)
        post_ohm_fn !== nothing && post_ohm_fn(lev)
        faraday_glm_rhs!(fields, basis, grid, lev; far_kw...)
        inertial && _solve_inertial_helmholtz!(fields, basis, grid, lev, electron_mass; n_floor = n_floor)
        return pack_state(rhs_mfs)
    end

    _with_gpu_stream(grid; sync_on_exit = false) do
        Bn = pack_state(state_mfs)
        Ln = eval_L(Bn)
        B_mid = Bn .+ half_dt .* Ln
        eps_fd = 1.0e-7
        for _ in 1:2
            Lm = eval_L(B_mid)
            res = Bn .+ half_dt .* Lm .- B_mid
            norm(res) < rtol * max(1.0, norm(Bn)) && break
            function jac_mv!(y, dx)
                ndx = norm(dx)
                if ndx < 1.0e-15
                    fill!(y, 0.0)
                    return y
                end
                h = eps_fd * max(1.0, norm(B_mid)) / ndx
                Lp = eval_L(B_mid .+ h .* dx)
                @. y = dx - half_dt * (Lp - Lm) / h
                return y
            end
            op = _MatrixFreeOp(n_tot, jac_mv!)
            dB, _ = _krylov_gmres(op, res; rtol = rtol, atol = 1.0e-14, itmax = 100)
            B_mid .+= dB
        end
        if stage_flux_fn !== nothing
            eval_L(B_mid)
            stage_flux_fn(lev, dt_f)
        end
        B_next = 2.0 .* B_mid .- Bn
        unpack_state!(state_mfs, B_next)
        pre_ohm_fn !== nothing && pre_ohm_fn(lev)
        compute_ohm_electric_field!(fields, basis, grid, lev; ohm_kw...)
        if inertial
            faraday_glm_rhs!(fields, basis, grid, lev; far_kw...)
            _solve_inertial_helmholtz!(fields, basis, grid, lev, electron_mass; n_floor = n_floor)
        end
        post_ohm_fn !== nothing && post_ohm_fn(lev)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Electron Pressure Closures (:pe, :cgl, :inertial Helmholtz) on GPU
# ------------------------------------------------------------------------------

@kernel function _gpu_init_pe_kernel!(
        @Const(pe_d), @Const(ppar_d), @Const(pperp_d), @Const(n_d),
        Te_f::Float64, ge_f::Float64, nf_f::Float64, is_adi::Bool, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = pe_d.n_fabs
        if n_fabs > 0
            mnz = pe_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = pe_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    pe_arr = e.arr; ppar = ppar_d.entries[fab].arr; pperp = pperp_d.entries[fab].arr; n_arr = n_d.entries[fab].arr
                    for c in 1:nn
                        nv = max(n_arr[i, j, k, c], nf_f)
                        pe_arr[i, j, k, c] = is_adi ? (Te_f * nv^ge_f) : (Te_f * nv)
                        ppar[i, j, k, c] = Te_f * nv
                        pperp[i, j, k, c] = Te_f * nv
                    end
                end
            end
        end
    end
end

function _gpu_initialize_electron_pressure!(
        fields::DGHybridFields{ND}, grid::DGGrid{ND}, Te::Real;
        gamma_e::Real = 5 / 3, electron_model::Symbol = :isothermal, n_floor::Real = 1.0e-4,
    ) where {ND}
    Te_f = Float64(Te); ge_f = Float64(gamma_e); nf_f = Float64(n_floor)
    is_adi = electron_model === :adiabatic
    nn = fields.n_nodes
    b = cuda_backend()
    _with_gpu_stream(grid; sync_on_exit = true) do
        for lev in 0:finest_level(grid)
            L = lev + 1
            pe_d = _mf_desc(fields.Pe[L])
            pe_d.n_fabs == 0 && continue
            mx, my, mz = _mf_max_fab_dims(fields.Pe[L])
            _gpu_init_pe_kernel!(b, _choose_wg(mx, my, mz))(
                pe_d, _mf_desc(fields.Pe_par[L]), _mf_desc(fields.Pe_perp[L]), _mf_desc(fields.n[L]),
                Te_f, ge_f, nf_f, is_adi, nn;
                ndrange = (mx, my, mz * pe_d.n_fabs),
            )
        end
    end
    return fields
end

@kernel function _gpu_ue_and_qohm_kernel!(
        @Const(uex_d), @Const(uey_d), @Const(uez_d), @Const(q_d), has_q::Bool,
        @Const(uxi_d), @Const(uyi_d), @Const(uzi_d),
        @Const(jx_d), @Const(jy_d), @Const(jz_d), @Const(n_d),
        n_floor::Float64, ohm_coef::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = uex_d.n_fabs
        if n_fabs > 0
            mnz = uex_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = uex_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ux_e = e.arr; uy_e = uey_d.entries[fab].arr; uz_e = uez_d.entries[fab].arr
                    qa = q_d.entries[fab].arr
                    ux_i = uxi_d.entries[fab].arr; uy_i = uyi_d.entries[fab].arr; uz_i = uzi_d.entries[fab].arr
                    jx = jx_d.entries[fab].arr; jy = jy_d.entries[fab].arr; jz = jz_d.entries[fab].arr
                    na = n_d.entries[fab].arr
                    for c in 1:nn
                        inv_n = inv(max(na[i, j, k, c], n_floor))
                        jxv = jx[i, j, k, c]; jyv = jy[i, j, k, c]; jzv = jz[i, j, k, c]
                        ux_e[i, j, k, c] = ux_i[i, j, k, c] - jxv * inv_n
                        uy_e[i, j, k, c] = uy_i[i, j, k, c] - jyv * inv_n
                        uz_e[i, j, k, c] = uz_i[i, j, k, c] - jzv * inv_n
                        if has_q
                            qa[i, j, k, c] = ohm_coef * (jxv * jxv + jyv * jyv + jzv * jzv)
                        end
                    end
                end
            end
        end
    end
end

function _gpu_fill_electron_velocity_and_ohm!(
        uex, uey, uez, Q_ohm, fields::DGHybridFields{ND}, lev::Int, n_floor::Float64, ohm_coef::Float64,
    ) where {ND}
    L = lev + 1; nn = fields.n_nodes
    desc = _mf_desc(uex); desc.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(uex)
    has_q = Q_ohm !== nothing
    q_d = has_q ? _mf_desc(Q_ohm) : desc
    _gpu_ue_and_qohm_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
        desc, _mf_desc(uey), _mf_desc(uez), q_d, has_q,
        _mf_desc(fields.ux[L]), _mf_desc(fields.uy[L]), _mf_desc(fields.uz[L]),
        _mf_desc(fields.Jx[L]), _mf_desc(fields.Jy[L]), _mf_desc(fields.Jz[L]),
        _mf_desc(fields.n[L]), n_floor, ohm_coef, nn;
        ndrange = (mx, my, mz * desc.n_fabs),
    )
    return nothing
end

@kernel function _gpu_advect_accum_kernel!(
        @Const(rhs_d), @Const(d_d), @Const(u_d), nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = rhs_d.n_fabs
        if n_fabs > 0
            mnz = rhs_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = rhs_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ra = e.arr; da = d_d.entries[fab].arr; ua = u_d.entries[fab].arr
                    for c in 1:nn
                        ra[i, j, k, c] -= ua[i, j, k, c] * da[i, j, k, c]
                    end
                end
            end
        end
    end
end

function _gpu_advect_axis!(
        rhs_A, A, ue_mf, d_tmp, basis, geom, per, nn::Int, vnd::Val{ND}, vax::Val{AX},
    ) where {ND, AX}
    _gpu_spatial_derivative_mf!(d_tmp, A, basis, geom, vnd, vax; is_periodic = per, fill_ghosts = false)
    desc = _mf_desc(rhs_A); desc.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(rhs_A)
    _gpu_advect_accum_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
        desc, _mf_desc(d_tmp), _mf_desc(ue_mf), nn;
        ndrange = (mx, my, mz * desc.n_fabs),
    )
    return nothing
end

@kernel function _gpu_pe_rk_stage1_kernel!(
        @Const(pe_d), @Const(rhs_d), @Const(div_d), @Const(q_d),
        dt_sub::Float64, ge::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = pe_d.n_fabs
        if n_fabs > 0
            mnz = pe_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = pe_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    pa = e.arr; ra = rhs_d.entries[fab].arr; da = div_d.entries[fab].arr; qa = q_d.entries[fab].arr
                    for c in 1:nn
                        pv = pa[i, j, k, c]
                        pa[i, j, k, c] = max(0.0, pv + dt_sub * (ra[i, j, k, c] - ge * pv * da[i, j, k, c] + qa[i, j, k, c]))
                    end
                end
            end
        end
    end
end

@kernel function _gpu_pe_rk_stage2_kernel!(
        @Const(pe_d), @Const(pe0_d), @Const(rhs_d), @Const(div_d), @Const(q_d),
        dt_sub::Float64, ge::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = pe_d.n_fabs
        if n_fabs > 0
            mnz = pe_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = pe_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    pa = e.arr; p0 = pe0_d.entries[fab].arr; ra = rhs_d.entries[fab].arr
                    da = div_d.entries[fab].arr; qa = q_d.entries[fab].arr
                    for c in 1:nn
                        p1 = pa[i, j, k, c]
                        pa[i, j, k, c] = max(0.0, 0.5 * p0[i, j, k, c] + 0.5 * (p1 + dt_sub * (ra[i, j, k, c] - ge * p1 * da[i, j, k, c] + qa[i, j, k, c])))
                    end
                end
            end
        end
    end
end

function _gpu_advance_electron_pressure_pe!(
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND},
        dt::Real, lev::Int = 0;
        gamma_e::Real = 5 / 3, eta::Real = 0.0, n_sub::Int = 2, n_floor::Real = 1.0e-4,
    ) where {ND, P}
    L = lev + 1; nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev); per = grid.is_periodic
    ge = Float64(gamma_e); ohm_coef = (ge - 1.0) * Float64(eta); nf = Float64(n_floor)
    dt_sub = Float64(dt) / max(1, n_sub)
    b = cuda_backend()

    _with_gpu_stream(grid; sync_on_exit = false) do
        compute_current_density!(fields, basis, grid, lev)
        ws = _get_closure_scratch!(fields, grid, lev, 7)
        uex, uey, uez, div_ue, Q_ohm, Pe0, rhs = ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7]
        _gpu_fill_electron_velocity_and_ohm!(uex, uey, uez, Q_ohm, fields, lev, nf, ohm_coef)

        AMReX.set_val!(div_ue, 0.0)
        d_tmp = fields.d1[L]
        _gpu_spatial_derivative_mf!(d_tmp, uex, basis, geom, Val(ND), Val(1); is_periodic = per)
        AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
        if ND >= 2
            _gpu_spatial_derivative_mf!(d_tmp, uey, basis, geom, Val(ND), Val(2); is_periodic = per)
            AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
        end
        if ND >= 3
            _gpu_spatial_derivative_mf!(d_tmp, uez, basis, geom, Val(ND), Val(3); is_periodic = per)
            AMReX.saxpy!(div_ue, 1.0, d_tmp, 0, 0, nn, 0)
        end

        Pe = fields.Pe[L]
        pe_d = _mf_desc(Pe); pe_d.n_fabs == 0 && return nothing
        mx, my, mz = _mf_max_fab_dims(Pe)
        wg = _choose_wg(mx, my, mz); ndr = (mx, my, mz * pe_d.n_fabs)
        pe0_d = _mf_desc(Pe0); rhs_d = _mf_desc(rhs); div_d = _mf_desc(div_ue); q_d = _mf_desc(Q_ohm)

        for _ in 1:max(1, n_sub)
            AMReX.copy!(Pe0, Pe, 0, 0, nn, 0)
            _advect_scalar_rhs!(rhs, Pe, uex, uey, uez, d_tmp, basis, grid, lev)
            _gpu_pe_rk_stage1_kernel!(b, wg)(pe_d, rhs_d, div_d, q_d, dt_sub, ge, nn; ndrange = ndr)
            _advect_scalar_rhs!(rhs, Pe, uex, uey, uez, d_tmp, basis, grid, lev)
            _gpu_pe_rk_stage2_kernel!(b, wg)(pe_d, pe0_d, rhs_d, div_d, q_d, dt_sub, ge, nn; ndrange = ndr)
        end
    end
    return nothing
end

@kernel function _gpu_cgl_isotropize_kernel!(
        @Const(ppar_d), @Const(pperp_d), @Const(pe_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        has_B0::Bool, is_marginal::Bool, decay::Float64, one_m_decay::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ppar_d.n_fabs
        if n_fabs > 0
            mnz = ppar_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ppar_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ppar = e.arr; pperp = pperp_d.entries[fab].arr; pe = pe_d.entries[fab].arr
                    bx = bx_d.entries[fab].arr; by = by_d.entries[fab].arr; bz = bz_d.entries[fab].arr
                    b0x = b0x_d.entries[fab].arr; b0y = b0y_d.entries[fab].arr; b0z = b0z_d.entries[fab].arr
                    for c in 1:nn
                        p1 = ppar[i, j, k, c]; p2 = pperp[i, j, k, c]
                        if is_marginal
                            btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                            bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                            btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                            B2 = btx * btx + bty * bty + btz * btz
                            pt1, pt2, unstable = _cgl_marginal_targets(p1, p2, B2)
                            if unstable
                                p1 = decay * p1 + one_m_decay * pt1
                                p2 = decay * p2 + one_m_decay * pt2
                            end
                        else
                            piso = (p1 + 2.0 * p2) / 3.0
                            p1 = decay * p1 + one_m_decay * piso
                            p2 = decay * p2 + one_m_decay * piso
                        end
                        ppar[i, j, k, c] = p1; pperp[i, j, k, c] = p2; pe[i, j, k, c] = (p1 + 2.0 * p2) / 3.0
                    end
                end
            end
        end
    end
end

function _gpu_isotropize_cgl_pressure!(
        fields::DGHybridFields{ND}, grid::DGGrid{ND}, dt::Real, lev::Int = 0;
        rate::Real = 0.0, mode::Symbol = :marginal,
    ) where {ND}
    mode in (:marginal, :isotropic) || throw(ArgumentError("Unsupported cgl_isotropization_mode :$mode"))
    iso = Float64(rate); dt_f = Float64(dt)
    (iso <= 0.0 || dt_f <= 0.0) && return nothing
    L = lev + 1; nn = fields.n_nodes; has_B0 = fields.has_B0
    ppar_d = _mf_desc(fields.Pe_par[L]); ppar_d.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(fields.Pe_par[L])
    bx_d = _mf_desc(fields.Bx[L]); by_d = _mf_desc(fields.By[L]); bz_d = _mf_desc(fields.Bz[L])
    b0x_d = has_B0 ? _mf_desc(fields.B0x[L]) : bx_d
    b0y_d = has_B0 ? _mf_desc(fields.B0y[L]) : by_d
    b0z_d = has_B0 ? _mf_desc(fields.B0z[L]) : bz_d
    _gpu_cgl_isotropize_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
        ppar_d, _mf_desc(fields.Pe_perp[L]), _mf_desc(fields.Pe[L]),
        bx_d, by_d, bz_d, b0x_d, b0y_d, b0z_d,
        has_B0, mode === :marginal, exp(-iso * dt_f), -expm1(-iso * dt_f), nn;
        ndrange = (mx, my, mz * ppar_d.n_fabs),
    )
    return nothing
end

@kernel function _gpu_cgl_to_invariants_kernel!(
        @Const(bm_d), @Const(ap_d), @Const(aq_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(n_d), @Const(ppar_d), @Const(pperp_d),
        has_B0::Bool, nf::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = bm_d.n_fabs
        if n_fabs > 0
            mnz = bm_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = bm_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    bm = e.arr; ap = ap_d.entries[fab].arr; aq = aq_d.entries[fab].arr
                    bx = bx_d.entries[fab].arr; by = by_d.entries[fab].arr; bz = bz_d.entries[fab].arr
                    b0x = b0x_d.entries[fab].arr; b0y = b0y_d.entries[fab].arr; b0z = b0z_d.entries[fab].arr
                    na = n_d.entries[fab].arr; ppar = ppar_d.entries[fab].arr; pperp = pperp_d.entries[fab].arr
                    for c in 1:nn
                        btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                        bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                        btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                        bv = max(sqrt(btx * btx + bty * bty + btz * btz), 1.0e-12)
                        nv = max(na[i, j, k, c], nf)
                        bm[i, j, k, c] = bv
                        ap[i, j, k, c] = ppar[i, j, k, c] * (bv * bv) / (nv * nv * nv)
                        aq[i, j, k, c] = pperp[i, j, k, c] / (nv * bv)
                    end
                end
            end
        end
    end
end

@kernel function _gpu_cgl_from_invariants_kernel!(
        @Const(ppar_d), @Const(pperp_d), @Const(pe_d),
        @Const(bm_d), @Const(n_d), @Const(ap_d), @Const(aq_d),
        nf::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ppar_d.n_fabs
        if n_fabs > 0
            mnz = ppar_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ppar_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ppar = e.arr; pperp = pperp_d.entries[fab].arr; pe = pe_d.entries[fab].arr
                    bm = bm_d.entries[fab].arr; na = n_d.entries[fab].arr
                    ap = ap_d.entries[fab].arr; aq = aq_d.entries[fab].arr
                    for c in 1:nn
                        bv = bm[i, j, k, c]
                        nv = max(na[i, j, k, c], nf)
                        p1 = max(0.0, ap[i, j, k, c] * (nv * nv * nv) / (bv * bv))
                        p2 = max(0.0, aq[i, j, k, c] * (nv * bv))
                        ppar[i, j, k, c] = p1; pperp[i, j, k, c] = p2
                        pe[i, j, k, c] = (p1 + 2.0 * p2) / 3.0
                    end
                end
            end
        end
    end
end

function _gpu_advance_electron_pressure_cgl!(
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND},
        dt::Real, lev::Int = 0;
        n_sub::Int = 2, n_floor::Real = 1.0e-4, isotropization_rate::Real = 0.0,
        isotropization_mode::Symbol = :marginal,
    ) where {ND, P}
    L = lev + 1; nn = fields.n_nodes; nf = Float64(n_floor)
    dt_sub = Float64(dt) / max(1, n_sub); iso = Float64(isotropization_rate)
    b = cuda_backend()
    _with_gpu_stream(grid; sync_on_exit = false) do
        compute_current_density!(fields, basis, grid, lev)
        ws = _get_closure_scratch!(fields, grid, lev, 8)
        uex, uey, uez, Apar, Aperp, Bmag, A0, rhs = ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7], ws[8]
        _gpu_fill_electron_velocity_and_ohm!(uex, uey, uez, nothing, fields, lev, nf, 0.0)

        has_B0 = fields.has_B0
        bm_d = _mf_desc(Bmag); bm_d.n_fabs == 0 && return nothing
        mx, my, mz = _mf_max_fab_dims(Bmag)
        wg = _choose_wg(mx, my, mz); ndr = (mx, my, mz * bm_d.n_fabs)
        bx_d = _mf_desc(fields.Bx[L]); by_d = _mf_desc(fields.By[L]); bz_d = _mf_desc(fields.Bz[L])
        b0x_d = has_B0 ? _mf_desc(fields.B0x[L]) : bx_d
        b0y_d = has_B0 ? _mf_desc(fields.B0y[L]) : by_d
        b0z_d = has_B0 ? _mf_desc(fields.B0z[L]) : bz_d

        _gpu_cgl_to_invariants_kernel!(b, wg)(
            bm_d, _mf_desc(Apar), _mf_desc(Aperp),
            bx_d, by_d, bz_d, b0x_d, b0y_d, b0z_d,
            _mf_desc(fields.n[L]), _mf_desc(fields.Pe_par[L]), _mf_desc(fields.Pe_perp[L]),
            has_B0, nf, nn; ndrange = ndr,
        )

        d_tmp = fields.d1[L]
        for A in (Apar, Aperp)
            for _ in 1:max(1, n_sub)
                AMReX.copy!(A0, A, 0, 0, nn, 0)
                _advect_scalar_rhs!(rhs, A, uex, uey, uez, d_tmp, basis, grid, lev)
                AMReX.saxpy!(A, dt_sub, rhs, 0, 0, nn, 0)
                _advect_scalar_rhs!(rhs, A, uex, uey, uez, d_tmp, basis, grid, lev)
                AMReX.lincomb!(A, 0.5, A0, 0, 0.5, A, 0, 0, nn, 0)
                AMReX.saxpy!(A, 0.5 * dt_sub, rhs, 0, 0, nn, 0)
            end
        end

        _gpu_cgl_from_invariants_kernel!(b, wg)(
            _mf_desc(fields.Pe_par[L]), _mf_desc(fields.Pe_perp[L]), _mf_desc(fields.Pe[L]),
            bm_d, _mf_desc(fields.n[L]), _mf_desc(Apar), _mf_desc(Aperp),
            nf, nn; ndrange = ndr,
        )
        iso > 0.0 && _gpu_isotropize_cgl_pressure!(fields, grid, dt, lev; rate = iso, mode = isotropization_mode)
    end
    return nothing
end

@kernel function _gpu_cgl_tensor_kernel!(
        @Const(pxx_d), @Const(pxy_d), @Const(pxz_d),
        @Const(pyy_d), @Const(pyz_d), @Const(pzz_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(ppar_d), @Const(pperp_d),
        has_B0::Bool, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = pxx_d.n_fabs
        if n_fabs > 0
            mnz = pxx_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = pxx_d.entries[fab]
                nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    pxx = e.arr; pxy = pxy_d.entries[fab].arr; pxz = pxz_d.entries[fab].arr
                    pyy = pyy_d.entries[fab].arr; pyz = pyz_d.entries[fab].arr; pzz = pzz_d.entries[fab].arr
                    bx = bx_d.entries[fab].arr; by = by_d.entries[fab].arr; bz = bz_d.entries[fab].arr
                    b0x = b0x_d.entries[fab].arr; b0y = b0y_d.entries[fab].arr; b0z = b0z_d.entries[fab].arr
                    ppar = ppar_d.entries[fab].arr; pperp = pperp_d.entries[fab].arr
                    for c in 1:nn
                        btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                        bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                        btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                        b2 = btx * btx + bty * bty + btz * btz
                        inv_b2 = b2 > 1.0e-24 ? inv(b2) : 0.0
                        dp = (ppar[i, j, k, c] - pperp[i, j, k, c]) * inv_b2
                        pq = pperp[i, j, k, c]
                        pxx[i, j, k, c] = pq + dp * btx * btx
                        pyy[i, j, k, c] = pq + dp * bty * bty
                        pzz[i, j, k, c] = pq + dp * btz * btz
                        pxy[i, j, k, c] = dp * btx * bty
                        pxz[i, j, k, c] = dp * btx * btz
                        pyz[i, j, k, c] = dp * bty * btz
                    end
                end
            end
        end
    end
end

function _gpu_cgl_pressure_divergence!(
        divPx::AMReX.JlMultiFab, divPy::AMReX.JlMultiFab, divPz::AMReX.JlMultiFab,
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND}, lev::Int = 0,
    ) where {ND, P}
    L = lev + 1; nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev); per = grid.is_periodic; has_B0 = fields.has_B0
    ws = _get_closure_scratch!(fields, grid, lev, 7)
    Pxx, Pxy, Pxz, Pyy, Pyz, Pzz, tmp = ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7]
    pxx_d = _mf_desc(Pxx); pxx_d.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(Pxx)
    bx_d = _mf_desc(fields.Bx[L]); by_d = _mf_desc(fields.By[L]); bz_d = _mf_desc(fields.Bz[L])
    b0x_d = has_B0 ? _mf_desc(fields.B0x[L]) : bx_d
    b0y_d = has_B0 ? _mf_desc(fields.B0y[L]) : by_d
    b0z_d = has_B0 ? _mf_desc(fields.B0z[L]) : bz_d
    _gpu_cgl_tensor_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
        pxx_d, _mf_desc(Pxy), _mf_desc(Pxz), _mf_desc(Pyy), _mf_desc(Pyz), _mf_desc(Pzz),
        bx_d, by_d, bz_d, b0x_d, b0y_d, b0z_d,
        _mf_desc(fields.Pe_par[L]), _mf_desc(fields.Pe_perp[L]), has_B0, nn;
        ndrange = (mx, my, mz * pxx_d.n_fabs),
    )
    _gpu_spatial_derivative_mf!(divPx, Pxx, basis, geom, Val(ND), Val(1); is_periodic = per)
    _gpu_spatial_derivative_mf!(divPy, Pxy, basis, geom, Val(ND), Val(1); is_periodic = per)
    _gpu_spatial_derivative_mf!(divPz, Pxz, basis, geom, Val(ND), Val(1); is_periodic = per)
    if ND >= 2
        _gpu_spatial_derivative_mf!(tmp, Pxy, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPx, 1.0, tmp, 0, 0, nn, 0)
        _gpu_spatial_derivative_mf!(tmp, Pyy, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPy, 1.0, tmp, 0, 0, nn, 0)
        _gpu_spatial_derivative_mf!(tmp, Pyz, basis, geom, Val(ND), Val(2); is_periodic = per); AMReX.saxpy!(divPz, 1.0, tmp, 0, 0, nn, 0)
    end
    if ND >= 3
        _gpu_spatial_derivative_mf!(tmp, Pxz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPx, 1.0, tmp, 0, 0, nn, 0)
        _gpu_spatial_derivative_mf!(tmp, Pyz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPy, 1.0, tmp, 0, 0, nn, 0)
        _gpu_spatial_derivative_mf!(tmp, Pzz, basis, geom, Val(ND), Val(3); is_periodic = per); AMReX.saxpy!(divPz, 1.0, tmp, 0, 0, nn, 0)
    end
    return nothing
end

# Inertial Helmholtz W-dot reductions & pointwise kernels
@kernel function _gpu_w_dot_kernel!(
        out, @Const(u_d), @Const(v_d), nw::SVector{NN, Float64},
    ) where {NN}
    tid = @index(Local); fab = @index(Group)
    sm = @localmem Float64 _REDUCE_WG
    @inbounds begin
        e = u_d.entries[fab]
        nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
        ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
        ncells = nx * ny * nz
        ua = e.arr; va = v_d.entries[fab].arr
        s = 0.0
        ic = tid
        while ic <= ncells
            rem0 = ic - 1; di = rem0 % nx; rem1 = rem0 ÷ nx; dj = rem1 % ny; dk = rem1 ÷ ny
            i = ilo + di; j = jlo + dj; k = klo + dk
            for c in 1:NN
                s += nw[c] * ua[i, j, k, c] * va[i, j, k, c]
            end
            ic += _REDUCE_WG
        end
        sm[tid] = s
        @synchronize()
        stride = _REDUCE_WG ÷ 2
        while stride >= 1
            if tid <= stride
                sm[tid] += sm[tid + stride]
            end
            @synchronize()
            stride ÷= 2
        end
        if tid == 1
            out[fab] = sm[1]
        end
    end
end

@kernel function _gpu_w_dot_vec3_kernel!(
        out, @Const(ux_d), @Const(uy_d), @Const(uz_d),
        @Const(vx_d), @Const(vy_d), @Const(vz_d), nw::SVector{NN, Float64},
    ) where {NN}
    tid = @index(Local); fab = @index(Group)
    sm = @localmem Float64 _REDUCE_WG
    @inbounds begin
        e = ux_d.entries[fab]
        nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
        ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
        ncells = nx * ny * nz
        ux = e.arr; uy = uy_d.entries[fab].arr; uz = uz_d.entries[fab].arr
        vx = vx_d.entries[fab].arr; vy = vy_d.entries[fab].arr; vz = vz_d.entries[fab].arr
        s = 0.0
        ic = tid
        while ic <= ncells
            rem0 = ic - 1; di = rem0 % nx; rem1 = rem0 ÷ nx; dj = rem1 % ny; dk = rem1 ÷ ny
            i = ilo + di; j = jlo + dj; k = klo + dk
            for c in 1:NN
                s += nw[c] * (ux[i, j, k, c] * vx[i, j, k, c] + uy[i, j, k, c] * vy[i, j, k, c] + uz[i, j, k, c] * vz[i, j, k, c])
            end
            ic += _REDUCE_WG
        end
        sm[tid] = s
        @synchronize()
        stride = _REDUCE_WG ÷ 2
        while stride >= 1
            if tid <= stride
                sm[tid] += sm[tid + stride]
            end
            @synchronize()
            stride ÷= 2
        end
        if tid == 1
            out[fab] = sm[1]
        end
    end
end

function _gpu_w_dot_mf(u, v, nw::SVector{NN, Float64})::Float64 where {NN}
    ud = _mf_desc(u); nfabs = ud.n_fabs
    s = 0.0
    if nfabs > 0
        b = cuda_backend()
        out_d = KernelAbstractions.allocate(b, Float64, nfabs)
        _gpu_w_dot_kernel!(b, _REDUCE_WG)(out_d, ud, _mf_desc(v), nw; ndrange = _REDUCE_WG * nfabs)
        KernelAbstractions.synchronize(b)
        s = sum(Array(out_d))
    end
    return Float64(AMReX.parallel_reduce_sum_real(s))
end

function _gpu_w_dot_vec3_mf(ux, uy, uz, vx, vy, vz, nw::SVector{NN, Float64})::Float64 where {NN}
    uxd = _mf_desc(ux); nfabs = uxd.n_fabs
    s = 0.0
    if nfabs > 0
        b = cuda_backend()
        out_d = KernelAbstractions.allocate(b, Float64, nfabs)
        _gpu_w_dot_vec3_kernel!(b, _REDUCE_WG)(
            out_d, uxd, _mf_desc(uy), _mf_desc(uz), _mf_desc(vx), _mf_desc(vy), _mf_desc(vz), nw;
            ndrange = _REDUCE_WG * nfabs,
        )
        KernelAbstractions.synchronize(b)
        s = sum(Array(out_d))
    end
    return Float64(AMReX.parallel_reduce_sum_real(s))
end

@kernel function _gpu_fill_inertial_coef_kernel!(@Const(c_d), @Const(n_d), me::Float64, nf::Float64, nn::Int)
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = c_d.n_fabs
        if n_fabs > 0
            mnz = c_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = c_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ca = e.arr; na = n_d.entries[fab].arr
                    for c in 1:nn
                        ca[i, j, k, c] = me / max(na[i, j, k, c], nf)
                    end
                end
            end
        end
    end
end

@kernel function _gpu_mul_coef_1_kernel!(@Const(t_d), @Const(c_d), nn::Int)
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = t_d.n_fabs
        if n_fabs > 0
            mnz = t_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = t_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ta = e.arr; ca = c_d.entries[fab].arr
                    for c in 1:nn
                        ta[i, j, k, c] *= ca[i, j, k, c]
                    end
                end
            end
        end
    end
end

@kernel function _gpu_mul_coef_3_kernel!(@Const(cx_d), @Const(cy_d), @Const(cz_d), @Const(c_d), nn::Int)
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = cx_d.n_fabs
        if n_fabs > 0
            mnz = cx_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = cx_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    cxa = e.arr; cya = cy_d.entries[fab].arr; cza = cz_d.entries[fab].arr; ca = c_d.entries[fab].arr
                    for c in 1:nn
                        cv = ca[i, j, k, c]
                        cxa[i, j, k, c] *= cv; cya[i, j, k, c] *= cv; cza[i, j, k, c] *= cv
                    end
                end
            end
        end
    end
end

@kernel function _gpu_add_inertial_E_1d_kernel!(@Const(ey_d), @Const(ez_d), @Const(c_d), @Const(t1_d), @Const(t2_d), nn::Int)
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ey_d.n_fabs
        if n_fabs > 0
            mnz = ey_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ey_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    eya = e.arr; eza = ez_d.entries[fab].arr; ca = c_d.entries[fab].arr
                    t1a = t1_d.entries[fab].arr; t2a = t2_d.entries[fab].arr
                    for c in 1:nn
                        cv = ca[i, j, k, c]
                        eya[i, j, k, c] -= cv * t1a[i, j, k, c]
                        eza[i, j, k, c] += cv * t2a[i, j, k, c]
                    end
                end
            end
        end
    end
end

@kernel function _gpu_add_inertial_E_nd_kernel!(@Const(ex_d), @Const(ey_d), @Const(ez_d), @Const(c_d), @Const(cx_d), @Const(cy_d), @Const(cz_d), nn::Int)
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ex_d.n_fabs
        if n_fabs > 0
            mnz = ex_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ex_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    exa = e.arr; eya = ey_d.entries[fab].arr; eza = ez_d.entries[fab].arr
                    ca = c_d.entries[fab].arr
                    cxa = cx_d.entries[fab].arr; cya = cy_d.entries[fab].arr; cza = cz_d.entries[fab].arr
                    for c in 1:nn
                        cv = ca[i, j, k, c]
                        exa[i, j, k, c] += cv * cxa[i, j, k, c]
                        eya[i, j, k, c] += cv * cya[i, j, k, c]
                        eza[i, j, k, c] += cv * cza[i, j, k, c]
                    end
                end
            end
        end
    end
end

function _gpu_solve_inertial_helmholtz!(
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND},
        lev::Int, me::Float64, nf::Float64, rtol::Float64, maxiter::Int,
    ) where {ND, P}
    L = lev + 1; nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev); per = grid.is_periodic
    nw = spatial_node_weights(basis, Val(ND))
    b = cuda_backend()
    cd = _mf_desc(fields.n[L]); nfabs = cd.n_fabs; nfabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(fields.n[L]); wg = _choose_wg(mx, my, mz); ndr = (mx, my, mz * nfabs)

    if ND == 1
        ws = _get_closure_scratch!(fields, grid, lev, 6)
        coef, r, p, Ap, t1, t2 = ws[1], ws[2], ws[3], ws[4], ws[5], ws[6]
        coef_d = _mf_desc(coef)
        _gpu_fill_inertial_coef_kernel!(b, wg)(coef_d, cd, me, nf, nn; ndrange = ndr)
        rBy, rBz = fields.rhs_By[L], fields.rhs_Bz[L]
        t1_d = _mf_desc(t1)
        for dBc in (rBy, rBz)
            rhs_n2 = _gpu_w_dot_mf(dBc, dBc, nw)
            tol_sq = (rtol * rtol) * max(1.0, rhs_n2)
            _gpu_spatial_derivative_mf!(t1, dBc, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
            _gpu_mul_coef_1_kernel!(b, wg)(t1_d, coef_d, nn; ndrange = ndr)
            _gpu_spatial_derivative_mf!(t2, t1, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
            AMReX.lincomb!(Ap, 1.0, dBc, 0, -1.0, t2, 0, 0, nn, 0)
            AMReX.lincomb!(r, 1.0, dBc, 0, -1.0, Ap, 0, 0, nn, 0)
            AMReX.copy!(p, r, 0, 0, nn, 0)
            rsold = _gpu_w_dot_mf(r, r, nw)
            for _ in 1:maxiter
                rsold <= tol_sq && break
                _gpu_spatial_derivative_mf!(t1, p, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
                _gpu_mul_coef_1_kernel!(b, wg)(t1_d, coef_d, nn; ndrange = ndr)
                _gpu_spatial_derivative_mf!(t2, t1, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
                AMReX.lincomb!(Ap, 1.0, p, 0, -1.0, t2, 0, 0, nn, 0)
                pAp = _gpu_w_dot_mf(p, Ap, nw)
                pAp <= 0.0 && break
                alpha = rsold / pAp
                AMReX.saxpy!(dBc, alpha, p, 0, 0, nn, 0)
                AMReX.saxpy!(r, -alpha, Ap, 0, 0, nn, 0)
                rsnew = _gpu_w_dot_mf(r, r, nw)
                rsnew <= tol_sq && break
                beta = rsnew / rsold
                AMReX.lincomb!(p, 1.0, r, 0, beta, p, 0, 0, nn, 0)
                rsold = rsnew
            end
        end
        _gpu_spatial_derivative_mf!(t1, rBz, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
        _gpu_spatial_derivative_mf!(t2, rBy, basis, geom, Val(1), Val(1); is_periodic = per, fill_ghosts = true)
        _gpu_add_inertial_E_1d_kernel!(b, wg)(_mf_desc(fields.Ey[L]), _mf_desc(fields.Ez[L]), coef_d, t1_d, _mf_desc(t2), nn; ndrange = ndr)
    else
        ws = _get_closure_scratch!(fields, grid, lev, 13)
        coef = ws[1]
        rx_mf, ry_mf, rz_mf = ws[2], ws[3], ws[4]
        px_mf, py_mf, pz_mf = ws[5], ws[6], ws[7]
        Apx, Apy, Apz = ws[8], ws[9], ws[10]
        cx, cy, cz = ws[11], ws[12], ws[13]
        d1, d2 = fields.d1[L], fields.d2[L]
        coef_d = _mf_desc(coef); cx_d = _mf_desc(cx); cy_d = _mf_desc(cy); cz_d = _mf_desc(cz)
        _gpu_fill_inertial_coef_kernel!(b, wg)(coef_d, cd, me, nf, nn; ndrange = ndr)
        rBx, rBy, rBz = fields.rhs_Bx[L], fields.rhs_By[L], fields.rhs_Bz[L]

        rhs_n2 = _gpu_w_dot_vec3_mf(rBx, rBy, rBz, rBx, rBy, rBz, nw)
        tol_sq = (rtol * rtol) * max(1.0, rhs_n2)

        function _apply_nd!(ox, oy, oz, ux, uy, uz)
            _curl_mf!(cx, cy, cz, ux, uy, uz, d1, d2, basis, geom, per, nn, Val(ND), Val(true))
            _gpu_mul_coef_3_kernel!(b, wg)(cx_d, cy_d, cz_d, coef_d, nn; ndrange = ndr)
            _curl_mf!(ox, oy, oz, cx, cy, cz, d1, d2, basis, geom, per, nn, Val(ND), Val(true))
            AMReX.saxpy!(ox, 1.0, ux, 0, 0, nn, 0)
            AMReX.saxpy!(oy, 1.0, uy, 0, 0, nn, 0)
            return AMReX.saxpy!(oz, 1.0, uz, 0, 0, nn, 0)
        end
        _apply_nd!(Apx, Apy, Apz, rBx, rBy, rBz)
        AMReX.lincomb!(rx_mf, 1.0, rBx, 0, -1.0, Apx, 0, 0, nn, 0)
        AMReX.lincomb!(ry_mf, 1.0, rBy, 0, -1.0, Apy, 0, 0, nn, 0)
        AMReX.lincomb!(rz_mf, 1.0, rBz, 0, -1.0, Apz, 0, 0, nn, 0)
        AMReX.copy!(px_mf, rx_mf, 0, 0, nn, 0); AMReX.copy!(py_mf, ry_mf, 0, 0, nn, 0); AMReX.copy!(pz_mf, rz_mf, 0, 0, nn, 0)
        rsold = _gpu_w_dot_vec3_mf(rx_mf, ry_mf, rz_mf, rx_mf, ry_mf, rz_mf, nw)
        for _ in 1:maxiter
            rsold <= tol_sq && break
            _apply_nd!(Apx, Apy, Apz, px_mf, py_mf, pz_mf)
            pAp = _gpu_w_dot_vec3_mf(px_mf, py_mf, pz_mf, Apx, Apy, Apz, nw)
            pAp <= 0.0 && break
            alpha = rsold / pAp
            AMReX.saxpy!(rBx, alpha, px_mf, 0, 0, nn, 0); AMReX.saxpy!(rBy, alpha, py_mf, 0, 0, nn, 0); AMReX.saxpy!(rBz, alpha, pz_mf, 0, 0, nn, 0)
            AMReX.saxpy!(rx_mf, -alpha, Apx, 0, 0, nn, 0); AMReX.saxpy!(ry_mf, -alpha, Apy, 0, 0, nn, 0); AMReX.saxpy!(rz_mf, -alpha, Apz, 0, 0, nn, 0)
            rsnew = _gpu_w_dot_vec3_mf(rx_mf, ry_mf, rz_mf, rx_mf, ry_mf, rz_mf, nw)
            rsnew <= tol_sq && break
            beta = rsnew / rsold
            AMReX.lincomb!(px_mf, 1.0, rx_mf, 0, beta, px_mf, 0, 0, nn, 0)
            AMReX.lincomb!(py_mf, 1.0, ry_mf, 0, beta, py_mf, 0, 0, nn, 0)
            AMReX.lincomb!(pz_mf, 1.0, rz_mf, 0, beta, pz_mf, 0, 0, nn, 0)
            rsold = rsnew
        end
        _curl_mf!(cx, cy, cz, rBx, rBy, rBz, d1, d2, basis, geom, per, nn, Val(ND), Val(true))
        _gpu_add_inertial_E_nd_kernel!(b, wg)(_mf_desc(fields.Ex[L]), _mf_desc(fields.Ey[L]), _mf_desc(fields.Ez[L]), coef_d, cx_d, cy_d, cz_d, nn; ndrange = ndr)
    end
    return nothing
end

@kernel function _gpu_inertial_screen_y_kernel!(
        y, @Const(u_d), @Const(lap_d), @Const(n_d), @Const(cell_offsets),
        me::Float64, nf::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = u_d.n_fabs
        if n_fabs > 0
            mnz = u_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = u_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ua = e.arr; la = lap_d.entries[fab].arr; na = n_d.entries[fab].arr
                    ic_glob = cell_offsets[fab] + (i0 - 1) + nx * ((j0 - 1) + ny * k_loc)
                    base = ic_glob * nn
                    for c in 1:nn
                        y[base + c] = ua[i, j, k, c] - (me / max(na[i, j, k, c], nf)) * la[i, j, k, c]
                    end
                end
            end
        end
    end
end

function _gpu_apply_inertial_screening!(
        E_mf::AMReX.JlMultiFab, n_mf::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64}, grid::DGGrid{ND}, lev::Int, electron_mass::Real;
        n_floor::Real = 1.0e-4, rtol::Real = 1.0e-10,
    ) where {ND, P}
    me = Float64(electron_mass); me <= 0.0 && return nothing
    nn = P^ND; nf = Float64(n_floor); backend = cuda_backend()
    dev_offs, ncells = _gpu_mf_flat_offsets(E_mf, backend)
    n_dof = ncells * nn
    rhs_v = KernelAbstractions.allocate(backend, Float64, n_dof)
    _gpu_mf_to_vec!(rhs_v, E_mf, nn, backend)

    u_mf = allocate_field_mf(grid, lev, nn, 1)
    lap_mf = allocate_field_mf(grid, lev, nn, 1)
    t1 = allocate_field_mf(grid, lev, nn, 1)
    t2 = allocate_field_mf(grid, lev, nn, 1)
    mx, my, mz = _mf_max_fab_dims(E_mf); u_d = _mf_desc(u_mf); lap_d = _mf_desc(lap_mf); n_d = _mf_desc(n_mf)
    wg = _choose_wg(mx, my, mz); ndr = (mx, my, mz * u_d.n_fabs)

    GC.@preserve u_mf lap_mf t1 t2 begin
        function matvec!(y, x)
            _gpu_vec_to_mf!(u_mf, x, nn, backend)
            _sbp_laplacian_mf!(lap_mf, u_mf, t1, t2, basis, grid, lev)
            u_d.n_fabs > 0 && _gpu_inertial_screen_y_kernel!(backend, wg)(y, u_d, lap_d, n_d, dev_offs, me, nf, nn; ndrange = ndr)
            return y
        end
        op = _MatrixFreeOp(n_dof, matvec!)
        sol, _ = _krylov_gmres(op, rhs_v; rtol = rtol, atol = 1.0e-14, itmax = 200)
        _gpu_vec_to_mf!(E_mf, sol, nn, backend)
        AMReX.sync_julia_stream!()
    end
    return nothing
end

# ------------------------------------------------------------------------------
# GPU Domain Boundaries (Fields & Vlasov)
# ------------------------------------------------------------------------------

@inline function _facebc_kind_code(kind::Symbol)::Int32
    kind === :periodic && return Int32(0)
    kind === :outflow && return Int32(1)
    kind === :reflecting && return Int32(2)
    kind === :inflow && return Int32(3)
    return Int32(4) # :conducting_wall
end

@kernel function _gpu_domain_bc_fields_kernel!(
        @Const(bx_d), @Const(by_d), @Const(bz_d), @Const(psi_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(ex_d), @Const(ey_d), @Const(ez_d),
        dlo::NTuple{3, Int}, dhi::NTuple{3, Int},
        kinds::NTuple{6, Int32}, bsws::NTuple{6, SVector{3, Float64}},
        shields::NTuple{6, Bool}, has_B0::Bool,
        P::Int, ::Val{ND},
    ) where {ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = bx_d.n_fabs
        if n_fabs > 0
            mnz = bx_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = bx_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    bx_a = e.arr; by_a = by_d.entries[fab].arr; bz_a = bz_d.entries[fab].arr
                    psi_a = psi_d.entries[fab].arr
                    b0x_a = b0x_d.entries[fab].arr; b0y_a = b0y_d.entries[fab].arr; b0z_a = b0z_d.entries[fab].arr
                    ex_a = ex_d.entries[fab].arr; ey_a = ey_d.entries[fab].arr; ez_a = ez_d.entries[fab].arr
                    nf = P^(ND - 1)
                    for pass in 1:2
                        for ax in 1:ND
                            coord = ax == 1 ? i : (ax == 2 ? j : k)
                            for side in 1:2
                                face_idx = 2 * (ax - 1) + side
                                kcode = kinds[face_idx]
                                kcode == Int32(0) && continue
                                ((pass == 2) == (kcode == Int32(3))) || continue
                                dom_edge = side == 1 ? dlo[ax] : dhi[ax]
                                coord == dom_edge || continue
                                face_a = side == 1 ? 1 : P
                                inner_a = side == 1 ? 2 : P - 1
                                bsw = bsws[face_idx]
                                shield = shields[face_idx] && has_B0
                                for s in 1:nf
                                    sp_f = if ND == 1
                                        face_a
                                    elseif ND == 2
                                        ax == 1 ? _vol_node_from_face(Val(2), Val(1), face_a, s, P) :
                                            _vol_node_from_face(Val(2), Val(2), face_a, s, P)
                                    else
                                        ax == 1 ? _vol_node_from_face(Val(3), Val(1), face_a, s, P) :
                                            (
                                                ax == 2 ? _vol_node_from_face(Val(3), Val(2), face_a, s, P) :
                                                _vol_node_from_face(Val(3), Val(3), face_a, s, P)
                                            )
                                    end
                                    sp_i = if ND == 1
                                        inner_a
                                    elseif ND == 2
                                        ax == 1 ? _vol_node_from_face(Val(2), Val(1), inner_a, s, P) :
                                            _vol_node_from_face(Val(2), Val(2), inner_a, s, P)
                                    else
                                        ax == 1 ? _vol_node_from_face(Val(3), Val(1), inner_a, s, P) :
                                            (
                                                ax == 2 ? _vol_node_from_face(Val(3), Val(2), inner_a, s, P) :
                                                _vol_node_from_face(Val(3), Val(3), inner_a, s, P)
                                            )
                                    end
                                    if kcode == Int32(3)
                                        if ND >= 2
                                            bx_a[i, j, k, sp_f] = bsw[1] - (shield ? b0x_a[i, j, k, sp_f] : 0.0)
                                        end
                                        by_a[i, j, k, sp_f] = bsw[2] - (shield ? b0y_a[i, j, k, sp_f] : 0.0)
                                        bz_a[i, j, k, sp_f] = bsw[3] - (shield ? b0z_a[i, j, k, sp_f] : 0.0)
                                        psi_a[i, j, k, sp_f] = 0.0
                                    elseif kcode == Int32(1) || kcode == Int32(2)
                                        if ND >= 2
                                            bx_a[i, j, k, sp_f] = bx_a[i, j, k, sp_i]
                                        end
                                        by_a[i, j, k, sp_f] = by_a[i, j, k, sp_i]; bz_a[i, j, k, sp_f] = bz_a[i, j, k, sp_i]
                                        psi_a[i, j, k, sp_f] = psi_a[i, j, k, sp_i]
                                    elseif kcode == Int32(4)
                                        if ax == 1
                                            if ND >= 2
                                                bx_a[i, j, k, sp_f] = 0.0
                                            end
                                            by_a[i, j, k, sp_f] = by_a[i, j, k, sp_i]
                                            bz_a[i, j, k, sp_f] = bz_a[i, j, k, sp_i]
                                            ey_a[i, j, k, sp_f] = 0.0; ez_a[i, j, k, sp_f] = 0.0
                                        elseif ax == 2
                                            bx_a[i, j, k, sp_f] = bx_a[i, j, k, sp_i]
                                            by_a[i, j, k, sp_f] = 0.0
                                            bz_a[i, j, k, sp_f] = bz_a[i, j, k, sp_i]
                                            ex_a[i, j, k, sp_f] = 0.0; ez_a[i, j, k, sp_f] = 0.0
                                        else
                                            bx_a[i, j, k, sp_f] = bx_a[i, j, k, sp_i]
                                            by_a[i, j, k, sp_f] = by_a[i, j, k, sp_i]
                                            bz_a[i, j, k, sp_f] = 0.0
                                            ex_a[i, j, k, sp_f] = 0.0; ey_a[i, j, k, sp_f] = 0.0
                                        end
                                        psi_a[i, j, k, sp_f] = psi_a[i, j, k, sp_i]
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_apply_domain_boundaries_fields!(
        fields::DGHybridFields{ND}, grid::DGGrid{ND}, bcs::DomainBoundaries, lev::Int = 0,
    ) where {ND}
    L = lev + 1; P = grid.P
    has_B0 = fields.has_B0
    geom = AMReX.geometry(grid, lev); dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dlo = (first(drx), first(dry), first(drz)); dhi = (last(drx), last(dry), last(drz))
    kinds = ntuple(i -> _facebc_kind_code(bcs.faces[i].field_kind), 6)
    bsws = ntuple(i -> bcs.faces[i].B_sw, 6)
    shields = ntuple(i -> bcs.faces[i].shield_B0, 6)
    bx_d = _mf_desc(fields.Bx[L]); bx_d.n_fabs == 0 && return nothing
    b0x_d = has_B0 ? _mf_desc(fields.B0x[L]) : bx_d
    b0y_d = has_B0 ? _mf_desc(fields.B0y[L]) : _mf_desc(fields.By[L])
    b0z_d = has_B0 ? _mf_desc(fields.B0z[L]) : _mf_desc(fields.Bz[L])
    mx, my, mz = _mf_max_fab_dims(fields.Bx[L])
    _with_gpu_stream(grid; sync_on_exit = false) do
        _gpu_domain_bc_fields_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
            bx_d, _mf_desc(fields.By[L]), _mf_desc(fields.Bz[L]), _mf_desc(fields.psi[L]),
            b0x_d, b0y_d, b0z_d,
            _mf_desc(fields.Ex[L]), _mf_desc(fields.Ey[L]), _mf_desc(fields.Ez[L]),
            dlo, dhi, kinds, bsws, shields, has_B0, P, Val(ND);
            ndrange = (mx, my, mz * bx_d.n_fabs),
        )
    end
    return nothing
end

@kernel function _gpu_domain_bc_E_kernel!(
        @Const(ex_d), @Const(ey_d), @Const(ez_d),
        dlo::NTuple{3, Int}, dhi::NTuple{3, Int},
        kinds::NTuple{6, Int32}, esws::NTuple{6, SVector{3, Float64}},
        P::Int, ::Val{ND},
    ) where {ND}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ex_d.n_fabs
        if n_fabs > 0
            mnz = ex_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ex_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ex_a = e.arr; ey_a = ey_d.entries[fab].arr; ez_a = ez_d.entries[fab].arr
                    nf = P^(ND - 1)
                    for ax in 1:ND
                        coord = ax == 1 ? i : (ax == 2 ? j : k)
                        for side in 1:2
                            face_idx = 2 * (ax - 1) + side
                            kcode = kinds[face_idx]
                            (kcode == Int32(3) || kcode == Int32(4)) || continue
                            dom_edge = side == 1 ? dlo[ax] : dhi[ax]
                            coord == dom_edge || continue
                            face_a = side == 1 ? 1 : P
                            esw = esws[face_idx]
                            for s in 1:nf
                                sp_f = if ND == 1
                                    face_a
                                elseif ND == 2
                                    ax == 1 ? _vol_node_from_face(Val(2), Val(1), face_a, s, P) :
                                        _vol_node_from_face(Val(2), Val(2), face_a, s, P)
                                else
                                    ax == 1 ? _vol_node_from_face(Val(3), Val(1), face_a, s, P) :
                                        (
                                            ax == 2 ? _vol_node_from_face(Val(3), Val(2), face_a, s, P) :
                                            _vol_node_from_face(Val(3), Val(3), face_a, s, P)
                                        )
                                end
                                if kcode == Int32(3)
                                    ex_a[i, j, k, sp_f] = esw[1]
                                    ey_a[i, j, k, sp_f] = esw[2]
                                    ez_a[i, j, k, sp_f] = esw[3]
                                else
                                    if ax == 1
                                        ey_a[i, j, k, sp_f] = 0.0; ez_a[i, j, k, sp_f] = 0.0
                                    elseif ax == 2
                                        ex_a[i, j, k, sp_f] = 0.0; ez_a[i, j, k, sp_f] = 0.0
                                    else
                                        ex_a[i, j, k, sp_f] = 0.0; ey_a[i, j, k, sp_f] = 0.0
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_apply_domain_boundaries_E!(
        fields::DGHybridFields{ND}, grid::DGGrid{ND}, bcs::DomainBoundaries, lev::Int = 0,
    ) where {ND}
    L = lev + 1; P = grid.P
    geom = AMReX.geometry(grid, lev); dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dlo = (first(drx), first(dry), first(drz)); dhi = (last(drx), last(dry), last(drz))
    kinds = ntuple(i -> _facebc_kind_code(bcs.faces[i].field_kind), 6)
    esws = ntuple(i -> bcs.faces[i].E_sw, 6)
    ex_d = _mf_desc(fields.Ex[L]); ex_d.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(fields.Ex[L])
    _with_gpu_stream(grid; sync_on_exit = false) do
        _gpu_domain_bc_E_kernel!(cuda_backend(), _choose_wg(mx, my, mz))(
            ex_d, _mf_desc(fields.Ey[L]), _mf_desc(fields.Ez[L]),
            dlo, dhi, kinds, esws, P, Val(ND);
            ndrange = (mx, my, mz * ex_d.n_fabs),
        )
    end
    return nothing
end

@kernel function _gpu_vlasov_inflow_bc_kernel!(
        buf, norm_c::Float64, inv_2v2::Float64, u_sw::SVector{3, Float64},
        vmin::SVector{3, Float64}, dv::SVector{3, Float64},
        ξv::SVector{Pv, Float64}, Nv::NTuple{3, Int}, ::Type{FT},
    ) where {Pv, FT}
    β, γ, δ, s, fc, iv = @index(Global, NTuple)
    @inbounds begin
        rem0 = iv - 1; ivx = rem0 % Nv[1] + 1; rem1 = rem0 ÷ Nv[1]; ivy = rem1 % Nv[2] + 1; ivz = rem1 ÷ Nv[2] + 1
        vx = vmin[1] + dv[1] * ((ivx - 1) + (ξv[β] + 1.0) * 0.5)
        vy = vmin[2] + dv[2] * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
        vz = vmin[3] + dv[3] * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
        d2 = (vx - u_sw[1])^2 + (vy - u_sw[2])^2 + (vz - u_sw[3])^2
        buf[β, γ, δ, s, fc, iv] = FT(norm_c * exp(-d2 * inv_2v2))
    end
end

@kernel function _gpu_vlasov_reflect_bc_kernel!(
        buf, @Const(f), @Const(coords), @Const(blist),
        dom_edge::Int, ::Val{ND}, ::Val{AX}, face_a::Int, P::Int, Pv::Int,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int}, Nv::NTuple{3, Int},
    ) where {ND, AX}
    β, γ, δ, s, idx = @index(Global, NTuple)
    @inbounds begin
        b = blist[idx]
        ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
        on_edge = AX == 1 ? (ci == dom_edge) : (AX == 2 ? (cj == dom_edge) : (ck == dom_edge))
        if on_edge
            ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
            fc = _face_cell_for_axis(Val(AX), ci, cj, ck, rx, ry, rz)
            m_ivx = AX == 1 ? (Nv[1] + 1 - ivx) : ivx
            m_ivy = AX == 2 ? (Nv[2] + 1 - ivy) : ivy
            m_ivz = AX == 3 ? (Nv[3] + 1 - ivz) : ivz
            m_iv = _v_linear(m_ivx, m_ivy, m_ivz, Nv)
            sp = _vol_node_from_face(Val(ND), Val(AX), face_a, s, P)
            mβ = AX == 1 ? (Pv + 1 - β) : β
            mγ = AX == 2 ? (Pv + 1 - γ) : γ
            mδ = AX == 3 ? (Pv + 1 - δ) : δ
            buf[mβ, mγ, mδ, s, fc, m_iv] = f[β, γ, δ, sp, b]
        end
    end
end

function _gpu_apply_domain_boundaries_vlasov!(
        ps::PhaseSpaceLevel{ND, FT}, geom::AMReX.JlGeometry,
        basis_v::GLLBasis{Pv, FT}, grid::DGGrid{ND}, bcs::DomainBoundaries,
    ) where {ND, FT, Pv}
    P = grid.P; Nv = grid.Nv; nf = P^(ND - 1); nv_tot = prod(Nv)
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    vmin = SVector{3, Float64}(grid.vmin); dv = SVector{3, Float64}(grid.dv)
    dom = AMReX.domain(geom); drx, dry, drz = AMReX.bounds(dom)
    dlo = (first(drx), first(dry), first(drz)); dhi = (last(drx), last(dry), last(drz))

    _with_gpu_stream(grid; sync_on_exit = false) do
        for patch in ps.patch_list
            rx, ry, rz = patch.rx, patch.ry, patch.rz
            b = patch.backend
            for ax in 1:ND
                vax = ax == 1 ? Val(1) : (ax == 2 ? Val(2) : Val(3))
                for (face_idx, dom_edge, face_a) in ((2 * ax - 1, dlo[ax], 1), (2 * ax, dhi[ax], P))
                    bc = bcs.faces[face_idx]
                    bc.kind === :periodic && continue
                    (ax == 1 && !(dom_edge in rx)) && continue
                    (ax == 2 && !(dom_edge in ry)) && continue
                    (ax == 3 && !(dom_edge in rz)) && continue
                    buf = patch.f_bc[face_idx]
                    n_fc = size(buf, 5)
                    if bc.kind === :inflow
                        norm_c = bc.n_sw / ((2pi * bc.vth_sw^2)^1.5)
                        inv_2v2 = 1.0 / (2.0 * bc.vth_sw^2)
                        _gpu_vlasov_inflow_bc_kernel!(b)(
                            buf, norm_c, inv_2v2, bc.u_sw, vmin, dv, ξv, Nv, FT;
                            ndrange = (Pv, Pv, Pv, nf, n_fc, nv_tot),
                        )
                    elseif bc.kind === :reflecting || bc.kind === :conducting_wall
                        blist = patch.boundary_blocks[face_idx]
                        nb = length(blist)
                        nb == 0 && continue
                        _gpu_vlasov_reflect_bc_kernel!(b)(
                            buf, patch.f, patch.block_coords, blist,
                            dom_edge, Val(ND), vax, face_a, P, Pv, rx, ry, rz, Nv;
                            ndrange = (Pv, Pv, Pv, nf, nb),
                        )
                    end
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# GPU Electrostatic Poisson & Quasineutral Solvers
# ------------------------------------------------------------------------------

@kernel function _gpu_scatter_poisson_1d_kernel!(
        @Const(ex_d), @Const(ey_d), @Const(ez_d), @Const(phi_d),
        @Const(Ex_all_d), @Const(Phi_all_d), xlo::Int, P::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = ex_d.n_fabs
        if n_fabs > 0
            mnz = ex_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = ex_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    ex = e.arr; ey = ey_d.entries[fab].arr; ez = ez_d.entries[fab].arr; ph = phi_d.entries[fab].arr
                    eidx = i - xlo + 1
                    for a in 1:P
                        ex[i, j, k, a] = Ex_all_d[a, eidx]
                        ey[i, j, k, a] = 0.0
                        ez[i, j, k, a] = 0.0
                        ph[i, j, k, a] = Phi_all_d[a, eidx]
                    end
                end
            end
        end
    end
end

@kernel function _gpu_gather_rho_1d_kernel!(
        rho_d, @Const(n_d), xlo::Int, nbg::Float64, P::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = n_d.n_fabs
        if n_fabs > 0
            mnz = n_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = n_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    na = e.arr
                    eidx = i - xlo + 1
                    for a in 1:P
                        rho_d[a, eidx] = na[i, j, k, a] - nbg
                    end
                end
            end
        end
    end
end

function _gpu_solve_poisson_1d!(
        fields::DGHybridFields{1}, basis::GLLBasis{P, Float64}, grid::DGGrid{1},
        lev::Int = 0; n_bg::Real = 1.0,
    ) where {P}
    L = lev + 1; geom = AMReX.geometry(grid, lev)
    dx = AMReX.cell_sizes(grid, lev)[1]; half_dx = 0.5 * dx
    Mint = basis.M_int; w = basis.w; nbg = Float64(n_bg)
    dom = AMReX.domain(geom); rx_dom = AMReX.bounds(dom)[1]
    Nx = length(rx_dom); xlo = first(rx_dom)
    b = cuda_backend()
    n_d = _mf_desc(fields.n[L]); n_d.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(fields.n[L]); wg = _choose_wg(mx, my, mz)

    rho_dev = KernelAbstractions.zeros(b, Float64, P, Nx)
    _gpu_gather_rho_1d_kernel!(b, wg)(rho_dev, n_d, xlo, nbg, P; ndrange = (mx, my, mz * n_d.n_fabs))
    KernelAbstractions.synchronize(b)
    rho = Array(rho_dev)

    mean_rho = 0.0
    @inbounds for e in 1:Nx, a in 1:P
        mean_rho += rho[a, e] * w[a] * half_dx
    end
    mean_rho /= (Nx * dx); rho .-= mean_rho

    Ex_all = zeros(Float64, P, Nx); running = 0.0
    @inbounds for e in 1:Nx
        for a in 1:P
            s = 0.0
            for m in 1:P
                s += Mint[a, m] * rho[m, e]
            end
            Ex_all[a, e] = running + half_dx * s
        end
        running = Ex_all[P, e]
    end
    mean_Ex = 0.0
    @inbounds for e in 1:Nx, a in 1:P
        mean_Ex += Ex_all[a, e] * w[a] * half_dx
    end
    mean_Ex /= (Nx * dx); Ex_all .-= mean_Ex

    Phi_all = zeros(Float64, P, Nx); running_p = 0.0
    @inbounds for e in 1:Nx
        for a in 1:P
            s = 0.0
            for m in 1:P
                s += Mint[a, m] * (-Ex_all[m, e])
            end
            Phi_all[a, e] = running_p + half_dx * s
        end
        running_p = Phi_all[P, e]
    end
    mean_Phi = sum(Phi_all[a, e] * w[a] * half_dx for e in 1:Nx, a in 1:P) / (Nx * dx)
    Phi_all .-= mean_Phi

    Ex_all_d = Adapt.adapt(b, Ex_all); Phi_all_d = Adapt.adapt(b, Phi_all)
    _gpu_scatter_poisson_1d_kernel!(b, wg)(
        _mf_desc(fields.Ex[L]), _mf_desc(fields.Ey[L]), _mf_desc(fields.Ez[L]), _mf_desc(fields.Phi[L]),
        Ex_all_d, Phi_all_d, xlo, P; ndrange = (mx, my, mz * n_d.n_fabs),
    )
    return nothing
end

@kernel function _gpu_poisson_avg_rhs_kernel!(@Const(r_d), @Const(n_d), w_avg::SVector{NN, Float64}, nbg::Float64) where {NN}
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = r_d.n_fabs
        if n_fabs > 0
            mnz = r_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = r_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    r_arr = e.arr; n_arr = n_d.entries[fab].arr
                    s = 0.0
                    for sp in 1:NN
                        s += w_avg[sp] * (n_arr[i, j, k, sp] - nbg)
                    end
                    r_arr[i, j, k, 1] = -s
                end
            end
        end
    end
end

@kernel function _gpu_poisson_project_phi_kernel!(@Const(phi_d), @Const(sol_d), nn::Int)
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = phi_d.n_fabs
        if n_fabs > 0
            mnz = phi_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = phi_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    phi_arr = e.arr; s_arr = sol_d.entries[fab].arr
                    val = s_arr[i, j, k, 1]
                    for sp in 1:nn
                        phi_arr[i, j, k, sp] = val
                    end
                end
            end
        end
    end
end

@kernel function _gpu_sum_cc_mf_kernel!(fab_sums, fab_cnts, @Const(mf_d), n_fabs::Int)
    tid = Int(@index(Local, Linear))
    wg = @uniform @groupsize()[1]
    fab = Int(@index(Group, Linear))
    sm_s = @localmem Float64 (64,)
    sm_c = @localmem Int64 (64,)
    @inbounds if fab <= n_fabs
        e = mf_d.entries[fab]
        nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
        ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
        arr = e.arr
        tot = nx * ny * nz
        s = 0.0; c = Int64(0)
        for off in 0:wg:(tot - 1)
            lidx = off + tid - 1
            if lidx < tot
                i = ilo + lidx % nx; rem = lidx ÷ nx
                j = jlo + rem % ny; k = klo + rem ÷ ny
                s += Float64(arr[i, j, k, 1])
                c += Int64(1)
            end
        end
        sm_s[tid] = s; sm_c[tid] = c
        @synchronize
        stride = wg ÷ 2
        while stride > 0
            if tid <= stride
                sm_s[tid] += sm_s[tid + stride]
                sm_c[tid] += sm_c[tid + stride]
            end
            @synchronize
            stride ÷= 2
        end
        if tid == 1
            fab_sums[fab] = sm_s[1]
            fab_cnts[fab] = sm_c[1]
        end
    end
end

function _gpu_solve_poisson_amrex!(
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND},
        lev::Int = 0; n_bg::Real = 1.0, reltol::Real = 1.0e-10,
    ) where {ND, P}
    L = lev + 1; nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev); ba = AMReX.box_array(grid, lev); dm = AMReX.dist_map(grid, lev)
    nbg = Float64(n_bg); per = grid.is_periodic; b = cuda_backend()
    nw = spatial_node_weights(basis, Val(ND))
    inv_vol = 1.0 / (2.0^ND)
    w_avg = nw .* inv_vol

    rhs_cc = AMReX.MultiFab(ba, dm, 1, 0)
    sol_cc = AMReX.MultiFab(ba, dm, 1, 1)
    GC.@preserve rhs_cc sol_cc begin
        _with_gpu_stream(grid; sync_on_exit = true) do
            AMReX.set_val!(sol_cc, 0.0)
            r_d = _mf_desc(rhs_cc)
            if r_d.n_fabs > 0
                mx, my, mz = _mf_max_fab_dims(rhs_cc); wg = _choose_wg(mx, my, mz)
                ndr = (mx, my, mz * r_d.n_fabs)
                _gpu_poisson_avg_rhs_kernel!(b, wg)(r_d, _mf_desc(fields.n[L]), w_avg, nbg; ndrange = ndr)
                sums_d = KernelAbstractions.zeros(b, Float64, r_d.n_fabs)
                cnts_d = KernelAbstractions.zeros(b, Int64, r_d.n_fabs)
                _gpu_sum_cc_mf_kernel!(b, 64)(sums_d, cnts_d, r_d, r_d.n_fabs; ndrange = 64 * r_d.n_fabs)
                AMReX.sync_julia_stream!()
                loc_sum = sum(Array(sums_d))
                loc_cnt = sum(Array(cnts_d))
                glob_sum = Float64(AMReX.parallel_reduce_sum_real(loc_sum))
                glob_cnt = Int64(AMReX.parallel_reduce_sum_long(loc_cnt))
                mean_rhs = glob_sum / max(Int64(1), glob_cnt)
                AMReX.plus_val!(rhs_cc, -mean_rhs, Int32(0), Int32(1), Int32(0))
                solve_cell_poisson_mlmg!(
                    sol_cc, rhs_cc, geom, ba, dm;
                    is_periodic = per, hidden_direction = (ND == 2 ? 2 : -1),
                    subtract_mean = false, reltol = reltol,
                )
                _gpu_poisson_project_phi_kernel!(b, wg)(_mf_desc(fields.Phi[L]), _mf_desc(sol_cc), nn; ndrange = ndr)
                _grad_phi_to_E!(fields, basis, grid, lev)
            end
        end
    end
    return nothing
end

@kernel function _gpu_poisson_rhs_vec_kernel!(
        rhs_v, @Const(n_d), @Const(cell_offsets), nbg::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = n_d.n_fabs
        if n_fabs > 0
            mnz = n_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = n_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    na = e.arr
                    ic_glob = cell_offsets[fab] + (i0 - 1) + nx * ((j0 - 1) + ny * k_loc)
                    base = ic_glob * nn
                    for c in 1:nn
                        rhs_v[base + c] = na[i, j, k, c] - nbg
                    end
                end
            end
        end
    end
end

function _gpu_solve_poisson_dg_krylov!(
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND},
        lev::Int = 0; n_bg::Real = 1.0, rtol::Real = 1.0e-10,
    ) where {ND, P}
    L = lev + 1; nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev); per = grid.is_periodic; nbg = Float64(n_bg)
    b = cuda_backend()
    dev_offs, ncells = _gpu_mf_flat_offsets(fields.Phi[L], b)
    n_dof = ncells * nn
    rhs_v = KernelAbstractions.allocate(b, Float64, n_dof)
    n_d = _mf_desc(fields.n[L]); n_d.n_fabs == 0 && return nothing
    mx, my, mz = _mf_max_fab_dims(fields.n[L]); wg = _choose_wg(mx, my, mz)
    _gpu_poisson_rhs_vec_kernel!(b, wg)(rhs_v, n_d, dev_offs, nbg, nn; ndrange = (mx, my, mz * n_d.n_fabs))
    rhs_v .-= sum(rhs_v) / max(1, n_dof)

    u_mf = allocate_field_mf(grid, lev, nn, 1)
    lap_mf = allocate_field_mf(grid, lev, nn, 1)
    t1 = allocate_field_mf(grid, lev, nn, 1)
    t2 = allocate_field_mf(grid, lev, nn, 1)
    GC.@preserve u_mf lap_mf t1 t2 begin
        function matvec!(y, x)
            _gpu_vec_to_mf!(u_mf, x, nn, b)
            _sbp_laplacian_mf!(lap_mf, u_mf, t1, t2, basis, grid, lev)
            _gpu_mf_to_vec!(y, lap_mf, nn, b)
            mx_mean = sum(x) / max(1, n_dof)
            y .= .-y .+ mx_mean
            return y
        end
        op = _MatrixFreeOp(n_dof, matvec!)
        sol, _ = _krylov_gmres(op, rhs_v; rtol = rtol, atol = 1.0e-14, itmax = 400)
        sol .-= sum(sol) / max(1, n_dof)
        _gpu_vec_to_mf!(fields.Phi[L], sol, nn, b)

        _grad_phi_to_E!(fields, basis, grid, lev)
        AMReX.sync_julia_stream!()
    end
    return nothing
end

@inline function _gpu_electron_mobility_tensor(bx::Float64, by::Float64, bz::Float64, alpha_e::Float64)
    a2 = alpha_e * alpha_e
    b2 = bx * bx + by * by + bz * bz
    inv_d = inv(alpha_e * (a2 + b2))
    return SMatrix{3, 3, Float64, 9}(
        (a2 + bx * bx) * inv_d,
        (by * bx + alpha_e * bz) * inv_d,
        (bz * bx - alpha_e * by) * inv_d,
        (bx * by - alpha_e * bz) * inv_d,
        (a2 + by * by) * inv_d,
        (bz * by + alpha_e * bx) * inv_d,
        (bx * bz + alpha_e * by) * inv_d,
        (by * bz - alpha_e * bx) * inv_d,
        (a2 + bz * bz) * inv_d,
    )
end

@kernel function _gpu_qn_rhs_flux_kernel!(
        @Const(fx_d), @Const(fy_d), @Const(fz_d),
        @Const(n_d), @Const(ux_d), @Const(uy_d), @Const(uz_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(dnx_d), @Const(dny_d), @Const(dnz_d),
        has_B0::Bool, nf::Float64, alpha_e::Float64, Te_f::Float64,
        e0::SVector{3, Float64}, unv::SVector{3, Float64}, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = fx_d.n_fabs
        if n_fabs > 0
            mnz = fx_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = fx_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    fxa = e.arr; fya = fy_d.entries[fab].arr; fza = fz_d.entries[fab].arr
                    na = n_d.entries[fab].arr
                    ux = ux_d.entries[fab].arr; uy = uy_d.entries[fab].arr; uz = uz_d.entries[fab].arr
                    bx = bx_d.entries[fab].arr; by = by_d.entries[fab].arr; bz = bz_d.entries[fab].arr
                    b0x = b0x_d.entries[fab].arr; b0y = b0y_d.entries[fab].arr; b0z = b0z_d.entries[fab].arr
                    gx = dnx_d.entries[fab].arr; gy = dny_d.entries[fab].arr; gz = dnz_d.entries[fab].arr
                    for c in 1:nn
                        nv = max(na[i, j, k, c], nf)
                        btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                        bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                        btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                        mu = _gpu_electron_mobility_tensor(btx, bty, btz, alpha_e)
                        force = nv .* e0 .+ Te_f .* SVector{3, Float64}(gx[i, j, k, c], gy[i, j, k, c], gz[i, j, k, c])
                        muf = mu * force
                        fxa[i, j, k, c] = nv * (ux[i, j, k, c] - unv[1]) + muf[1]
                        fya[i, j, k, c] = nv * (uy[i, j, k, c] - unv[2]) + muf[2]
                        fza[i, j, k, c] = nv * (uz[i, j, k, c] - unv[3]) + muf[3]
                    end
                end
            end
        end
    end
end

@kernel function _gpu_qn_matvec_flux_kernel!(
        @Const(fx_d), @Const(fy_d), @Const(fz_d),
        @Const(n_d), @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(dpx_d), @Const(dpy_d), @Const(dpz_d),
        has_B0::Bool, nf::Float64, alpha_e::Float64, nn::Int,
    )
    i0, j0, k0_fab = @index(Global, NTuple)
    @inbounds begin
        n_fabs = fx_d.n_fabs
        if n_fabs > 0
            mnz = fx_d.mnz
            fab = (k0_fab - 1) ÷ mnz + 1; k_loc = (k0_fab - 1) % mnz
            if fab <= n_fabs
                e = fx_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
                if i0 <= nx && j0 <= ny && (k_loc + 1) <= nz
                    i = Int(e.valid_lo[1]) + i0 - 1; j = Int(e.valid_lo[2]) + j0 - 1; k = Int(e.valid_lo[3]) + k_loc
                    fxa = e.arr; fya = fy_d.entries[fab].arr; fza = fz_d.entries[fab].arr
                    na = n_d.entries[fab].arr
                    bx = bx_d.entries[fab].arr; by = by_d.entries[fab].arr; bz = bz_d.entries[fab].arr
                    b0x = b0x_d.entries[fab].arr; b0y = b0y_d.entries[fab].arr; b0z = b0z_d.entries[fab].arr
                    gx = dpx_d.entries[fab].arr; gy = dpy_d.entries[fab].arr; gz = dpz_d.entries[fab].arr
                    for c in 1:nn
                        nv = max(na[i, j, k, c], nf)
                        btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                        bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                        btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                        mu = _gpu_electron_mobility_tensor(btx, bty, btz, alpha_e)
                        flux = (nv * mu) * SVector{3, Float64}(gx[i, j, k, c], gy[i, j, k, c], gz[i, j, k, c])
                        fxa[i, j, k, c] = flux[1]
                        fya[i, j, k, c] = flux[2]
                        fza[i, j, k, c] = flux[3]
                    end
                end
            end
        end
    end
end

function _gpu_solve_quasineutral!(
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND},
        lev::Int = 0; Te::Real = 1.0, nu_en::Real = 1.0, electron_mass::Real = 1.0e-3,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0), un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        n_floor::Real = 1.0e-4, rtol::Real = 1.0e-9,
    ) where {ND, P}
    L = lev + 1; nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev); per = grid.is_periodic
    alpha_e = Float64(electron_mass) * Float64(nu_en)
    alpha_e > 0.0 || throw(ArgumentError("solve_quasineutral! requires electron_mass * nu_en > 0"))
    Te_f = Float64(Te); nf = Float64(n_floor)
    e0 = SVector{3, Float64}(Float64(E0[1]), Float64(E0[2]), Float64(E0[3]))
    unv = SVector{3, Float64}(Float64(un[1]), Float64(un[2]), Float64(un[3]))
    has_B0 = fields.has_B0
    b = cuda_backend()

    dnx = allocate_field_mf(grid, lev, nn, 1); dny = allocate_field_mf(grid, lev, nn, 1); dnz = allocate_field_mf(grid, lev, nn, 1)
    fx = allocate_field_mf(grid, lev, nn, 1); fy = allocate_field_mf(grid, lev, nn, 1); fz = allocate_field_mf(grid, lev, nn, 1)
    rhs_mf = allocate_field_mf(grid, lev, nn, 1); tmp = allocate_field_mf(grid, lev, nn, 1)
    phi_mf = allocate_field_mf(grid, lev, nn, 1)
    dpx = allocate_field_mf(grid, lev, nn, 1); dpy = allocate_field_mf(grid, lev, nn, 1); dpz = allocate_field_mf(grid, lev, nn, 1)

    GC.@preserve dnx dny dnz fx fy fz rhs_mf tmp phi_mf dpx dpy dpz begin
        AMReX.set_val!(dnx, 0.0); AMReX.set_val!(dny, 0.0); AMReX.set_val!(dnz, 0.0)
        _gpu_fill_field_ghosts!(fields.n[L], geom, P, Val(ND); is_periodic = per)
        _gpu_spatial_derivative_mf!(dnx, fields.n[L], basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
        ND >= 2 && _gpu_spatial_derivative_mf!(dny, fields.n[L], basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
        ND >= 3 && _gpu_spatial_derivative_mf!(dnz, fields.n[L], basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)

        fx_d = _mf_desc(fx); fy_d = _mf_desc(fy); fz_d = _mf_desc(fz)
        fx_d.n_fabs == 0 && return nothing
        mx, my, mz = _mf_max_fab_dims(fx); wg = _choose_wg(mx, my, mz); ndr = (mx, my, mz * fx_d.n_fabs)
        bx_d = _mf_desc(fields.Bx[L]); by_d = _mf_desc(fields.By[L]); bz_d = _mf_desc(fields.Bz[L])
        b0x_d = has_B0 ? _mf_desc(fields.B0x[L]) : bx_d
        b0y_d = has_B0 ? _mf_desc(fields.B0y[L]) : by_d
        b0z_d = has_B0 ? _mf_desc(fields.B0z[L]) : bz_d
        n_d = _mf_desc(fields.n[L])

        _gpu_qn_rhs_flux_kernel!(b, wg)(
            fx_d, fy_d, fz_d, n_d,
            _mf_desc(fields.ux[L]), _mf_desc(fields.uy[L]), _mf_desc(fields.uz[L]),
            bx_d, by_d, bz_d, b0x_d, b0y_d, b0z_d,
            _mf_desc(dnx), _mf_desc(dny), _mf_desc(dnz),
            has_B0, nf, alpha_e, Te_f, e0, unv, nn; ndrange = ndr,
        )

        _gpu_spatial_derivative_mf!(rhs_mf, fx, basis, geom, Val(ND), Val(1); is_periodic = per)
        if ND >= 2
            _gpu_spatial_derivative_mf!(tmp, fy, basis, geom, Val(ND), Val(2); is_periodic = per)
            AMReX.saxpy!(rhs_mf, 1.0, tmp, 0, 0, nn, 0)
        end
        if ND >= 3
            _gpu_spatial_derivative_mf!(tmp, fz, basis, geom, Val(ND), Val(3); is_periodic = per)
            AMReX.saxpy!(rhs_mf, 1.0, tmp, 0, 0, nn, 0)
        end

        _, ncells = _gpu_mf_flat_offsets(rhs_mf, b)
        n_dof = ncells * nn
        rhs_v = KernelAbstractions.allocate(b, Float64, n_dof)
        _gpu_mf_to_vec!(rhs_v, rhs_mf, nn, b)
        rhs_v .-= sum(rhs_v) / max(1, n_dof)

        dpx_d = _mf_desc(dpx); dpy_d = _mf_desc(dpy); dpz_d = _mf_desc(dpz)
        function matvec!(y, x)
            _gpu_vec_to_mf!(phi_mf, x, nn, b)
            _gpu_fill_field_ghosts!(phi_mf, geom, P, Val(ND); is_periodic = per)
            _gpu_spatial_derivative_mf!(dpx, phi_mf, basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
            if ND >= 2
                _gpu_spatial_derivative_mf!(dpy, phi_mf, basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
            else
                AMReX.set_val!(dpy, 0.0)
            end
            if ND >= 3
                _gpu_spatial_derivative_mf!(dpz, phi_mf, basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
            else
                AMReX.set_val!(dpz, 0.0)
            end
            _gpu_qn_matvec_flux_kernel!(b, wg)(
                fx_d, fy_d, fz_d, n_d, bx_d, by_d, bz_d, b0x_d, b0y_d, b0z_d,
                dpx_d, dpy_d, dpz_d, has_B0, nf, alpha_e, nn; ndrange = ndr,
            )
            _gpu_spatial_derivative_mf!(rhs_mf, fx, basis, geom, Val(ND), Val(1); is_periodic = per)
            if ND >= 2
                _gpu_spatial_derivative_mf!(tmp, fy, basis, geom, Val(ND), Val(2); is_periodic = per)
                AMReX.saxpy!(rhs_mf, 1.0, tmp, 0, 0, nn, 0)
            end
            if ND >= 3
                _gpu_spatial_derivative_mf!(tmp, fz, basis, geom, Val(ND), Val(3); is_periodic = per)
                AMReX.saxpy!(rhs_mf, 1.0, tmp, 0, 0, nn, 0)
            end
            _gpu_mf_to_vec!(y, rhs_mf, nn, b)
            mx_mean = sum(x) / max(1, n_dof)
            y .+= mx_mean
            return y
        end

        op = _MatrixFreeOp(n_dof, matvec!)
        sol, _ = _krylov_gmres(op, rhs_v; rtol = rtol, atol = 1.0e-14, itmax = 400)
        sol .-= sum(sol) / max(1, n_dof)
        _gpu_vec_to_mf!(fields.Phi[L], sol, nn, b)

        _grad_phi_to_E!(fields, basis, grid, lev; E0 = e0)
        AMReX.sync_julia_stream!()
    end
    return nothing
end

# ------------------------------------------------------------------------------
# GPU Vlasov CFL Max Reduction
# ------------------------------------------------------------------------------

@kernel function _gpu_vlasov_dt_reduce_kernel!(
        out,
        @Const(ex_d), @Const(ey_d), @Const(ez_d),
        @Const(bx_d), @Const(by_d), @Const(bz_d),
        @Const(b0x_d), @Const(b0y_d), @Const(b0z_d),
        @Const(mask_d), nn::Int, has_B0::Bool, has_mask::Bool,
    )
    tid = @index(Local); fab = @index(Group)
    s_em = @localmem Float64 _REDUCE_WG
    s_bm = @localmem Float64 _REDUCE_WG
    @inbounds begin
        e = ex_d.entries[fab]; nx = Int(e.valid_dims[1]); ny = Int(e.valid_dims[2]); nz = Int(e.valid_dims[3])
        ilo = Int(e.valid_lo[1]); jlo = Int(e.valid_lo[2]); klo = Int(e.valid_lo[3])
        ncells = nx * ny * nz
        ex = e.arr; ey = ey_d.entries[fab].arr; ez = ez_d.entries[fab].arr
        bx = bx_d.entries[fab].arr; by = by_d.entries[fab].arr; bz = bz_d.entries[fab].arr
        b0x = b0x_d.entries[fab].arr; b0y = b0y_d.entries[fab].arr; b0z = b0z_d.entries[fab].arr
        ct_a = mask_d.entries[fab].arr

        em_loc = 0.0; bm_loc = 0.0
        ic = tid
        while ic <= ncells
            rem0 = ic - 1; di = rem0 % nx; rem1 = rem0 ÷ nx; dj = rem1 % ny; dk = rem1 ÷ ny
            i = ilo + di; j = jlo + dj; k = klo + dk
            if !(has_mask && ct_a[i, j, k, 1] == Int32(2))
                for c in 1:nn
                    em_loc = max(em_loc, max(abs(ex[i, j, k, c]), max(abs(ey[i, j, k, c]), abs(ez[i, j, k, c]))))
                    if has_B0
                        bt2 = (bx[i, j, k, c] + b0x[i, j, k, c])^2 +
                            (by[i, j, k, c] + b0y[i, j, k, c])^2 +
                            (bz[i, j, k, c] + b0z[i, j, k, c])^2
                        bm_loc = max(bm_loc, sqrt(bt2))
                    else
                        bm_loc = max(bm_loc, max(abs(bx[i, j, k, c]), max(abs(by[i, j, k, c]), abs(bz[i, j, k, c]))))
                    end
                end
            end
            ic += _REDUCE_WG
        end
        s_em[tid] = em_loc; s_bm[tid] = bm_loc
        @synchronize()
        stride = _REDUCE_WG ÷ 2
        while stride >= 1
            if tid <= stride
                s_em[tid] = max(s_em[tid], s_em[tid + stride])
                s_bm[tid] = max(s_bm[tid], s_bm[tid + stride])
            end
            @synchronize()
            stride ÷= 2
        end
        if tid == 1
            out[1, fab] = s_em[1]
            out[2, fab] = s_bm[1]
        end
    end
end

function _gpu_vlasov_dt_field_bounds(sim)::Tuple{Float64, Float64}
    grid = sim.grid; ND = ndim_spatial(grid)
    nn = sim.fields.n_nodes; has_B0 = sim.fields.has_B0
    has_mask = sim.obstacle_masks !== nothing
    b = cuda_backend()
    loc_emax = 0.0; loc_bmax = ND == 1 ? abs(grid.Bx0) : 0.0
    _with_gpu_stream(grid; sync_on_exit = true) do
        for lev in 0:finest_level(grid)
            L = lev + 1
            ex_d = _mf_desc(sim.fields.Ex[L]); nfabs = ex_d.n_fabs
            nfabs == 0 && continue
            out_d = KernelAbstractions.allocate(b, Float64, 2, nfabs)
            bx_d = _mf_desc(sim.fields.Bx[L]); by_d = _mf_desc(sim.fields.By[L]); bz_d = _mf_desc(sim.fields.Bz[L])
            b0x_d = has_B0 ? _mf_desc(sim.fields.B0x[L]) : bx_d
            b0y_d = has_B0 ? _mf_desc(sim.fields.B0y[L]) : by_d
            b0z_d = has_B0 ? _mf_desc(sim.fields.B0z[L]) : bz_d
            mask_d = has_mask ? _mf_desc(sim.obstacle_masks[L]) : bx_d
            _gpu_vlasov_dt_reduce_kernel!(b, _REDUCE_WG)(
                out_d, ex_d, _mf_desc(sim.fields.Ey[L]), _mf_desc(sim.fields.Ez[L]),
                bx_d, by_d, bz_d, b0x_d, b0y_d, b0z_d, mask_d, nn, has_B0, has_mask;
                ndrange = _REDUCE_WG * nfabs,
            )
            KernelAbstractions.synchronize(b)
            out_h = Array(out_d)
            for f in 1:nfabs
                loc_emax = max(loc_emax, out_h[1, f])
                loc_bmax = max(loc_bmax, out_h[2, f])
            end
        end
    end
    return (loc_emax, loc_bmax)
end
