# ==============================================================================
# Strong-Form SBP-SAT DG Field Operators on AMReX MultiFabs
# ==============================================================================

function _cpu_spatial_derivative_mf!(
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
    if fill_ghosts
        _cpu_fill_field_ghosts!(U_mf, geom, P, Val(ND); is_periodic = is_periodic, bc_type = bc_type)
    end
    inv_h = Float64(AMReX.inv_cell_size(geom, Int32(AX - 1)))
    factor = 2.0 * inv_h
    D = basis.D
    winv1 = basis.w_inv[1]
    winvP = basis.w_inv[P]

    AMReX.each_fab(dU_mf) do mfi, vbx, d_arr
        u_arr = AMReX.array4(U_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        _sbp_fab_loop!(d_arr, u_arr, rx, ry, rz, D, winv1, winvP, factor, Val(ND), Val(AX), Val(P))
    end
    return nothing
end

@inline function _spatial_derivative_mf!(
        dU_mf::AMReX.JlMultiFab,
        U_mf::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        geom::AMReX.JlGeometry,
        ::Val{ND},
        ::Val{AX},
        ::Val{GPU};
        is_periodic::NTuple{3, Bool} = (true, true, true),
        bc_type::Symbol = :outflow,
        fill_ghosts::Bool = true,
    ) where {ND, AX, P, GPU}
    if GPU
        return _gpu_spatial_derivative_mf!(
            dU_mf, U_mf, basis, geom, Val(ND), Val(AX);
            is_periodic = is_periodic, bc_type = bc_type, fill_ghosts = fill_ghosts,
        )
    end
    return _cpu_spatial_derivative_mf!(
        dU_mf, U_mf, basis, geom, Val(ND), Val(AX);
        is_periodic = is_periodic, bc_type = bc_type, fill_ghosts = fill_ghosts,
    )
end

"""
    spatial_derivative_mf!(dU_mf, U_mf, basis, geom, ::Val{ND}, ::Val{AX};
                           is_periodic=(true,true,true), bc_type=:outflow, fill_ghosts=true)

Compute strong-form SBP-SAT DG spatial derivative `∂U/∂x_{AX}` on AMReX `MultiFab`s
with central interface flux. Reads adjacent elements `(i±1, j±1, k±1)` directly from
the `nghost = 1` guard layer populated by `fill_field_ghosts!`.
"""
function spatial_derivative_mf!(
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
    if _is_gpu_mf(dU_mf)
        return _gpu_spatial_derivative_mf!(
            dU_mf, U_mf, basis, geom, Val(ND), Val(AX);
            is_periodic = is_periodic, bc_type = bc_type, fill_ghosts = fill_ghosts,
        )
    end
    return _cpu_spatial_derivative_mf!(
        dU_mf, U_mf, basis, geom, Val(ND), Val(AX);
        is_periodic = is_periodic, bc_type = bc_type, fill_ghosts = fill_ghosts,
    )
end

@muladd @inline function _sbp_line_apply!(
        d_arr, u_arr, i::Int, j::Int, k::Int, u_L_ext::Float64, u_R_ext::Float64,
        D::SMatrix{P, P, Float64}, winv1::Float64, winvP::Float64, factor::Float64,
        idx_fn::F, ::Val{P},
    ) where {P, F}
    u = SVector{P, Float64}(ntuple(m -> @inbounds(u_arr[i, j, k, idx_fn(m)]), Val(P)))
    du = D * u
    sat1 = -0.5 * (u_L_ext - u[1]) * winv1
    satP = 0.5 * (u_R_ext - u[P]) * winvP
    @inbounds for a in 1:P
        sat = a == 1 ? sat1 : (a == P ? satP : 0.0)
        d_arr[i, j, k, idx_fn(a)] = factor * (du[a] + sat)
    end
    return nothing
end

@muladd function _sbp_fab_loop!(
        d_arr, u_arr, rx, ry, rz, D::SMatrix{P, P, Float64},
        winv1::Float64, winvP::Float64, factor::Float64,
        ::Val{1}, ::Val{1}, ::Val{P},
    ) where {P}
    @inbounds for k in rz, j in ry, i in rx
        _sbp_line_apply!(
            d_arr, u_arr, i, j, k,
            u_arr[i - 1, j, k, P], u_arr[i + 1, j, k, 1],
            D, winv1, winvP, factor, identity, Val(P),
        )
    end
    return nothing
end

@muladd function _sbp_fab_loop!(
        d_arr, u_arr, rx, ry, rz, D::SMatrix{P, P, Float64},
        winv1::Float64, winvP::Float64, factor::Float64,
        ::Val{2}, ::Val{1}, ::Val{P},
    ) where {P}
    @inbounds for k in rz, j in ry, i in rx
        for ay in 1:P
            base = P * (ay - 1)
            _sbp_line_apply!(
                d_arr, u_arr, i, j, k,
                u_arr[i - 1, j, k, P + base], u_arr[i + 1, j, k, 1 + base],
                D, winv1, winvP, factor, a -> a + base, Val(P),
            )
        end
    end
    return nothing
end

@muladd function _sbp_fab_loop!(
        d_arr, u_arr, rx, ry, rz, D::SMatrix{P, P, Float64},
        winv1::Float64, winvP::Float64, factor::Float64,
        ::Val{2}, ::Val{2}, ::Val{P},
    ) where {P}
    @inbounds for k in rz, j in ry, i in rx
        for ax in 1:P
            _sbp_line_apply!(
                d_arr, u_arr, i, j, k,
                u_arr[i, j - 1, k, node_index_2d(ax, P, P)],
                u_arr[i, j + 1, k, node_index_2d(ax, 1, P)],
                D, winv1, winvP, factor, a -> node_index_2d(ax, a, P), Val(P),
            )
        end
    end
    return nothing
end

@muladd function _sbp_fab_loop!(
        d_arr, u_arr, rx, ry, rz, D::SMatrix{P, P, Float64},
        winv1::Float64, winvP::Float64, factor::Float64,
        ::Val{3}, ::Val{1}, ::Val{P},
    ) where {P}
    @inbounds for k in rz, j in ry, i in rx
        for az in 1:P, ay in 1:P
            _sbp_line_apply!(
                d_arr, u_arr, i, j, k,
                u_arr[i - 1, j, k, node_index_3d(P, ay, az, P)],
                u_arr[i + 1, j, k, node_index_3d(1, ay, az, P)],
                D, winv1, winvP, factor, a -> node_index_3d(a, ay, az, P), Val(P),
            )
        end
    end
    return nothing
end

@muladd function _sbp_fab_loop!(
        d_arr, u_arr, rx, ry, rz, D::SMatrix{P, P, Float64},
        winv1::Float64, winvP::Float64, factor::Float64,
        ::Val{3}, ::Val{2}, ::Val{P},
    ) where {P}
    @inbounds for k in rz, j in ry, i in rx
        for az in 1:P, ax in 1:P
            _sbp_line_apply!(
                d_arr, u_arr, i, j, k,
                u_arr[i, j - 1, k, node_index_3d(ax, P, az, P)],
                u_arr[i, j + 1, k, node_index_3d(ax, 1, az, P)],
                D, winv1, winvP, factor, a -> node_index_3d(ax, a, az, P), Val(P),
            )
        end
    end
    return nothing
end

@muladd function _sbp_fab_loop!(
        d_arr, u_arr, rx, ry, rz, D::SMatrix{P, P, Float64},
        winv1::Float64, winvP::Float64, factor::Float64,
        ::Val{3}, ::Val{3}, ::Val{P},
    ) where {P}
    @inbounds for k in rz, j in ry, i in rx
        for ay in 1:P, ax in 1:P
            _sbp_line_apply!(
                d_arr, u_arr, i, j, k,
                u_arr[i, j, k - 1, node_index_3d(ax, ay, P, P)],
                u_arr[i, j, k + 1, node_index_3d(ax, ay, 1, P)],
                D, winv1, winvP, factor, a -> node_index_3d(ax, ay, a, P), Val(P),
            )
        end
    end
    return nothing
end

# ==============================================================================
# Current Density J = ∇ × B
# ==============================================================================

"Compute current density `J = ∇ × B` on AMR level `lev` using SBP-SAT DG derivatives."
function compute_current_density!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND, GPU},
        lev::Int = 0,
    ) where {ND, P, GPU}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    Jx, Jy, Jz = fields.Jx[L], fields.Jy[L], fields.Jz[L]
    Bx, By, Bz = fields.Bx[L], fields.By[L], fields.Bz[L]
    d1, d2 = fields.d1[L], fields.d2[L]
    nn = fields.n_nodes
    vg = Val(GPU)

    if ND == 1
        AMReX.set_val!(Jx, 0.0)
        _spatial_derivative_mf!(Jy, Bz, basis, geom, Val(1), Val(1), vg; is_periodic = per)
        AMReX.scale!(Jy, -1.0)
        _spatial_derivative_mf!(Jz, By, basis, geom, Val(1), Val(1), vg; is_periodic = per)
    elseif ND == 2
        _fill_field_ghosts!(Bx, geom, P, Val(2), vg; is_periodic = per)
        _fill_field_ghosts!(By, geom, P, Val(2), vg; is_periodic = per)
        _fill_field_ghosts!(Bz, geom, P, Val(2), vg; is_periodic = per)
        _spatial_derivative_mf!(Jx, Bz, basis, geom, Val(2), Val(2), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(Jy, Bz, basis, geom, Val(2), Val(1), vg; is_periodic = per, fill_ghosts = false)
        AMReX.scale!(Jy, -1.0)
        _spatial_derivative_mf!(d1, By, basis, geom, Val(2), Val(1), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, Bx, basis, geom, Val(2), Val(2), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(Jz, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
    else # ND == 3
        _fill_field_ghosts!(Bx, geom, P, Val(3), vg; is_periodic = per)
        _fill_field_ghosts!(By, geom, P, Val(3), vg; is_periodic = per)
        _fill_field_ghosts!(Bz, geom, P, Val(3), vg; is_periodic = per)
        # Jx = ∂Bz/∂y - ∂By/∂z
        _spatial_derivative_mf!(d1, Bz, basis, geom, Val(3), Val(2), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, By, basis, geom, Val(3), Val(3), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(Jx, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
        # Jy = ∂Bx/∂z - ∂Bz/∂x
        _spatial_derivative_mf!(d1, Bx, basis, geom, Val(3), Val(3), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, Bz, basis, geom, Val(3), Val(1), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(Jy, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
        # Jz = ∂By/∂x - ∂Bx/∂y
        _spatial_derivative_mf!(d1, By, basis, geom, Val(3), Val(1), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, Bx, basis, geom, Val(3), Val(2), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(Jz, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
    end
    return nothing
end

# ==============================================================================
# Generalized Ohm's Law: E = -u × B + (J × B - ∇Pe) / n + η J
# ==============================================================================

@muladd function _ohm_fab_loop!(
        ex_arr, ey_arr, ez_arr,
        bx_arr, by_arr, bz_arr,
        b0x_arr, b0y_arr, b0z_arr,
        n_arr, ux_arr, uy_arr, uz_arr,
        jx_arr, jy_arr, jz_arr,
        dpx, dpy, dpz,
        rx, ry, rz, nn::Int,
        nf_f::Float64, eta_f::Float64, di_scale::Float64, alpha_e::Float64,
        unx::Float64, uny::Float64, unz::Float64,
        has_B0::Bool, has_grad_pe::Bool,
        use_tikhonov::Bool = false,
    )
    @inbounds for c in 1:nn, k in rz, j in ry, i in rx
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
    return nothing
end

@inline function _validate_electron_model(::Val{EM}) where {EM}
    (EM === :isothermal || EM === :adiabatic || EM === :pe || EM === :cgl || EM === :inertial) && return nothing
    throw(ArgumentError("Unsupported electron_model :$EM"))
end

function _compute_ohm_electric_field!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND, GPU},
        lev::Int,
        ::Val{EM},
        Te_f::Float64,
        ge_f::Float64,
        me_f::Float64,
        nu_en_f::Float64,
        un::NTuple{3, Float64},
        eta_f::Float64,
        nf_f::Float64,
    ) where {ND, P, GPU, EM}
    _validate_electron_model(Val(EM))
    if GPU
        return _gpu_compute_ohm_electric_field!(
            fields, basis, grid, lev, Val(EM),
            Te_f, ge_f, me_f, nu_en_f, un, eta_f, nf_f,
        )
    end
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = fields.n_nodes
    has_B0 = fields.has_B0

    compute_current_density!(fields, basis, grid, lev)

    alpha_e = me_f * nu_en_f
    unx, uny, unz = un[1], un[2], un[3]

    has_grad_pe = (EM === :cgl) || (EM === :pe) || (Te_f > 0.0)
    if EM === :cgl
        cgl_pressure_divergence!(fields.d1[L], fields.d2[L], fields.d3[L], fields, basis, grid, lev)
    elseif has_grad_pe
        if EM !== :pe
            is_adi = EM === :adiabatic
            AMReX.each_fab(fields.Pe[L]) do mfi, vbx, pe_arr
                n_arr = AMReX.array4(fields.n[L], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    nv = max(n_arr[i, j, k, c], nf_f)
                    pe_arr[i, j, k, c] = is_adi ? (Te_f * nv^ge_f) : (Te_f * nv)
                end
            end
        end
        _cpu_fill_field_ghosts!(fields.Pe[L], geom, P, Val(ND); is_periodic = per)
        _cpu_spatial_derivative_mf!(fields.d1[L], fields.Pe[L], basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
        if ND >= 2
            _cpu_spatial_derivative_mf!(fields.d2[L], fields.Pe[L], basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
        else
            AMReX.set_val!(fields.d2[L], 0.0)
        end
        if ND >= 3
            _cpu_spatial_derivative_mf!(fields.d3[L], fields.Pe[L], basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
        else
            AMReX.set_val!(fields.d3[L], 0.0)
        end
    end

    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_arr
        ey_arr = AMReX.array4(fields.Ey[L], mfi)
        ez_arr = AMReX.array4(fields.Ez[L], mfi)
        bx_arr = AMReX.array4(fields.Bx[L], mfi)
        by_arr = AMReX.array4(fields.By[L], mfi)
        bz_arr = AMReX.array4(fields.Bz[L], mfi)
        b0x_arr = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx_arr
        b0y_arr = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by_arr
        b0z_arr = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz_arr
        n_arr = AMReX.array4(fields.n[L], mfi)
        ux_arr = AMReX.array4(fields.ux[L], mfi)
        uy_arr = AMReX.array4(fields.uy[L], mfi)
        uz_arr = AMReX.array4(fields.uz[L], mfi)
        jx_arr = AMReX.array4(fields.Jx[L], mfi)
        jy_arr = AMReX.array4(fields.Jy[L], mfi)
        jz_arr = AMReX.array4(fields.Jz[L], mfi)
        dpx = AMReX.array4(fields.d1[L], mfi)
        dpy = AMReX.array4(fields.d2[L], mfi)
        dpz = AMReX.array4(fields.d3[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        _ohm_fab_loop!(
            ex_arr, ey_arr, ez_arr, bx_arr, by_arr, bz_arr,
            b0x_arr, b0y_arr, b0z_arr, n_arr, ux_arr, uy_arr, uz_arr,
            jx_arr, jy_arr, jz_arr, dpx, dpy, dpz,
            rx, ry, rz, nn, nf_f, eta_f, grid.di_scale, alpha_e, unx, uny, unz,
            has_B0, has_grad_pe, ND >= 2,
        )
    end

    # Electron inertia Helmholtz screening: (1 - (m_e / n) ∇²) E = E_rhs
    if EM === :inertial && me_f > 0.0
        apply_inertial_screening!(fields.Ex[L], fields.n[L], basis, grid, lev, me_f; n_floor = nf_f)
        apply_inertial_screening!(fields.Ey[L], fields.n[L], basis, grid, lev, me_f; n_floor = nf_f)
        apply_inertial_screening!(fields.Ez[L], fields.n[L], basis, grid, lev, me_f; n_floor = nf_f)
    end
    return nothing
end

@inline function _dispatch_ohm_em!(
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND, GPU}, lev::Int,
        em::Symbol, Te_f::Float64, ge_f::Float64, me_f::Float64, nu_en_f::Float64,
        un_f::NTuple{3, Float64}, eta_f::Float64, nf_f::Float64,
    ) where {ND, P, GPU}
    em === :isothermal && return _compute_ohm_electric_field!(fields, basis, grid, lev, Val(:isothermal), Te_f, ge_f, me_f, nu_en_f, un_f, eta_f, nf_f)
    em === :adiabatic && return _compute_ohm_electric_field!(fields, basis, grid, lev, Val(:adiabatic), Te_f, ge_f, me_f, nu_en_f, un_f, eta_f, nf_f)
    em === :pe && return _compute_ohm_electric_field!(fields, basis, grid, lev, Val(:pe), Te_f, ge_f, me_f, nu_en_f, un_f, eta_f, nf_f)
    em === :cgl && return _compute_ohm_electric_field!(fields, basis, grid, lev, Val(:cgl), Te_f, ge_f, me_f, nu_en_f, un_f, eta_f, nf_f)
    em === :inertial && return _compute_ohm_electric_field!(fields, basis, grid, lev, Val(:inertial), Te_f, ge_f, me_f, nu_en_f, un_f, eta_f, nf_f)
    throw(ArgumentError("Unsupported electron_model :$em"))
end

"""
    compute_ohm_electric_field!(fields, basis, grid, lev; Te=0.0, gamma_e=5/3, electron_model=:isothermal, ...)

Evaluate Generalized Ohm's Law `E = -u × B + (J × B - ∇Pe) / n + η J - η_h ∇²J`
(with optional electron-neutral drag and `:inertial` electron screening) on AMR level `lev`.
"""
function compute_ohm_electric_field!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Union{Symbol, Val} = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
    ) where {ND, P}
    un_f = (Float64(un[1]), Float64(un[2]), Float64(un[3]))
    if electron_model isa Val
        return _compute_ohm_electric_field!(
            fields, basis, grid, lev, electron_model,
            Float64(Te), Float64(gamma_e), Float64(electron_mass),
            Float64(nu_en), un_f, Float64(eta), Float64(n_floor),
        )
    end
    return _dispatch_ohm_em!(
        fields, basis, grid, lev, electron_model,
        Float64(Te), Float64(gamma_e), Float64(electron_mass),
        Float64(nu_en), un_f, Float64(eta), Float64(n_floor),
    )
end

# ==============================================================================
# Faraday + Dedner GLM RHS, Hyper-Resistivity, Upwind Dissipation & Implicit Midpoint
# ==============================================================================

@inline _is_pe_closure(em::Symbol)::Bool = (em === :pe || em === :adiabatic)
@inline _is_pe_closure(::Val{EM}) where {EM} = (EM === :pe || EM === :adiabatic)

@inline function _fill_sensor_static_ghosts!(
        fields::DGHybridFields{ND},
        geom::AMReX.JlGeometry,
        lev::Int,
        ::Val{ND},
        is_pe::Bool,
    ) where {ND}
    L = lev + 1
    AMReX.fill_boundary!(fields.n[L], geom)
    AMReX.fill_boundary!(fields.ux[L], geom)
    if ND == 1
        AMReX.fill_boundary!(fields.Bx[L], geom)
    end
    if ND >= 2
        AMReX.fill_boundary!(fields.uy[L], geom)
    end
    if ND == 3
        AMReX.fill_boundary!(fields.uz[L], geom)
    end
    if is_pe
        AMReX.fill_boundary!(fields.Pe[L], geom)
    end
    if fields.has_B0
        AMReX.fill_boundary!(fields.B0x[L], geom)
        AMReX.fill_boundary!(fields.B0y[L], geom)
        AMReX.fill_boundary!(fields.B0z[L], geom)
    end
    return nothing
end

@inline function _modal_hi_and_sensor_1d(
        u_a, i::Int, j::Int, k::Int,
        w::SVector{P, Float64}, q::SVector{P, Float64}, phi_floor::Float64,
    ) where {P}
    @inbounds begin
        if P <= 2
            return 0.0, 1.0
        end
        u_mean = 0.0
        for m in 1:P
            u_mean += w[m] * u_a[i, j, k, m]
        end
        u_mean *= 0.5
        c_p = 0.0
        e_tot = 0.0
        for m in 1:P
            um = u_a[i, j, k, m]
            wm = w[m]
            c_p += wm * q[m] * um
            du = um - u_mean
            e_tot += wm * du * du
        end
        s_e = (c_p * c_p) / (e_tot + 1.0e-30)
        p = P - 1
        s_ref = 0.5 / Float64(p * p * p * p)
        phi = clamp(s_e / s_ref, phi_floor, 1.0)
        return c_p, phi
    end
end

@inline function _modal_hi_and_sensor_2d(
        u_a, i::Int, j::Int, k::Int,
        w::SVector{P, Float64}, q::SVector{P, Float64}, phi_floor::Float64,
        t_idx::Int, ::Val{A},
    ) where {P, A}
    @inbounds begin
        if P <= 2
            return 0.0, 1.0
        end
        u_mean = 0.0
        for m in 1:P
            c = A == 1 ? node_index_2d(m, t_idx, P) : node_index_2d(t_idx, m, P)
            u_mean += w[m] * u_a[i, j, k, c]
        end
        u_mean *= 0.5
        c_p = 0.0
        e_tot = 0.0
        for m in 1:P
            c = A == 1 ? node_index_2d(m, t_idx, P) : node_index_2d(t_idx, m, P)
            um = u_a[i, j, k, c]
            wm = w[m]
            c_p += wm * q[m] * um
            du = um - u_mean
            e_tot += wm * du * du
        end
        s_e = (c_p * c_p) / (e_tot + 1.0e-30)
        p = P - 1
        s_ref = 0.5 / Float64(p * p * p * p)
        phi = clamp(s_e / s_ref, phi_floor, 1.0)
        return c_p, phi
    end
end

@inline function _modal_hi_and_sensor_3d(
        u_a, i::Int, j::Int, k::Int,
        w::SVector{P, Float64}, q::SVector{P, Float64}, phi_floor::Float64,
        t1::Int, t2::Int, ::Val{A},
    ) where {P, A}
    @inbounds begin
        if P <= 2
            return 0.0, 1.0
        end
        u_mean = 0.0
        for m in 1:P
            c = A == 1 ? node_index_3d(m, t1, t2, P) :
                A == 2 ? node_index_3d(t1, m, t2, P) :
                node_index_3d(t1, t2, m, P)
            u_mean += w[m] * u_a[i, j, k, c]
        end
        u_mean *= 0.5
        c_p = 0.0
        e_tot = 0.0
        for m in 1:P
            c = A == 1 ? node_index_3d(m, t1, t2, P) :
                A == 2 ? node_index_3d(t1, m, t2, P) :
                node_index_3d(t1, t2, m, P)
            um = u_a[i, j, k, c]
            wm = w[m]
            c_p += wm * q[m] * um
            du = um - u_mean
            e_tot += wm * du * du
        end
        s_e = (c_p * c_p) / (e_tot + 1.0e-30)
        p = P - 1
        s_ref = 0.5 / Float64(p * p * p * p)
        phi = clamp(s_e / s_ref, phi_floor, 1.0)
        return c_p, phi
    end
end

@inline function _sensor_speed_1d_at(
        n_a, ux_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
        i::Int, j::Int, k::Int, c::Int,
        n_floor::Float64, Te::Float64, gamma_e::Float64, di_scale::Float64,
        inv_dx::Float64, alpha_w::Float64, has_B0::Bool, is_pe::Bool,
    )::Float64
    @inbounds begin
        n_safe = max(n_a[i, j, k, c], n_floor)
        inv_n = inv(n_safe)
        bx = bx_a[i, j, k, c] + (has_B0 ? b0x_a[i, j, k, c] : 0.0)
        by = by_a[i, j, k, c] + (has_B0 ? b0y_a[i, j, k, c] : 0.0)
        bz = bz_a[i, j, k, c] + (has_B0 ? b0z_a[i, j, k, c] : 0.0)
        b2 = bx * bx + by * by + bz * bz
        va2 = b2 * inv_n
        cse2 = is_pe ? max(gamma_e * pe_a[i, j, k, c] * inv_n, 0.0) : max(Te, 0.0)
        c_fast = sqrt(va2 + cse2)
        w_term = alpha_w > 0.0 ? alpha_w * di_scale * sqrt(b2) * inv_n * 0.25 * inv_dx : 0.0
        return abs(ux_a[i, j, k, c]) + c_fast + w_term
    end
end

@inline function _sensor_speed_nd_at(
        n_a, uA_a, jA_a, bx_a, by_a, bz_a, b0x_a, b0y_a, b0z_a, pe_a,
        i::Int, j::Int, k::Int, c::Int,
        n_floor::Float64, Te::Float64, gamma_e::Float64, di_scale::Float64,
        inv_hd::Float64, alpha_w::Float64, has_B0::Bool, is_pe::Bool,
    )::Float64
    @inbounds begin
        n_val = n_a[i, j, k, c]
        w_hall = n_val > 0.0 ? (n_val / (n_val * n_val + n_floor)) : 0.0
        bx = bx_a[i, j, k, c] + (has_B0 ? b0x_a[i, j, k, c] : 0.0)
        by = by_a[i, j, k, c] + (has_B0 ? b0y_a[i, j, k, c] : 0.0)
        bz = bz_a[i, j, k, c] + (has_B0 ? b0z_a[i, j, k, c] : 0.0)
        b2 = bx * bx + by * by + bz * bz
        va2 = b2 * w_hall
        cse2 = is_pe ? max(gamma_e * pe_a[i, j, k, c] * w_hall, 0.0) : max(Te, 0.0)
        c_fast = sqrt(va2 + cse2)
        u_e = uA_a[i, j, k, c] - di_scale * jA_a[i, j, k, c] * w_hall
        w_term = alpha_w > 0.0 ? alpha_w * di_scale * sqrt(b2) * w_hall * 0.25 * inv_hd : 0.0
        return abs(u_e) + c_fast + w_term
    end
end

function _add_upwind_sensor_mf!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND, GPU},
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
    ) where {ND, P, GPU}
    if GPU
        return _gpu_add_upwind_sensor_mf!(
            fields, basis, grid, lev, Te, gamma_e, is_pe, n_floor, phi_floor, alpha_w;
            fill_B_ghosts = fill_B_ghosts,
            fill_static_ghosts = fill_static_ghosts,
            compute_J = compute_J,
        )
    end
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    has_B0 = fields.has_B0
    di_scale = grid.di_scale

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

    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx), last(dry), last(drz))
    inv_dx = AMReX.inv_cell_sizes(geom)
    fx = 2.0 * inv_dx[1]
    fy = ND >= 2 ? 2.0 * inv_dx[2] : 0.0
    fz = ND >= 3 ? 2.0 * inv_dx[3] : 0.0
    w = basis.w
    q = basis.modal_hi
    winv1 = basis.w_inv[1]
    winvP = basis.w_inv[P]
    a_mid = (P + 1) ÷ 2
    px, py, pz = per

    Bx, By, Bz = fields.Bx[L], fields.By[L], fields.Bz[L]
    rBx, rBy, rBz = fields.rhs_Bx[L], fields.rhs_By[L], fields.rhs_Bz[L]

    AMReX.each_fab(rBy) do mfi, vbx, rby_a
        rbx_a = AMReX.array4(rBx, mfi)
        rbz_a = AMReX.array4(rBz, mfi)
        bx_a = AMReX.array4(Bx, mfi)
        by_a = AMReX.array4(By, mfi)
        bz_a = AMReX.array4(Bz, mfi)
        n_a = AMReX.array4(fields.n[L], mfi)
        ux_a = AMReX.array4(fields.ux[L], mfi)
        uy_a = ND >= 2 ? AMReX.array4(fields.uy[L], mfi) : ux_a
        uz_a = ND == 3 ? AMReX.array4(fields.uz[L], mfi) : ux_a
        jx_a = ND >= 2 ? AMReX.array4(fields.Jx[L], mfi) : ux_a
        jy_a = ND >= 2 ? AMReX.array4(fields.Jy[L], mfi) : ux_a
        jz_a = ND == 3 ? AMReX.array4(fields.Jz[L], mfi) : ux_a
        b0x_a = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx_a
        b0y_a = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by_a
        b0z_a = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz_a
        pe_a = is_pe ? AMReX.array4(fields.Pe[L], mfi) : n_a
        rx, ry, rz = AMReX.bounds(vbx)

        if ND == 1
            invs1 = inv_dx[1]
            @inbounds for k in rz, j in ry, i in rx
                x_hm = px || i > dlo[1]
                x_hp = px || i < dhi[1]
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
            end
        elseif ND == 2
            invs1, invs2 = inv_dx[1], inv_dx[2]
            @inbounds for k in rz, j in ry, i in rx
                x_hm = px || i > dlo[1]
                x_hp = px || i < dhi[1]
                y_hm = py || j > dlo[2]
                y_hp = py || j < dhi[2]

                # X-axis transverse upwind (By, Bz)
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

                # Y-axis transverse upwind (Bx, Bz)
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
            end
        else
            invs1, invs2, invs3 = inv_dx[1], inv_dx[2], inv_dx[3]
            @inbounds for k in rz, j in ry, i in rx
                x_hm = px || i > dlo[1]
                x_hp = px || i < dhi[1]
                y_hm = py || j > dlo[2]
                y_hp = py || j < dhi[2]
                z_hm = pz || k > dlo[3]
                z_hp = pz || k < dhi[3]

                # X-axis transverse upwind (By, Bz)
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

                # Y-axis transverse upwind (Bx, Bz)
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

                # Z-axis transverse upwind (Bx, By)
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
    return nothing
end

function _add_upwind_dissipation_mf!(
        rB::AMReX.JlMultiFab,
        B::AMReX.JlMultiFab,
        basis::GLLBasis{P, Float64},
        geom::AMReX.JlGeometry,
        ::Val{ND},
        alpha_wave::Float64,
        is_periodic::NTuple{3, Bool},
        ::Val{GPU} = Val(false);
        fill_ghosts::Bool = true,
    ) where {ND, P, GPU}
    alpha_wave <= 0.0 && return nothing
    if GPU
        return _gpu_add_upwind_dissipation_mf!(
            rB, B, basis, geom, Val(ND), alpha_wave, is_periodic;
            fill_ghosts = fill_ghosts,
        )
    end
    if fill_ghosts
        _cpu_fill_field_ghosts!(B, geom, P, Val(ND); is_periodic = is_periodic)
    end
    winv1 = basis.w_inv[1]
    winvP = basis.w_inv[P]
    inv_dx = AMReX.inv_cell_sizes(geom)

    AMReX.each_fab(rB) do mfi, vbx, rb
        ba = AMReX.array4(B, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            # X faces
            cx = alpha_wave * inv_dx[1]
            if ND == 1
                rb[i, j, k, 1] += cx * winv1 * (ba[i - 1, j, k, P] - ba[i, j, k, 1])
                rb[i, j, k, P] += cx * winvP * (ba[i + 1, j, k, 1] - ba[i, j, k, P])
            elseif ND == 2
                cy = alpha_wave * inv_dx[2]
                for a in 1:P
                    idxL = node_index_2d(1, a, P); idxR = node_index_2d(P, a, P)
                    rb[i, j, k, idxL] += cx * winv1 * (ba[i - 1, j, k, idxR] - ba[i, j, k, idxL])
                    rb[i, j, k, idxR] += cx * winvP * (ba[i + 1, j, k, idxL] - ba[i, j, k, idxR])
                    idyL = node_index_2d(a, 1, P); idyR = node_index_2d(a, P, P)
                    rb[i, j, k, idyL] += cy * winv1 * (ba[i, j - 1, k, idyR] - ba[i, j, k, idyL])
                    rb[i, j, k, idyR] += cy * winvP * (ba[i, j + 1, k, idyL] - ba[i, j, k, idyR])
                end
            else
                cy = alpha_wave * inv_dx[2]; cz = alpha_wave * inv_dx[3]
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
    return nothing
end

@muladd function _rpsi_fab_loop_2d!(
        rp_arr, d1a, d2a, pa, rx, ry, rz,
        nn::Int, ch2::Float64, damp::Float64,
    )
    @inbounds for c in 1:nn, k in rz, j in ry, i in rx
        rp_arr[i, j, k, c] = -ch2 * (d1a[i, j, k, c] + d2a[i, j, k, c]) - damp * pa[i, j, k, c]
    end
    return nothing
end

@muladd function _rpsi_fab_loop_3d!(
        rp_arr, d1a, d2a, d3a, pa, rx, ry, rz,
        nn::Int, ch2::Float64, damp::Float64,
    )
    @inbounds for c in 1:nn, k in rz, j in ry, i in rx
        rp_arr[i, j, k, c] = -ch2 * (d1a[i, j, k, c] + d2a[i, j, k, c] + d3a[i, j, k, c]) - damp * pa[i, j, k, c]
    end
    return nothing
end

function _eval_rpsi_2d!(rPsi, d1, d2, psi, nn::Int, ch2::Float64, damp::Float64, ::Val{GPU} = Val(false)) where {GPU}
    if GPU
        return _gpu_eval_rpsi_2d!(rPsi, d1, d2, psi, nn, ch2, damp)
    end
    AMReX.each_fab(rPsi) do mfi, vbx, rp_arr
        d1a = AMReX.array4(d1, mfi)
        d2a = AMReX.array4(d2, mfi)
        pa = AMReX.array4(psi, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        _rpsi_fab_loop_2d!(rp_arr, d1a, d2a, pa, rx, ry, rz, nn, ch2, damp)
    end
    return nothing
end

function _eval_rpsi_3d!(rPsi, d1, d2, d3, psi, nn::Int, ch2::Float64, damp::Float64, ::Val{GPU} = Val(false)) where {GPU}
    if GPU
        return _gpu_eval_rpsi_3d!(rPsi, d1, d2, d3, psi, nn, ch2, damp)
    end
    AMReX.each_fab(rPsi) do mfi, vbx, rp_arr
        d1a = AMReX.array4(d1, mfi)
        d2a = AMReX.array4(d2, mfi)
        d3a = AMReX.array4(d3, mfi)
        pa = AMReX.array4(psi, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        _rpsi_fab_loop_3d!(rp_arr, d1a, d2a, d3a, pa, rx, ry, rz, nn, ch2, damp)
    end
    return nothing
end

"Evaluate the Faraday–Dedner GLM right-hand side `(∂t B, ∂t ψ)` on AMR level `lev`."
function faraday_glm_rhs!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND, GPU},
        lev::Int = 0;
        eta_h::Real = 0.0,
        upwind_fields::Bool = false,
        upwind_alpha::Real = 0.5,
        upwind_mode::Symbol = :isotropic,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Union{Symbol, Val} = :isothermal,
        n_floor::Real = 1.0e-4,
        fill_B_ghosts::Bool = true,
        fill_static_ghosts::Bool = true,
        compute_J::Bool = true,
    ) where {ND, P, GPU}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = fields.n_nodes
    vg = Val(GPU)

    Ex, Ey, Ez = fields.Ex[L], fields.Ey[L], fields.Ez[L]
    Bx, By, Bz, psi = fields.Bx[L], fields.By[L], fields.Bz[L], fields.psi[L]
    rBx, rBy, rBz, rPsi = fields.rhs_Bx[L], fields.rhs_By[L], fields.rhs_Bz[L], fields.rhs_psi[L]
    d1, d2, d3 = fields.d1[L], fields.d2[L], fields.d3[L]

    if ND == 1
        AMReX.set_val!(rBx, 0.0)
        AMReX.set_val!(rPsi, 0.0)
        _spatial_derivative_mf!(rBy, Ez, basis, geom, Val(1), Val(1), vg; is_periodic = per)
        _spatial_derivative_mf!(rBz, Ey, basis, geom, Val(1), Val(1), vg; is_periodic = per)
        AMReX.scale!(rBz, -1.0)
    elseif ND == 2
        _fill_field_ghosts!(Ex, geom, P, Val(2), vg; is_periodic = per)
        _fill_field_ghosts!(Ey, geom, P, Val(2), vg; is_periodic = per)
        _fill_field_ghosts!(Ez, geom, P, Val(2), vg; is_periodic = per)
        _spatial_derivative_mf!(rBx, Ez, basis, geom, Val(2), Val(2), vg; is_periodic = per, fill_ghosts = false)
        AMReX.scale!(rBx, -1.0)
        _spatial_derivative_mf!(rBy, Ez, basis, geom, Val(2), Val(1), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d1, Ey, basis, geom, Val(2), Val(1), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, Ex, basis, geom, Val(2), Val(2), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(rBz, -1.0, d1, 0, 1.0, d2, 0, 0, nn, 0)

        if grid.ch > 0.0
            _fill_field_ghosts!(psi, geom, P, Val(2), vg; is_periodic = per)
            if fill_B_ghosts
                _fill_field_ghosts!(Bx, geom, P, Val(2), vg; is_periodic = per)
                _fill_field_ghosts!(By, geom, P, Val(2), vg; is_periodic = per)
            end
            _spatial_derivative_mf!(d1, psi, basis, geom, Val(2), Val(1), vg; is_periodic = per, fill_ghosts = false)
            _spatial_derivative_mf!(d2, psi, basis, geom, Val(2), Val(2), vg; is_periodic = per, fill_ghosts = false)
            AMReX.saxpy!(rBx, -1.0, d1, 0, 0, nn, 0)
            AMReX.saxpy!(rBy, -1.0, d2, 0, 0, nn, 0)
            _spatial_derivative_mf!(d1, Bx, basis, geom, Val(2), Val(1), vg; is_periodic = per, fill_ghosts = false)
            _spatial_derivative_mf!(d2, By, basis, geom, Val(2), Val(2), vg; is_periodic = per, fill_ghosts = false)
            ch2 = grid.ch^2
            damp = grid.cp > 0.0 ? (ch2 / grid.cp^2) : 0.0
            _eval_rpsi_2d!(rPsi, d1, d2, psi, nn, ch2, damp, vg)
        else
            AMReX.set_val!(rPsi, 0.0)
        end
    else
        _fill_field_ghosts!(Ex, geom, P, Val(3), vg; is_periodic = per)
        _fill_field_ghosts!(Ey, geom, P, Val(3), vg; is_periodic = per)
        _fill_field_ghosts!(Ez, geom, P, Val(3), vg; is_periodic = per)
        _spatial_derivative_mf!(d1, Ez, basis, geom, Val(3), Val(2), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, Ey, basis, geom, Val(3), Val(3), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(rBx, -1.0, d1, 0, 1.0, d2, 0, 0, nn, 0)
        _spatial_derivative_mf!(d1, Ex, basis, geom, Val(3), Val(3), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, Ez, basis, geom, Val(3), Val(1), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(rBy, -1.0, d1, 0, 1.0, d2, 0, 0, nn, 0)
        _spatial_derivative_mf!(d1, Ey, basis, geom, Val(3), Val(1), vg; is_periodic = per, fill_ghosts = false)
        _spatial_derivative_mf!(d2, Ex, basis, geom, Val(3), Val(2), vg; is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(rBz, -1.0, d1, 0, 1.0, d2, 0, 0, nn, 0)

        if grid.ch > 0.0
            _fill_field_ghosts!(psi, geom, P, Val(3), vg; is_periodic = per)
            if fill_B_ghosts
                _fill_field_ghosts!(Bx, geom, P, Val(3), vg; is_periodic = per)
                _fill_field_ghosts!(By, geom, P, Val(3), vg; is_periodic = per)
                _fill_field_ghosts!(Bz, geom, P, Val(3), vg; is_periodic = per)
            end
            _spatial_derivative_mf!(d1, psi, basis, geom, Val(3), Val(1), vg; is_periodic = per, fill_ghosts = false)
            _spatial_derivative_mf!(d2, psi, basis, geom, Val(3), Val(2), vg; is_periodic = per, fill_ghosts = false)
            _spatial_derivative_mf!(d3, psi, basis, geom, Val(3), Val(3), vg; is_periodic = per, fill_ghosts = false)
            AMReX.saxpy!(rBx, -1.0, d1, 0, 0, nn, 0)
            AMReX.saxpy!(rBy, -1.0, d2, 0, 0, nn, 0)
            AMReX.saxpy!(rBz, -1.0, d3, 0, 0, nn, 0)
            _spatial_derivative_mf!(d1, Bx, basis, geom, Val(3), Val(1), vg; is_periodic = per, fill_ghosts = false)
            _spatial_derivative_mf!(d2, By, basis, geom, Val(3), Val(2), vg; is_periodic = per, fill_ghosts = false)
            _spatial_derivative_mf!(d3, Bz, basis, geom, Val(3), Val(3), vg; is_periodic = per, fill_ghosts = false)
            ch2 = grid.ch^2
            damp = grid.cp > 0.0 ? (ch2 / grid.cp^2) : 0.0
            _eval_rpsi_3d!(rPsi, d1, d2, d3, psi, nn, ch2, damp, vg)
        else
            AMReX.set_val!(rPsi, 0.0)
        end
    end

    # Optional hyper-resistivity: ∂B/∂t += -η_h ∇⁴B (reuses persistent closure_ws scratch)
    eh = Float64(eta_h)
    if eh > 0.0
        ws = _get_closure_scratch!(fields, grid, lev, 2)
        lap1, lap2 = ws[1], ws[2]
        pairs = ND == 1 ? ((By, rBy), (Bz, rBz)) : ((Bx, rBx), (By, rBy), (Bz, rBz))
        for (Bmf, rBmf) in pairs
            _sbp_laplacian_mf!(lap1, Bmf, d1, d2, basis, grid, lev)
            _sbp_laplacian_mf!(lap2, lap1, d1, d2, basis, grid, lev)
            AMReX.saxpy!(rBmf, -eh, lap2, 0, 0, nn, 0)
        end
    end

    # Optional upwind stabilization on Faraday operator
    if upwind_fields
        if upwind_mode === :sensor
            _add_upwind_sensor_mf!(
                fields, basis, grid, lev,
                Float64(Te), Float64(gamma_e), _is_pe_closure(electron_model),
                Float64(n_floor), Float64(upwind_floor), Float64(upwind_alpha_w);
                fill_B_ghosts = fill_B_ghosts,
                fill_static_ghosts = fill_static_ghosts,
                compute_J = compute_J,
            )
        elseif upwind_mode === :isotropic
            if upwind_alpha > 0.0
                aw = Float64(upwind_alpha)
                if ND >= 2
                    _add_upwind_dissipation_mf!(rBx, Bx, basis, geom, Val(ND), aw, per, vg; fill_ghosts = fill_B_ghosts)
                end
                _add_upwind_dissipation_mf!(rBy, By, basis, geom, Val(ND), aw, per, vg; fill_ghosts = fill_B_ghosts)
                _add_upwind_dissipation_mf!(rBz, Bz, basis, geom, Val(ND), aw, per, vg; fill_ghosts = fill_B_ghosts)
            end
        else
            throw(ArgumentError("Unsupported upwind_mode :$upwind_mode; expected :isotropic or :sensor"))
        end
    end
    return nothing
end

"""
    compute_faraday_nsub(sim, dt; c_sub=0.6, min_nsub=2, max_nsub=100_000) -> Int

Automatically compute an even SSP-RK3 Faraday subcycle count over `dt` satisfying
Hall-whistler, resistive, hyper-resistive, motional, and Dedner-GLM CFL bounds
across all MPI ranks and AMR levels.
"""
function compute_faraday_nsub(sim, dt::Real; c_sub::Real = 0.6, min_nsub::Int = 2, max_nsub::Int = 100_000)::Int
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    nn = sim.fields.n_nodes
    k_fac = 0.78 * P * (P - 1) + 0.85
    inv_dx = AMReX.inv_cell_sizes(grid, finest_level(grid))
    k1 = sum(d -> k_fac * inv_dx[d], 1:ND)
    k2 = sum(d -> (k_fac * inv_dx[d])^2, 1:ND)

    if grid.is_gpu
        bmax_loc, umax_loc, nmin_loc = _gpu_faraday_cfl_bounds(sim)
    else
        loc_bmax = Ref(0.0); loc_umax = Ref(0.0); loc_nmin = Ref(Inf)
        has_B0 = sim.fields.has_B0
        masks = sim.obstacle_masks
        has_mask = masks !== nothing
        for lev in 0:finest_level(grid)
            L = lev + 1
            mask_mf = has_mask ? masks[L] : nothing
            AMReX.each_fab(sim.fields.Bx[L]) do mfi, vbx, bx
                by = AMReX.array4(sim.fields.By[L], mfi); bz = AMReX.array4(sim.fields.Bz[L], mfi)
                b0x = has_B0 ? AMReX.array4(sim.fields.B0x[L], mfi) : bx
                b0y = has_B0 ? AMReX.array4(sim.fields.B0y[L], mfi) : by
                b0z = has_B0 ? AMReX.array4(sim.fields.B0z[L], mfi) : bz
                ux = AMReX.array4(sim.fields.ux[L], mfi); uy = AMReX.array4(sim.fields.uy[L], mfi); uz = AMReX.array4(sim.fields.uz[L], mfi)
                na = AMReX.array4(sim.fields.n[L], mfi)
                ct_a = has_mask ? AMReX.iarray4(mask_mf, mfi) : nothing
                rx, ry, rz = AMReX.bounds(vbx)
                bmax_f = loc_bmax[]; umax_f = loc_umax[]; nmin_f = loc_nmin[]
                @inbounds for k in rz, j in ry, i in rx
                    has_mask && ct_a[i, j, k, 1] == Int32(2) && continue
                    for c in 1:nn
                        btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                        bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                        btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                        bmax_f = max(bmax_f, sqrt(btx * btx + bty * bty + btz * btz))
                        umax_f = max(umax_f, sqrt(ux[i, j, k, c]^2 + uy[i, j, k, c]^2 + uz[i, j, k, c]^2))
                        nmin_f = min(nmin_f, na[i, j, k, c])
                    end
                end
                loc_bmax[] = bmax_f; loc_umax[] = umax_f; loc_nmin[] = nmin_f
            end
        end
        bmax_loc = loc_bmax[]; umax_loc = loc_umax[]; nmin_loc = loc_nmin[]
    end

    bmax = Float64(AMReX.parallel_reduce_max_real(bmax_loc))
    umax = Float64(AMReX.parallel_reduce_max_real(umax_loc))
    nmin = Float64(AMReX.parallel_reduce_min_real(nmin_loc))

    nf = Float64(sim.n_floor)
    inv_n = if ND == 1
        inv(max(nmin, nf))
    else
        # Upper bound of n / (n^2 + nf) on [max(nmin, 0), Inf) occurs at max(nmin, sqrt(nf)).
        x_star = max(max(nmin, 0.0), sqrt(nf))
        x_star / (x_star * x_star + nf)
    end
    denom_iner = (sim.electron_model === :inertial && sim.electron_mass > 0.0) ? (1.0 + sim.electron_mass * inv_n * k2) : 1.0
    eta_eff = sim.eta + sim.electron_mass * sim.nu_en * inv_n
    omega_upwind = if sim.upwind_fields && sim.upwind_mode === :sensor
        v_a_max = sqrt(bmax * bmax * inv_n)
        (umax + v_a_max) * k1 + 0.25 * sim.upwind_alpha_w * grid.di_scale * (bmax * inv_n) * k2
    elseif sim.upwind_fields && sim.upwind_alpha > 0.0
        sim.upwind_alpha * k1
    else
        0.0
    end
    omega_B = (grid.di_scale * bmax * inv_n) * (k2 / denom_iner) + eta_eff * k2 + sim.eta_h * k2 * k2 + (umax + grid.ch) * k1 + omega_upwind

    dt_f = Float64(dt)
    (dt_f <= 0.0 || omega_B <= 0.0) && return min_nsub
    req_half = 0.5 * dt_f * omega_B / (Float64(c_sub) * sqrt(3.0))
    n_half = max(cld(min_nsub, 2), ceil(Int, req_half))
    return min(max_nsub, max(min_nsub, 2 * n_half))
end

@muladd function _fused_field_rk_update!(
        Bx, By, Bz, psi, Bx0, By0, Bz0, psi0, rBx, rBy, rBz, rPsi,
        nn::Int, ::Val{ND}, stage::Int, dt_sub::Float64, ::Val{GPU} = Val(false),
    ) where {ND, GPU}
    if GPU
        return _gpu_fused_field_rk_update!(Bx, By, Bz, psi, Bx0, By0, Bz0, psi0, rBx, rBy, rBz, rPsi, nn, Val(ND), stage, dt_sub)
    end
    AMReX.each_fab(By) do mfi, vbx, by_a
        bz_a = AMReX.array4(Bz, mfi)
        by0_a = AMReX.array4(By0, mfi); bz0_a = AMReX.array4(Bz0, mfi)
        rby_a = AMReX.array4(rBy, mfi); rbz_a = AMReX.array4(rBz, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        if ND == 1
            if stage == 1
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    by0 = by_a[i, j, k, c]; bz0 = bz_a[i, j, k, c]
                    by0_a[i, j, k, c] = by0; bz0_a[i, j, k, c] = bz0
                    by_a[i, j, k, c] = by0 + dt_sub * rby_a[i, j, k, c]
                    bz_a[i, j, k, c] = bz0 + dt_sub * rbz_a[i, j, k, c]
                end
            elseif stage == 2
                c3 = 0.25 * dt_sub
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    by_a[i, j, k, c] = 0.75 * by0_a[i, j, k, c] + 0.25 * by_a[i, j, k, c] + c3 * rby_a[i, j, k, c]
                    bz_a[i, j, k, c] = 0.75 * bz0_a[i, j, k, c] + 0.25 * bz_a[i, j, k, c] + c3 * rbz_a[i, j, k, c]
                end
            else
                c1 = 1.0 / 3.0; c2 = 2.0 / 3.0; c3 = (2.0 / 3.0) * dt_sub
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    by_a[i, j, k, c] = c1 * by0_a[i, j, k, c] + c2 * by_a[i, j, k, c] + c3 * rby_a[i, j, k, c]
                    bz_a[i, j, k, c] = c1 * bz0_a[i, j, k, c] + c2 * bz_a[i, j, k, c] + c3 * rbz_a[i, j, k, c]
                end
            end
        else
            bx_a = AMReX.array4(Bx, mfi); ps_a = AMReX.array4(psi, mfi)
            bx0_a = AMReX.array4(Bx0, mfi); ps0_a = AMReX.array4(psi0, mfi)
            rbx_a = AMReX.array4(rBx, mfi); rps_a = AMReX.array4(rPsi, mfi)
            if stage == 1
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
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
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    bx_a[i, j, k, c] = 0.75 * bx0_a[i, j, k, c] + 0.25 * bx_a[i, j, k, c] + c3 * rbx_a[i, j, k, c]
                    by_a[i, j, k, c] = 0.75 * by0_a[i, j, k, c] + 0.25 * by_a[i, j, k, c] + c3 * rby_a[i, j, k, c]
                    bz_a[i, j, k, c] = 0.75 * bz0_a[i, j, k, c] + 0.25 * bz_a[i, j, k, c] + c3 * rbz_a[i, j, k, c]
                    ps_a[i, j, k, c] = 0.75 * ps0_a[i, j, k, c] + 0.25 * ps_a[i, j, k, c] + c3 * rps_a[i, j, k, c]
                end
            else
                c1 = 1.0 / 3.0; c2 = 2.0 / 3.0; c3 = (2.0 / 3.0) * dt_sub
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    bx_a[i, j, k, c] = c1 * bx0_a[i, j, k, c] + c2 * bx_a[i, j, k, c] + c3 * rbx_a[i, j, k, c]
                    by_a[i, j, k, c] = c1 * by0_a[i, j, k, c] + c2 * by_a[i, j, k, c] + c3 * rby_a[i, j, k, c]
                    bz_a[i, j, k, c] = c1 * bz0_a[i, j, k, c] + c2 * bz_a[i, j, k, c] + c3 * rbz_a[i, j, k, c]
                    ps_a[i, j, k, c] = c1 * ps0_a[i, j, k, c] + c2 * ps_a[i, j, k, c] + c3 * rps_a[i, j, k, c]
                end
            end
        end
    end
    return nothing
end

"Advance `(B, ψ)` by `dt` via `n_sub` subcycled explicit SSP-RK3 Faraday–GLM substeps."
function solve_fields_subcycled!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND, GPU},
        dt::Real,
        lev::Int = 0;
        n_sub::Int = 4,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Union{Symbol, Val} = :isothermal,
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
        pre_ohm_fn = nothing,
        post_ohm_fn = nothing,
        stage_flux_fn = nothing,
    ) where {ND, P, GPU}
    un_f = (Float64(un[1]), Float64(un[2]), Float64(un[3]))
    ua = Float64(upwind_alpha)
    uf = Float64(upwind_floor)
    uaw = Float64(upwind_alpha_w)
    return _with_gpu_stream(grid; sync_on_exit = false) do
        if electron_model isa Val
            _solve_fields_subcycled_impl!(
                fields, basis, grid, Float64(dt), lev, n_sub,
                Float64(Te), Float64(gamma_e), electron_model, Float64(electron_mass),
                Float64(nu_en), un_f, Float64(eta), Float64(eta_h), upwind_fields, Float64(n_floor),
                pre_ohm_fn, post_ohm_fn, stage_flux_fn, ua, upwind_mode, uf, uaw,
            )
        elseif electron_model === :isothermal
            _solve_fields_subcycled_impl!(
                fields, basis, grid, Float64(dt), lev, n_sub,
                Float64(Te), Float64(gamma_e), Val(:isothermal), Float64(electron_mass),
                Float64(nu_en), un_f, Float64(eta), Float64(eta_h), upwind_fields, Float64(n_floor),
                pre_ohm_fn, post_ohm_fn, stage_flux_fn, ua, upwind_mode, uf, uaw,
            )
        elseif electron_model === :adiabatic
            _solve_fields_subcycled_impl!(
                fields, basis, grid, Float64(dt), lev, n_sub,
                Float64(Te), Float64(gamma_e), Val(:adiabatic), Float64(electron_mass),
                Float64(nu_en), un_f, Float64(eta), Float64(eta_h), upwind_fields, Float64(n_floor),
                pre_ohm_fn, post_ohm_fn, stage_flux_fn, ua, upwind_mode, uf, uaw,
            )
        elseif electron_model === :pe
            _solve_fields_subcycled_impl!(
                fields, basis, grid, Float64(dt), lev, n_sub,
                Float64(Te), Float64(gamma_e), Val(:pe), Float64(electron_mass),
                Float64(nu_en), un_f, Float64(eta), Float64(eta_h), upwind_fields, Float64(n_floor),
                pre_ohm_fn, post_ohm_fn, stage_flux_fn, ua, upwind_mode, uf, uaw,
            )
        elseif electron_model === :cgl
            _solve_fields_subcycled_impl!(
                fields, basis, grid, Float64(dt), lev, n_sub,
                Float64(Te), Float64(gamma_e), Val(:cgl), Float64(electron_mass),
                Float64(nu_en), un_f, Float64(eta), Float64(eta_h), upwind_fields, Float64(n_floor),
                pre_ohm_fn, post_ohm_fn, stage_flux_fn, ua, upwind_mode, uf, uaw,
            )
        elseif electron_model === :inertial
            _solve_fields_subcycled_impl!(
                fields, basis, grid, Float64(dt), lev, n_sub,
                Float64(Te), Float64(gamma_e), Val(:inertial), Float64(electron_mass),
                Float64(nu_en), un_f, Float64(eta), Float64(eta_h), upwind_fields, Float64(n_floor),
                pre_ohm_fn, post_ohm_fn, stage_flux_fn, ua, upwind_mode, uf, uaw,
            )
        else
            throw(ArgumentError("Unsupported electron_model :$electron_model"))
        end
    end
end

@inline function _field_subcycle_stage!(
        fields::DGHybridFields{ND}, basis::GLLBasis{P, Float64}, grid::DGGrid{ND, GPU},
        lev::Int, stage::Int, dt_sub::Float64, flux_weight::Float64,
        Te::Float64, gamma_e::Float64, ::Val{EM}, ::Val{OHM_EM},
        electron_mass::Float64, nu_en::Float64, un::NTuple{3, Float64},
        eta::Float64, eta_h::Float64, upwind_fields::Bool, n_floor::Float64,
        pre_ohm_fn, post_ohm_fn, stage_flux_fn,
        Bx, By, Bz, psi, Bx0, By0, Bz0, psi0, rBx, rBy, rBz, rPsi, nn::Int,
        upwind_alpha::Float64 = 0.5,
        upwind_mode::Symbol = :isotropic,
        upwind_floor::Float64 = 0.1,
        upwind_alpha_w::Float64 = 0.0,
    ) where {ND, P, GPU, EM, OHM_EM}
    pre_ohm_fn !== nothing && pre_ohm_fn(lev)
    _compute_ohm_electric_field!(
        fields, basis, grid, lev, Val(OHM_EM),
        Te, gamma_e, electron_mass, nu_en, un, eta, n_floor,
    )
    post_ohm_fn !== nothing && post_ohm_fn(lev)
    faraday_glm_rhs!(
        fields, basis, grid, lev;
        eta_h = eta_h, upwind_fields = upwind_fields, upwind_alpha = upwind_alpha,
        upwind_mode = upwind_mode, upwind_floor = upwind_floor, upwind_alpha_w = upwind_alpha_w,
        Te = Te, gamma_e = gamma_e, electron_model = Val(OHM_EM), n_floor = n_floor,
        fill_B_ghosts = (post_ohm_fn !== nothing),
        fill_static_ghosts = false,
        compute_J = false,
    )
    if EM === :inertial && electron_mass > 0.0
        _solve_inertial_helmholtz!(fields, basis, grid, lev, electron_mass; n_floor = n_floor)
    end
    stage_flux_fn !== nothing && stage_flux_fn(lev, flux_weight * dt_sub)
    _fused_field_rk_update!(
        Bx, By, Bz, psi, Bx0, By0, Bz0, psi0, rBx, rBy, rBz, rPsi,
        nn, Val(ND), stage, dt_sub, Val(GPU),
    )
    return nothing
end

function _solve_fields_subcycled_impl!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND, GPU},
        dt::Float64,
        lev::Int,
        n_sub::Int,
        Te::Float64,
        gamma_e::Float64,
        ::Val{EM},
        electron_mass::Float64,
        nu_en::Float64,
        un::NTuple{3, Float64},
        eta::Float64,
        eta_h::Float64,
        upwind_fields::Bool,
        n_floor::Float64,
        pre_ohm_fn,
        post_ohm_fn,
        stage_flux_fn,
        upwind_alpha::Float64 = 0.5,
        upwind_mode::Symbol = :isotropic,
        upwind_floor::Float64 = 0.1,
        upwind_alpha_w::Float64 = 0.0,
    ) where {ND, P, GPU, EM}
    _validate_electron_model(Val(EM))
    L = lev + 1
    nn = fields.n_nodes
    dt_sub = dt / n_sub
    Bx, By, Bz, psi = fields.Bx[L], fields.By[L], fields.Bz[L], fields.psi[L]
    Bx0, By0, Bz0, psi0 = fields.Bx0[L], fields.By0[L], fields.Bz0[L], fields.psi0[L]
    rBx, rBy, rBz, rPsi = fields.rhs_Bx[L], fields.rhs_By[L], fields.rhs_Bz[L], fields.rhs_psi[L]
    ohm_em = EM === :inertial ? Val(:isothermal) : Val(EM)

    if upwind_fields && upwind_mode === :sensor
        geom = AMReX.geometry(grid, lev)
        _fill_sensor_static_ghosts!(fields, geom, lev, Val(ND), _is_pe_closure(ohm_em))
    end

    for _ in 1:n_sub
        _field_subcycle_stage!(
            fields, basis, grid, lev, 1, dt_sub, 1.0 / 6.0,
            Te, gamma_e, Val(EM), ohm_em, electron_mass, nu_en, un,
            eta, eta_h, upwind_fields, n_floor, pre_ohm_fn, post_ohm_fn, stage_flux_fn,
            Bx, By, Bz, psi, Bx0, By0, Bz0, psi0, rBx, rBy, rBz, rPsi, nn,
            upwind_alpha, upwind_mode, upwind_floor, upwind_alpha_w,
        )
        _field_subcycle_stage!(
            fields, basis, grid, lev, 2, dt_sub, 1.0 / 6.0,
            Te, gamma_e, Val(EM), ohm_em, electron_mass, nu_en, un,
            eta, eta_h, upwind_fields, n_floor, pre_ohm_fn, post_ohm_fn, stage_flux_fn,
            Bx, By, Bz, psi, Bx0, By0, Bz0, psi0, rBx, rBy, rBz, rPsi, nn,
            upwind_alpha, upwind_mode, upwind_floor, upwind_alpha_w,
        )
        _field_subcycle_stage!(
            fields, basis, grid, lev, 3, dt_sub, 2.0 / 3.0,
            Te, gamma_e, Val(EM), ohm_em, electron_mass, nu_en, un,
            eta, eta_h, upwind_fields, n_floor, pre_ohm_fn, post_ohm_fn, stage_flux_fn,
            Bx, By, Bz, psi, Bx0, By0, Bz0, psi0, rBx, rBy, rBz, rPsi, nn,
            upwind_alpha, upwind_mode, upwind_floor, upwind_alpha_w,
        )
    end

    pre_ohm_fn !== nothing && pre_ohm_fn(lev)
    _compute_ohm_electric_field!(
        fields, basis, grid, lev, ohm_em,
        Te, gamma_e, electron_mass, nu_en, un, eta, n_floor,
    )
    if EM === :inertial && electron_mass > 0.0
        faraday_glm_rhs!(
            fields, basis, grid, lev;
            eta_h = eta_h, upwind_fields = upwind_fields, upwind_alpha = upwind_alpha,
            upwind_mode = upwind_mode, upwind_floor = upwind_floor, upwind_alpha_w = upwind_alpha_w,
            Te = Te, gamma_e = gamma_e, electron_model = ohm_em, n_floor = n_floor,
            fill_B_ghosts = false, fill_static_ghosts = false, compute_J = false,
        )
        _solve_inertial_helmholtz!(fields, basis, grid, lev, electron_mass; n_floor = n_floor)
    end
    post_ohm_fn !== nothing && post_ohm_fn(lev)
    return nothing
end

"""
    solve_fields_implicit_midpoint!(fields, basis, grid, dt, lev=0; kwargs...)

Unconditionally A-stable 2nd-order implicit midpoint Hall-Faraday solver:
`B^{n+1} - (dt/2) L(B^{n+1}) = B^n + (dt/2) L(B^n)`
solved via matrix-free Picard/Newton-Krylov (`Krylov.gmres`) directly on AMReX `MultiFab`s.
"""
function solve_fields_implicit_midpoint!(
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
    if grid.is_gpu
        return _gpu_solve_fields_implicit_midpoint!(
            fields, basis, grid, dt, lev;
            Te = Te, gamma_e = gamma_e, electron_model = electron_model,
            electron_mass = electron_mass, nu_en = nu_en, un = un, eta = eta, eta_h = eta_h,
            upwind_fields = upwind_fields, upwind_alpha = upwind_alpha,
            upwind_mode = upwind_mode, upwind_floor = upwind_floor, upwind_alpha_w = upwind_alpha_w,
            n_floor = n_floor, rtol = rtol,
            pre_ohm_fn = pre_ohm_fn, post_ohm_fn = post_ohm_fn, stage_flux_fn = stage_flux_fn,
        )
    end
    L = lev + 1
    nn = fields.n_nodes
    dt_f = Float64(dt)
    half_dt = 0.5 * dt_f
    n1 = _local_mf_len(fields.By[L], nn)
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
        v = Vector{Float64}(undef, n_tot)
        for (k, mf) in enumerate(mfs)
            _mf_to_vec!(@view(v[((k - 1) * n1 + 1):(k * n1)]), mf, nn)
        end
        return v
    end
    function unpack_state!(mfs, v)
        for (k, mf) in enumerate(mfs)
            _vec_to_mf!(mf, @view(v[((k - 1) * n1 + 1):(k * n1)]), nn)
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

    Bn = pack_state(state_mfs)
    Ln = eval_L(Bn)
    # Fixed-point Newton-Krylov (2 Newton iterations for nonlinear J×B term, exact for linear Hall/MHD)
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
    return nothing
end
