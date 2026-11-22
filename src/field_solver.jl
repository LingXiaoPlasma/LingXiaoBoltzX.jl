# ==============================================================================
# Strong-Form SBP-SAT DG Field Operators on AMReX MultiFabs
# ==============================================================================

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
    if fill_ghosts
        fill_field_ghosts!(U_mf, geom, P, Val(ND); is_periodic = is_periodic, bc_type = bc_type)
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

@muladd function _sbp_fab_loop!(
        d_arr, u_arr, rx, ry, rz, D::SMatrix{P, P, Float64},
        winv1::Float64, winvP::Float64, factor::Float64,
        ::Val{1}, ::Val{1}, ::Val{P},
    ) where {P}
    @inbounds for k in rz, j in ry, i in rx
        u1 = u_arr[i, j, k, 1]
        uP = u_arr[i, j, k, P]
        u_L_ext = u_arr[i - 1, j, k, P]
        u_R_ext = u_arr[i + 1, j, k, 1]
        sat1 = -0.5 * (u_L_ext - u1) * winv1
        satP =  0.5 * (u_R_ext - uP) * winvP
        for a in 1:P
            vol = 0.0
            for m in 1:P
                vol += D[a, m] * u_arr[i, j, k, m]
            end
            sat = a == 1 ? sat1 : (a == P ? satP : 0.0)
            d_arr[i, j, k, a] = factor * (vol + sat)
        end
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
            u1 = u_arr[i, j, k, 1 + base]
            uP = u_arr[i, j, k, P + base]
            sat1 = -0.5 * (u_arr[i - 1, j, k, P + base] - u1) * winv1
            satP =  0.5 * (u_arr[i + 1, j, k, 1 + base] - uP) * winvP
            for ax in 1:P
                vol = 0.0
                for m in 1:P
                    vol += D[ax, m] * u_arr[i, j, k, m + base]
                end
                sat = ax == 1 ? sat1 : (ax == P ? satP : 0.0)
                d_arr[i, j, k, ax + base] = factor * (vol + sat)
            end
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
            u1 = u_arr[i, j, k, node_index_2d(ax, 1, P)]
            uP = u_arr[i, j, k, node_index_2d(ax, P, P)]
            sat1 = -0.5 * (u_arr[i, j - 1, k, node_index_2d(ax, P, P)] - u1) * winv1
            satP =  0.5 * (u_arr[i, j + 1, k, node_index_2d(ax, 1, P)] - uP) * winvP
            for ay in 1:P
                vol = 0.0
                for m in 1:P
                    vol += D[ay, m] * u_arr[i, j, k, node_index_2d(ax, m, P)]
                end
                sat = ay == 1 ? sat1 : (ay == P ? satP : 0.0)
                d_arr[i, j, k, node_index_2d(ax, ay, P)] = factor * (vol + sat)
            end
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
            u1 = u_arr[i, j, k, node_index_3d(1, ay, az, P)]
            uP = u_arr[i, j, k, node_index_3d(P, ay, az, P)]
            sat1 = -0.5 * (u_arr[i - 1, j, k, node_index_3d(P, ay, az, P)] - u1) * winv1
            satP =  0.5 * (u_arr[i + 1, j, k, node_index_3d(1, ay, az, P)] - uP) * winvP
            for ax in 1:P
                vol = 0.0
                for m in 1:P
                    vol += D[ax, m] * u_arr[i, j, k, node_index_3d(m, ay, az, P)]
                end
                sat = ax == 1 ? sat1 : (ax == P ? satP : 0.0)
                d_arr[i, j, k, node_index_3d(ax, ay, az, P)] = factor * (vol + sat)
            end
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
            u1 = u_arr[i, j, k, node_index_3d(ax, 1, az, P)]
            uP = u_arr[i, j, k, node_index_3d(ax, P, az, P)]
            sat1 = -0.5 * (u_arr[i, j - 1, k, node_index_3d(ax, P, az, P)] - u1) * winv1
            satP =  0.5 * (u_arr[i, j + 1, k, node_index_3d(ax, 1, az, P)] - uP) * winvP
            for ay in 1:P
                vol = 0.0
                for m in 1:P
                    vol += D[ay, m] * u_arr[i, j, k, node_index_3d(ax, m, az, P)]
                end
                sat = ay == 1 ? sat1 : (ay == P ? satP : 0.0)
                d_arr[i, j, k, node_index_3d(ax, ay, az, P)] = factor * (vol + sat)
            end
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
            u1 = u_arr[i, j, k, node_index_3d(ax, ay, 1, P)]
            uP = u_arr[i, j, k, node_index_3d(ax, ay, P, P)]
            sat1 = -0.5 * (u_arr[i, j, k - 1, node_index_3d(ax, ay, P, P)] - u1) * winv1
            satP =  0.5 * (u_arr[i, j, k + 1, node_index_3d(ax, ay, 1, P)] - uP) * winvP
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
    return nothing
end

# ==============================================================================
# Current Density J = ∇ × B
# ==============================================================================

function compute_current_density!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0,
    ) where {ND, P}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    Jx, Jy, Jz = fields.Jx[L], fields.Jy[L], fields.Jz[L]
    Bx, By, Bz = fields.Bx[L], fields.By[L], fields.Bz[L]
    d1, d2 = fields.d1[L], fields.d2[L]
    nn = fields.n_nodes

    if ND == 1
        AMReX.set_val!(Jx, 0.0)
        spatial_derivative_mf!(Jy, Bz, basis, geom, Val(1), Val(1); is_periodic = per)
        AMReX.scale!(Jy, -1.0)
        spatial_derivative_mf!(Jz, By, basis, geom, Val(1), Val(1); is_periodic = per)
    elseif ND == 2
        fill_field_ghosts!(Bx, geom, P, Val(2); is_periodic = per)
        fill_field_ghosts!(By, geom, P, Val(2); is_periodic = per)
        fill_field_ghosts!(Bz, geom, P, Val(2); is_periodic = per)
        spatial_derivative_mf!(Jx, Bz, basis, geom, Val(2), Val(2); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(Jy, Bz, basis, geom, Val(2), Val(1); is_periodic = per, fill_ghosts = false)
        AMReX.scale!(Jy, -1.0)
        spatial_derivative_mf!(d1, By, basis, geom, Val(2), Val(1); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(d2, Bx, basis, geom, Val(2), Val(2); is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(Jz, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
    else # ND == 3
        fill_field_ghosts!(Bx, geom, P, Val(3); is_periodic = per)
        fill_field_ghosts!(By, geom, P, Val(3); is_periodic = per)
        fill_field_ghosts!(Bz, geom, P, Val(3); is_periodic = per)
        # Jx = ∂Bz/∂y - ∂By/∂z
        spatial_derivative_mf!(d1, Bz, basis, geom, Val(3), Val(2); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(d2, By, basis, geom, Val(3), Val(3); is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(Jx, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
        # Jy = ∂Bx/∂z - ∂Bz/∂x
        spatial_derivative_mf!(d1, Bx, basis, geom, Val(3), Val(3); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(d2, Bz, basis, geom, Val(3), Val(1); is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(Jy, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
        # Jz = ∂By/∂x - ∂Bx/∂y
        spatial_derivative_mf!(d1, By, basis, geom, Val(3), Val(1); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(d2, Bx, basis, geom, Val(3), Val(2); is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(Jz, 1.0, d1, 0, -1.0, d2, 0, 0, nn, 0)
    end
    return nothing
end

# ==============================================================================
# Generalized Ohm's Law: E = -u × B + (J × B - ∇Pe) / n + η J
# ==============================================================================

function compute_ohm_electric_field!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
    ) where {ND, P}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = fields.n_nodes

    compute_current_density!(fields, basis, grid, lev)

    # Refresh electron pressure Pe from density n
    Te_f = Float64(Te)
    ge_f = Float64(gamma_e)
    nf_f = Float64(n_floor)
    eta_f = Float64(eta)
    use_pe = Te_f > 0.0

    if use_pe
        AMReX.each_fab(fields.Pe[L]) do mfi, vbx, pe_arr
            n_arr = AMReX.array4(fields.n[L], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                nv = max(n_arr[i, j, k, c], nf_f)
                pe_arr[i, j, k, c] = electron_model === :adiabatic ? (Te_f * nv^ge_f) : (Te_f * nv)
            end
        end
        fill_field_ghosts!(fields.Pe[L], geom, P, Val(ND); is_periodic = per)
        spatial_derivative_mf!(fields.d1[L], fields.Pe[L], basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
        if ND >= 2
            spatial_derivative_mf!(fields.d2[L], fields.Pe[L], basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
        else
            AMReX.set_val!(fields.d2[L], 0.0)
        end
        if ND >= 3
            spatial_derivative_mf!(fields.d3[L], fields.Pe[L], basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
        else
            AMReX.set_val!(fields.d3[L], 0.0)
        end
    else
        AMReX.set_val!(fields.d1[L], 0.0)
        AMReX.set_val!(fields.d2[L], 0.0)
        AMReX.set_val!(fields.d3[L], 0.0)
    end

    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_arr
        ey_arr = AMReX.array4(fields.Ey[L], mfi)
        ez_arr = AMReX.array4(fields.Ez[L], mfi)
        bx_arr = AMReX.array4(fields.Bx[L], mfi)
        by_arr = AMReX.array4(fields.By[L], mfi)
        bz_arr = AMReX.array4(fields.Bz[L], mfi)
        n_arr  = AMReX.array4(fields.n[L], mfi)
        ux_arr = AMReX.array4(fields.ux[L], mfi)
        uy_arr = AMReX.array4(fields.uy[L], mfi)
        uz_arr = AMReX.array4(fields.uz[L], mfi)
        jx_arr = AMReX.array4(fields.Jx[L], mfi)
        jy_arr = AMReX.array4(fields.Jy[L], mfi)
        jz_arr = AMReX.array4(fields.Jz[L], mfi)
        dpx    = AMReX.array4(fields.d1[L], mfi)
        dpy    = AMReX.array4(fields.d2[L], mfi)
        dpz    = AMReX.array4(fields.d3[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            inv_n = inv(max(n_arr[i, j, k, c], nf_f))
            ux = ux_arr[i, j, k, c]; uy = uy_arr[i, j, k, c]; uz = uz_arr[i, j, k, c]
            bx = bx_arr[i, j, k, c]; by = by_arr[i, j, k, c]; bz = bz_arr[i, j, k, c]
            jx = jx_arr[i, j, k, c]; jy = jy_arr[i, j, k, c]; jz = jz_arr[i, j, k, c]

            ex_arr[i, j, k, c] = -(uy * bz - uz * by) + (jy * bz - jz * by - dpx[i, j, k, c]) * inv_n + eta_f * jx
            ey_arr[i, j, k, c] = -(uz * bx - ux * bz) + (jz * bx - jx * bz - dpy[i, j, k, c]) * inv_n + eta_f * jy
            ez_arr[i, j, k, c] = -(ux * by - uy * bx) + (jx * by - jy * bx - dpz[i, j, k, c]) * inv_n + eta_f * jz
        end
    end
    return nothing
end

# ==============================================================================
# Faraday + Dedner GLM RHS & SSP-RK3 Field Subcycling
# ==============================================================================

function faraday_glm_rhs!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0,
    ) where {ND, P}
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nn = fields.n_nodes

    Ex, Ey, Ez = fields.Ex[L], fields.Ey[L], fields.Ez[L]
    Bx, By, Bz, psi = fields.Bx[L], fields.By[L], fields.Bz[L], fields.psi[L]
    rBx, rBy, rBz, rPsi = fields.rhs_Bx[L], fields.rhs_By[L], fields.rhs_Bz[L], fields.rhs_psi[L]
    d1, d2, d3 = fields.d1[L], fields.d2[L], fields.d3[L]

    if ND == 1
        AMReX.set_val!(rBx, 0.0)
        AMReX.set_val!(rPsi, 0.0)
        # ∂By/∂t = +∂Ez/∂x, ∂Bz/∂t = -∂Ey/∂x
        spatial_derivative_mf!(rBy, Ez, basis, geom, Val(1), Val(1); is_periodic = per)
        spatial_derivative_mf!(rBz, Ey, basis, geom, Val(1), Val(1); is_periodic = per)
        AMReX.scale!(rBz, -1.0)
    elseif ND == 2
        fill_field_ghosts!(Ex, geom, P, Val(2); is_periodic = per)
        fill_field_ghosts!(Ey, geom, P, Val(2); is_periodic = per)
        fill_field_ghosts!(Ez, geom, P, Val(2); is_periodic = per)
        # ∂Bx/∂t = -∂Ez/∂y - ∂ψ/∂x
        spatial_derivative_mf!(rBx, Ez, basis, geom, Val(2), Val(2); is_periodic = per, fill_ghosts = false)
        AMReX.scale!(rBx, -1.0)
        # ∂By/∂t = +∂Ez/∂x - ∂ψ/∂y
        spatial_derivative_mf!(rBy, Ez, basis, geom, Val(2), Val(1); is_periodic = per, fill_ghosts = false)
        # ∂Bz/∂t = -(∂Ey/∂x - ∂Ex/∂y)
        spatial_derivative_mf!(d1, Ey, basis, geom, Val(2), Val(1); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(d2, Ex, basis, geom, Val(2), Val(2); is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(rBz, -1.0, d1, 0, 1.0, d2, 0, 0, nn, 0)

        if grid.ch > 0.0
            fill_field_ghosts!(psi, geom, P, Val(2); is_periodic = per)
            fill_field_ghosts!(Bx, geom, P, Val(2); is_periodic = per)
            fill_field_ghosts!(By, geom, P, Val(2); is_periodic = per)
            spatial_derivative_mf!(d1, psi, basis, geom, Val(2), Val(1); is_periodic = per, fill_ghosts = false)
            spatial_derivative_mf!(d2, psi, basis, geom, Val(2), Val(2); is_periodic = per, fill_ghosts = false)
            AMReX.saxpy!(rBx, -1.0, d1, 0, 0, nn, 0)
            AMReX.saxpy!(rBy, -1.0, d2, 0, 0, nn, 0)
            # ∂ψ/∂t = -ch² (∂Bx/∂x + ∂By/∂y) - (ch²/cp²) ψ
            spatial_derivative_mf!(d1, Bx, basis, geom, Val(2), Val(1); is_periodic = per, fill_ghosts = false)
            spatial_derivative_mf!(d2, By, basis, geom, Val(2), Val(2); is_periodic = per, fill_ghosts = false)
            ch2 = grid.ch^2
            damp = grid.cp > 0.0 ? (ch2 / grid.cp^2) : 0.0
            AMReX.each_fab(rPsi) do mfi, vbx, rp_arr
                d1a = AMReX.array4(d1, mfi)
                d2a = AMReX.array4(d2, mfi)
                pa  = AMReX.array4(psi, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    rp_arr[i, j, k, c] = -ch2 * (d1a[i, j, k, c] + d2a[i, j, k, c]) - damp * pa[i, j, k, c]
                end
            end
        else
            AMReX.set_val!(rPsi, 0.0)
        end
    else # ND == 3
        fill_field_ghosts!(Ex, geom, P, Val(3); is_periodic = per)
        fill_field_ghosts!(Ey, geom, P, Val(3); is_periodic = per)
        fill_field_ghosts!(Ez, geom, P, Val(3); is_periodic = per)
        # rBx = -(∂Ez/∂y - ∂Ey/∂z)
        spatial_derivative_mf!(d1, Ez, basis, geom, Val(3), Val(2); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(d2, Ey, basis, geom, Val(3), Val(3); is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(rBx, -1.0, d1, 0, 1.0, d2, 0, 0, nn, 0)
        # rBy = -(∂Ex/∂z - ∂Ez/∂x)
        spatial_derivative_mf!(d1, Ex, basis, geom, Val(3), Val(3); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(d2, Ez, basis, geom, Val(3), Val(1); is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(rBy, -1.0, d1, 0, 1.0, d2, 0, 0, nn, 0)
        # rBz = -(∂Ey/∂x - ∂Ex/∂y)
        spatial_derivative_mf!(d1, Ey, basis, geom, Val(3), Val(1); is_periodic = per, fill_ghosts = false)
        spatial_derivative_mf!(d2, Ex, basis, geom, Val(3), Val(2); is_periodic = per, fill_ghosts = false)
        AMReX.lincomb!(rBz, -1.0, d1, 0, 1.0, d2, 0, 0, nn, 0)

        if grid.ch > 0.0
            fill_field_ghosts!(psi, geom, P, Val(3); is_periodic = per)
            fill_field_ghosts!(Bx, geom, P, Val(3); is_periodic = per)
            fill_field_ghosts!(By, geom, P, Val(3); is_periodic = per)
            fill_field_ghosts!(Bz, geom, P, Val(3); is_periodic = per)
            spatial_derivative_mf!(d1, psi, basis, geom, Val(3), Val(1); is_periodic = per, fill_ghosts = false)
            spatial_derivative_mf!(d2, psi, basis, geom, Val(3), Val(2); is_periodic = per, fill_ghosts = false)
            spatial_derivative_mf!(d3, psi, basis, geom, Val(3), Val(3); is_periodic = per, fill_ghosts = false)
            AMReX.saxpy!(rBx, -1.0, d1, 0, 0, nn, 0)
            AMReX.saxpy!(rBy, -1.0, d2, 0, 0, nn, 0)
            AMReX.saxpy!(rBz, -1.0, d3, 0, 0, nn, 0)
            spatial_derivative_mf!(d1, Bx, basis, geom, Val(3), Val(1); is_periodic = per, fill_ghosts = false)
            spatial_derivative_mf!(d2, By, basis, geom, Val(3), Val(2); is_periodic = per, fill_ghosts = false)
            spatial_derivative_mf!(d3, Bz, basis, geom, Val(3), Val(3); is_periodic = per, fill_ghosts = false)
            ch2 = grid.ch^2
            damp = grid.cp > 0.0 ? (ch2 / grid.cp^2) : 0.0
            AMReX.each_fab(rPsi) do mfi, vbx, rp_arr
                d1a = AMReX.array4(d1, mfi)
                d2a = AMReX.array4(d2, mfi)
                d3a = AMReX.array4(d3, mfi)
                pa  = AMReX.array4(psi, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                    rp_arr[i, j, k, c] = -ch2 * (d1a[i, j, k, c] + d2a[i, j, k, c] + d3a[i, j, k, c]) - damp * pa[i, j, k, c]
                end
            end
        else
            AMReX.set_val!(rPsi, 0.0)
        end
    end
    return nothing
end

"""
    solve_fields_subcycled!(fields, basis, grid, dt, lev=0; n_sub=4, Te=0.0, gamma_e=5/3,
                            electron_model=:isothermal, eta=0.0, n_floor=1e-4)

Advance magnetic field `B` (and Dedner `psi`) over `dt` using `n_sub` explicit
SSP-RK3 subcycles with Generalized Ohm's Law re-evaluated at every stage.
"""
function solve_fields_subcycled!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        dt::Real,
        lev::Int = 0;
        n_sub::Int = 4,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
    ) where {ND, P}
    L = lev + 1
    nn = fields.n_nodes
    dt_sub = Float64(dt) / n_sub
    Bx, By, Bz, psi = fields.Bx[L], fields.By[L], fields.Bz[L], fields.psi[L]
    Bx0, By0, Bz0, psi0 = fields.Bx0[L], fields.By0[L], fields.Bz0[L], fields.psi0[L]
    rBx, rBy, rBz, rPsi = fields.rhs_Bx[L], fields.rhs_By[L], fields.rhs_Bz[L], fields.rhs_psi[L]

    for _ in 1:n_sub
        if ND >= 2
            AMReX.copy!(Bx0, Bx, 0, 0, nn, 0)
            AMReX.copy!(psi0, psi, 0, 0, nn, 0)
        end
        AMReX.copy!(By0, By, 0, 0, nn, 0)
        AMReX.copy!(Bz0, Bz, 0, 0, nn, 0)

        # Stage 1: B^(1) = B^n + dt_sub * L(B^n)
        compute_ohm_electric_field!(fields, basis, grid, lev; Te = Te, gamma_e = gamma_e, electron_model = electron_model, eta = eta, n_floor = n_floor)
        faraday_glm_rhs!(fields, basis, grid, lev)
        if ND >= 2
            AMReX.saxpy!(Bx, dt_sub, rBx, 0, 0, nn, 0)
            AMReX.saxpy!(psi, dt_sub, rPsi, 0, 0, nn, 0)
        end
        AMReX.saxpy!(By, dt_sub, rBy, 0, 0, nn, 0)
        AMReX.saxpy!(Bz, dt_sub, rBz, 0, 0, nn, 0)

        # Stage 2: B^(2) = 3/4 B^n + 1/4 B^(1) + 1/4 dt_sub * L(B^(1))
        compute_ohm_electric_field!(fields, basis, grid, lev; Te = Te, gamma_e = gamma_e, electron_model = electron_model, eta = eta, n_floor = n_floor)
        faraday_glm_rhs!(fields, basis, grid, lev)
        if ND >= 2
            AMReX.lincomb!(Bx, 0.75, Bx0, 0, 0.25, Bx, 0, 0, nn, 0)
            AMReX.saxpy!(Bx, 0.25 * dt_sub, rBx, 0, 0, nn, 0)
            AMReX.lincomb!(psi, 0.75, psi0, 0, 0.25, psi, 0, 0, nn, 0)
            AMReX.saxpy!(psi, 0.25 * dt_sub, rPsi, 0, 0, nn, 0)
        end
        AMReX.lincomb!(By, 0.75, By0, 0, 0.25, By, 0, 0, nn, 0)
        AMReX.saxpy!(By, 0.25 * dt_sub, rBy, 0, 0, nn, 0)
        AMReX.lincomb!(Bz, 0.75, Bz0, 0, 0.25, Bz, 0, 0, nn, 0)
        AMReX.saxpy!(Bz, 0.25 * dt_sub, rBz, 0, 0, nn, 0)

        # Stage 3: B^(n+1) = 1/3 B^n + 2/3 B^(2) + 2/3 dt_sub * L(B^(2))
        compute_ohm_electric_field!(fields, basis, grid, lev; Te = Te, gamma_e = gamma_e, electron_model = electron_model, eta = eta, n_floor = n_floor)
        faraday_glm_rhs!(fields, basis, grid, lev)
        c1, c2, c3 = 1.0 / 3.0, 2.0 / 3.0, (2.0 / 3.0) * dt_sub
        if ND >= 2
            AMReX.lincomb!(Bx, c1, Bx0, 0, c2, Bx, 0, 0, nn, 0)
            AMReX.saxpy!(Bx, c3, rBx, 0, 0, nn, 0)
            AMReX.lincomb!(psi, c1, psi0, 0, c2, psi, 0, 0, nn, 0)
            AMReX.saxpy!(psi, c3, rPsi, 0, 0, nn, 0)
        end
        AMReX.lincomb!(By, c1, By0, 0, c2, By, 0, 0, nn, 0)
        AMReX.saxpy!(By, c3, rBy, 0, 0, nn, 0)
        AMReX.lincomb!(Bz, c1, Bz0, 0, c2, Bz, 0, 0, nn, 0)
        AMReX.saxpy!(Bz, c3, rBz, 0, 0, nn, 0)
    end

    # Leave E consistent with the final updated B
    compute_ohm_electric_field!(fields, basis, grid, lev; Te = Te, gamma_e = gamma_e, electron_model = electron_model, eta = eta, n_floor = n_floor)
    return nothing
end
