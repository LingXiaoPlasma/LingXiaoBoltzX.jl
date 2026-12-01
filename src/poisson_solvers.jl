# ==============================================================================
# Electrostatic Poisson (1D Exact, AMReX MLMG, Matrix-Free DG) & Quasineutral
# ==============================================================================

"""
    solve_poisson_1d!(fields, basis, grid, lev=0; n_bg=1.0)

Exact 1D periodic GLL Poisson solver using the nodal antiderivative matrix `M_int`:
`∂²Φ/∂x² = -(n - n_bg)`, `Ex = -∂Φ/∂x`, with exact zero-mean gauge.
"""
function solve_poisson_1d!(
        fields::DGHybridFields{1},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{1},
        lev::Int = 0;
        n_bg::Real = 1.0,
    ) where {P}
    if grid.is_gpu
        return _gpu_solve_poisson_1d!(fields, basis, grid, lev; n_bg = n_bg)
    end
    L = lev + 1
    geom = AMReX.geometry(grid, lev)
    dx = AMReX.cell_sizes(grid, lev)[1]
    half_dx = 0.5 * dx
    Mint = basis.M_int
    w = basis.w
    nbg = Float64(n_bg)

    # Gather 1D elements in global order 0:(Nx-1)
    dom = AMReX.domain(geom)
    rx_dom = AMReX.bounds(dom)[1]
    Nx = length(rx_dom)
    xlo = first(rx_dom)

    rho = zeros(Float64, P, Nx)
    AMReX.each_fab(fields.n[L]) do _, vbx, n_arr
        rx, ry, rz = AMReX.bounds(vbx)
        j0 = first(ry); k0 = first(rz)
        @inbounds for i in rx, a in 1:P
            rho[a, i - xlo + 1] = n_arr[i, j0, k0, a] - nbg
        end
    end

    # Subtract global mean charge for periodic solvability
    mean_rho = 0.0
    for e in 1:Nx, a in 1:P
        mean_rho += rho[a, e] * w[a] * half_dx
    end
    mean_rho /= (Nx * dx)
    rho .-= mean_rho

    # Integrate dEx/dx = rho  =>  Ex(x) = Ex(0) + ∫_0^x rho(s) ds
    Ex_all = zeros(Float64, P, Nx)
    running = 0.0
    for e in 1:Nx
        for a in 1:P
            s = 0.0
            for b in 1:P
                s += Mint[a, b] * rho[b, e]
            end
            Ex_all[a, e] = running + half_dx * s
        end
        running = Ex_all[P, e]
    end

    # Periodic gauge: ∫ Ex dx = 0
    mean_Ex = 0.0
    for e in 1:Nx, a in 1:P
        mean_Ex += Ex_all[a, e] * w[a] * half_dx
    end
    mean_Ex /= (Nx * dx)
    Ex_all .-= mean_Ex

    # Integrate dΦ/dx = -Ex
    Phi_all = zeros(Float64, P, Nx)
    running_p = 0.0
    for e in 1:Nx
        for a in 1:P
            s = 0.0
            for b in 1:P
                s += Mint[a, b] * (-Ex_all[b, e])
            end
            Phi_all[a, e] = running_p + half_dx * s
        end
        running_p = Phi_all[P, e]
    end
    mean_Phi = sum(Phi_all[a, e] * w[a] * half_dx for e in 1:Nx, a in 1:P) / (Nx * dx)
    Phi_all .-= mean_Phi

    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_arr
        ey_arr = AMReX.array4(fields.Ey[L], mfi)
        ez_arr = AMReX.array4(fields.Ez[L], mfi)
        phi_arr = AMReX.array4(fields.Phi[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, a in 1:P
            ex_arr[i, j, k, a] = Ex_all[a, i - xlo + 1]
            ey_arr[i, j, k, a] = 0.0
            ez_arr[i, j, k, a] = 0.0
            phi_arr[i, j, k, a] = Phi_all[a, i - xlo + 1]
        end
    end
    return nothing
end

"""
    solve_poisson_amrex!(fields, basis, grid, lev=0; n_bg=1.0, reltol=1e-10)

AMReX-native multi-patch / MPI-parallel Poisson solver using `AMReX.MLPoisson` +
`AMReX.MLMG` on cell-averaged charge density, followed by SBP-SAT `E = -∇Φ`.
"""
function solve_poisson_amrex!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0;
        n_bg::Real = 1.0,
        reltol::Real = 1.0e-10,
    ) where {ND, P}
    if grid.is_gpu
        return _gpu_solve_poisson_amrex!(fields, basis, grid, lev; n_bg = n_bg, reltol = reltol)
    end
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    ba = AMReX.box_array(grid, lev)
    dm = AMReX.dist_map(grid, lev)
    nbg = Float64(n_bg)

    wx = basis.w
    inv_vol = 1.0 / (2.0^ND)
    w_avg = Vector{Float64}(undef, nn)
    if ND == 1
        for ax in 1:P
            w_avg[ax] = wx[ax] * inv_vol
        end
    elseif ND == 2
        for ay in 1:P, ax in 1:P
            w_avg[node_index_2d(ax, ay, P)] = wx[ax] * wx[ay] * inv_vol
        end
    else
        for az in 1:P, ay in 1:P, ax in 1:P
            w_avg[node_index_3d(ax, ay, az, P)] = wx[ax] * wx[ay] * wx[az] * inv_vol
        end
    end

    rhs_cc = AMReX.MultiFab(ba, dm, 1, 0)
    sol_cc = AMReX.MultiFab(ba, dm, 1, 1)
    AMReX.set_val!(sol_cc, 0.0)

    AMReX.each_fab(rhs_cc) do mfi, vbx, r_arr
        n_arr = AMReX.array4(fields.n[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            s = 0.0
            for sp in 1:nn
                s += w_avg[sp] * (n_arr[i, j, k, sp] - nbg)
            end
            r_arr[i, j, k, 1] = -s  # ∇²Φ = -(n - n_bg)
        end
    end

    solve_cell_poisson_mlmg!(
        sol_cc, rhs_cc, geom, ba, dm;
        is_periodic = grid.is_periodic,
        hidden_direction = (ND == 2 ? 2 : -1),
        subtract_mean = true,
        reltol = reltol,
    )

    # Project cell-centered Φ onto nodal MultiFab (piecewise constant or interpolated) & compute E = -∇Φ
    AMReX.each_fab(fields.Phi[L]) do mfi, vbx, phi_arr
        s_arr = AMReX.array4(sol_cc, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, sp in 1:nn
            phi_arr[i, j, k, sp] = s_arr[i, j, k, 1]
        end
    end
    per = grid.is_periodic
    fill_field_ghosts!(fields.Phi[L], geom, P, Val(ND); is_periodic = per)
    spatial_derivative_mf!(fields.Ex[L], fields.Phi[L], basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
    AMReX.scale!(fields.Ex[L], -1.0)
    if ND >= 2
        spatial_derivative_mf!(fields.Ey[L], fields.Phi[L], basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
        AMReX.scale!(fields.Ey[L], -1.0)
    else
        AMReX.set_val!(fields.Ey[L], 0.0)
    end
    if ND >= 3
        spatial_derivative_mf!(fields.Ez[L], fields.Phi[L], basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
        AMReX.scale!(fields.Ez[L], -1.0)
    else
        AMReX.set_val!(fields.Ez[L], 0.0)
    end
    return nothing
end

"""
    solve_poisson!(fields, basis, grid, lev=0; n_bg=1.0, method=:auto, rtol=1e-10)

Solve electrostatic Poisson equation `-∇²Φ = n - n_bg`, `E = -∇Φ`:
- In 1D (`method == :auto` or `:exact`): exact GLL antiderivative `solve_poisson_1d!`.
- In 2D/3D (`method == :amrex_mlmg`): AMReX `MLPoisson` + `MLMG`.
- In 2D/3D (`method == :auto` or `:dg_krylov`): high-order nodal SBP-SAT DG `Krylov.gmres`.
"""
function solve_poisson!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0;
        n_bg::Real = 1.0,
        method::Symbol = :auto,
        rtol::Real = 1.0e-10,
    ) where {ND, P}
    if ND == 1 && (method === :auto || method === :exact)
        return solve_poisson_1d!(fields, basis, grid, lev; n_bg = n_bg)
    elseif method === :amrex_mlmg
        return solve_poisson_amrex!(fields, basis, grid, lev; n_bg = n_bg, reltol = rtol)
    elseif grid.is_gpu
        return _gpu_solve_poisson_dg_krylov!(fields, basis, grid, lev; n_bg = n_bg, rtol = rtol)
    end

    # High-order nodal SBP-SAT DG Krylov solve: -∇²Φ = n - n_bg
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    nbg = Float64(n_bg)
    n_dof = _local_mf_len(fields.Phi[L], nn)

    rhs_v = Vector{Float64}(undef, n_dof)
    idx_ref = Ref(0)
    AMReX.each_fab(fields.n[L]) do _, vbx, n_arr
        rx, ry, rz = AMReX.bounds(vbx)
        k_idx = idx_ref[]
        @inbounds for k in rz, j in ry, i in rx, c in 1:nn
            k_idx += 1
            rhs_v[k_idx] = n_arr[i, j, k, c] - nbg
        end
        idx_ref[] = k_idx
    end
    rhs_v .-= sum(rhs_v) / max(1, n_dof)

    u_mf = allocate_field_mf(grid, lev, nn, 1)
    lap_mf = allocate_field_mf(grid, lev, nn, 1)
    t1 = allocate_field_mf(grid, lev, nn, 1)
    t2 = allocate_field_mf(grid, lev, nn, 1)

    function matvec!(y, x)
        _vec_to_mf!(u_mf, x, nn)
        _sbp_laplacian_mf!(lap_mf, u_mf, t1, t2, basis, grid, lev)
        _mf_to_vec!(y, lap_mf, nn)
        y .= .-y .+ (sum(x) / max(1, n_dof)) # gauge-fix nullspace
        return y
    end

    op = _MatrixFreeOp(n_dof, matvec!)
    sol, _ = Krylov.gmres(op, rhs_v; rtol = rtol, atol = 1.0e-14, itmax = 400)
    sol .-= sum(sol) / max(1, n_dof)
    _vec_to_mf!(fields.Phi[L], sol, nn)

    fill_field_ghosts!(fields.Phi[L], geom, P, Val(ND); is_periodic = per)
    spatial_derivative_mf!(fields.Ex[L], fields.Phi[L], basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
    AMReX.scale!(fields.Ex[L], -1.0)
    if ND >= 2
        spatial_derivative_mf!(fields.Ey[L], fields.Phi[L], basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
        AMReX.scale!(fields.Ey[L], -1.0)
    else
        AMReX.set_val!(fields.Ey[L], 0.0)
    end
    if ND >= 3
        spatial_derivative_mf!(fields.Ez[L], fields.Phi[L], basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
        AMReX.scale!(fields.Ez[L], -1.0)
    else
        AMReX.set_val!(fields.Ez[L], 0.0)
    end
    return nothing
end

"""
    solve_quasineutral!(fields, basis, grid, lev=0; Te=1.0, nu_en=1.0, electron_mass=1e-3,
                        E0=(0.0,0.0,0.0), un=(0.0,0.0,0.0), n_floor=1e-4, rtol=1e-9)

Periodic E-region electrostatic quasineutrality solver:
`∇ · (n μ_e (∇Φ - E0) - T_e μ_e ∇n) = ∇ · (n (u_i - u_n))`
solved matrix-free via `Krylov.gmres` on AMReX `MultiFab`s, setting `E = E0 - ∇Φ`.
"""
function solve_quasineutral!(
        fields::DGHybridFields{ND},
        basis::GLLBasis{P, Float64},
        grid::DGGrid{ND},
        lev::Int = 0;
        Te::Real = 1.0,
        nu_en::Real = 1.0,
        electron_mass::Real = 1.0e-3,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        n_floor::Real = 1.0e-4,
        rtol::Real = 1.0e-9,
    ) where {ND, P}
    if grid.is_gpu
        return _gpu_solve_quasineutral!(
            fields, basis, grid, lev;
            Te = Te, nu_en = nu_en, electron_mass = electron_mass,
            E0 = E0, un = un, n_floor = n_floor, rtol = rtol,
        )
    end
    L = lev + 1
    nn = fields.n_nodes
    geom = AMReX.geometry(grid, lev)
    per = grid.is_periodic
    alpha_e = Float64(electron_mass) * Float64(nu_en)
    alpha_e > 0.0 || throw(ArgumentError("solve_quasineutral! requires electron_mass * nu_en > 0"))
    Te_f = Float64(Te)
    nf = Float64(n_floor)
    e0 = SVector{3, Float64}(Float64(E0[1]), Float64(E0[2]), Float64(E0[3]))
    unv = SVector{3, Float64}(Float64(un[1]), Float64(un[2]), Float64(un[3]))
    has_B0 = fields.has_B0

    # Precompute ∇n
    dnx = allocate_field_mf(grid, lev, nn, 1)
    dny = allocate_field_mf(grid, lev, nn, 1)
    dnz = allocate_field_mf(grid, lev, nn, 1)
    fill_field_ghosts!(fields.n[L], geom, P, Val(ND); is_periodic = per)
    spatial_derivative_mf!(dnx, fields.n[L], basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
    ND >= 2 && spatial_derivative_mf!(dny, fields.n[L], basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
    ND >= 3 && spatial_derivative_mf!(dnz, fields.n[L], basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)

    # Assemble RHS flux F_rhs = n (u_i - u_n) + n μ_e E0 + T_e μ_e ∇n, then take ∇ · F_rhs
    fx = allocate_field_mf(grid, lev, nn, 1)
    fy = allocate_field_mf(grid, lev, nn, 1)
    fz = allocate_field_mf(grid, lev, nn, 1)
    AMReX.each_fab(fx) do mfi, vbx, fxa
        fya = AMReX.array4(fy, mfi); fza = AMReX.array4(fz, mfi)
        na = AMReX.array4(fields.n[L], mfi)
        ux = AMReX.array4(fields.ux[L], mfi); uy = AMReX.array4(fields.uy[L], mfi); uz = AMReX.array4(fields.uz[L], mfi)
        bx = AMReX.array4(fields.Bx[L], mfi); by = AMReX.array4(fields.By[L], mfi); bz = AMReX.array4(fields.Bz[L], mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz
        gx = AMReX.array4(dnx, mfi); gy = AMReX.array4(dny, mfi); gz = AMReX.array4(dnz, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for c in 1:nn, k in rz, j in ry, i in rx
            nv = max(na[i, j, k, c], nf)
            btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
            bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
            btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
            mu = electron_mobility_tensor(btx, bty, btz, alpha_e)
            force = nv .* e0 .+ Te_f .* SVector{3, Float64}(gx[i, j, k, c], gy[i, j, k, c], gz[i, j, k, c])
            muf = mu * force
            fxa[i, j, k, c] = nv * (ux[i, j, k, c] - unv[1]) + muf[1]
            fya[i, j, k, c] = nv * (uy[i, j, k, c] - unv[2]) + muf[2]
            fza[i, j, k, c] = nv * (uz[i, j, k, c] - unv[3]) + muf[3]
        end
    end

    rhs_mf = allocate_field_mf(grid, lev, nn, 1)
    tmp = allocate_field_mf(grid, lev, nn, 1)
    spatial_derivative_mf!(rhs_mf, fx, basis, geom, Val(ND), Val(1); is_periodic = per)
    if ND >= 2
        spatial_derivative_mf!(tmp, fy, basis, geom, Val(ND), Val(2); is_periodic = per)
        AMReX.saxpy!(rhs_mf, 1.0, tmp, 0, 0, nn, 0)
    end
    if ND >= 3
        spatial_derivative_mf!(tmp, fz, basis, geom, Val(ND), Val(3); is_periodic = per)
        AMReX.saxpy!(rhs_mf, 1.0, tmp, 0, 0, nn, 0)
    end

    n_dof = _local_mf_len(rhs_mf, nn)
    rhs_v = Vector{Float64}(undef, n_dof)
    _mf_to_vec!(rhs_v, rhs_mf, nn)
    rhs_v .-= sum(rhs_v) / max(1, n_dof)

    phi_mf = allocate_field_mf(grid, lev, nn, 1)
    dpx = allocate_field_mf(grid, lev, nn, 1)
    dpy = allocate_field_mf(grid, lev, nn, 1)
    dpz = allocate_field_mf(grid, lev, nn, 1)

    function matvec!(y, x)
        _vec_to_mf!(phi_mf, x, nn)
        fill_field_ghosts!(phi_mf, geom, P, Val(ND); is_periodic = per)
        spatial_derivative_mf!(dpx, phi_mf, basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
        if ND >= 2
            spatial_derivative_mf!(dpy, phi_mf, basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
        else
            AMReX.set_val!(dpy, 0.0)
        end
        if ND >= 3
            spatial_derivative_mf!(dpz, phi_mf, basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
        else
            AMReX.set_val!(dpz, 0.0)
        end
        AMReX.each_fab(fx) do mfi, vbx, fxa
            fya = AMReX.array4(fy, mfi); fza = AMReX.array4(fz, mfi)
            na = AMReX.array4(fields.n[L], mfi)
            bx = AMReX.array4(fields.Bx[L], mfi); by = AMReX.array4(fields.By[L], mfi); bz = AMReX.array4(fields.Bz[L], mfi)
            b0x = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx
            b0y = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by
            b0z = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz
            gx = AMReX.array4(dpx, mfi); gy = AMReX.array4(dpy, mfi); gz = AMReX.array4(dpz, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:nn, k in rz, j in ry, i in rx
                nv = max(na[i, j, k, c], nf)
                btx = bx[i, j, k, c] + (has_B0 ? b0x[i, j, k, c] : 0.0)
                bty = by[i, j, k, c] + (has_B0 ? b0y[i, j, k, c] : 0.0)
                btz = bz[i, j, k, c] + (has_B0 ? b0z[i, j, k, c] : 0.0)
                mu = electron_mobility_tensor(btx, bty, btz, alpha_e)
                flux = (nv * mu) * SVector{3, Float64}(gx[i, j, k, c], gy[i, j, k, c], gz[i, j, k, c])
                fxa[i, j, k, c] = flux[1]
                fya[i, j, k, c] = flux[2]
                fza[i, j, k, c] = flux[3]
            end
        end
        spatial_derivative_mf!(rhs_mf, fx, basis, geom, Val(ND), Val(1); is_periodic = per)
        if ND >= 2
            spatial_derivative_mf!(tmp, fy, basis, geom, Val(ND), Val(2); is_periodic = per)
            AMReX.saxpy!(rhs_mf, 1.0, tmp, 0, 0, nn, 0)
        end
        if ND >= 3
            spatial_derivative_mf!(tmp, fz, basis, geom, Val(ND), Val(3); is_periodic = per)
            AMReX.saxpy!(rhs_mf, 1.0, tmp, 0, 0, nn, 0)
        end
        _mf_to_vec!(y, rhs_mf, nn)
        y .+= sum(x) / max(1, n_dof)
        return y
    end

    op = _MatrixFreeOp(n_dof, matvec!)
    sol, _ = Krylov.gmres(op, rhs_v; rtol = rtol, atol = 1.0e-14, itmax = 400)
    sol .-= sum(sol) / max(1, n_dof)
    _vec_to_mf!(fields.Phi[L], sol, nn)

    fill_field_ghosts!(fields.Phi[L], geom, P, Val(ND); is_periodic = per)
    spatial_derivative_mf!(fields.Ex[L], fields.Phi[L], basis, geom, Val(ND), Val(1); is_periodic = per, fill_ghosts = false)
    AMReX.scale!(fields.Ex[L], -1.0); AMReX.plus_val!(fields.Ex[L], e0[1], Int32(0), Int32(nn), Int32(0))
    if ND >= 2
        spatial_derivative_mf!(fields.Ey[L], fields.Phi[L], basis, geom, Val(ND), Val(2); is_periodic = per, fill_ghosts = false)
        AMReX.scale!(fields.Ey[L], -1.0); AMReX.plus_val!(fields.Ey[L], e0[2], Int32(0), Int32(nn), Int32(0))
    else
        AMReX.set_val!(fields.Ey[L], e0[2])
    end
    if ND >= 3
        spatial_derivative_mf!(fields.Ez[L], fields.Phi[L], basis, geom, Val(ND), Val(3); is_periodic = per, fill_ghosts = false)
        AMReX.scale!(fields.Ez[L], -1.0); AMReX.plus_val!(fields.Ez[L], e0[3], Int32(0), Int32(nn), Int32(0))
    else
        AMReX.set_val!(fields.Ez[L], e0[3])
    end
    return nothing
end
