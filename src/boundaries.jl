# ==============================================================================
# Full Spatial Domain Boundary Conditions (Periodic, Outflow, Inflow, Wall)
# ==============================================================================

"""
    FaceBC

Single spatial domain face boundary specification:
`kind ∈ (:periodic, :outflow, :inflow, :reflecting, :conducting_wall)` applies to the
distribution function `f`, and `field_kind` (defaults to `kind`) applies to electromagnetic
fields `(B, E, ψ)`. Setting `shield_B0 = true` pins `B₁ = B_sw - B₀` on `:inflow` faces.
"""
struct FaceBC
    kind::Symbol
    n_sw::Float64
    u_sw::SVector{3, Float64}
    vth_sw::Float64
    B_sw::SVector{3, Float64}
    E_sw::SVector{3, Float64}
    shield_B0::Bool
    field_kind::Symbol
end

const _VALID_FACE_BC = (:periodic, :outflow, :inflow, :reflecting, :conducting_wall)

function FaceBC(
        kind::Symbol = :periodic;
        n_sw::Real = 1.0,
        u_sw = (0.0, 0.0, 0.0),
        vth_sw::Real = 0.5,
        B_sw = (0.0, 0.0, 0.0),
        E_sw = (0.0, 0.0, 0.0),
        shield_B0::Bool = false,
        field_kind::Symbol = kind,
    )
    kind in _VALID_FACE_BC || throw(ArgumentError("Invalid FaceBC kind :$kind; expected one of $_VALID_FACE_BC"))
    field_kind in _VALID_FACE_BC || throw(ArgumentError("Invalid FaceBC field_kind :$field_kind; expected one of $_VALID_FACE_BC"))
    return FaceBC(
        kind, Float64(n_sw),
        SVector{3, Float64}(Float64(u_sw[1]), Float64(u_sw[2]), Float64(u_sw[3])),
        Float64(vth_sw),
        SVector{3, Float64}(Float64(B_sw[1]), Float64(B_sw[2]), Float64(B_sw[3])),
        SVector{3, Float64}(Float64(E_sw[1]), Float64(E_sw[2]), Float64(E_sw[3])),
        shield_B0,
        field_kind,
    )
end

"""
    DomainBoundaries

Per-face boundary condition specification across up to 3 spatial axes:
`(x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)`.
"""
struct DomainBoundaries
    faces::NTuple{6, FaceBC}
end

"Construct a 1D `DomainBoundaries` with `left`/`right` face BC kinds and solar-wind parameters."
function BoundaryCondition1D(;
        left::Symbol = :periodic,
        right::Symbol = :periodic,
        n_sw::Real = 1.0,
        u_sw = (1.0, 0.0, 0.0),
        vth_sw::Real = 0.5,
        B_sw = (0.0, 0.0, 0.0),
    )
    b3 = length(B_sw) == 2 ? (0.0, B_sw[1], B_sw[2]) : B_sw
    p = FaceBC(:periodic)
    return DomainBoundaries(
        (
            FaceBC(left; n_sw = n_sw, u_sw = u_sw, vth_sw = vth_sw, B_sw = b3),
            FaceBC(right; n_sw = n_sw, u_sw = u_sw, vth_sw = vth_sw, B_sw = b3),
            p, p, p, p,
        )
    )
end

"Construct a 2D `DomainBoundaries` from per-face `FaceBC` specifications `(x_lo, x_hi, y_lo, y_hi)`."
function DomainBoundaries2D(;
        x_lo::FaceBC = FaceBC(:periodic),
        x_hi::FaceBC = FaceBC(:periodic),
        y_lo::FaceBC = FaceBC(:periodic),
        y_hi::FaceBC = FaceBC(:periodic),
    )
    p = FaceBC(:periodic)
    return DomainBoundaries((x_lo, x_hi, y_lo, y_hi, p, p))
end

"Construct a 3D `DomainBoundaries` from per-face `FaceBC` specifications `(x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)`."
function DomainBoundaries3D(;
        x_lo::FaceBC = FaceBC(:periodic),
        x_hi::FaceBC = FaceBC(:periodic),
        y_lo::FaceBC = FaceBC(:periodic),
        y_hi::FaceBC = FaceBC(:periodic),
        z_lo::FaceBC = FaceBC(:periodic),
        z_hi::FaceBC = FaceBC(:periodic),
    )
    return DomainBoundaries((x_lo, x_hi, y_lo, y_hi, z_lo, z_hi))
end

"""
    apply_domain_boundaries_fields!(fields, grid, bcs::DomainBoundaries, lev=0)

Enforce outer magnetic/GLM field boundary conditions (`:inflow` pinning to `B_sw` or
`B_sw - B₀` when `shield_B0 = true`, `:conducting_wall` zero normal `B`, zero tangential `E`,
and zero-gradient tangential `B` & `ψ`, `:outflow`/`:reflecting` zero-gradient `B` & `ψ`) on
AMReX `MultiFab`s.
"""
function apply_domain_boundaries_fields!(
        fields::DGHybridFields{ND},
        grid::DGGrid{ND},
        bcs::DomainBoundaries,
        lev::Int = 0,
    ) where {ND}
    if grid.is_gpu
        return _gpu_apply_domain_boundaries_fields!(fields, grid, bcs, lev)
    end
    L = lev + 1
    P = grid.P
    has_B0 = fields.has_B0
    geom = AMReX.geometry(grid, lev)
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx), last(dry), last(drz))

    AMReX.each_fab(fields.Bx[L]) do mfi, vbx, bx_a
        by_a = AMReX.array4(fields.By[L], mfi)
        bz_a = AMReX.array4(fields.Bz[L], mfi)
        psi_a = AMReX.array4(fields.psi[L], mfi)
        ex_a = AMReX.array4(fields.Ex[L], mfi)
        ey_a = AMReX.array4(fields.Ey[L], mfi)
        ez_a = AMReX.array4(fields.Ez[L], mfi)
        b0x_a = has_B0 ? AMReX.array4(fields.B0x[L], mfi) : bx_a
        b0y_a = has_B0 ? AMReX.array4(fields.B0y[L], mfi) : by_a
        b0z_a = has_B0 ? AMReX.array4(fields.B0z[L], mfi) : bz_a
        rx, ry, rz = AMReX.bounds(vbx)

        for inflow_pass in (false, true)
            for ax in 1:ND
                for (is_lo, face_idx, dom_edge, face_a, inner_a) in (
                        (true, 2 * ax - 1, dlo[ax], 1, 2),
                        (false, 2 * ax, dhi[ax], P, P - 1),
                    )
                    bc = bcs.faces[face_idx]
                    fkind = bc.field_kind
                    fkind === :periodic && continue
                    (fkind === :inflow) == inflow_pass || continue
                    (ax == 1 && !(dom_edge in rx)) && continue
                    (ax == 2 && !(dom_edge in ry)) && continue
                    (ax == 3 && !(dom_edge in rz)) && continue

                    ir = ax == 1 ? (dom_edge:dom_edge) : rx
                    jr = ax == 2 ? (dom_edge:dom_edge) : ry
                    kr = ax == 3 ? (dom_edge:dom_edge) : rz
                    nf = P^(ND - 1)
                    shield = bc.shield_B0 && has_B0
                    @inbounds for k in kr, j in jr, i in ir, s in 1:nf
                        sp_f = _vol_node_from_face(Val(ND), Val(ax), face_a, s, P)
                        sp_i = _vol_node_from_face(Val(ND), Val(ax), inner_a, s, P)
                        if fkind === :inflow
                            if ND >= 2
                                bx_a[i, j, k, sp_f] = bc.B_sw[1] - (shield ? b0x_a[i, j, k, sp_f] : 0.0)
                            end
                            by_a[i, j, k, sp_f] = bc.B_sw[2] - (shield ? b0y_a[i, j, k, sp_f] : 0.0)
                            bz_a[i, j, k, sp_f] = bc.B_sw[3] - (shield ? b0z_a[i, j, k, sp_f] : 0.0)
                            psi_a[i, j, k, sp_f] = 0.0
                        elseif fkind === :outflow || fkind === :reflecting
                            if ND >= 2
                                bx_a[i, j, k, sp_f] = bx_a[i, j, k, sp_i]
                            end
                            by_a[i, j, k, sp_f] = by_a[i, j, k, sp_i]
                            bz_a[i, j, k, sp_f] = bz_a[i, j, k, sp_i]
                            psi_a[i, j, k, sp_f] = psi_a[i, j, k, sp_i]
                        elseif fkind === :conducting_wall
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
    return nothing
end

"""
    apply_domain_boundaries_E!(fields, grid, bcs::DomainBoundaries, lev=0)

Enforce outer electric field boundary conditions (`:inflow` pinning to `E_sw` and
`:conducting_wall` zero tangential `E`) on AMReX `MultiFab`s.
"""
function apply_domain_boundaries_E!(
        fields::DGHybridFields{ND},
        grid::DGGrid{ND},
        bcs::DomainBoundaries,
        lev::Int = 0,
    ) where {ND}
    if grid.is_gpu
        return _gpu_apply_domain_boundaries_E!(fields, grid, bcs, lev)
    end
    L = lev + 1
    P = grid.P
    geom = AMReX.geometry(grid, lev)
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx), last(dry), last(drz))

    AMReX.each_fab(fields.Ex[L]) do mfi, vbx, ex_a
        ey_a = AMReX.array4(fields.Ey[L], mfi)
        ez_a = AMReX.array4(fields.Ez[L], mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        for ax in 1:ND
            for (face_idx, dom_edge, face_a) in (
                    (2 * ax - 1, dlo[ax], 1),
                    (2 * ax, dhi[ax], P),
                )
                bc = bcs.faces[face_idx]
                fkind = bc.field_kind
                (fkind === :inflow || fkind === :conducting_wall) || continue
                (ax == 1 && !(dom_edge in rx)) && continue
                (ax == 2 && !(dom_edge in ry)) && continue
                (ax == 3 && !(dom_edge in rz)) && continue

                ir = ax == 1 ? (dom_edge:dom_edge) : rx
                jr = ax == 2 ? (dom_edge:dom_edge) : ry
                kr = ax == 3 ? (dom_edge:dom_edge) : rz
                nf = P^(ND - 1)
                @inbounds for k in kr, j in jr, i in ir, s in 1:nf
                    sp_f = _vol_node_from_face(Val(ND), Val(ax), face_a, s, P)
                    if fkind === :inflow
                        ex_a[i, j, k, sp_f] = bc.E_sw[1]
                        ey_a[i, j, k, sp_f] = bc.E_sw[2]
                        ez_a[i, j, k, sp_f] = bc.E_sw[3]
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
    return nothing
end

@inline function _discrete_maxwellian_q1d(
        u::Float64, inv_2v2::Float64, vmin::Float64, dv::Float64, nv::Int, ξv, wv,
    )::Float64
    Pv = length(ξv)
    q = 0.0
    @inbounds for iv in 1:nv, a in 1:Pv
        v = vmin + dv * ((iv - 1) + (Float64(ξv[a]) + 1.0) * 0.5)
        d = v - u
        q += Float64(wv[a]) * exp(-(d * d) * inv_2v2)
    end
    return 0.5 * dv * q
end

"""
    apply_domain_boundaries_vlasov!(ps, geom, basis_v, grid, bcs::DomainBoundaries)

Populate physical domain boundary traces in `patch.f_bc` for `:inflow` (shifted
Maxwellian), `:reflecting` / `:conducting_wall` (specular reflection `v_n -> -v_n`),
and `:outflow` (zero-gradient extrapolation).
"""
function apply_domain_boundaries_vlasov!(
        ps::PhaseSpaceLevel{ND, FT},
        geom::AMReX.JlGeometry,
        basis_v::GLLBasis{Pv, FT},
        grid::DGGrid{ND},
        bcs::DomainBoundaries,
    ) where {ND, FT, Pv}
    if grid.is_gpu || _is_gpu_ps(ps)
        return _gpu_apply_domain_boundaries_vlasov!(ps, geom, basis_v, grid, bcs)
    end
    P = grid.P
    Nv = grid.Nv
    nf = P^(ND - 1)
    ξv = basis_v.ξ
    wv = basis_v.w
    dom = AMReX.domain(geom)
    drx, dry, drz = AMReX.bounds(dom)
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx), last(dry), last(drz))

    for patch in values(ps.patches)
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        coords = patch.block_coords
        f = patch.f

        for ax in 1:ND
            for (is_lo, face_idx, dom_edge, face_a) in (
                    (true, 2 * ax - 1, dlo[ax], 1),
                    (false, 2 * ax, dhi[ax], P),
                )
                bc = bcs.faces[face_idx]
                bc.kind === :periodic && continue
                (ax == 1 && !(dom_edge in rx)) && continue
                (ax == 2 && !(dom_edge in ry)) && continue
                (ax == 3 && !(dom_edge in rz)) && continue

                buf = patch.f_bc[face_idx]
                if bc.kind === :inflow
                    inv_2v2 = 1.0 / (2.0 * bc.vth_sw^2)
                    qx = _discrete_maxwellian_q1d(bc.u_sw[1], inv_2v2, grid.vmin[1], grid.dv[1], Nv[1], ξv, wv)
                    qy = _discrete_maxwellian_q1d(bc.u_sw[2], inv_2v2, grid.vmin[2], grid.dv[2], Nv[2], ξv, wv)
                    qz = _discrete_maxwellian_q1d(bc.u_sw[3], inv_2v2, grid.vmin[3], grid.dv[3], Nv[3], ξv, wv)
                    norm_c = bc.n_sw / max(1.0e-30, qx * qy * qz)
                    ir = ax == 1 ? (dom_edge:dom_edge) : rx
                    jr = ax == 2 ? (dom_edge:dom_edge) : ry
                    kr = ax == 3 ? (dom_edge:dom_edge) : rz
                    @inbounds for k in kr, j in jr, i in ir
                        fc = ax == 1 ? _face_cell_index_x(j, k, ry, rz) :
                            ax == 2 ? _face_cell_index_y(i, k, rx, rz) :
                            _face_cell_index_z(i, j, rx, ry)
                        for ivz in 1:Nv[3], ivy in 1:Nv[2], ivx in 1:Nv[1]
                            iv = _v_linear(ivx, ivy, ivz, Nv)
                            for s in 1:nf, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (Float64(ξv[β]) + 1.0) * 0.5)
                                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (Float64(ξv[γ]) + 1.0) * 0.5)
                                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (Float64(ξv[δ]) + 1.0) * 0.5)
                                d2 = (vx - bc.u_sw[1])^2 + (vy - bc.u_sw[2])^2 + (vz - bc.u_sw[3])^2
                                buf[β, γ, δ, s, fc, iv] = FT(norm_c * exp(-d2 * inv_2v2))
                            end
                        end
                    end
                elseif bc.kind === :reflecting || bc.kind === :conducting_wall
                    # Specular reflection v_ax -> -v_ax (assuming symmetric v_bounds along ax)
                    @inbounds for b in patch.boundary_blocks[face_idx]
                        ci, cj, ck = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
                        (ax == 1 && ci != dom_edge) && continue
                        (ax == 2 && cj != dom_edge) && continue
                        (ax == 3 && ck != dom_edge) && continue
                        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
                        fc = ax == 1 ? _face_cell_index_x(cj, ck, ry, rz) :
                            ax == 2 ? _face_cell_index_y(ci, ck, rx, rz) :
                            _face_cell_index_z(ci, cj, rx, ry)
                        # Mirror velocity block index along normal axis ax
                        m_ivx = ax == 1 ? (Nv[1] + 1 - ivx) : ivx
                        m_ivy = ax == 2 ? (Nv[2] + 1 - ivy) : ivy
                        m_ivz = ax == 3 ? (Nv[3] + 1 - ivz) : ivz
                        m_iv = _v_linear(m_ivx, m_ivy, m_ivz, Nv)
                        for s in 1:nf
                            sp = _vol_node_from_face(Val(ND), Val(ax), face_a, s, P)
                            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                                mβ = ax == 1 ? (Pv + 1 - β) : β
                                mγ = ax == 2 ? (Pv + 1 - γ) : γ
                                mδ = ax == 3 ? (Pv + 1 - δ) : δ
                                buf[mβ, mγ, mδ, s, fc, m_iv] = f[β, γ, δ, sp, b]
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end
