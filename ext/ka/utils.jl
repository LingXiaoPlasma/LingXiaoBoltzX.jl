struct _MFKernelDesc{DArr <: AbstractVector}
    entries::DArr
    mnz::Int
    n_fabs::Int
end
Adapt.@adapt_structure _MFKernelDesc

# Weak-key cache of (BatchedMFDescriptor, _MFKernelDesc) (entries live on device
# on GPU builds). Keys are AMReX MultiFab / iMultiFab handles so steady-state
# stepping performs zero descriptor allocations and zero host-to-device uploads.
const _MF_DESC_CACHE = WeakKeyDict{Any, Any}()

function _get_desc(mf::Union{AMReX.JlMultiFabAllocated, AMReX.JliMultiFabAllocated})
    cached = get(_MF_DESC_CACHE, mf, nothing)
    cached !== nothing && return cached::Tuple{Any, _MFKernelDesc}
    desc = AMReX.batched_mf_descriptor(mf)
    kdesc = _MFKernelDesc(desc.entries, Int(desc.max_valid_dims[3]), desc.n_fabs)
    val = (desc, kdesc)
    _MF_DESC_CACHE[mf] = val
    return val
end

@inline _mf_desc(mf) = _get_desc(mf)[2]
@inline function _mf_max_fab_dims(mf)
    desc = _get_desc(mf)[1]
    m = desc.max_valid_dims
    return (Int(m[1]), Int(m[2]), Int(m[3]))
end

# Weak-key cache mapping AMReX MultiFab / iMultiFab handles -> Dict{Int, ViewType}
# of `gid => OffsetDeviceArray4` (on GPU) or `Array4View` (on CPU) so per-patch
# GPU kernels avoid recreating MFIter handles during steady-state stepping.
const _MF_PATCH_VIEWS_CACHE = WeakKeyDict{Any, Any}()

@inline _device_arr4(mf::AMReX.JlMultiFabAllocated, mfi) = AMReX.device_array4(mf, mfi)
@inline _device_arr4(imf::AMReX.JliMultiFabAllocated, mfi) = AMReX.device_iarray4(imf, mfi)

function _build_patch_view_dict(mf::Union{AMReX.JlMultiFabAllocated, AMReX.JliMultiFabAllocated})
    use_dev = AMReX.is_device_accessible(mf)
    pairs = Pair{Int, Any}[]
    AMReX.each_fab(mf) do mfi, _, cpu_arr
        gid = Int(AMReX.index(mfi))
        v = use_dev ? _device_arr4(mf, mfi) : cpu_arr
        push!(pairs, gid => v)
    end
    isempty(pairs) && return Dict{Int, Any}()
    V = typeof(pairs[1].second)
    d = Dict{Int, V}()
    sizehint!(d, length(pairs))
    for (gid, v) in pairs
        d[gid] = v::V
    end
    return d
end

@inline function _mf_patch_views(mf::Union{AMReX.JlMultiFabAllocated, AMReX.JliMultiFabAllocated})
    cached = get(_MF_PATCH_VIEWS_CACHE, mf, nothing)
    cached !== nothing && return cached
    d = _build_patch_view_dict(mf)
    _MF_PATCH_VIEWS_CACHE[mf] = d
    return d
end

@inline _get_patch_view(mf::Union{AMReX.JlMultiFabAllocated, AMReX.JliMultiFabAllocated}, gid::Int) =
    _mf_patch_views(mf)[gid]



"""
    _device_sync_if_needed(backend, grid::DGGrid)

Synchronize `backend` only when not running asynchronously inside an active AMReX
CUDA build (e.g. `JLArrays` or CPU backends), or call `KernelAbstractions.synchronize`.
"""
@inline function _sync_backend(backend)
    KernelAbstractions.synchronize(backend)
    return nothing
end

# ------------------------------------------------------------------------------
# CPU-MultiFab / GPU-PhasePatch staging helpers (Stage 3a fallback when
# `!grid.is_gpu && _is_gpu_patch(patch)`, e.g. GPU emulation or mixed mode).
# ------------------------------------------------------------------------------

function _stage_mf_to_backend(mf::AMReX.JlMultiFabAllocated, backend, ::Type{FT}) where {FT}
    d = Dict{Int, Any}()
    AMReX.each_fab(mf) do mfi, _, arr_cpu
        gid = Int(AMReX.index(mfi))
        lo = first.(axes(arr_cpu))
        host = FT.(Array(arr_cpu))
        dev = KernelAbstractions.allocate(backend, FT, size(host))
        copyto!(dev, host)
        d[gid] = AMReX.OffsetDeviceArray4{FT, typeof(dev)}(dev, (Int32(lo[1]), Int32(lo[2]), Int32(lo[3])))
    end
    return d
end

function _stage_imf_to_backend(imf::AMReX.JliMultiFabAllocated, backend)
    d = Dict{Int, Any}()
    AMReX.each_fab(imf) do mfi, _, arr_cpu
        gid = Int(AMReX.index(mfi))
        lo = first.(axes(arr_cpu))
        host = Int32.(Array(arr_cpu))
        dev = KernelAbstractions.allocate(backend, Int32, size(host))
        copyto!(dev, host)
        d[gid] = AMReX.OffsetDeviceArray4{Int32, typeof(dev)}(dev, (Int32(lo[1]), Int32(lo[2]), Int32(lo[3])))
    end
    return d
end

function _copy_dev_mf_views_back!(mf::AMReX.JlMultiFabAllocated, dev_dict::Dict{Int, Any})
    AMReX.each_fab(mf) do mfi, vbx, arr_cpu
        gid = Int(AMReX.index(mfi))
        v = dev_dict[gid]
        host = Array(v.data)
        rx, ry, rz = AMReX.bounds(vbx)
        ilo, jlo, klo = Int(v.lo[1]), Int(v.lo[2]), Int(v.lo[3])
        ncomp = size(host, 4)
        @inbounds for c in 1:ncomp, k in rz, j in ry, i in rx
            arr_cpu[i, j, k, c] = host[i - ilo + 1, j - jlo + 1, k - klo + 1, c]
        end
    end
    return nothing
end
