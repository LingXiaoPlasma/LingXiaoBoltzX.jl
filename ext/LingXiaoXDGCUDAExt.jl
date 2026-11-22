module LingXiaoXDGCUDAExt

using CUDA
using KernelAbstractions
using LingXiaoXDG

"""
    LingXiaoXDG.cuda_backend() -> CUDABackend

Return the `CUDA.CUDABackend()` when `CUDA.jl` is loaded.
"""
LingXiaoXDG.cuda_backend() = CUDA.CUDABackend()

end # module LingXiaoXDGCUDAExt
