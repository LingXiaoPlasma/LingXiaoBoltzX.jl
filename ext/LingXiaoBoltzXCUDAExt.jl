module LingXiaoBoltzXCUDAExt

using CUDA
using KernelAbstractions
using LingXiaoBoltzX

"""
    LingXiaoBoltzX.cuda_backend() -> CUDABackend

Return the `CUDA.CUDABackend()` when `CUDA.jl` is loaded.
"""
LingXiaoBoltzX.cuda_backend() = CUDA.CUDABackend()

end # module LingXiaoBoltzXCUDAExt
