# source env_rocm.sh : ROCm paths of the pip SDK (rocm[libraries,devel,device-gfx...]) for building and running
[ -n "${GPU_ARCH:-}" ] || GPU_ARCH=$(cat "${VIRTUAL_ENV:-.venv}/gpu_arch" 2>/dev/null || echo gfx1201)   # written by install_rocm.sh
export GPU_ARCH
# Use the graphics card, not the small GPU inside the processor, when the system has both
if [ -z "${ROCR_VISIBLE_DEVICES:-}${HIP_VISIBLE_DEVICES:-}${CUDA_VISIBLE_DEVICES:-}" ]; then
  _gpu=$("$(dirname "${BASH_SOURCE[0]:-$0}")/scripts/pick_gpu.sh" 2>/dev/null) && export ROCR_VISIBLE_DEVICES=${_gpu%% *}; unset _gpu
fi
export ROCM_HOME="$(rocm-sdk path --root)"; export ROCM_PATH=$ROCM_HOME HIP_PATH=$ROCM_HOME HIP_HOME=$ROCM_HOME CUDA_HOME=$ROCM_HOME
export PATH="$(rocm-sdk path --bin):$PATH" PYTORCH_ROCM_ARCH="$GPU_ARCH" HCC_AMDGPU_TARGET="$GPU_ARCH" AMDGPU_TARGETS="$GPU_ARCH"
export TORCH_BLAS_PREFER_HIPBLASLT=0 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
# Copy through ROCm's own buffer instead of mapping program memory into the card. Without this, results can
# silently contain old data when the system swaps. See "Lost pages" in README_ROCM.md.
export GPU_PINNED_MIN_XFER_SIZE="${GPU_PINNED_MIN_XFER_SIZE:-1048576}"
