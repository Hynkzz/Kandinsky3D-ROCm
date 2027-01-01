# source env_rocm.sh : ROCm paths of the pip SDK (rocm[libraries,devel,device-gfx...]) for building and running
export GPU_ARCH="${GPU_ARCH:-gfx1201}"
export ROCM_HOME="$(rocm-sdk path --root)"; export ROCM_PATH=$ROCM_HOME HIP_PATH=$ROCM_HOME HIP_HOME=$ROCM_HOME CUDA_HOME=$ROCM_HOME
export PATH="$(rocm-sdk path --bin):$PATH" PYTORCH_ROCM_ARCH="$GPU_ARCH" HCC_AMDGPU_TARGET="$GPU_ARCH" AMDGPU_TARGETS="$GPU_ARCH"
export TORCH_BLAS_PREFER_HIPBLASLT=0 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
