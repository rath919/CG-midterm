#!/usr/bin/env bash
# GeoSplatting environment setup for a Linux NVIDIA GPU machine (T4 / V100 / A10).
# Default mirrors are Huawei Cloud / Tsinghua / Aliyun (for CN VMs).
# Usage:
#   bash setup_env.sh
# Optional:
#   TORCH_CUDA=cu118 bash setup_env.sh
#   TORCH_CUDA=cu121 bash setup_env.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/GeoSplatting" && pwd)"
ENV_NAME="${ENV_NAME:-geosplatting}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
TORCH_CUDA="${TORCH_CUDA:-cu118}"

# Huawei Cloud VM: Huawei PyPI is typically the fastest.
PIP_INDEX="${PIP_INDEX:-https://mirrors.huaweicloud.com/repository/pypi/simple}"
PIP_HOST="${PIP_HOST:-mirrors.huaweicloud.com}"
PIP_EXTRA_INDEX="${PIP_EXTRA_INDEX:-https://mirrors.aliyun.com/pypi/simple}"
TORCH_WHEEL_MIRRORS=(
  "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/${TORCH_CUDA}"
  "https://mirrors.aliyun.com/pytorch-wheels/${TORCH_CUDA}"
  "https://download.pytorch.org/whl/${TORCH_CUDA}"
)
GIT_GITHUB_MIRRORS=(
  "https://gitclone.com/github.com"
  "https://ghfast.top/https://github.com"
  "https://github.com"
)

echo "==> GeoSplatting setup"
echo "    repo: ${ROOT}"
echo "    conda env: ${ENV_NAME}"
echo "    torch wheel: ${TORCH_CUDA}"
echo "    pip index: ${PIP_INDEX}"

if [[ ! -d "${ROOT}" ]]; then
  echo "ERROR: ${ROOT} not found. Put GeoSplatting next to this script."
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. Install Miniconda first (see 复现指南.md)."
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Pick a GPU image / NVIDIA driver on the cloud VM."
  exit 1
fi

echo "==> GPU"
nvidia-smi -L || true
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda tos --help >/dev/null 2>&1; then
  echo "==> accepting Anaconda Terms of Service"
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true
fi

# Conda packages from Tsinghua if still hitting repo.anaconda.com slowly.
conda config --set show_channel_urls yes
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main || true
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r || true
# tuna anaconda/cloud/nvidia is 404 and makes every later conda install abort.
conda config --remove channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/nvidia || true

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "==> conda env ${ENV_NAME} already exists"
else
  echo "==> creating conda env ${ENV_NAME} (python=${PYTHON_VERSION})"
  conda create --name "${ENV_NAME}" -y "python=${PYTHON_VERSION}"
fi

conda activate "${ENV_NAME}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "==> nvcc missing; installing CUDA 11.8 toolkit into the conda env"
  conda install -y --override-channels \
    -c "nvidia/label/cuda-11.8.0" \
    -c "https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main" \
    cuda-nvcc cuda-cudart-dev cuda-nvrtc-dev
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: still no nvcc. Install CUDA Toolkit 11.8 system-wide, then re-run."
  exit 1
fi
echo "==> nvcc"
nvcc --version | tail -n 1

if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)"
  case "${GPU_NAME}" in
    *T4*) export TORCH_CUDA_ARCH_LIST="7.5" ;;
    *V100*) export TORCH_CUDA_ARCH_LIST="7.0" ;;
    *P4*) export TORCH_CUDA_ARCH_LIST="6.1" ;;
    *) export TORCH_CUDA_ARCH_LIST="7.5" ;;
  esac
fi
echo "==> TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"

python -m pip config unset global.extra-index-url >/dev/null 2>&1 || true
python -m pip config set global.index-url "${PIP_INDEX}"
python -m pip config set global.trusted-host "${PIP_HOST} mirrors.aliyun.com mirrors.tuna.tsinghua.edu.cn"
python -m pip config set global.timeout 120
python -m pip config set global.retries 10

pip_cn() {
  python -m pip install --default-timeout=120 --retries 10 "$@"
}

echo "==> pip / numpy from ${PIP_INDEX}"
# torch 2.1.2 cpp_extension breaks on setuptools>=81 (pkg_resources removed).
pip_cn --upgrade pip wheel ninja "setuptools>=69,<81"
pip_cn "numpy==1.26.4"

install_torch() {
  python - <<'PY' && return 0
import importlib.util, sys
spec = importlib.util.find_spec("torch")
if spec is None:
    sys.exit(1)
import torch
ok = torch.cuda.is_available() and "cu" in (torch.version.cuda or "")
print("existing torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda)
sys.exit(0 if ok else 1)
PY
  local url
  # CN PyPI has CPU torch==2.1.2 (no +cu118). CUDA wheels live on pytorch-wheels/cu118
  # and are listed as torch==2.1.2 there. Use --index-url exclusively.
  for url in "${TORCH_WHEEL_MIRRORS[@]}"; do
    echo "==> trying torch==2.1.2 from ${url} (CUDA index only)"
    if pip_cn "torch==2.1.2" "torchvision==0.16.2" --index-url "${url}"; then
      python - <<'PY' && return 0
import torch, sys
print("installed", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda)
sys.exit(0 if torch.cuda.is_available() else 1)
PY
      echo "==> that index served a CPU wheel; trying next"
    fi
  done
  echo "ERROR: failed to install CUDA torch==2.1.2"
  return 1
}
install_torch

echo "==> NVIDIA CUDA 11 pip runtime libs (needed when torch came from a wheels-only index)"
# Loosely pinned: Aliyun/Huawei often have 2.18.3 not 2.18.1 for nccl.
# nvidia-cuda-cupti-cu11 provides libcpti.so (torch 2.1 preload).
pip_cn \
  "nvidia-cublas-cu11==11.11.3.6" \
  "nvidia-cuda-nvrtc-cu11==11.8.89" \
  "nvidia-cuda-runtime-cu11==11.8.89" \
  "nvidia-cuda-cupti-cu11==11.8.87" \
  "nvidia-cudnn-cu11==8.7.0.84" \
  "nvidia-cufft-cu11==10.9.0.58" \
  "nvidia-curand-cu11==10.3.0.86" \
  "nvidia-cusolver-cu11==11.4.1.48" \
  "nvidia-cusparse-cu11==11.7.5.86" \
  "nvidia-nccl-cu11==2.18.3" \
  "nvidia-nvtx-cu11==11.8.86" || \
pip_cn nvidia-cublas-cu11 nvidia-cuda-nvrtc-cu11 nvidia-cuda-runtime-cu11 \
  nvidia-cuda-cupti-cu11 nvidia-cudnn-cu11 nvidia-cufft-cu11 nvidia-curand-cu11 \
  nvidia-cusolver-cu11 nvidia-cusparse-cu11 nvidia-nccl-cu11 nvidia-nvtx-cu11 || true

# torch 2.1 only searches site-packages/ and lib-dynload/; nvidia-* wheels put
# .so files under nvidia/*/lib/. Export LD_LIBRARY_PATH and persist it in conda.
SP="$(python -c 'import site; print(site.getsitepackages()[0])')"
NVIDIA_LIB_PATH="$(find "${SP}/nvidia" -type d -name lib 2>/dev/null | paste -sd: - || true)"
if [[ -n "${NVIDIA_LIB_PATH}" ]]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIB_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d"
  cat > "${CONDA_PREFIX}/etc/conda/activate.d/cuda_libs.sh" <<EOF
export LD_LIBRARY_PATH="${NVIDIA_LIB_PATH}\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
EOF
  echo "==> LD_LIBRARY_PATH nvidia libs: ${NVIDIA_LIB_PATH}"
fi

echo "==> checking CUDA tensor"
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda runtime:", torch.version.cuda)
if not torch.cuda.is_available() or "+cu" not in torch.__version__:
    raise SystemExit(f"Need CUDA torch, got {torch.__version__}")
x = torch.zeros(1, device="cuda")
print("cuda tensor ok:", x.device)
print("gpu:", torch.cuda.get_device_name(0))
PY

install_git_pkg() {
  local repo_path="$1"
  shift
  local mirror url
  for mirror in "${GIT_GITHUB_MIRRORS[@]}"; do
    url="git+${mirror}/${repo_path}"
    echo "==> pip install $* ${url}"
    # Flags must come before the URL. pip 25+ ignores --no-build-isolation after it,
    # then the isolated build cannot see torch and nvdiffrast prints a generic error.
    if pip_cn "$@" "${url}"; then
      return 0
    fi
  done
  echo "ERROR: failed to install git+github.com/${repo_path} from all mirrors"
  return 1
}

# torch's ATen/cuda/CUDAContext.h includes <cusparse.h>. conda nvcc/cudart-dev
# do not ship it; PyTorch only adds -I$CUDA_HOME/include, while the nvidia
# conda packages install headers under targets/x86_64-linux/include.
echo "==> CUDA 11.8 dev headers (cusparse.h, cublas_v2.h, ...)"
# --override-channels: ignore a broken mirror left in ~/.condarc (tuna cloud/nvidia 404).
conda install -y --override-channels --freeze-installed \
  -c "nvidia/label/cuda-11.8.0" \
  -c "https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main" \
  cuda-libraries-dev \
  || conda install -y --override-channels \
       -c "nvidia/label/cuda-11.8.0" \
       -c "https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main" \
       cuda-libraries-dev \
  || conda install -y --override-channels \
       -c "nvidia/label/cuda-11.8.0" \
       -c "https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main" \
       libcusparse-dev libcublas-dev libcufft-dev libcurand-dev libcusolver-dev

mkdir -p "${CONDA_PREFIX}/include" "${CONDA_PREFIX}/lib64"
if [[ -d "${CONDA_PREFIX}/targets/x86_64-linux/include" ]]; then
  cp -a "${CONDA_PREFIX}/targets/x86_64-linux/include/." "${CONDA_PREFIX}/include/"
fi
if [[ -d "${CONDA_PREFIX}/targets/x86_64-linux/lib" ]]; then
  shopt -s nullglob
  for f in "${CONDA_PREFIX}/targets/x86_64-linux/lib/"*.so*; do
    ln -sfn "${f}" "${CONDA_PREFIX}/lib64/$(basename "${f}")"
  done
  shopt -u nullglob
fi

export CUDA_HOME="${CONDA_PREFIX}"
export CPATH="${CONDA_PREFIX}/include${CPATH:+:${CPATH}}"
export CPLUS_INCLUDE_PATH="${CONDA_PREFIX}/include${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}"
export LIBRARY_PATH="${CONDA_PREFIX}/lib64:${CONDA_PREFIX}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"

if [[ ! -f "${CONDA_PREFIX}/include/cusparse.h" ]]; then
  echo "ERROR: ${CONDA_PREFIX}/include/cusparse.h still missing. Refusing to compile nvdiffrast."
  find "${CONDA_PREFIX}" -name 'cusparse.h' 2>/dev/null || true
  exit 1
fi
echo "==> cusparse.h ok"

if ! command -v g++ >/dev/null 2>&1; then
  apt-get update && apt-get install -y build-essential python3-dev
fi
GCC_MAJOR="$(g++ -dumpversion 2>/dev/null | cut -d. -f1 || true)"
GCC_MAJOR="${GCC_MAJOR:-0}"
if [[ "${GCC_MAJOR}" -ge 11 ]] && ! command -v g++-10 >/dev/null 2>&1; then
  apt-get update && apt-get install -y gcc-10 g++-10 || true
fi
if command -v g++-10 >/dev/null 2>&1; then
  export CC=/usr/bin/gcc-10
  export CXX=/usr/bin/g++-10
  export CUDAHOSTCXX=/usr/bin/g++-10
  echo "==> host compiler gcc-10"
fi

mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d"
cat > "${CONDA_PREFIX}/etc/conda/activate.d/cuda_dev.sh" <<EOF
export CUDA_HOME="${CONDA_PREFIX}"
export CPATH="${CONDA_PREFIX}/include\${CPATH:+:\${CPATH}}"
export CPLUS_INCLUDE_PATH="${CONDA_PREFIX}/include\${CPLUS_INCLUDE_PATH:+:\${CPLUS_INCLUDE_PATH}}"
export LIBRARY_PATH="${CONDA_PREFIX}/lib64:${CONDA_PREFIX}/lib\${LIBRARY_PATH:+:\${LIBRARY_PATH}}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"
EOF
if [[ -n "${CUDAHOSTCXX:-}" ]]; then
  cat >> "${CONDA_PREFIX}/etc/conda/activate.d/cuda_dev.sh" <<EOF
export CC="${CC}"
export CXX="${CXX}"
export CUDAHOSTCXX="${CUDAHOSTCXX}"
EOF
fi

# git+https installs build in an isolated env and cannot see this env's torch.
# Clone first, then pip install the directory with --no-build-isolation.
clone_github() {
  local repo="$1"
  local dest="$2"
  local mirror
  rm -rf "${dest}"
  for mirror in "${GIT_GITHUB_MIRRORS[@]}"; do
    echo "==> git clone --recursive ${mirror}/${repo}"
    if git clone --depth 1 --recursive "${mirror}/${repo}" "${dest}"; then
      return 0
    fi
  done
  echo "ERROR: failed to clone ${repo}"
  return 1
}

echo "==> installing nvdiffrast (local clone, no build isolation)"
clone_github "NVlabs/nvdiffrast.git" /tmp/nvdiffrast
pip_cn --no-build-isolation --no-cache-dir /tmp/nvdiffrast

echo "==> installing tiny-cuda-nn (compiles CUDA, several minutes)"
clone_github "NVlabs/tiny-cuda-nn.git" /tmp/tiny-cuda-nn
# --inplace copy needs this directory; --depth 1 clone needs submodules (fmt).
mkdir -p /tmp/tiny-cuda-nn/bindings/torch/tinycudann_bindings
pip_cn --no-build-isolation --no-cache-dir \
  --config-settings="--build-option=--no-networks" \
  /tmp/tiny-cuda-nn/bindings/torch \
  || pip_cn --no-build-isolation --no-cache-dir \
       --global-option="--no-networks" \
       /tmp/tiny-cuda-nn/bindings/torch

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "==> installing ffmpeg (ffmpegcv imports it at load time)"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update && apt-get install -y -o Dpkg::Options::="--force-confdef" -o Dpkg::Options::="--force-confold" ffmpeg \
    || conda install -y -c conda-forge ffmpeg
fi

echo "==> installing rfstudio (no-deps so it cannot replace CUDA torch)"
cd "${ROOT}"
pip_cn -e . --no-deps
pip_cn \
  "appdirs>=1.4.4" \
  "gsplat~=1.4.0" \
  "jaxtyping>=0.2.25" \
  "open3d~=0.18.0" \
  "Pillow>=10.2.0" \
  "plotext~=5.2.8" \
  "rich>=13.7.1" \
  "ffmpegcv~=0.3.16" \
  "torchmetrics~=1.3.1" \
  "trimesh>=4.1.7" \
  "tyro==0.7.3" \
  "kornia>=0.8.0" \
  "nerfacc>=0.5.3" \
  "rfviser>=0.2.23" \
  "pyexr>=0.5.0" \
  "opencv-python>=4.9,<5" \
  "huggingface-hub>=0.26.2"

# opencv / gsplat may pull numpy 2.x; torch 2.1.2 was built against 1.x.
pip_cn "numpy==1.26.4"

echo "==> pytorch3d (imported by geosplat_prior even for stage 1)"
# Official wheels: py3.10, torch 2.1.0, cu118. Use -f, not --index-url.
pip_cn --no-deps "pytorch3d" \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt210/download.html \
  || pip_cn --no-build-isolation "git+https://ghfast.top/https://github.com/facebookresearch/pytorch3d.git@v0.7.8" \
  || pip_cn --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.8"

# Later pip installs may bump setuptools / plotext / numpy. Pin again.
pip_cn "setuptools>=69,<81" "plotext~=5.2.8" "numpy==1.26.4"

# gsplat / nerfacc may pull a CPU torch; pin CUDA wheels again.
python - <<'PY' || install_torch
import torch, sys
print("torch after deps:", torch.__version__, "cuda", torch.cuda.is_available())
sys.exit(0 if torch.cuda.is_available() and "+cu" in torch.__version__ else 1)
PY

echo "==> verifying key imports"
python - <<'PY'
import torch, numpy, plotext as plt
assert torch.cuda.is_available() and "+cu" in torch.__version__, torch.__version__
assert numpy.__version__.startswith("1.26"), numpy.__version__
plt.clf()
import nvdiffrast.torch as dr  # noqa: F401
import tinycudann as tcnn  # noqa: F401
import gsplat  # noqa: F401
import pytorch3d  # noqa: F401
import rfstudio  # noqa: F401
print("nvdiffrast ok")
print("tinycudann ok")
print("pytorch3d ok")
print("plotext", plt.__version__, "clf ok")
print("gsplat", getattr(gsplat, "__version__", "unknown"))
print("rfstudio imported")
print("torch", torch.__version__, "cuda", torch.version.cuda, "numpy", numpy.__version__)
print("setup complete")
PY

echo
echo "Done. Next:"
echo "  conda activate ${ENV_NAME}"
echo "  cd ${ROOT}"
echo "  python tests/model/test_geosplat.py s4r-hotdog --trainer.batch-size 2"
