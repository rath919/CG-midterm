#!/usr/bin/env bash
# Minimal T4-safe run for Synthetic4Relight / hotdog.
# Usage:
#   conda activate geosplatting
#   cd GeoSplatting
#   bash ../run_hotdog.sh           # stage 1 only
#   bash ../run_hotdog.sh full      # three stages + relight
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/GeoSplatting"
BATCH="${BATCH_SIZE:-2}"
MODE="${1:-stage1}"

need() {
  local p="$1"
  if [[ ! -e "$p" ]]; then
    echo "ERROR: missing $p"
    echo "See 复现指南.md section 5 for dataset layout."
    exit 1
  fi
}

need data/Synthetic4Relight/hotdog/transforms_train.json
need data/Synthetic4Relight/hotdog/train
need data/Synthetic4Relight/envmap3.exr
need data/Synthetic4Relight/envmap6.exr
need data/Synthetic4Relight/envmap12.exr

echo "==> mode=${MODE} batch_size=${BATCH}"
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"

run_stage1() {
  python tests/model/test_geosplat.py s4r-hotdog --trainer.batch-size "${BATCH}" --no-auto-breakpoint
}

run_full() {
  # PrettyShader hardcodes data/tensoir/city.hdr. Do not symlink a .exr to .hdr:
  # OpenCV 4.11 then hits a disabled OpenEXR codec. Write a real Radiance HDR.
  mkdir -p data/tensoir
  python - <<'PY'
from pathlib import Path
import numpy as np, cv2, pyexr
src = Path("data/Synthetic4Relight/envmap6.exr")
dst = Path("data/tensoir/city.hdr")
if dst.is_symlink() or (dst.exists() and dst.stat().st_size < 1000):
    dst.unlink()
if not dst.exists():
    with pyexr.open(str(src)) as f:
        img = f.get()[..., :3].astype(np.float32)
    assert cv2.imwrite(str(dst), img[..., ::-1]), "failed to write city.hdr"
out = cv2.imread(str(dst), cv2.IMREAD_UNCHANGED)
assert out is not None and out.dtype == np.float32, out
print("city.hdr ok", out.shape)
PY
  python tests/model/test_geosplat.py s4r-hotdog --trainer.batch-size "${BATCH}" --no-auto-breakpoint
  python tests/model/test_geosplat.py export \
    --load outputs/geosplat/s4r_hotdog/task.py \
    --output exports/s4r_hotdog.pkl
  python tests/model/test_geosplat_mc.py s4r-hotdog --trainer.batch-size "${BATCH}" --no-auto-breakpoint
  python tests/model/test_geosplat_mc.py export \
    --load outputs/geosplat_mc/s4r_hotdog/task.py \
    --output exports/s4r_hotdog.mc.pkl
  python tests/model/test_geosplat_defer.py s4r-hotdog \
    --trainer.batch-size "${BATCH}" --trainer.no-hold-after-train --no-auto-breakpoint
  python tests/model/test_geosplat_defer.py reliteval \
    --load outputs/geosplat_defer/s4r_hotdog/task.py \
    --skip-nvs --render-rlit --render-albedo --no-auto-breakpoint
}

case "${MODE}" in
  stage1) run_stage1 ;;
  full) run_full ;;
  *) echo "usage: bash run_hotdog.sh [stage1|full]"; exit 1 ;;
esac
