#!/usr/bin/env bash
# On the rented machine, after setup_vm.sh: download the PSAI source videos (17 GB) and Qwen3-0.6B, encode the
# training videos (1 s keyframes + change maps, about 46 GB) and check them. Resumable: just run it again.
#   bash tools/cloud/prepare_data.sh
# Optional: export HF_TOKEN=... first (a read-only token is enough; it makes downloads faster).
set -euo pipefail
cd "$(dirname "$0")/../.."
. .venv/bin/activate
mkdir -p results

free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 70 ]; then
  echo "only ${free_gb} GB free here; need about 70 GB (17 GB source videos + 46 GB encoded + weights)"; exit 1
fi
W=${WORKERS:-$(nproc)}

echo "== 1/4 PSAI source videos (3,167 files, 16.9 GB)"
for pass in 1 2 3; do  # later passes fetch only what an earlier one missed
  python -I tools/psai_download.py videos --workers 16 2>&1 | tee -a results/vm_download_log.txt
  have=$(ls downloads/psai/videos/*.mp4 2>/dev/null | wc -l)
  [ "$have" -ge 3167 ] && break
done

echo "== 2/4 Qwen3-0.6B weights"
python -I tools/cloud/get_qwen.py

echo "== 3/4 encode with $W workers, 1 thread each"
python -I tools/psai_build.py encode --workers "$W" --threads 1 2>&1 | tee -a results/vm_encode_log.txt

echo "== 4/4 verify"
python -I tools/cloud/verify_encoded.py 2>&1 | tee results/vm_verify.txt
echo "done. The source videos (downloads/psai/videos, 17 GB) are no longer needed for training."
