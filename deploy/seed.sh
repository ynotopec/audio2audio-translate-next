#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
k=(kubectl -n "${NAMESPACE:?}")
pod=audio2audio-translate-next-gpu-seed
v=${VENV:-$HOME/venv/audio2audio-translate-next-py312}
base=$(dirname "$(dirname "$(realpath "$v/bin/python")")")
hub=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
run() { "${k[@]}" exec -i "$pod" -- "$@"; }
"${k[@]}" apply -f deploy/seed.yaml
"${k[@]}" wait --for=condition=Ready pod/$pod --timeout=120s
run nvidia-smi -L
run mkdir -p /bundle/{python,hub,lib}
copy_runtime() {
  tar -C "$base" --exclude=__pycache__ -cf - bin lib | run tar -C /bundle/python -xf -
  tar -C /usr/lib/aarch64-linux-gnu -chf - libgomp.so.1 libatomic.so.1 libstdc++.so.6 | run tar -C /bundle/lib -xf -
  tar -C "$v" --exclude=__pycache__ -cf - lib/python3.12/site-packages | run tar -C /bundle/python -xf -
}
copy_models() {
  cd "$hub"
  tar -chf - --exclude='models--nvidia--*/snapshots/*/model.safetensors' models--{nvidia--nemotron-3.5-asr-streaming-0.6b,k2-fsa--OmniVoice,Helsinki-NLP--opus-mt-{en-fr,fr-en,en-de,de-en,en-es,es-en}}/{refs,snapshots} | run tar -C /bundle/hub -xf -
}
copy_runtime & runtime=$!
copy_models & models=$!
wait "$runtime"
wait "$models"
run /bundle/python/bin/python3.12 -c '
import os, pathlib
for f in pathlib.Path("/bundle").rglob("*"):
    if f.is_file() and f.stat().st_size > 1048576:
        with f.open("rb") as h:
            os.fsync(h.fileno())
            os.posix_fadvise(h.fileno(),0,0,os.POSIX_FADV_DONTNEED)'
run env LD_LIBRARY_PATH=/bundle/lib /bundle/python/bin/python3.12 -c 'import torch; print(torch.cuda.get_device_name(),torch.cuda.mem_get_info())'
"${k[@]}" delete pod "$pod" --grace-period=2
