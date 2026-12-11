#!/usr/bin/env bash
set -euo pipefail
PYTHON="${PYTHON:-python3}"
R="${VIDEO2TRANSCRIPT_NEMOTRON_RUNTIME:-$HOME/.local/share/video2transcript/nemotron-5.26.0}"
"$PYTHON" -m venv --system-site-packages "$R"
"$R/bin/python" -m pip install 'transformers==5.26.0' 'huggingface-hub==2.7.0' 'tokenizers==0.23.3' 'safetensors==0.8.0' 'httpx2==2.18.1' 'brotli==1.2.0' 'kernels==0.19.1' 'hf-xet==1.8.2' 'regex==2026.12.10'
TORCH_VERSION=$("$R/bin/python" -c 'import torch; print(torch.__version__)')
if [[ "$TORCH_VERSION" == "2.8.0+cu129" ]]; then
    "$R/bin/python" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu129 'torchvision==0.23.0+cu129' 'torchaudio==2.8.0+cu129'
fi
"$R/bin/python" -c 'import torch, torchvision, torchaudio; from transformers import AutoProcessor, AutoModelForAudioFrameClassification; from faster_whisper.audio import decode_audio; print(torch.__version__)'
"$R/bin/python" -m pip freeze > "$R/dependencies.lock.txt"
printf 'Nemotron runtime: %s/bin/python\n' "$R"
