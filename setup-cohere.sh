#!/usr/bin/env bash
set -euo pipefail
PYTHON="${PYTHON:-python3}"
R="${VIDEO2TRANSCRIPT_COHERE_RUNTIME:-$HOME/.local/share/video2transcript/cohere-581cb557}"
"$PYTHON" -m venv --system-site-packages "$R"
"$R/bin/python" -m pip install 'huggingface_hub==2.6.0' 'tokenizers==0.23.3' 'safetensors==0.8.0' 'kernels==0.19.1' 'httpx2==2.18.1' 'brotli==1.2.1' 'regex==2026.12.6' 'hf-xet==1.8.0'
"$R/bin/python" -m pip install --force-reinstall --no-deps 'transformers @ git+https://github.com/huggingface/transformers.git@581cb5576f975c0d36a1d05a23ea41d0b5b7cc16'
"$R/bin/python" -c 'import torch, torchvision, torchaudio; from faster_whisper.audio import decode_audio; from transformers.models.auto.configuration_auto import CONFIG_MAPPING; print(torch.__version__, CONFIG_MAPPING["cohere_asr_v2"])'
"$R/bin/python" -m pip freeze > "$R/dependencies.lock.txt"
printf 'Cohere runtime: %s/bin/python\n' "$R"
