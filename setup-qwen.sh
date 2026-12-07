#!/usr/bin/env bash
set -euo pipefail
PYTHON="${PYTHON:-python3}"
R="${VIDEO2TRANSCRIPT_QWEN_RUNTIME:-$HOME/.local/share/video2transcript/qwen-0.0.6}"
"$PYTHON" -m venv --system-site-packages "$R"
"$R/bin/python" -m pip install 'qwen-asr==0.0.6' 'transformers==4.57.6' 'accelerate==1.12.0' 'huggingface_hub==0.36.2' 'librosa==0.11.0' 'soundfile==0.13.1'
"$R/bin/python" -c 'import torch; from qwen_asr import Qwen3ASRModel; from faster_whisper.audio import decode_audio; print(torch.__version__)'
"$R/bin/python" -m pip freeze > "$R/dependencies.lock.txt"
printf 'Qwen runtime: %s/bin/python\n' "$R"
