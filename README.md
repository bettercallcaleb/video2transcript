# video2transcript

Turn a public video URL into a timestamped transcript. Use existing captions when available; otherwise download the audio and transcribe it locally with Cohere Transcribe 2.0 or faster-whisper. For Bilibili, prefers extractor-provided audio URLs and downloads using bounded HTTP byte ranges with Content-Range and length validation, falling back across advertised audio CDNs when needed.

## Install

Python 3.10+.

```bash
pip install git+https://github.com/bettercallcaleb/video2transcript.git
```

## Usage

```bash
video2transcript "https://www.bilibili.com/video/BV..."
video2transcript "https://www.youtube.com/watch?v=..." -l en -o transcript.txt
video2transcript recording.m4a -l zh --model small
video2transcript "VIDEO_URL" --format json -o transcript.json
video2transcript "VIDEO_URL" --force-asr --model large-v3
```

Defaults: captions first, Chinese, Cohere Transcribe 2.0 (FP16) on CUDA with the isolated runtime installed. Otherwise auto mode selects Whisper Small and logs the selection. Explicit `--backend cohere` or `--backend nano` fails clearly if unavailable. The first use downloads pinned Cohere weights. Runtime inference errors do not silently switch models.

### Cohere runtime

Install the normal CLI first, then install a separate runtime from the repository. The parent Python must have a compatible CUDA-enabled PyTorch, torchaudio, torchvision, and faster-whisper installation. The validated configuration is Python 3.13, torch 2.8.0+cu129, torchvision 0.23.0+cu129 and torchaudio 2.8.0+cu129.

```bash
git clone https://github.com/bettercallcaleb/video2transcript.git
cd video2transcript
pip install -e .
PYTHON=python ./setup-cohere.sh
```

The script pins Transformers to the commit implementing Cohere ASR v2 and freezes the resolved environment. It checks the inherited PyTorch stack rather than replacing it. If the installed torch/torchvision/torchaudio are incompatible, fix that stack first. Set `VIDEO2TRANSCRIPT_COHERE_PYTHON` to use a different runtime interpreter. For YouTube extraction install Node.js (tested with v22); the downloader enables it when present.

```bash
video2transcript recording.wav -o transcript.txt
video2transcript recording.wav --backend nano --gpu-index 1
video2transcript recording.wav --backend whisper --model large-v3
video2transcript recording.wav --word-timestamps --format json -o aligned.json
video2transcript recording.wav --checkpoint-dir runs/recording -o transcript.txt
```

Cohere uses 30-second audio chunks and preserves decoded text. Ordinary output timestamps are chunk ranges, not speech boundaries. The optional JSON word/character alignment uses the native alignment heads and records unaligned words and alignment errors. The text output does not include word-level alignment. A checkpoint directory retains a manifest, per-chunk JSONL and progress status; rerunning the same command resumes completed chunks without re-inference. Use distinct directories for different recordings/configurations, and do not run two writers against one checkpoint.

Explicit Whisper model, CPU, auto language detection, custom compute precision and diarization select Whisper in auto mode. Whisper defaults to Small, FP16 on CUDA or INT8 on CPU. GPU index is relative to CUDA_VISIBLE_DEVICES. Explicit Cohere supports ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh. Fine-grained speaker attribution remains Whisper-only.

The tool outputs timestamped UTF-8 text or structured JSON. Downloaded temporary audio is removed on exit. No API key or cloud transcription service is required. Video URLs still require internet access. Only access media you have permission to download and transcribe. Site restrictions, unavailable captions, rate limits and extractor changes can cause failures. ASR output can contain recognition errors; verify important quotes and numbers.

## Optional speaker diarization

Install the extra and download the two pretrained models from the official sherpa-onnx releases:

```bash
pip install 'video2transcript[diarize] @ git+https://github.com/bettercallcaleb/video2transcript.git'
mkdir -p ~/.cache/video2transcript/diarization
cd ~/.cache/video2transcript/diarization
curl -fL -o segmentation.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
tar -xjf segmentation.tar.bz2
curl -fL -o embedding.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
```

```bash
video2transcript "VIDEO_URL" --diarize -l auto -o transcript.txt
video2transcript "VIDEO_URL" --diarize --num-speakers 3 --format json -o transcript.json
```

Diarization uses local CPU inference with sherpa-onnx and word-level Faster-Whisper timestamps. It forces audio transcription even when captions exist. Use `--diarization-models` to specify another model directory, and `--speaker-threshold` to tune automatic clustering (default 0.9). With `-l auto`, multilingual ASR is enabled in diarization mode. Speaker IDs are anonymous and local to each recording; they are not personal identities or inferred roles. Words with no matching speech turn or competing assignments are marked UNKNOWN or AMBIGUOUS. JSON also includes the original diarization turns, which may overlap. Speaker counts and assignments are estimates, especially for noisy or edited recordings. In a four-speaker reference clip, threshold 0.9 produced four clusters; a noisy bodycam compilation still over-clustered. Use a known speaker count when available, and do not treat cluster count as ground truth. No audio or embeddings are uploaded by the diarization pipeline.

## Tests

```bash
python -m unittest -v
```

MIT license.
