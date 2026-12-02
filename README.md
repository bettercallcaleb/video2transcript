# video2transcript

Turn a public video URL into a timestamped transcript. Use existing captions when available; otherwise download the audio and transcribe it locally with faster-whisper. For Bilibili, prefers extractor-provided audio URLs and downloads using bounded HTTP byte ranges with Content-Range and length validation, falling back across advertised audio CDNs when needed.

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

Defaults: Chinese, Whisper small, CUDA when available (FP16), otherwise CPU (INT8). The model is downloaded on first use. Use `--device cpu` for CPU-only systems, `--language auto` to detect the spoken language with Whisper, or `--compute-type` to override precision. GPU execution requires compatible CUDA/cuDNN libraries for CTranslate2.

The tool outputs timestamped UTF-8 text or structured JSON. Downloaded temporary audio is removed on exit. No API key or cloud transcription service is required. Video URLs still require internet access. Only access media you have permission to download and transcribe. Site restrictions, unavailable captions, rate limits and extractor changes can cause failures. Whisper output can contain recognition errors; verify important quotes and numbers.

## Tests

```bash
python -m unittest -v
```

MIT license.
