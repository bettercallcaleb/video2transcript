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
