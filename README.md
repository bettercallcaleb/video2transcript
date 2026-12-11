# video2transcript

Turn a public video URL into a timestamped transcript. Use existing captions when available; otherwise download the audio and transcribe it locally with Qwen3-ASR-1.7B, Cohere Transcribe 2.0 or faster-whisper. For Bilibili, prefers extractor-provided audio URLs and downloads using bounded HTTP byte ranges with Content-Range and length validation, falling back across advertised audio CDNs when needed.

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

Defaults: captions first, Chinese, Qwen3-ASR-1.7B (BF16) when its isolated CUDA runtime is installed. Otherwise auto mode selects Cohere for supported languages when available, then Whisper Small. English uses Cohere when available. The selected ASR backend and GPU are logged. Explicit backends fail clearly if unavailable; inference errors never silently switch models.

### Qwen runtime (multilingual)

Install the CLI first, with a compatible CUDA-enabled PyTorch and faster-whisper in the parent Python environment:

```bash
git clone https://github.com/bettercallcaleb/video2transcript.git
cd video2transcript
pip install -e .
PYTHON=python ./setup-qwen.sh
video2transcript "VIDEO_URL" -l zh
video2transcript "VIDEO_URL" --backend qwen --gpu-index 0
video2transcript recording.wav --backend qwen -l ja
video2transcript recording.wav --backend qwen -l auto --format json
video2transcript "VIDEO_URL" --backend qwen --checkpoint-dir runs/recording
```

Qwen uses a pinned model revision, BF16 and 30-second chunks. First use downloads the pinned weights; cached weights work offline for local files. The isolated runtime pins qwen-asr 0.0.6 and Transformers 4.57.6, and saves the resolved dependencies. Set `VIDEO2TRANSCRIPT_QWEN_PYTHON` to override its interpreter. All GPU ASR backends default to CUDA index 0, including Qwen. Override with `--gpu-index`; indices are relative to CUDA_VISIBLE_DEVICES. PCI_BUS_ID ordering is used unless the environment sets another ordering. Explicit Qwen supports 30 languages: zh, en, yue, ar, de, fr, es, pt, id, it, ko, ru, th, vi, ja, tr, hi, ms, nl, sv, da, fi, pl, cs, fil, fa, el, ro, hu, mk. Use `--backend qwen -l auto` for per-chunk automatic language detection; JSON contains detected_languages for each nonempty chunk and the top-level language is a single code, mixed, or und (unknown). TXT also shows chunk language labels. Auto backend routing is unchanged; non-Chinese inputs do not automatically select Qwen. Qwen does not provide word alignment or diarization. Use explicit `--backend qwen` for resumable Qwen checkpoints; automatic checkpoint requests retain Cohere for backward compatibility.

### Optional Qwen silence gating

```bash
video2transcript recording.wav --backend qwen -l auto --qwen-vad --format json
```

`--qwen-vad` forces ASR and runs the bundled Faster-Whisper Silero VAD on the full decoded audio. Only whole chunks on the fixed 30-second grid (including the final partial chunk) with no detected speech are skipped; retained chunks are passed unchanged to Qwen. There is no minimum speech-duration cutoff. The model revision, VAD policy, runtime versions and selected chunks are frozen in checkpoint manifests; skipped chunks are journaled. Use a fresh checkpoint when enabling or disabling VAD. Output methods include `+silero-vad`. If all chunks have no speech, the CLI reports no speech and does not write a transcript. This optional heuristic may miss speech, especially quiet or noisy speech, and cannot prevent hallucinations inside retained chunks. Default behavior remains unchanged.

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

Cohere and Qwen use 30-second audio chunks and preserves decoded text. Ordinary output timestamps are chunk ranges, not speech boundaries. Cohere’s optional JSON word/character alignment uses the native alignment heads and records unaligned words and alignment errors. The text output does not include word-level alignment. A checkpoint directory retains a manifest, per-chunk JSONL and progress status; rerunning the same command resumes completed chunks without re-inference. Use distinct directories for different recordings/configurations, and do not run two writers against one checkpoint.

Explicit Whisper model, CPU, auto language detection, custom compute precision and diarization select Whisper in auto mode. Whisper defaults to Small, FP16 on CUDA or INT8 on CPU. GPU index is relative to CUDA_VISIBLE_DEVICES. Explicit Cohere supports ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh. Speaker attribution remains Whisper-only.

The tool outputs timestamped UTF-8 text or structured JSON. Downloaded temporary audio is removed on exit. No API key or cloud transcription service is required. Video URLs still require internet access. Only access media you have permission to download and transcribe. Site restrictions, unavailable captions, rate limits and extractor changes can cause failures. ASR output can contain recognition errors; verify important quotes and numbers.

## Reddit access errors

Reddit can deny unauthenticated extractor requests. If you have a permitted local copy or an alternate public media URL, you can explicitly supply it:

```bash
video2transcript "REDDIT_URL" --fallback-source recording.mp4 -l ja
video2transcript "REDDIT_URL" --fallback-source "PUBLIC_MEDIA_URL" -l ja --format json
```

Fallback is used only for Reddit access-denial download errors, never for ASR failures. It always transcribes the alternate audio rather than using unrelated captions. The output records both requested and actual sources; the caller is responsible for verifying that the alternate media matches the original. No browser cookies, login automation, or third-party bypass service is used.

## Optional speaker diarization

Nemotron 3 Diarization is the default for `--diarize` on CUDA. Install its isolated runtime under the same user as the CLI:

```bash
PYTHON=python ./setup-nemotron.sh
video2transcript recording.wav -l en --diarize --format json
```

The setup inherits the parent CUDA-enabled PyTorch and faster-whisper stack. The tested stack is PyTorch 2.8.0+cu129, with compatible torchvision and torchaudio installed in the Nemotron runtime. The pinned model revision is downloaded on first use; cached models work offline. Set `VIDEO2TRANSCRIPT_NEMOTRON_PYTHON` to override the runtime interpreter. Both Whisper and Nemotron use the same requested CUDA device, default 0. Nemotron runs in FP32 in a separate process that exits before ASR loads, releasing its GPU resources. It supports up to eight anonymous speakers.

Diarization does not change the ASR decoding settings or transcript text. Speaker labels are assigned to intact Whisper segments by time overlap. A competing speaker covering at least 35% of the segment produces AMBIGUOUS; less than 50% coverage by the best speaker produces UNKNOWN. JSON includes raw speaker turns, backend name and model revision in the method field. These are estimates, not verified identities; diarization does not improve ASR word error rate by itself. Explicit Qwen and Cohere remain incompatible with diarization because their ordinary timestamps are coarse chunk ranges. Missing Nemotron runtime or CUDA fails explicitly, without switching to CPU or another model.

### Legacy CPU diarization (sherpa-onnx)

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
video2transcript "VIDEO_URL" --diarize --diarization-backend sherpa -l auto -o transcript.txt
video2transcript "VIDEO_URL" --diarize --num-speakers 3 --format json -o transcript.json
```

The legacy backend uses local CPU inference with sherpa-onnx and word-level Faster-Whisper timestamps. It forces audio transcription even when captions exist. Legacy options `--num-speakers`, `--speaker-threshold` or `--diarization-models` select sherpa unless a conflicting backend is explicitly requested. Use `--diarization-models` to specify another model directory, and `--speaker-threshold` to tune automatic clustering (default 0.9). With `-l auto`, multilingual ASR is enabled in diarization mode. Speaker IDs are anonymous and local to each recording; they are not personal identities or inferred roles. Words with no matching speech turn or competing assignments are marked UNKNOWN or AMBIGUOUS. JSON also includes the original diarization turns, which may overlap. Speaker counts and assignments are estimates, especially for noisy or edited recordings. In a four-speaker reference clip, threshold 0.9 produced four clusters; a noisy bodycam compilation still over-clustered. Use a known speaker count when available, and do not treat cluster count as ground truth. No audio or embeddings are uploaded by the diarization pipeline.

## Tests

```bash
python -m unittest -v
```

MIT license.
