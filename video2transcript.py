import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import requests
import yt_dlp

from video2transcript_cohere import LANGUAGES, MODELS, ASR_MODELS, QWEN_LANGUAGES
from video2transcript_nemotron import MODEL_ID as NEMOTRON_MODEL, MODEL_REVISION as NEMOTRON_REVISION, assign_segment_speaker, validate_turns

HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bilibili.com/"}
MEDIA_EXTS = {".m4a", ".mp3", ".webm", ".wav", ".mp4", ".ogg", ".opus", ".flac", ".mkv", ".aac"}

def log(message):
    print(message, file=sys.stderr, flush=True)

def stamp(value):
    ms = round(max(0, value) * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}.{ms:03}"

def seconds(value):
    parts = value.replace(",", ".").split(":")
    return sum(float(v) * 60 ** i for i, v in enumerate(reversed(parts)))

def clean(value):
    return html.unescape(re.sub(r"<[^>]+>", "", value)).strip()

def parse_subtitles(raw, ext):
    rows = []
    if ext in {"json", "json3"}:
        data = json.loads(raw)
        if "body" in data:
            rows = [(x["from"], x["to"], x["content"]) for x in data["body"]]
        else:
            for x in data.get("events", []):
                if x.get("segs"):
                    start = x.get("tStartMs", 0) / 1000
                    rows.append((start, start + x.get("dDurationMs", 0) / 1000,
                                 "".join(y.get("utf8", "") for y in x["segs"])))
    elif ext in {"vtt", "srt"}:
        lines = raw.replace("\r", "").splitlines()
        i = 0
        while i < len(lines):
            match = re.search(r"(\d[\d:. ,]*?)\s+-->\s+(\d[\d:.,]*)", lines[i])
            i += 1
            if not match:
                continue
            start, end = map(seconds, match.groups())
            body = []
            while i < len(lines) and lines[i].strip() and "-->" not in lines[i]:
                body.append(lines[i])
                i += 1
            rows.append((start, end, " ".join(body)))
    result = []
    for start, end, value in rows:
        value = " ".join(clean(value).split())
        if value and end > start:
            if result and value == result[-1]["text"] and start <= result[-1]["end"]:
                result[-1]["end"] = max(end, result[-1]["end"])
            else:
                result.append({"start": float(start), "end": float(end), "text": value})
    return result

def options():
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True,
            "socket_timeout": 15, "retries": 1}
    if shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
    return opts

def choose_subtitles(info, language):
    language = language.lower()
    for group in ("subtitles", "automatic_captions"):
        tracks = info.get(group) or {}
        for key, formats in tracks.items():
            if key.lower() == language or key.lower().startswith(language + "-") or (
                language == "zh" and key.lower().startswith(("zh", "ai-zh"))
            ):
                for ext in ("json", "json3", "srt", "vtt"):
                    for fmt in formats:
                        if fmt.get("ext") != ext or not fmt.get("url"):
                            continue
                        try:
                            r = requests.get(fmt["url"], headers={
                                **(info.get("http_headers") or {}),
                                **(fmt.get("http_headers") or {})}, timeout=20)
                            r.raise_for_status()
                            rows = parse_subtitles(r.text, ext)
                            if rows:
                                return rows, f"{group}:{key}"
                        except Exception as exc:
                            log(f"Subtitle attempt failed: {type(exc).__name__}")
    return None, None

def bili_identity(url, info):
    parsed = urlparse(info.get("webpage_url") or url)
    host = parsed.hostname or ""
    if not (host == "bilibili.com" or host.endswith(".bilibili.com")):
        return None
    match = re.search(r"\bBV[a-zA-Z0-9]+", parsed.path)
    if not match:
        return None
    bvid = match.group()
    page = int(info.get("playlist_index") or 1)
    from urllib.parse import parse_qs
    page = int(parse_qs(parsed.query).get("p", [page])[0])
    return bvid, page

def bili_audio_urls(bvid, page, session):
    r = session.get("https://api.bilibili.com/x/player/pagelist",
                    params={"bvid": bvid}, headers=HEADERS, timeout=15)
    r.raise_for_status()
    data = r.json()
    if data.get("code") != 0:
        raise RuntimeError("Bilibili metadata API rejected request")
    pages = data["data"]
    if not 1 <= page <= len(pages):
        raise ValueError("Invalid Bilibili page")
    cid = pages[page - 1]["cid"]
    r = session.get("https://api.bilibili.com/x/player/playurl",
                    params={"bvid": bvid, "cid": cid, "fnval": 4048, "qn": 80},
                    headers=HEADERS, timeout=15)
    r.raise_for_status()
    data = r.json()
    if data.get("code") != 0:
        raise RuntimeError("Bilibili audio API rejected request")
    audio = data.get("data", {}).get("dash", {}).get("audio") or []
    seen = set()
    for track in sorted(audio, key=lambda x: x.get("bandwidth", 0), reverse=True):
        for url in [track.get("baseUrl") or track.get("base_url"),
                    *(track.get("backupUrl") or track.get("backup_url") or [])]:
            if url and url.startswith("https://") and url not in seen:
                seen.add(url)
                yield url

def duration(path):
    import av
    with av.open(str(path)) as media:
        if not media.streams.audio:
            raise ValueError("No audio stream")
        stream = media.streams.audio[0]
        if stream.duration is not None:
            return float(stream.duration * stream.time_base)
        if media.duration is not None:
            return media.duration / 1_000_000
        return None

def validate_audio(path, expected=None):
    if path.stat().st_size < 1024:
        raise ValueError("Audio file too small")
    actual = duration(path)
    if expected and actual and actual < expected * 0.95:
        raise ValueError("Audio appears incomplete")
    return actual

def download_ranges(session, url, destination, headers, chunk_size=4 * 1024 * 1024):
    offset, total = 0, None
    with destination.open("wb") as f:
        while total is None or offset < total:
            end = offset + chunk_size - 1
            if total is not None:
                end = min(end, total - 1)
            request_headers = {**headers, "Range": f"bytes={offset}-{end}",
                               "Accept-Encoding": "identity"}
            with session.get(url, headers=request_headers, stream=True, timeout=(10, 30)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                         response.headers.get("Content-Range", ""))
                    if not match:
                        raise ValueError("Invalid Content-Range")
                    start, last, size = map(int, match.groups())
                    if start != offset or last != min(end, size - 1) or size <= last or (
                        total is not None and total != size
                    ):
                        raise ValueError("Unexpected Content-Range")
                    total = size
                    expected_bytes = last - start + 1
                elif response.status_code == 200 and offset == 0:
                    expected_bytes = int(response.headers.get("Content-Length") or 0)
                    total = expected_bytes or None
                else:
                    raise ValueError(f"Unexpected HTTP status {response.status_code}")
                count = 0
                for chunk in response.iter_content(256 * 1024):
                    f.write(chunk)
                    count += len(chunk)
                if expected_bytes and count != expected_bytes:
                    raise ValueError("Incomplete media response")
                if not count:
                    raise ValueError("Empty media response")
                offset += count
                if response.status_code == 200:
                    break
    if total is not None and offset != total:
        raise ValueError("Incomplete media download")

def download_bili(identity, folder, expected, info):
    destination = folder / "audio.m4a"
    seen = set()
    formats = sorted(
        (f for f in info.get("formats", []) if f.get("vcodec") == "none"
         and f.get("acodec") != "none" and f.get("url", "").startswith("https://")),
        key=lambda f: f.get("abr") or f.get("tbr") or 0, reverse=True)
    with requests.Session() as session:
        def attempt(url, headers):
            if url in seen:
                return None
            seen.add(url)
            try:
                download_ranges(session, url, destination, headers)
                validate_audio(destination, expected)
                log(f"Audio downloaded from {urlparse(url).hostname} ({destination.stat().st_size} bytes)")
                return destination
            except Exception as exc:
                destination.unlink(missing_ok=True)
                status = getattr(getattr(exc, "response", None), "status_code", None)
                log(f"CDN {urlparse(url).hostname} failed: {type(exc).__name__}"
                    + (f" HTTP {status}" if status else ""))

        for fmt in formats:
            headers = {**HEADERS, **(info.get("http_headers") or {}),
                       **(fmt.get("http_headers") or {})}
            result = attempt(fmt["url"], headers)
            if result:
                return result
        for url in bili_audio_urls(*identity, session):
            result = attempt(url, {**HEADERS, **(info.get("http_headers") or {})})
            if result:
                return result
    raise RuntimeError("All Bilibili audio CDN candidates failed")

def download_audio(url, info, folder):
    identity = bili_identity(url, info)
    expected = info.get("duration")
    if identity:
        try:
            return download_bili(identity, folder, expected, info)
        except Exception as exc:
            log(f"Bilibili direct download failed: {type(exc).__name__}; trying yt-dlp")
    with yt_dlp.YoutubeDL({**options(), "format": "bestaudio/best",
                           "outtmpl": str(folder / "download.%(ext)s")}) as ydl:
        ydl.download([url])
    for path in folder.glob("download.*"):
        if path.suffix.lower() in MEDIA_EXTS:
            validate_audio(path, expected)
            return path
    raise RuntimeError("No downloaded audio file")

def nemotron_runtime():
    return Path(os.environ.get("VIDEO2TRANSCRIPT_NEMOTRON_PYTHON",
                               str(Path.home() / ".local/share/video2transcript/nemotron-5.26.0/bin/python"))).expanduser()

def diarization_backend(args):
    explicit = getattr(args, "diarization_backend", None)
    if explicit:
        return explicit
    if (getattr(args, "num_speakers", None) is not None or
            getattr(args, "speaker_threshold", None) is not None or
            getattr(args, "diarization_models", None) is not None):
        return "sherpa"
    return "nemotron"

def nemotron_turns(path, args):
    runtime = nemotron_runtime()
    if not runtime.is_file():
        raise RuntimeError("Nemotron runtime missing; run setup-nemotron.sh")
    with tempfile.TemporaryDirectory(prefix="video2transcript-diarization-") as tmp:
        output = Path(tmp) / "turns.json"
        cmd = [str(runtime), str(Path(__file__).with_name("video2transcript_nemotron.py")),
               str(path), str(output), "--gpu-index", str(args.gpu_index)]
        subprocess.run(cmd, check=True)
        turns = validate_turns(json.loads(output.read_text()))
    log(f"Nemotron diarization: {len({t['speaker'] for t in turns})} speakers, {len(turns)} turns")
    return turns

def speaker_turns(path, args):
    try:
        import sherpa_onnx as sherpa
    except ImportError as exc:
        raise RuntimeError("Install the optional diarization extra: pip install 'video2transcript[diarize]'") from exc
    from faster_whisper.audio import decode_audio
    root = (args.diarization_models or Path.home() / ".cache/video2transcript/diarization").expanduser()
    segmentation = root / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    embedding = root / "embedding.onnx"
    if not segmentation.is_file() or not embedding.is_file():
        raise RuntimeError(f"Diarization models missing in {root}; see README")
    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(segmentation), window_shift_ratio=0.1),
            num_threads=4),
        embedding=sherpa.SpeakerEmbeddingExtractorConfig(model=str(embedding), num_threads=4),
        clustering=sherpa.FastClusteringConfig(num_clusters=args.num_speakers or -1,
                                               threshold=args.speaker_threshold if args.speaker_threshold is not None else 0.9),
        min_duration_on=0.3, min_duration_off=0.5)
    if not config.validate():
        raise RuntimeError("Invalid diarization configuration")
    pipeline = sherpa.OfflineSpeakerDiarization(config)
    log("Diarizing audio locally with sherpa-onnx")
    audio = decode_audio(str(path), sampling_rate=pipeline.sample_rate)
    result = pipeline.process(audio).sort_by_start_time()
    labels = {}
    turns = []
    for turn in result:
        label = labels.setdefault(turn.speaker, f"SPEAKER_{len(labels)+1:02d}")
        turns.append({"start": float(turn.start), "end": float(turn.end), "speaker": label})
    log(f"Diarization: {len(labels)} speakers, {len(turns)} turns")
    if not turns:
        raise RuntimeError("Diarization found no speakers")
    if args.num_speakers is None and len(labels) > 20:
        log("Warning: more than 20 speaker clusters; possible over-clustering. Verify the count or use --num-speakers.")
    return turns

def assign_speaker(start, end, turns):
    if end <= start:
        end = start + 0.001
    overlaps = {}
    for turn in turns:
        overlap = min(end, turn["end"]) - max(start, turn["start"])
        if overlap > 0:
            label = turn["speaker"]
            overlaps[label] = overlaps.get(label, 0) + overlap
    if not overlaps:
        return "UNKNOWN"
    ranked = sorted(overlaps.items(), key=lambda item: (-item[1], item[0]))
    if len(ranked) > 1 and ranked[1][1] >= ranked[0][1] * 0.85:
        return "AMBIGUOUS"
    return ranked[0][0]

def split_speakers(row, words, turns):
    if not words:
        return [{**row, "speaker": assign_speaker(row["start"], row["end"], turns)}]
    groups = []
    for word in words:
        start, end = word.start, word.end
        if start is None or end is None:
            return [{**row, "speaker": assign_speaker(row["start"], row["end"], turns)}]
        label = assign_speaker(start, end, turns)
        if groups and groups[-1]["speaker"] == label:
            groups[-1]["end"] = max(groups[-1]["end"], end)
            groups[-1]["text"] += word.word
        else:
            groups.append({"start": start, "end": end, "text": word.word, "speaker": label})
    return [{**group, "text": group["text"].strip()} for group in groups if group["text"].strip()]

def transcribe_whisper(path, args):
    import ctranslate2
    from faster_whisper import WhisperModel
    device = args.device
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
    compute = args.compute_type or ("float16" if device == "cuda" else "int8")
    diarizer = diarization_backend(args) if args.diarize else None
    turns = []
    if diarizer == "nemotron":
        if device != "cuda":
            raise ValueError("Nemotron diarization requires CUDA; use --diarization-backend sherpa for CPU")
        turns = nemotron_turns(path, args)
    elif diarizer == "sherpa":
        turns = speaker_turns(path, args)
    log(f"Whisper model={args.model or 'small'} device={device} gpu-index={args.gpu_index} compute={compute}")
    model = WhisperModel(args.model or "small", device=device, device_index=args.gpu_index, compute_type=compute)
    extra = {"word_timestamps": True, "condition_on_previous_text": False,
             "multilingual": args.language == "auto"} if diarizer == "sherpa" else {}
    segments, info = model.transcribe(str(path), language=None if args.language == "auto" else args.language,
                                     beam_size=3, vad_filter=True, **extra)
    rows = []
    for segment in segments:
        row = {"start": segment.start, "end": segment.end, "text": segment.text.strip()}
        if diarizer == "sherpa":
            rows.extend(split_speakers(row, segment.words, turns))
        elif diarizer == "nemotron":
            rows.append({**row, "speaker": assign_segment_speaker(row["start"], row["end"], turns)})
        else:
            rows.append(row)
        if len(rows) % 100 == 0:
            log(f"Transcribed through {stamp(segment.end)}")
    suffix = ("+" + NEMOTRON_MODEL + "@" + NEMOTRON_REVISION if diarizer == "nemotron"
              else "+sherpa-onnx" if diarizer == "sherpa" else "")
    return rows, f"whisper:{args.model or 'small'}" + suffix, info.language, turns

def cohere_runtime():
    return Path(os.environ.get("VIDEO2TRANSCRIPT_COHERE_PYTHON",
                               str(Path.home() / ".local/share/video2transcript/cohere-581cb557/bin/python"))).expanduser()

def qwen_runtime():
    return Path(os.environ.get("VIDEO2TRANSCRIPT_QWEN_PYTHON",
                               str(Path.home() / ".local/share/video2transcript/qwen-0.0.6/bin/python"))).expanduser()

def select_backend(args, cuda_available, runtime_available, qwen_available=False):
    compatible = cuda_available and args.device != "cpu" and args.language in LANGUAGES and not args.diarize and not args.compute_type
    qwen_compatible = (cuda_available and args.device != "cpu" and not args.diarize
                       and not args.compute_type and not args.model and not getattr(args, "word_timestamps", False)
                       and (args.language in QWEN_LANGUAGES or args.language == "auto"))
    if getattr(args, "qwen_vad", False) and args.backend != "qwen":
        raise ValueError("--qwen-vad requires explicit --backend qwen")
    if args.backend == "whisper":
        return "whisper"
    if args.backend == "qwen":
        if not qwen_compatible:
            raise ValueError("Qwen requires CUDA, a supported language (or auto), BF16, and no Whisper model, diarization or word alignment")
        if not qwen_available:
            raise RuntimeError("Qwen runtime missing; run setup-qwen.sh")
        return "qwen"
    if args.backend in MODELS:
        if not compatible or args.model:
            raise ValueError("Cohere requires CUDA, a supported explicit language, FP16, and no Whisper model or diarization option")
        if not runtime_available:
            raise RuntimeError("Cohere runtime missing; install it as described in README")
        return args.backend
    if qwen_compatible and args.language == "zh" and qwen_available and not getattr(args, "checkpoint_dir", None):
        return "qwen"
    if compatible and runtime_available and not args.model:
        return "cohere"
    return "whisper"

def transcribe(path, args):
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    import ctranslate2
    count = ctranslate2.get_cuda_device_count()
    cohere = cohere_runtime()
    qwen = qwen_runtime()
    backend = select_backend(args, count > 0, cohere.is_file(), qwen.is_file())
    runtime = qwen if backend == "qwen" else cohere
    if args.gpu_index is None:
        args.gpu_index = 0
    if args.device != "cpu" and (args.device == "cuda" or backend != "whisper" or count > 0) and args.gpu_index >= count:
        raise ValueError(f"CUDA index {args.gpu_index} unavailable ({count} visible devices)")
    log(f"ASR backend={backend} gpu-index={args.gpu_index}")
    if backend == "whisper":
        if args.backend == "auto" and not args.model:
            log("Auto backend selected Whisper (Cohere requires installed CUDA runtime, supported language and no diarization)")
        if args.word_timestamps or args.checkpoint_dir:
            raise ValueError("--word-timestamps and --checkpoint-dir require the Cohere backend")
        return transcribe_whisper(path, args)
    with tempfile.TemporaryDirectory(prefix="video2transcript-asr-") as tmp:
        output = Path(tmp) / "rows.json"
        cmd = [str(runtime), str(Path(__file__).with_name("video2transcript_cohere.py")), str(path), str(output),
               "--backend", backend, "--language", args.language, "--gpu-index", str(args.gpu_index)]
        if args.word_timestamps:
            cmd.append("--word-timestamps")
        if args.checkpoint_dir:
            cmd.extend(["--checkpoint-dir", str(args.checkpoint_dir)])
        if getattr(args, "qwen_vad", False):
            cmd.append("--qwen-vad")
        subprocess.run(cmd, check=True)
        rows = json.loads(output.read_text())
    language = args.language
    if backend == "qwen" and language == "auto":
        languages = {code for row in rows for code in row.get("detected_languages", []) if code != "und"}
        language = next(iter(languages)) if len(languages) == 1 else ("mixed" if languages else "und")
    method = ASR_MODELS[backend][0] + "@" + ASR_MODELS[backend][1]
    if getattr(args, "qwen_vad", False):
        method += "+silero-vad"
    return rows, method, language, []

def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(content)
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

def reddit_access_denied(url, exc):
    host = (urlparse(url).hostname or "").lower()
    if not (host in {"reddit.com", "redd.it"} or host.endswith((".reddit.com", ".redd.it"))):
        return False
    message = str(exc).lower()
    return isinstance(exc, yt_dlp.utils.DownloadError) and (
        bool(re.search(r"\b(?:http(?: error)?|status(?: code)?)\s*[:=]?\s*(?:401|403)\b", message))
        or "authentication is required" in message or "login required" in message)

def load_url(url, args, folder, allow_captions=True):
    with yt_dlp.YoutubeDL(options()) as ydl:
        info = ydl.extract_info(url, download=False)
    if info.get("_type") in {"playlist", "multi_video"}:
        raise ValueError("Please provide a single video URL")
    rows = origin = None
    if allow_captions and not args.force_asr and not args.diarize and not args.word_timestamps and not args.checkpoint_dir and args.language != "auto" and not args.qwen_vad:
        rows, origin = choose_subtitles(info, args.language)
    audio = None
    if not rows:
        log("Downloading audio for diarization" if args.diarize else "No usable captions; downloading audio")
        audio = download_audio(url, info, folder)
    return info.get("title", "Video"), info.get("id", "transcript"), rows, origin, audio

def main(argv=None):
    parser = argparse.ArgumentParser(description="Get captions or transcribe public video/audio locally")
    parser.add_argument("source", help="Public HTTP(S) video URL or local media file")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--fallback-source", help="Authorized alternate public media URL or local file, used only after Reddit access denial")
    parser.add_argument("-l", "--language", default="zh", help="Language code or auto")
    parser.add_argument("--backend", choices=["auto", "qwen", "cohere", "nano", "whisper"], default="auto")
    parser.add_argument("--model", help="Whisper model; selects Whisper in auto mode")
    parser.add_argument("--gpu-index", type=int, default=None, help="CUDA device index (default 0 for all GPU backends; relative to CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--word-timestamps", action="store_true", help="Cohere native word/character alignment in JSON")
    parser.add_argument("--checkpoint-dir", type=Path, help="Persistent Qwen (explicit backend) or Cohere progress and resumable chunks")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--compute-type")
    parser.add_argument("--force-asr", action="store_true")
    parser.add_argument("--qwen-vad", action="store_true", help="Opt-in Qwen ASR: skip whole chunks without detected speech; forces ASR")
    parser.add_argument("--format", choices=["txt", "json"], default="txt")
    parser.add_argument("--diarize", action="store_true", help="Identify anonymous speaker turns locally; uses ASR even if captions exist")
    parser.add_argument("--num-speakers", type=int, help="Known speaker count; default auto")
    parser.add_argument("--diarization-backend", choices=["nemotron", "sherpa"], help="Default Nemotron on CUDA; legacy sherpa-specific options select sherpa")
    parser.add_argument("--speaker-threshold", type=float)
    parser.add_argument("--diarization-models", type=Path)
    args = parser.parse_args(argv)
    if args.qwen_vad and args.backend != "qwen":
        parser.error("--qwen-vad requires explicit --backend qwen")
    if args.gpu_index is not None and args.gpu_index < 0:
        parser.error("--gpu-index must be non-negative")
    if args.num_speakers is not None and (not args.diarize or args.num_speakers < 1):
        parser.error("--num-speakers requires --diarize and a positive count")
    if args.speaker_threshold is not None and not 0 < args.speaker_threshold <= 2:
        parser.error("--speaker-threshold must be in (0, 2]")
    legacy_options = any(x is not None for x in (args.num_speakers, args.speaker_threshold, args.diarization_models))
    if not args.diarize and (args.diarization_backend or legacy_options):
        parser.error("Diarization options require --diarize")
    if args.diarize and diarization_backend(args) == "nemotron" and legacy_options:
        parser.error("Known speaker count, clustering threshold and model directory require sherpa")
    if args.diarize and diarization_backend(args) == "nemotron" and args.device == "cpu":
        parser.error("Nemotron requires CUDA; use --diarization-backend sherpa for CPU")
    if args.diarize:
        log(f"Diarization backend={diarization_backend(args)}")
    try:
        source = Path(args.source).expanduser()
        rows = origin = None
        turns = []
        language = args.language
        actual_source = args.source
        with tempfile.TemporaryDirectory(prefix="video2transcript-") as tmp:
            if source.is_file():
                title, identifier = source.stem, source.stem
                rows, origin, language, turns = transcribe(source, args)
            elif urlparse(args.source).scheme in {"http", "https"}:
                try:
                    title, identifier, rows, origin, audio = load_url(args.source, args, Path(tmp))
                except yt_dlp.utils.DownloadError as exc:
                    if not reddit_access_denied(args.source, exc):
                        raise
                    if not args.fallback_source:
                        raise RuntimeError("Reddit denied access; provide an authorized local file or public media URL via --fallback-source. No login cookies are used.") from exc
                    actual_source = args.fallback_source
                    log(f"Reddit denied access; using user-supplied alternate media: {actual_source}")
                    alternate = Path(actual_source).expanduser()
                    fallback_dir = Path(tmp) / "fallback"
                    fallback_dir.mkdir()
                    if alternate.is_file():
                        title, identifier, audio = alternate.stem, alternate.stem, alternate
                    elif urlparse(actual_source).scheme in {"http", "https"}:
                        title, identifier, rows, origin, audio = load_url(actual_source, args, fallback_dir, allow_captions=False)
                    else:
                        raise ValueError("Expected an authorized alternate public URL or existing local file")
                if not rows:
                    rows, origin, language, turns = transcribe(audio, args)
            else:
                raise ValueError("Expected a public video URL or existing local file")
        if not rows:
            raise RuntimeError("No speech or captions found")
        safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", str(identifier)).strip(".") or "transcript"
        output = args.output or Path(f"{safe_id}.{args.format}")
        speaker_count = len({turn["speaker"] for turn in turns})
        warning = "Possible over-clustering; verify speaker count" if args.diarize and args.num_speakers is None and speaker_count > 20 else None
        precision = "chunk" if any(x.get("timestamp_precision") == "chunk" for x in rows) else "segment"
        if args.format == "json":
            content = json.dumps({"title": title, "source": args.source, "method": origin,
                                  "language": language, "timestamp_precision": precision, "segments": rows,
                                  **({"actual_source": actual_source} if actual_source != args.source else {}),
                                  **({"speaker_turns": turns, "speaker_count": speaker_count, "diarization_backend": diarization_backend(args), "diarization_warning": warning} if args.diarize else {})},
                                 ensure_ascii=False, indent=2) + "\n"
        else:
            content = f"# {title}\n# Method: {origin} | Language: {language}\n\n"
            if actual_source != args.source:
                content += f"# Requested source: {args.source}\n# Actual source: {actual_source}\n\n"
            if precision == "chunk":
                content += "# Timestamps are 30-second audio chunk ranges, not exact speech boundaries.\n\n"
            if warning:
                content += f"# Warning: {warning}\n\n"
            content += "".join(f"[{stamp(x['start'])} - {stamp(x['end'])}] "
                               + (f"{x['speaker']}: " if "speaker" in x else "")
                               + (f"[languages: {','.join(x['detected_languages']) or 'und'}] " if "detected_languages" in x else "")
                               + x["text"] + "\n" for x in rows)
        atomic_write(output, content)
        log(f"Saved {len(rows)} segments to {output}")
        return 0
    except Exception as exc:
        log(f"Error: {exc}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
