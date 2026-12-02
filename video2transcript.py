import argparse
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import requests
import yt_dlp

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
    return {"quiet": True, "no_warnings": True, "noplaylist": True,
            "socket_timeout": 15, "retries": 1}

def choose_subtitles(info, language):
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

def transcribe(path, args):
    import ctranslate2
    from faster_whisper import WhisperModel
    device = args.device
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
    compute = args.compute_type or ("float16" if device == "cuda" else "int8")
    log(f"Whisper model={args.model} device={device} compute={compute}")
    model = WhisperModel(args.model, device=device, compute_type=compute)
    segments, info = model.transcribe(str(path), language=None if args.language == "auto" else args.language,
                                     beam_size=3, vad_filter=True)
    rows = []
    for segment in segments:
        rows.append({"start": segment.start, "end": segment.end, "text": segment.text.strip()})
        if len(rows) % 100 == 0:
            log(f"Transcribed through {stamp(segment.end)}")
    return rows, f"whisper:{args.model}", info.language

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

def main(argv=None):
    parser = argparse.ArgumentParser(description="Get captions or transcribe public video/audio locally")
    parser.add_argument("source", help="Public HTTP(S) video URL or local media file")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("-l", "--language", default="zh", help="Language code or auto")
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--compute-type")
    parser.add_argument("--force-asr", action="store_true")
    parser.add_argument("--format", choices=["txt", "json"], default="txt")
    args = parser.parse_args(argv)
    try:
        source = Path(args.source).expanduser()
        rows = origin = None
        language = args.language
        with tempfile.TemporaryDirectory(prefix="video2transcript-") as tmp:
            if source.is_file():
                title, identifier = source.stem, source.stem
                rows, origin, language = transcribe(source, args)
            elif urlparse(args.source).scheme in {"http", "https"}:
                with yt_dlp.YoutubeDL(options()) as ydl:
                    info = ydl.extract_info(args.source, download=False)
                if info.get("_type") in {"playlist", "multi_video"}:
                    raise ValueError("Please provide a single video URL")
                title, identifier = info.get("title", "Video"), info.get("id", "transcript")
                if not args.force_asr and language != "auto":
                    rows, origin = choose_subtitles(info, language)
                if not rows:
                    log("No usable captions; downloading audio")
                    audio = download_audio(args.source, info, Path(tmp))
                    rows, origin, language = transcribe(audio, args)
            else:
                raise ValueError("Expected a public video URL or existing local file")
        if not rows:
            raise RuntimeError("No speech or captions found")
        safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", str(identifier)).strip(".") or "transcript"
        output = args.output or Path(f"{safe_id}.{args.format}")
        if args.format == "json":
            content = json.dumps({"title": title, "source": args.source, "method": origin,
                                  "language": language, "segments": rows},
                                 ensure_ascii=False, indent=2) + "\n"
        else:
            content = f"# {title}\n# Method: {origin} | Language: {language}\n\n"
            content += "".join(f"[{stamp(x['start'])} - {stamp(x['end'])}] {x['text']}\n" for x in rows)
        atomic_write(output, content)
        log(f"Saved {len(rows)} segments to {output}")
        return 0
    except Exception as exc:
        log(f"Error: {exc}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
