import argparse
import hashlib
from importlib.metadata import version
import json
import os
import sys
import time
from pathlib import Path

MODELS = {
    "cohere": ("CohereLabs/cohere-transcribe-2.0", "2562dea0dd1c526a942d5e5c2b53a2af53d8b401"),
    "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "f99c59783033a47d6258fc658ed64b6e5be9c2de"),
}
QWEN_MODEL = ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5")
ASR_MODELS = {**MODELS, "qwen": QWEN_MODEL}
LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

QWEN_LANGUAGES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian",
    "hu": "Hungarian", "mk": "Macedonian",
}

def qwen_language(code):
    if code == "auto":
        return None
    if code not in QWEN_LANGUAGES:
        raise ValueError(f"Unsupported Qwen language: {code}")
    return QWEN_LANGUAGES[code]

def detected_qwen_languages(value):
    reverse = {name.casefold(): code for code, name in QWEN_LANGUAGES.items()}
    return list(dict.fromkeys(reverse.get(name.strip().casefold(), "und")
                              for name in (value or "").split(",") if name.strip()))

VAD_CONFIG = {"threshold": 0.5, "min_speech_duration_ms": 0,
              "min_silence_duration_ms": 2000, "speech_pad_ms": 0}
CHUNK_SAMPLES = 480000

def speech_chunk_indices(intervals, audio_samples):
    selected = set()
    for interval in intervals:
        start = max(0, int(interval["start"]))
        end = min(audio_samples, int(interval["end"]))
        if end > start:
            selected.update(range(start // CHUNK_SAMPLES, (end - 1) // CHUNK_SAMPLES + 1))
    return selected

def qwen_vad_chunks(audio):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    intervals = get_speech_timestamps(audio, VadOptions(**VAD_CONFIG), sampling_rate=16000) if len(audio) else []
    selected = speech_chunk_indices(intervals, len(audio))
    return selected, {"policy": "silero-whole-chunk-v1", "options": VAD_CONFIG,
                      "faster_whisper": version("faster-whisper"),
                      "onnxruntime": version("onnxruntime"), "speech_chunks": sorted(selected)}

def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=ASR_MODELS, required=True)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--word-timestamps", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--qwen-vad", action="store_true")
    args = parser.parse_args()
    import torch
    from faster_whisper.audio import decode_audio
    if not torch.cuda.is_available() or args.gpu_index >= torch.cuda.device_count() or args.gpu_index < 0:
        raise RuntimeError("Requested CUDA device unavailable")
    device = torch.device("cuda", args.gpu_index)
    audio = decode_audio(args.audio, sampling_rate=16000)
    model_id, revision = ASR_MODELS[args.backend]
    is_qwen = args.backend == "qwen"
    if is_qwen and args.word_timestamps:
        raise ValueError("Qwen backend does not support word alignment")
    if args.qwen_vad and not is_qwen:
        raise ValueError("--qwen-vad requires Qwen")
    language = qwen_language(args.language) if is_qwen else None
    signature = {"audio_sha256": hashlib.sha256(audio.tobytes()).hexdigest(), "model": model_id, "revision": revision,
                 "language": args.language, "chunk_seconds": 30, "dtype": "bfloat16" if is_qwen else "float16", "word_timestamps": args.word_timestamps}
    total = (len(audio) + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES
    speech_chunks = set(range(total))
    if args.qwen_vad:
        speech_chunks, signature["vad"] = qwen_vad_chunks(audio)
        print(f"VAD selected {len(speech_chunks)}/{total} chunks", file=sys.stderr, flush=True)
    rows = {}
    journal = None
    started = time.monotonic()
    def status(stage):
        if args.checkpoint_dir:
            data = {"pid": os.getpid(), "stage": stage, "completed": len(rows), "total": total,
                    "heartbeat": time.time(), "elapsed": time.monotonic() - started}
            write_json(args.checkpoint_dir / "status.json", data)
    if args.checkpoint_dir:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest = args.checkpoint_dir / "manifest.json"
        journal = args.checkpoint_dir / "chunks.jsonl"
        if manifest.exists():
            if json.loads(manifest.read_text()) != signature:
                raise RuntimeError("Checkpoint input/config mismatch; choose a new directory")
        else:
            if journal.exists():
                raise RuntimeError("Checkpoint manifest missing")
            write_json(manifest, signature)
        if journal.exists():
            for line in journal.read_text().splitlines():
                row = json.loads(line)
                rows[row["chunk"]] = row
    status("loading")
    try:
        if len(rows) != total:
            if speech_chunks.difference(rows) and is_qwen:
                from huggingface_hub import snapshot_download
                from qwen_asr import Qwen3ASRModel
                snapshot = snapshot_download(model_id, revision=revision)
                model = Qwen3ASRModel.from_pretrained(snapshot, dtype=torch.bfloat16, device_map=str(device),
                                                       max_inference_batch_size=1, max_new_tokens=1024)
            elif speech_chunks.difference(rows):
                from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
                processor = AutoProcessor.from_pretrained(model_id, revision=revision)
                model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, revision=revision, torch_dtype=torch.float16).to(device).eval()
            if speech_chunks.difference(rows):
                print(f"{model_id} {torch.cuda.get_device_name(device)} {'BF16' if is_qwen else 'FP16'}", file=sys.stderr, flush=True)
            for i, off in enumerate(range(0, len(audio), CHUNK_SAMPLES)):
                if i in rows:
                    continue
                chunk = audio[off:off + CHUNK_SAMPLES]
                start, end = off / 16000, (off + len(chunk)) / 16000
                if i not in speech_chunks:
                    row = {"chunk": i, "start": start, "end": end, "text": "",
                           "timestamp_precision": "chunk", "vad_skipped": True}
                    print(f"VAD skipped chunk {i + 1}/{total} ({start:.1f}-{end:.1f}s)", file=sys.stderr, flush=True)
                else:
                    with torch.inference_mode():
                        if is_qwen:
                            result = model.transcribe(audio=(chunk, 16000), language=language)
                            text = result[0].text.strip() if result else ""
                        else:
                            inputs = processor.apply_transcription_request(chunk, language=args.language).to(device, dtype=model.dtype)
                            generated = model.generate(**inputs, **({"return_alignment_logits": True} if args.word_timestamps else {}))
                            tokens = generated.sequences if args.word_timestamps else generated
                            text = processor.decode(tokens, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0].strip()
                        row = {"chunk": i, "start": start, "end": end, "text": text, "timestamp_precision": "chunk"}
                        if is_qwen and args.language == "auto":
                            row["detected_languages"] = detected_qwen_languages(result[0].language) if result else []
                        if args.word_timestamps and text:
                            aligned = processor.align_word_timestamps([text], generated.alignment_logits, inputs["attention_mask"], language=args.language)[0]
                            row["words"] = [{"text": w["text"], "start": min(end, start + w["timestamp"][0]), "end": min(end, start + w["timestamp"][1])} for w in aligned["chunks"]]
                            row["unaligned_words"] = aligned["unaligned_words"]
                            row["alignment_error"] = aligned["alignment_error"]
                if journal:
                    with journal.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                rows[i] = row
                status("transcribing")
                print(f"{args.backend} {len(rows)}/{total} chunks ({end:.1f}s)", file=sys.stderr, flush=True)
        write_json(args.output, [{k: v for k, v in rows[i].items() if k != "chunk"} for i in sorted(rows) if rows[i]["text"]])
        status("complete")
    except BaseException:
        status("failed")
        raise

if __name__ == "__main__":
    main()
