import argparse
import json
import math
import sys
import time
from pathlib import Path

MODEL_ID = "nvidia/Nemotron-3-Diarization"
MODEL_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"

def validate_turns(turns):
    if not isinstance(turns, list):
        raise ValueError("Invalid speaker turn list")
    for turn in turns:
        if not isinstance(turn, dict) or set(turn) != {"start", "end", "speaker"}:
            raise ValueError("Invalid speaker turn")
        a, b, label = turn["start"], turn["end"], turn["speaker"]
        if (type(a) not in (int, float) or type(b) not in (int, float)
                or not math.isfinite(a) or not math.isfinite(b) or not 0 <= a < b
                or not isinstance(label, str) or label not in {f"SPEAKER_{i:02d}" for i in range(1, 9)}):
            raise ValueError("Invalid speaker turn bounds or label")
    return sorted(turns, key=lambda t: (t["start"], t["end"], t["speaker"]))

def assign_segment_speaker(start, end, turns):
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return "UNKNOWN"
    intervals = {}
    for turn in turns:
        a, b = max(start, turn["start"]), min(end, turn["end"])
        if b > a:
            intervals.setdefault(turn["speaker"], []).append((a, b))
    scores = {}
    for label, spans in intervals.items():
        total = 0.0
        a, b = sorted(spans)[0]
        for c, d in sorted(spans)[1:]:
            if c <= b:
                b = max(b, d)
            else:
                total += b - a
                a, b = c, d
        scores[label] = total + b - a
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    length = end - start
    if not ranked:
        return "UNKNOWN"
    if len(ranked) > 1 and ranked[1][1] >= 0.35 * length:
        return "AMBIGUOUS"
    return ranked[0][0] if ranked[0][1] >= 0.5 * length else "UNKNOWN"

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args(argv)
    import torch
    from faster_whisper.audio import decode_audio
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    if not torch.cuda.is_available() or not 0 <= args.gpu_index < torch.cuda.device_count():
        raise RuntimeError("Requested CUDA device is unavailable")
    device = torch.device("cuda", args.gpu_index)
    audio = decode_audio(str(args.audio), sampling_rate=16000)
    if not len(audio):
        raise ValueError("Empty audio")
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.float32).eval().to(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t = time.perf_counter()
    inputs = processor(audio, sampling_rate=16000).to(device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t
    duration = len(audio) / 16000
    turns = []
    for segment in processor.extract_speaker_dict(logits, inputs.attention_mask)[0]:
        speaker = int(segment["Speaker"])
        if not 0 <= speaker < 8:
            raise ValueError("Unexpected Nemotron speaker index")
        start, end = float(segment["Start"]), float(segment["End"])
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            raise ValueError("Unexpected Nemotron speaker bounds")
        end = min(end, duration)
        if end > start:
            turns.append({"start": start, "end": end, "speaker": f"SPEAKER_{speaker+1:02d}"})
    turns = validate_turns(turns)
    args.output.write_text(json.dumps(turns), encoding="utf-8")
    print(f"Nemotron {MODEL_REVISION} {torch.cuda.get_device_name(device)} FP32 "
          f"audio={duration:.3f}s inference={elapsed:.3f}s "
          f"peak_allocated={torch.cuda.max_memory_allocated(device)/2**20:.1f} MiB", file=sys.stderr, flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
