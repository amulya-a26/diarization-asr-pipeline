"""
Stage 3 — ASR (Transcription)
==============================
Joint Speaker Diarization + ASR pipeline.

Responsibility of this stage: given the cleaned audio (Stage 1) and
speaker-labeled segments (Stage 2), transcribe the words spoken in each
segment — producing the final speaker-attributed transcript that is the
whole point of this project ("SPEAKER_00: ...", "SPEAKER_03: ...", etc.).

Implementation approach
------------------------
This transcribes each diarized segment independently (rather than
transcribing the full file once and aligning word-timestamps back to
speakers, as WhisperX does). This is a deliberate simplification:
  - It sidesteps needing a separate forced-alignment library.
  - Since Stage 2's segments already come from VAD-detected speech
    boundaries, each one is already a coherent, silence-bounded chunk of
    audio — a reasonable unit to hand to Whisper directly.
  - The tradeoff: a sentence split across two segments by a short pause
    gets transcribed as two separate pieces rather than one continuous
    one, and per-segment inference is slower than one pass over the whole
    file. Both are acceptable for a Tier 1 baseline; seealso the
    `--merge-gap` option below, which merges same-speaker segments
    separated by a short pause before transcribing, reducing exactly this
    fragmentation.

Engine: faster-whisper (CTranslate2-based Whisper implementation) — no
torch dependency, notably faster and lighter than the original
openai-whisper package for CPU inference.

A note on where this was and wasn't tested
--------------------------------------------
faster-whisper's model weights are hosted on Hugging Face and downloaded
automatically on first use. That download is blocked in the sandbox this
was developed in (huggingface.co is not reachable there), so the actual
transcription step could not be run or verified end-to-end in that
environment. What WAS verified there: the segment-merging logic, output
formatting (JSON/SRT/plain text), and CLI, all using a mock transcription
function standing in for the real model (see `test_mock.py` alongside
this file). The real model should download and run normally on a machine
with unrestricted internet access — faster-whisper's default models are
not gated/license-walled the way pyannote's are, so no account or token
is needed.

Output of Stage 3:
  - A final transcript JSON: [{start, end, speaker, text}, ...]
  - A human-readable plain-text transcript
  - An SRT subtitle file, speaker-labeled
"""

import argparse
import json
import os
from typing import List, Dict, Optional, Callable

import numpy as np
import soundfile as sf
import librosa

TARGET_SR = 16000


# --------------------------------------------------------------------------
# Step 1: Optionally merge same-speaker segments separated by short pauses
# --------------------------------------------------------------------------

def merge_same_speaker_segments(segments: List[Dict], max_gap: float = 0.5) -> List[Dict]:
    """Merge consecutive segments from the same speaker if the gap between
    them is <= max_gap seconds. Reduces sentence fragmentation from Stage
    2's per-VAD-segment granularity before handing chunks to Whisper —
    a short pause mid-sentence shouldn't produce two separate transcribed
    fragments."""
    if not segments:
        return []

    merged = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg["start"] - prev["end"]
        if seg["speaker"] == prev["speaker"] and gap <= max_gap:
            prev["end"] = seg["end"]
            prev["duration"] = round(prev["end"] - prev["start"], 3)
        else:
            merged.append(dict(seg))
    return merged


# --------------------------------------------------------------------------
# Step 2: Transcribe each segment
# --------------------------------------------------------------------------

def make_whisper_transcribe_fn(model_size: str = "base", device: str = "cpu",
                                compute_type: str = "int8") -> Callable[[np.ndarray, int], str]:
    """Build a transcribe(audio_clip, sr) -> str function backed by a real
    faster-whisper model. Imports faster_whisper lazily so this module can
    still be imported/tested (with the mock function) in environments
    where faster_whisper or its model weights aren't available."""
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(clip: np.ndarray, sr: int) -> str:
        if clip.size < sr * 0.05:
            return ""
        segments, _info = model.transcribe(clip, language=None, beam_size=5, vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()

    return transcribe


def transcribe_segments(audio, sr, segments, transcribe_fn):
    """Transcribe each diarized segment, preserving its timing and speaker."""
    out = []
    for i, seg in enumerate(segments, 1):
        start = float(seg["start"])
        end = float(seg["end"])
        if start < 0 or end <= start:
            raise ValueError(
                f"Invalid segment {i}: start={start}, end={end}. "
                "Each segment must have end > start >= 0."
            )

        start_sample = max(0, int(start * sr))
        end_sample = min(len(audio), int(np.ceil(end * sr)))
        clip = audio[start_sample:end_sample] if start_sample < len(audio) else np.array([], dtype=np.float32)
        text = transcribe_fn(clip, sr) if clip.size else ""
        out.append({**seg, "text": text})

        if i % 10 == 0 or i == len(segments):
            print(f"  transcribed {i}/{len(segments)} segments", flush=True)
    return out


# --------------------------------------------------------------------------
# Step 3: Output formats
# --------------------------------------------------------------------------

def write_plain_text(segments: List[Dict], path: str):
    lines = []
    for s in segments:
        if not s["text"]:
            continue
        m, sec = int(s["start"] // 60), s["start"] % 60
        lines.append(f"[{m:02d}:{sec:05.2f}] {s['speaker']}: {s['text']}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _srt_timestamp(t: float) -> str:
    total_ms = max(0, int(round(float(t) * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def write_srt(segments: List[Dict], path: str):
    lines = []
    idx = 1
    for s in segments:
        if not s["text"]:
            continue
        lines.append(str(idx))
        lines.append(f"{_srt_timestamp(s['start'])} --> {_srt_timestamp(s['end'])}")
        lines.append(f"{s['speaker']}: {s['text']}")
        lines.append("")
        idx += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def run_stage3(
    audio_path: str,
    diarization_json_path: str,
    output_dir: str,
    transcribe_fn: Callable[[np.ndarray, int], str],
    merge_gap: float = 0.5,
) -> dict:
    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    with open(diarization_json_path, "r", encoding="utf-8") as f:
        diarization_manifest = json.load(f)

    if not isinstance(diarization_manifest, dict) or "segments" not in diarization_manifest:
        raise ValueError("The diarization JSON must contain a top-level 'segments' list.")

    segments = diarization_manifest["segments"]
    if not isinstance(segments, list):
        raise ValueError("The 'segments' field in the diarization JSON must be a list.")

    required_keys = {"start", "end", "speaker"}
    for index, segment in enumerate(segments, 1):
        if not isinstance(segment, dict) or not required_keys.issubset(segment):
            raise ValueError(
                f"Segment {index} must contain 'start', 'end', and 'speaker'."
            )

    if merge_gap > 0:
        segments = merge_same_speaker_segments(segments, max_gap=merge_gap)

    transcribed = transcribe_segments(audio, sr, segments, transcribe_fn)

    base = os.path.splitext(os.path.basename(audio_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"{base}.transcript.json")
    txt_path = os.path.join(output_dir, f"{base}.transcript.txt")
    srt_path = os.path.join(output_dir, f"{base}.transcript.srt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"source_audio": os.path.abspath(audio_path), "segments": transcribed}, f, indent=2)
    write_plain_text(transcribed, txt_path)
    write_srt(transcribed, srt_path)

    return {
        "num_segments": len(transcribed),
        "num_empty": sum(1 for s in transcribed if not s["text"]),
        "_output_paths": {"json": json_path, "txt": txt_path, "srt": srt_path},
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage 3: ASR transcription of diarized segments")
    parser.add_argument("audio", help="Cleaned audio WAV from Stage 1")
    parser.add_argument("diarization_json", help="Stage 2 diarization.json manifest")
    parser.add_argument("-o", "--output-dir", default="stage3_out")
    parser.add_argument("--model-size", default="base",
                         choices=["tiny", "base", "small", "medium", "large-v3"],
                         help="Whisper model size (bigger = more accurate, slower). 'base' is a good default; "
                              "'small' or 'medium' for better accuracy if your machine can handle it.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--compute-type", default="int8",
                         help="int8 = fastest/lowest memory on CPU; use float16 if running on GPU")
    parser.add_argument("--merge-gap", type=float, default=0.5,
                         help="Merge same-speaker segments separated by up to this many seconds "
                              "before transcribing (reduces sentence fragmentation). 0 disables merging.")
    args = parser.parse_args()

    transcribe_fn = make_whisper_transcribe_fn(args.model_size, args.device, args.compute_type)
    result = run_stage3(args.audio, args.diarization_json, args.output_dir, transcribe_fn, args.merge_gap)

    print(f"Transcript JSON -> {result['_output_paths']['json']}")
    print(f"Transcript TXT  -> {result['_output_paths']['txt']}")
    print(f"Transcript SRT  -> {result['_output_paths']['srt']}")
    print(f"Segments transcribed: {result['num_segments']} ({result['num_empty']} came back empty)")


if __name__ == "__main__":
    main()
