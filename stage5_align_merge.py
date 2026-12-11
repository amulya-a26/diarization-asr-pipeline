"""
Stage 5 - Joint ASR + Diarization merge (word-level alignment)
===============================================================
Transcribes the WHOLE cleaned recording once with faster-whisper (word
timestamps on), then assigns every word to the speaker whose diarization
segment overlaps it most. Words are grouped into speaker turns.

Why this beats per-segment transcription (stage4_asr.py):
  - Whisper sees full context, so sentences are not chopped at segment edges.
  - Overlapping diarization segments no longer produce duplicated text
    (each word is assigned to exactly ONE speaker).
  - Speaker changes mid-segment are handled at word level.

Output: <base>.joint.json / .txt / .srt  (speaker-labelled, timestamped)
"""
import argparse, json, os

TARGET_SR = 16000


def build_prompt(vocab):
    """Turn 'Laura, Andrew, user interface' into a Whisper prompt that biases
    spelling of names and jargon. Returns None when there is nothing to use."""
    if not vocab:
        return None
    terms = [t.strip() for t in str(vocab).replace("\n", ",").split(",") if t.strip()]
    if not terms:
        return None
    return "Names and terms used in this recording: " + ", ".join(terms) + "."


def transcribe_words(audio_path, model_size="small", device="cpu", compute_type="int8",
                     language=None, beam_size=5, progress_cb=None, vocab=None):
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    # Load audio ourselves (16 kHz mono float32) so faster-whisper never calls
    # its PyAV-based decoder, which breaks on some av versions.
    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segs, info = model.transcribe(audio, language=language, beam_size=beam_size,
                                  initial_prompt=build_prompt(vocab),
                                  word_timestamps=True, vad_filter=True,
                                  vad_parameters=dict(min_silence_duration_ms=300))
    duration = len(audio) / TARGET_SR
    words = []
    for s in segs:
        for w in (s.words or []):
            words.append({"start": float(w.start), "end": float(w.end), "word": w.word.strip()})
        if progress_cb and duration:
            progress_cb(min(1.0, float(s.end) / duration))   # 0..1 through the recording
    return words, info.language


def assign_speakers(words, diar_segments, max_snap=0.5):
    """Give each word the speaker with max time-overlap. If a word falls in a
    gap, snap to the nearest segment within `max_snap` s, else 'UNKNOWN'."""
    segs = sorted(diar_segments, key=lambda s: s["start"])
    out = []
    for w in words:
        best, best_ov = None, 0.0
        for s in segs:
            if s["start"] > w["end"]:
                break
            ov = min(w["end"], s["end"]) - max(w["start"], s["start"])
            if ov > best_ov:
                best, best_ov = s["speaker"], ov
        if best is None:
            mid = (w["start"] + w["end"]) / 2
            d, spk = min(((min(abs(mid - s["start"]), abs(mid - s["end"])), s["speaker"]) for s in segs),
                         default=(1e9, None))
            best = spk if d <= max_snap else "UNKNOWN"
        out.append({**w, "speaker": best})
    return out


def group_turns(words, max_pause=1.5):
    """Merge consecutive same-speaker words into turns (split on long pauses)."""
    turns = []
    for w in words:
        if (turns and turns[-1]["speaker"] == w["speaker"]
                and w["start"] - turns[-1]["end"] <= max_pause):
            t = turns[-1]
            t["end"] = w["end"]; t["text"] += " " + w["word"]
        else:
            turns.append({"start": w["start"], "end": w["end"], "speaker": w["speaker"], "text": w["word"]})
    for t in turns:
        t["start"], t["end"] = round(t["start"], 2), round(t["end"], 2)
    return turns


def _merge_text(a, b):
    return (a + " " + b).strip()


def clean_turns(turns, unk_gap=0.5, join_gap=1.5):
    """Post-process speaker turns:
      A. Words left as UNKNOWN (Whisper timing missed every diarization segment)
         are attached to the following turn (or the previous one).
      B. A 1-2 word fragment from another speaker that interrupts a sentence
         (previous turn has no final . ? !) is folded back into that sentence.
      C. Consecutive turns by the same speaker (short gap) are merged."""
    out, carry = [], None
    for t in turns:
        t = dict(t)
        if t["speaker"] == "UNKNOWN":
            if carry:
                carry["text"] = _merge_text(carry["text"], t["text"]); carry["end"] = t["end"]
            else:
                carry = t
            continue
        if carry:
            if t["start"] - carry["end"] <= unk_gap or not out:
                t["text"] = _merge_text(carry["text"], t["text"]); t["start"] = min(carry["start"], t["start"])
            else:
                out[-1]["text"] = _merge_text(out[-1]["text"], carry["text"]); out[-1]["end"] = carry["end"]
            carry = None
        out.append(t)
    if carry and out:
        out[-1]["text"] = _merge_text(out[-1]["text"], carry["text"]); out[-1]["end"] = carry["end"]

    changed = True
    while changed:
        changed = False
        for i in range(1, len(out) - 1):
            p, c, n = out[i - 1], out[i], out[i + 1]
            if (c["speaker"] != p["speaker"] and p["speaker"] == n["speaker"]
                    and len(c["text"].split()) <= 2
                    and not p["text"].rstrip().endswith((".", "?", "!"))
                    and n["start"] - p["end"] <= join_gap):
                p["text"] = _merge_text(_merge_text(p["text"], c["text"]), n["text"])
                p["end"] = n["end"]
                del out[i:i + 2]
                changed = True
                break

    merged = []
    for t in out:
        if merged and merged[-1]["speaker"] == t["speaker"] and t["start"] - merged[-1]["end"] <= join_gap:
            merged[-1]["text"] = _merge_text(merged[-1]["text"], t["text"]); merged[-1]["end"] = t["end"]
        else:
            merged.append(t)
    return merged


def relabel_by_talk_time(turns):
    """Optional: SPEAKER_00 = who talks most, etc. Makes output stable/readable."""
    tt = {}
    for t in turns:
        tt[t["speaker"]] = tt.get(t["speaker"], 0) + (t["end"] - t["start"])
    order = [s for s, _ in sorted(tt.items(), key=lambda x: -x[1]) if s != "UNKNOWN"]
    m = {s: f"SPEAKER_{i:02d}" for i, s in enumerate(order)}
    for t in turns:
        t["speaker"] = m.get(t["speaker"], t["speaker"])
    return turns


def _ts(t):
    return f"{int(t//3600):02d}:{int(t%3600//60):02d}:{int(t%60):02d},{int(round((t-int(t))*1000)):03d}"


def write_outputs(turns, base, out_dir, meta):
    os.makedirs(out_dir, exist_ok=True)
    jp, tp, sp = (os.path.join(out_dir, f"{base}.joint.{e}") for e in ("json", "txt", "srt"))
    json.dump({**meta, "turns": turns}, open(jp, "w"), indent=2)
    with open(tp, "w", encoding="utf-8") as f:
        for t in turns:
            f.write(f"[{int(t['start']//60):02d}:{t['start']%60:05.2f}] {t['speaker']}: {t['text']}\n")
    with open(sp, "w", encoding="utf-8") as f:
        for i, t in enumerate(turns, 1):
            f.write(f"{i}\n{_ts(t['start'])} --> {_ts(t['end'])}\n{t['speaker']}: {t['text']}\n\n")
    return jp, tp, sp


def run_stage5(audio_path, diar_json, out_dir, model_size="small", device="cpu",
               compute_type="int8", language=None, words=None, progress_cb=None, vocab=None):
    diar = json.load(open(diar_json))["segments"]
    if words is None:
        words, lang = transcribe_words(audio_path, model_size, device, compute_type, language,
                                       progress_cb=progress_cb, vocab=vocab)
    else:
        lang = language
    labelled = assign_speakers(words, diar)
    turns = relabel_by_talk_time(clean_turns(group_turns(labelled)))
    base = os.path.splitext(os.path.basename(audio_path))[0]
    meta = {"source_audio": os.path.abspath(audio_path), "language": lang,
            "num_words": len(words), "num_speakers": len({t["speaker"] for t in turns})}
    return write_outputs(turns, base, out_dir, meta), turns


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Stage 5: word-level ASR + diarization merge")
    p.add_argument("audio"); p.add_argument("diarization_json")
    p.add_argument("-o", "--output-dir", default="stage5_output")
    p.add_argument("--model-size", default="small")
    p.add_argument("--device", default="cpu"); p.add_argument("--compute-type", default="int8")
    p.add_argument("--language", default=None, help="e.g. en (auto-detect if omitted)")
    a = p.parse_args()
    (jp, tp, sp), _ = run_stage5(a.audio, a.diarization_json, a.output_dir, a.model_size,
                                 a.device, a.compute_type, a.language)
    print("JSON ->", jp); print("TXT  ->", tp); print("SRT  ->", sp)
