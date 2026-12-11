"""
End-to-end pipeline: audio -> preprocess/VAD -> neural diarization -> ASR -> merged transcript
Usage:
    python run_pipeline.py meeting.wav --num-speakers 4 --model-size small
    python run_pipeline.py meeting.wav --reference ref.rttm      # also prints DER
"""
import argparse, os, time


def main():
    p = argparse.ArgumentParser(description="Joint Speaker Diarization + ASR pipeline")
    p.add_argument("audio")
    p.add_argument("-o", "--output-dir", default="pipeline_output")
    p.add_argument("--num-speakers", type=int, default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--model-size", default="small", choices=["tiny", "base", "small", "medium", "large-v3"])
    p.add_argument("--device", default="cpu"); p.add_argument("--compute-type", default="int8")
    p.add_argument("--language", default=None)
    p.add_argument("--skip-denoise", action="store_true")
    p.add_argument("--reference", default=None, help="Reference RTTM to score DER (optional)")
    a = p.parse_args()

    from stage1_preprocessing import run_stage1
    from stage2_diarization_neural import run_stage3
    from stage5_align_merge import run_stage5

    base = os.path.splitext(os.path.basename(a.audio))[0]
    d1, d2, d5 = (os.path.join(a.output_dir, x) for x in ("stage1", "stage2", "stage5"))
    clean = os.path.join(d1, f"{base}.16k.clean.wav")
    t0 = time.time()

    print("[1/3] Pre-processing (resample, denoise, VAD)...")
    run_stage1(a.audio, clean, os.path.join(d1, f"{base}.segments.json"), skip_denoise=a.skip_denoise)

    print("[2/3] Speaker diarization (pyannote-seg-3.0 + WeSpeaker)...")
    m = run_stage3(clean, d2, a.num_speakers, a.threshold)
    print(f"      speakers: {m['num_speakers_detected']}, overlap: {m['overlap_speech_sec']}s")

    if a.reference:
        from score_der import load_rttm, score
        print("      DER:", score(load_rttm(a.reference), load_rttm(m["_output_paths"]["rttm"])))

    print("[3/3] Faster-Whisper ASR + speaker merge...")
    (jp, tp, sp), _ = run_stage5(clean, m["_output_paths"]["json"], d5, a.model_size,
                                 a.device, a.compute_type, a.language)
    print(f"Done in {time.time()-t0:.0f}s\n  {tp}\n  {sp}\n  {jp}")


if __name__ == "__main__":
    main()
