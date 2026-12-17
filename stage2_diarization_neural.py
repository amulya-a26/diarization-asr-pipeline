
"""
Stage 2 (v2) - Neural Speaker Diarization
==========================================

Drop-in replacement for the MFCC baseline in stage2_diarization.py.

Why this exists:
The MFCC + pitch baseline could not reliably tell four voices apart
in one room on one microphone (measured DER 69% on AMI ES2002a,
mostly speaker confusion).

This version uses two neural models, run through sherpa-onnx
(ONNX runtime, no torch, no account/token needed):

  1. Segmentation:
     pyannote-segmentation-3.0 (ONNX export).
     Finds speech and speaker changes frame by frame, and can output
     overlapping segments when two people talk at once.

  2. Speaker embedding:
     WeSpeaker ResNet34 (trained on VoxCeleb, English).
     Turns each segment into a voice fingerprint.

  3. Clustering:
     Groups fingerprints into speakers.

Models are downloaded automatically from GitHub releases on first run
(~35 MB total) into a `models/` folder next to this script.

Output format is identical to the MFCC version (same JSON keys + RTTM),
so Stage 3 (ASR) runs unchanged on it.

Usage:
    python stage2_diarization_neural.py cleaned.wav -o stage2_output --num-speakers 4
    python stage2_diarization_neural.py cleaned.wav -o stage2_output
"""

import argparse
import json
import os
import tarfile
import urllib.request
from collections import defaultdict

import numpy as np
import soundfile as sf
import sherpa_onnx


TARGET_SR = 16000

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models"
)

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

SEG_URL = (
    f"{BASE}/speaker-segmentation-models/"
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)

EMB_NAME = "wespeaker_en_voxceleb_resnet34_LM.onnx"

# Note: The upstream sherpa-onnx release URL uses this spelling.
EMB_URL = (
    f"{BASE}/speaker-recongition-models/{EMB_NAME}"
)


def _download(url: str, dest: str):
    """Download a model file."""
    print(f"Downloading {os.path.basename(dest)} ...")
    urllib.request.urlretrieve(url, dest)


def ensure_models():
    """
    Download and unpack the two models if they aren't already
    available locally.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    seg_dir = os.path.join(
        MODELS_DIR,
        "sherpa-onnx-pyannote-segmentation-3-0"
    )

    seg_model = os.path.join(seg_dir, "model.onnx")

    if not os.path.exists(seg_model):
        archive = os.path.join(MODELS_DIR, "seg.tar.bz2")

        _download(SEG_URL, archive)

        with tarfile.open(archive, "r:bz2") as t:
            t.extractall(MODELS_DIR)

        os.remove(archive)

    emb_model = os.path.join(MODELS_DIR, EMB_NAME)

    if not os.path.exists(emb_model):
        _download(EMB_URL, emb_model)

    return seg_model, emb_model


def diarize(
    audio: np.ndarray,
    num_speakers: int = None,
    threshold: float = 0.5,
    num_threads: int = 2
):
    """
    Run neural speaker diarization.

    Returns:
        List of dictionaries containing:
        start, end, duration, speaker

    Args:
        num_speakers:
            Exact speaker count if known (most reliable).
            If None, the count is inferred using the clustering threshold.

        threshold:
            Clustering threshold. Higher values generally produce
            fewer speakers.

        num_threads:
            Number of CPU threads used by the models.

    Note:
        Segments from different speakers may overlap in time.
        This represents overlapping speech detected by the
        segmentation model.
    """

    seg_model, emb_model = ensure_models()

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=seg_model
            ),
            num_threads=num_threads,
        ),

        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=emb_model,
            num_threads=num_threads
        ),

        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers if num_speakers else -1,
            threshold=threshold
        ),

        min_duration_on=0.3,
        min_duration_off=0.5,
    )

    sd = sherpa_onnx.OfflineSpeakerDiarization(config)

    if sd.sample_rate != TARGET_SR:
        raise RuntimeError(
            f"Model expects {sd.sample_rate} Hz, "
            f"pipeline uses {TARGET_SR} Hz"
        )

    result = sd.process(audio).sort_by_start_time()

    return [
        {
            "start": round(s.start, 3),
            "end": round(s.end, 3),
            "duration": round(s.end - s.start, 3),
            "speaker": f"SPEAKER_{s.speaker:02d}",
        }
        for s in result
    ]


def write_rttm(segments, uri, path):
    """Write diarization segments in RTTM format."""

    with open(path, "w") as f:
        for s in segments:
            f.write(
                f"SPEAKER {uri} 1 "
                f"{s['start']:.3f} "
                f"{s['duration']:.3f} "
                f"<NA> <NA> "
                f"{s['speaker']} <NA> <NA>\n"
            )


def count_overlap_seconds(segments):
    """Calculate total time during which two or more speakers are active."""

    events = sorted(
        [(s["start"], 1) for s in segments]
        + [(s["end"], -1) for s in segments]
    )

    active = 0
    last_t = 0.0
    overlap = 0.0

    for t, d in events:
        if active >= 2:
            overlap += t - last_t

        active += d
        last_t = t

    return overlap


def run_stage2(
    audio_path,
    output_dir,
    num_speakers=None,
    threshold=0.5,
    num_threads=2
):
    """
    Run Stage 2: Neural Speaker Diarization.

    Input:
        Cleaned 16 kHz mono audio from Stage 1.

    Output:
        Diarization JSON and RTTM files.
    """

    audio, sr = sf.read(audio_path, dtype="float32")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != TARGET_SR:
        raise ValueError(
            f"Expected {TARGET_SR} Hz audio "
            f"(run Stage 1 first); got {sr} Hz"
        )

    segments = diarize(
        audio,
        num_speakers,
        threshold,
        num_threads
    )

    talk = defaultdict(float)

    for s in segments:
        talk[s["speaker"]] += s["duration"]

    base = os.path.splitext(os.path.basename(audio_path))[0]

    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(
        output_dir,
        f"{base}.diarization.json"
    )

    rttm_path = os.path.join(
        output_dir,
        f"{base}.rttm"
    )

    manifest = {
        "source_audio": os.path.abspath(audio_path),

        "method": (
            "sherpa-onnx: pyannote-segmentation-3.0 "
            "+ wespeaker-resnet34"
        ),

        "num_speakers_detected": len(talk),

        "speaker_talk_time_sec": {
            k: round(v, 2)
            for k, v in sorted(talk.items())
        },

        "overlap_speech_sec": round(
            count_overlap_seconds(segments), 2
        ),

        "num_segments": len(segments),

        "segments": segments,
    }

    with open(json_path, "w") as f:
        json.dump(manifest, f, indent=2)

    write_rttm(segments, base, rttm_path)

    manifest["_output_paths"] = {
        "json": json_path,
        "rttm": rttm_path
    }

    return manifest


# Backwards-compatible alias: app.py and run_pipeline.py import this name.
run_stage3 = run_stage2


def main():

    p = argparse.ArgumentParser(
        description="Stage 2: Neural Speaker Diarization"
    )

    p.add_argument(
        "audio",
        help="Cleaned 16 kHz mono WAV from Stage 1"
    )

    p.add_argument(
        "-o",
        "--output-dir",
        default="stage2_output"
    )

    p.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Exact number of speakers, if known (recommended)"
    )

    p.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Clustering threshold used only when speaker count is not given"
    )

    p.add_argument(
        "--num-threads",
        type=int,
        default=2,
        help="CPU threads (raise on a multi-core machine)"
    )

    a = p.parse_args()

    m = run_stage2(
        a.audio,
        a.output_dir,
        a.num_speakers,
        a.threshold,
        a.num_threads
    )

    print(f"Diarization JSON -> {m['_output_paths']['json']}")
    print(f"RTTM file        -> {m['_output_paths']['rttm']}")

    print(
        f"Speakers detected: "
        f"{m['num_speakers_detected']}"
    )

    print(
        f"Overlapping speech: "
        f"{m['overlap_speech_sec']:.1f}s"
    )

    print("Talk time per speaker:")

    for spk, secs in m["speaker_talk_time_sec"].items():
        print(f"  {spk}: {secs:.1f}s")


if __name__ == "__main__":
    main()
