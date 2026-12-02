"""
Stage 2 — Classical Speaker Diarization Baseline
================================================
Assign a speaker label to each speech segment produced by Stage 1.

Method:
    1. Extract MFCC, delta, delta-delta and pitch features per segment.
    2. Cluster segment features using agglomerative clustering.
    3. Assign very short segments to the nearest labelled segment in time.
    4. Save a diarization JSON manifest and an RTTM file.

This is the classical baseline. It is separate from
stage2_diarization_neural.py, which uses Pyannote + WeSpeaker through
sherpa-onnx.

Expected Stage 1 manifest:
    A JSON file containing a top-level "segments" list. Each segment must
    contain "start" and "end" (seconds). "duration" is optional.

Example:
    python stage2_diarization.py ^
        "stage1_out/ES2002a.Mix-Headset.16k.clean.wav" ^
        "stage1_out/ES2002a.Mix-Headset.segments.json" ^
        -o stage2_baseline_out --num-speakers 4
"""

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

import librosa
import numpy as np
import soundfile as sf
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


TARGET_SR = 16000
MIN_RELIABLE_SEGMENT_SEC = 1.0


def _make_agglomerative_model(n_clusters: int):
    """Support both newer and older scikit-learn constructor arguments."""
    try:
        return AgglomerativeClustering(
            n_clusters=n_clusters, metric="cosine", linkage="average"
        )
    except TypeError:
        return AgglomerativeClustering(
            n_clusters=n_clusters, affinity="cosine", linkage="average"
        )


def extract_segment_embedding(
    audio: np.ndarray, sr: int, start: float, end: float
) -> np.ndarray:
    """
    Extract a fixed-length handcrafted feature vector for one speech turn.

    Features: MFCC mean/std, delta mean/std, delta-delta mean/std,
    and pitch (F0) mean/std. Output length is 80.
    """
    start_sample = max(0, int(float(start) * sr))
    end_sample = min(len(audio), int(float(end) * sr))

    if end_sample <= start_sample:
        return np.zeros(80, dtype=np.float32)

    clip = np.asarray(audio[start_sample:end_sample], dtype=np.float32)
    if clip.size < max(1, int(sr * 0.05)):
        return np.zeros(80, dtype=np.float32)

    # Use a valid FFT size for short as well as long segments.
    n_fft = min(512, max(64, 2 ** int(np.floor(np.log2(clip.size)))))
    hop_length = max(1, n_fft // 4)

    mfcc = librosa.feature.mfcc(
        y=clip,
        sr=sr,
        n_mfcc=13,
        n_fft=n_fft,
        hop_length=hop_length,
    )

    # librosa's default delta width is 9. Reduce it for short feature sequences.
    frames = mfcc.shape[1]
    if frames >= 3:
        width = min(9, frames if frames % 2 == 1 else frames - 1)
        delta = librosa.feature.delta(mfcc, width=width, order=1)
        delta2 = librosa.feature.delta(mfcc, width=width, order=2)
    else:
        delta = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)

    stacked = np.vstack([mfcc, delta, delta2])  # 39 x frames
    pooled = np.concatenate(
        [stacked.mean(axis=1), stacked.std(axis=1)]
    )  # 78 values

    try:
        frame_length = min(2048, clip.size)
        frame_length = max(2, frame_length)
        # yin requires an even frame length and a sensible range.
        if frame_length % 2:
            frame_length -= 1

        f0 = librosa.yin(
            clip,
            fmin=librosa.note_to_hz("C2"),
            fmax=min(librosa.note_to_hz("C7"), sr / 2 - 1),
            sr=sr,
            frame_length=frame_length,
        )
        f0 = f0[np.isfinite(f0)]
        f0_feats = np.array(
            [f0.mean(), f0.std()] if f0.size else [0.0, 0.0],
            dtype=np.float32,
        )
    except (ValueError, ZeroDivisionError, FloatingPointError):
        f0_feats = np.array([0.0, 0.0], dtype=np.float32)

    features = np.concatenate([pooled, f0_feats]).astype(np.float32)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def _auto_select_k(
    features: np.ndarray, k_min: int = 2, k_max: int = 8
) -> int:
    """Choose k using silhouette score, with safe handling of small datasets."""
    n_samples = features.shape[0]
    if n_samples <= 1:
        return 1

    lower = max(2, int(k_min))
    upper = min(int(k_max), n_samples - 1)
    if upper < lower:
        return min(n_samples, max(1, lower))

    best_k = lower
    best_score = -1.0

    for k in range(lower, upper + 1):
        try:
            labels = _make_agglomerative_model(k).fit_predict(features)
            if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= n_samples:
                continue
            score = silhouette_score(features, labels, metric="cosine")
            if np.isfinite(score) and score > best_score:
                best_score = float(score)
                best_k = k
        except ValueError:
            # Some k/features combinations cannot produce a valid silhouette.
            continue

    return best_k


def cluster_speakers(
    embeddings: np.ndarray,
    num_speakers: Optional[int] = None,
    min_speakers: int = 2,
    max_speakers: int = 8,
) -> np.ndarray:
    """Cluster feature vectors and return integer labels from 0 to k-1."""
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("No valid segment embeddings were produced.")

    if num_speakers is not None and num_speakers < 1:
        raise ValueError("--num-speakers must be at least 1.")
    if min_speakers < 1 or max_speakers < min_speakers:
        raise ValueError("Require 1 <= min-speakers <= max-speakers.")

    if embeddings.shape[0] == 1:
        return np.zeros(1, dtype=int)

    scaled = StandardScaler().fit_transform(embeddings)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)

    if num_speakers is not None:
        k = int(num_speakers)
    else:
        k = _auto_select_k(scaled, min_speakers, max_speakers)

    # Cannot create more clusters than there are samples.
    k = min(max(1, k), scaled.shape[0])

    if k == 1:
        return np.zeros(scaled.shape[0], dtype=int)

    return _make_agglomerative_model(k).fit_predict(scaled)


def diarize(
    audio: np.ndarray,
    sr: int,
    segments: List[Dict],
    num_speakers: Optional[int] = None,
    min_speakers: int = 2,
    max_speakers: int = 8,
) -> List[Dict]:
    """
    Label Stage 1 speech segments with speaker IDs.

    Segments shorter than MIN_RELIABLE_SEGMENT_SEC are not used to fit
    clustering when longer segments are available. They are assigned to
    the closest labelled temporal neighbour.
    """
    if not segments:
        return []

    normalized_segments = []
    for index, segment in enumerate(segments):
        if "start" not in segment or "end" not in segment:
            raise ValueError(
                f"Stage 1 segment {index} must contain 'start' and 'end'."
            )

        start = float(segment["start"])
        end = float(segment["end"])
        if start < 0 or end <= start or end > len(audio) / sr + 0.1:
            raise ValueError(
                f"Invalid timestamps in Stage 1 segment {index}: "
                f"start={start}, end={end}."
            )

        item = dict(segment)
        item["start"] = start
        item["end"] = end
        item["duration"] = float(item.get("duration", end - start))
        normalized_segments.append(item)

    # The nearest-neighbour assignment below assumes chronological ordering.
    normalized_segments.sort(key=lambda item: (item["start"], item["end"]))

    reliable_idx = [
        i for i, seg in enumerate(normalized_segments)
        if seg["duration"] >= MIN_RELIABLE_SEGMENT_SEC
    ]
    short_idx = [
        i for i, seg in enumerate(normalized_segments)
        if seg["duration"] < MIN_RELIABLE_SEGMENT_SEC
    ]

    labels = [None] * len(normalized_segments)

    fit_indices = reliable_idx if reliable_idx else list(range(len(normalized_segments)))
    embeddings = np.stack([
        extract_segment_embedding(
            audio,
            sr,
            normalized_segments[i]["start"],
            normalized_segments[i]["end"],
        )
        for i in fit_indices
    ])

    cluster_labels = cluster_speakers(
        embeddings,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    for index, label in zip(fit_indices, cluster_labels):
        labels[index] = int(label)

    # Assign short fragments to the closest labelled segment in time.
    for i in short_idx if reliable_idx else []:
        candidates = []

        left = i - 1
        while left >= 0 and labels[left] is None:
            left -= 1
        if left >= 0:
            gap = max(
                0.0,
                normalized_segments[i]["start"] - normalized_segments[left]["end"],
            )
            candidates.append((gap, labels[left]))

        right = i + 1
        while right < len(labels) and labels[right] is None:
            right += 1
        if right < len(labels):
            gap = max(
                0.0,
                normalized_segments[right]["start"] - normalized_segments[i]["end"],
            )
            candidates.append((gap, labels[right]))

        labels[i] = min(candidates, key=lambda pair: pair[0])[1] if candidates else 0

    labelled_segments = []
    for segment, label in zip(normalized_segments, labels):
        labelled_segments.append({
            **segment,
            "speaker": f"SPEAKER_{int(label):02d}",
        })

    return labelled_segments


def write_rttm(segments: List[Dict], uri: str, path: str) -> None:
    """Write diarization turns in NIST RTTM format."""
    with open(path, "w", encoding="utf-8") as file:
        for segment in segments:
            duration = float(segment["end"]) - float(segment["start"])
            if duration <= 0:
                continue
            file.write(
                f"SPEAKER {uri} 1 "
                f"{float(segment['start']):.3f} "
                f"{duration:.3f} <NA> <NA> "
                f"{segment['speaker']} <NA> <NA>\n"
            )


def run_stage2(
    audio_path: str,
    segments_manifest_path: str,
    output_dir: str,
    num_speakers: Optional[int] = None,
    min_speakers: int = 2,
    max_speakers: int = 8,
) -> dict:
    """Run the classical Stage 2 baseline and save JSON + RTTM outputs."""
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not os.path.isfile(segments_manifest_path):
        raise FileNotFoundError(
            f"Stage 1 segments manifest not found: {segments_manifest_path}"
        )

    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != TARGET_SR:
        audio = librosa.resample(
            audio, orig_sr=sr, target_sr=TARGET_SR
        ).astype(np.float32)
        sr = TARGET_SR

    with open(segments_manifest_path, "r", encoding="utf-8") as file:
        stage1_manifest = json.load(file)

    if "segments" not in stage1_manifest:
        raise ValueError(
            "The Stage 1 JSON must contain a top-level 'segments' list."
        )
    segments = stage1_manifest["segments"]
    if not isinstance(segments, list):
        raise ValueError("The 'segments' field in the Stage 1 JSON must be a list.")

    labelled_segments = diarize(
        audio,
        sr,
        segments,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    speaker_talk_time = defaultdict(float)
    for segment in labelled_segments:
        speaker_talk_time[segment["speaker"]] += segment["duration"]

    base = os.path.splitext(os.path.basename(audio_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"{base}.diarization.json")
    rttm_path = os.path.join(output_dir, f"{base}.rttm")

    manifest = {
        "source_audio": os.path.abspath(audio_path),
        "method": "classical MFCC + delta + delta-delta + pitch + agglomerative clustering",
        "num_speakers_detected": len(speaker_talk_time),
        "speaker_talk_time_sec": {
            speaker: round(seconds, 2)
            for speaker, seconds in sorted(speaker_talk_time.items())
        },
        "num_segments": len(labelled_segments),
        "segments": labelled_segments,
        "_output_paths": {
            "json": json_path,
            "rttm": rttm_path,
        },
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    write_rttm(labelled_segments, base, rttm_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2: Classical MFCC speaker diarization baseline"
    )
    parser.add_argument("audio", help="Cleaned audio WAV produced by Stage 1")
    parser.add_argument(
        "segments",
        help="Stage 1 JSON manifest containing the speech segments",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="stage2_baseline_out",
        help="Output directory (default: stage2_baseline_out)",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Known number of speakers; otherwise estimate using silhouette score",
    )
    parser.add_argument("--min-speakers", type=int, default=2)
    parser.add_argument("--max-speakers", type=int, default=8)
    args = parser.parse_args()

    manifest = run_stage2(
        args.audio,
        args.segments,
        args.output_dir,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    print(f"Diarization JSON -> {manifest['_output_paths']['json']}")
    print(f"RTTM file        -> {manifest['_output_paths']['rttm']}")
    print(f"Speakers detected: {manifest['num_speakers_detected']}")
    print("Talk time per speaker:")
    for speaker, seconds in manifest["speaker_talk_time_sec"].items():
        print(f"  {speaker}: {seconds:.1f}s")


if __name__ == "__main__":
    main()
