"""
Stage 1 — Pre-processing
Joint Speaker Diarization + ASR Pipeline.

Responsibilities:
1. Convert input audio to mono and resample it to 16 kHz.
2. Reduce background noise using a custom spectral-gating algorithm.
3. Detect speech regions using WebRTC Voice Activity Detection (VAD).
4. Generate timestamps for detected speech segments.

Outputs:
1. A cleaned, resampled 16 kHz mono WAV file.
2. A JSON file containing speech segment timestamps and metadata.

Note:
The original recording is not physically split into speech-only audio.
Speech regions are identified through timestamps in the JSON file.
"""
import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import List

import numpy as np
import soundfile as sf
import librosa
from scipy.signal import stft, istft
import webrtcvad

TARGET_SR = 16000


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class SpeechSegment:
    start: float   # seconds
    end: float     # seconds

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


# --------------------------------------------------------------------------
# Step 1: Load + resample to 16kHz mono
# --------------------------------------------------------------------------

def load_and_resample(input_path: str, target_sr: int = TARGET_SR) -> np.ndarray:
    """Load any audio file librosa/soundfile can read, downmix to mono,
    and resample to `target_sr`. Returns float32 samples in [-1, 1]."""
    audio, sr = librosa.load(input_path, sr=None, mono=True)  # mono downmix, keep native sr
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    audio = audio.astype(np.float32)
    # guard against clipping introduced by resampling
    peak = np.max(np.abs(audio)) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio


# --------------------------------------------------------------------------
# Step 2: Denoise
# --------------------------------------------------------------------------

def _smooth(mask: np.ndarray, freq_smooth: int = 3, time_smooth: int = 5) -> np.ndarray:
    """Cheap moving-average smoothing over frequency and time axes so the
    gate doesn't create audible musical-noise artifacts at bin edges."""
    if freq_smooth > 1:
        kernel = np.ones(freq_smooth) / freq_smooth
        mask = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=mask)
    if time_smooth > 1:
        kernel = np.ones(time_smooth) / time_smooth
        mask = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=1, arr=mask)
    return mask


def _denoise_chunk(
    audio: np.ndarray,
    sr: int,
    noise_clip_seconds: float,
    prop_decrease: float,
    n_std_thresh: float,
    stationary: bool,
) -> np.ndarray:
    """Core spectral-gate denoise algorithm, applied to a single chunk of
    audio that comfortably fits in memory. See `denoise()` for the full
    algorithm description; this is the same logic, factored out so it can
    be called once per chunk by the memory-safe wrapper below."""
    nperseg = 512
    noverlap = nperseg - nperseg // 4  # 75% overlap
    f, t_bins, Z = stft(audio, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag, phase = np.abs(Z), np.angle(Z)

    if stationary:
        n_noise_frames = max(1, int(noise_clip_seconds * sr / (nperseg - noverlap)))
        n_noise_frames = min(n_noise_frames, mag.shape[1])
        noise_mag = mag[:, :n_noise_frames]
    else:
        frame_energy = mag.mean(axis=0)
        n_quiet = max(1, int(0.10 * mag.shape[1]))
        quiet_idx = np.argsort(frame_energy)[:n_quiet]
        noise_mag = mag[:, quiet_idx]

    noise_mean = noise_mag.mean(axis=1, keepdims=True)
    noise_std = noise_mag.std(axis=1, keepdims=True)
    threshold = noise_mean + n_std_thresh * noise_std

    above = (mag > threshold).astype(np.float32)
    gate = above + (1 - above) * (1 - prop_decrease)
    gate = _smooth(gate)
    gate = np.clip(gate, 0.0, 1.0)

    mag_clean = mag * gate
    Z_clean = mag_clean * np.exp(1j * phase)
    _, audio_clean = istft(Z_clean, fs=sr, nperseg=nperseg, noverlap=noverlap)

    if len(audio_clean) < len(audio):
        audio_clean = np.pad(audio_clean, (0, len(audio) - len(audio_clean)))
    else:
        audio_clean = audio_clean[: len(audio)]

    return audio_clean.astype(np.float32)


def denoise(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    noise_clip_seconds: float = 0.5,
    prop_decrease: float = 0.75,
    n_std_thresh: float = 1.5,
    stationary: bool = None,
    chunk_seconds: float = 30.0,
    overlap_seconds: float = 1.0,
) -> np.ndarray:
    """Spectral-gating noise reduction (self-contained, numpy/scipy only —
    no torch dependency).

    Algorithm (classic spectral gate, à la Sainburg's noisereduce v1):
      1. STFT the signal.
      2. Estimate a per-frequency-bin noise floor (mean + n_std_thresh * std
         of magnitude) either from the first `noise_clip_seconds` of audio
         (stationary noise assumption) or from the quietest 10% of frames
         (adaptive, better for intermittent noise).
      3. Build a soft gate: bins above the noise floor pass through, bins
         below are attenuated by `prop_decrease`.
      4. Smooth the gate slightly across time/frequency to avoid musical
         noise, then reconstruct via inverse STFT using the original phase.

    Memory safety: a single STFT over an entire long recording (e.g. a
    60-minute meeting) requires several GB of RAM — enough to get the
    process killed by the OS on a memory-constrained machine. To avoid
    that, audio longer than ~1.5x `chunk_seconds` is processed in
    overlapping chunks (each denoised independently via `_denoise_chunk`),
    then stitched back together with a linear crossfade over the overlap
    region so there's no audible click or discontinuity at chunk
    boundaries. Memory use is therefore bounded by `chunk_seconds`
    regardless of total file length — a 90-second clip and a 3-hour
    recording use the same peak memory.

    Parameters
    ----------
    prop_decrease : how much to attenuate detected noise, 0 = no reduction,
                    1 = full gating (all noise-hypothesis bins to ~zero)
    n_std_thresh  : number of standard deviations above the noise mean a
                    bin must exceed to be treated as signal, not noise
    stationary    : force stationary/adaptive noise estimation; None = auto
                    (stationary if the clip is long enough to have a clean
                    leading silence, else adaptive)
    chunk_seconds : size of each processing chunk, in seconds
    overlap_seconds : overlap between consecutive chunks, in seconds, used
                      for the crossfade stitch
    """
    if audio.size == 0:
        return audio

    if stationary is None:
        stationary = audio.size > int(noise_clip_seconds * sr) * 4

    chunk_len = int(chunk_seconds * sr)
    overlap_len = int(overlap_seconds * sr)

    # Small enough to fit comfortably in memory as a single STFT — skip the
    # chunking machinery entirely and denoise it in one pass.
    if audio.size <= chunk_len * 1.5:
        audio_clean = _denoise_chunk(audio, sr, noise_clip_seconds, prop_decrease,
                                      n_std_thresh, stationary)
    else:
        hop = chunk_len - overlap_len
        output = np.zeros_like(audio, dtype=np.float32)
        weight = np.zeros_like(audio, dtype=np.float32)
        fade = np.linspace(0.0, 1.0, overlap_len, dtype=np.float32) if overlap_len > 0 else np.array([])

        pos = 0
        while pos < audio.size:
            end = min(pos + chunk_len, audio.size)
            chunk = audio[pos:end]
            cleaned_chunk = _denoise_chunk(chunk, sr, noise_clip_seconds, prop_decrease,
                                            n_std_thresh, stationary)

            # crossfade weights: ramp up at the start of this chunk if it
            # overlaps the previous one, ramp down at the end if another
            # chunk follows — this is what makes the seam inaudible.
            w = np.ones(len(chunk), dtype=np.float32)
            if pos > 0 and overlap_len > 0:
                n = min(overlap_len, len(w))
                w[:n] = fade[:n]
            if end < audio.size and overlap_len > 0:
                n = min(overlap_len, len(w))
                w[-n:] = fade[::-1][:n]

            output[pos:end] += cleaned_chunk * w
            weight[pos:end] += w

            if end == audio.size:
                break
            pos += hop

        weight[weight == 0] = 1.0  # guard divide-by-zero (shouldn't happen, but be safe)
        audio_clean = (output / weight).astype(np.float32)

    peak = np.max(np.abs(audio_clean)) if audio_clean.size else 0.0
    if peak > 1.0:
        audio_clean = audio_clean / peak

    return audio_clean.astype(np.float32)


# --------------------------------------------------------------------------
# Step 3: Voice Activity Detection (webrtcvad backend)
# --------------------------------------------------------------------------

def _float_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    ints = (clipped * 32767.0).astype(np.int16)
    return ints.tobytes()


def detect_speech_segments(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    aggressiveness: int = 2,
    frame_ms: int = 30,
    min_speech_ms: int = 200,
    max_silence_gap_ms: int = 200,
    padding_ms: int = 100,
) -> List[SpeechSegment]:
    """Frame-level VAD using WebRTC's VAD, then merge frames into segments.

    Parameters
    ----------
    aggressiveness : 0-3, higher = more aggressive at filtering out non-speech
    frame_ms       : must be 10, 20, or 30 (webrtcvad constraint)
    min_speech_ms  : discard speech segments shorter than this (likely clicks/noise)
    max_silence_gap_ms : bridge two speech segments if the silence between
                          them is shorter than this (avoids chopping a
                          sentence into fragments on short pauses)
    padding_ms     : expand each kept segment by this much on both sides so
                      word onsets/offsets aren't clipped
    """
    assert frame_ms in (10, 20, 30), "webrtcvad only supports 10/20/30ms frames"
    vad = webrtcvad.Vad(aggressiveness)

    pcm = _float_to_pcm16_bytes(audio)
    bytes_per_sample = 2
    frame_len = int(sr * frame_ms / 1000)
    frame_bytes = frame_len * bytes_per_sample

    flags = []
    n_frames = len(pcm) // frame_bytes
    for i in range(n_frames):
        chunk = pcm[i * frame_bytes: (i + 1) * frame_bytes]
        if len(chunk) < frame_bytes:
            break
        is_speech = vad.is_speech(chunk, sr)
        flags.append(is_speech)

    # merge consecutive speech frames into raw segments
    raw_segments = []
    seg_start = None
    for i, is_speech in enumerate(flags):
        t = i * frame_ms / 1000.0
        if is_speech and seg_start is None:
            seg_start = t
        elif not is_speech and seg_start is not None:
            raw_segments.append((seg_start, t))
            seg_start = None
    if seg_start is not None:
        raw_segments.append((seg_start, len(flags) * frame_ms / 1000.0))

    if not raw_segments:
        return []

    # bridge segments separated by short silence gaps
    bridged = [list(raw_segments[0])]
    for start, end in raw_segments[1:]:
        prev_start, prev_end = bridged[-1]
        gap_ms = (start - prev_end) * 1000
        if gap_ms <= max_silence_gap_ms:
            bridged[-1][1] = end
        else:
            bridged.append([start, end])

    # apply padding, clip to audio bounds, drop too-short segments
    duration = len(audio) / sr
    pad = padding_ms / 1000.0
    final = []
    for start, end in bridged:
        start = max(0.0, start - pad)
        end = min(duration, end + pad)
        if (end - start) * 1000 >= min_speech_ms:
            final.append(SpeechSegment(round(start, 3), round(end, 3)))

    return final


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def run_stage1(
    input_path: str,
    output_audio_path: str,
    output_segments_path: str,
    skip_denoise: bool = False,
    vad_aggressiveness: int = 2,
) -> dict:
    audio = load_and_resample(input_path, TARGET_SR)
    original_duration = len(audio) / TARGET_SR

    if not skip_denoise:
        audio = denoise(audio, TARGET_SR)

    segments = detect_speech_segments(audio, TARGET_SR, aggressiveness=vad_aggressiveness)

    os.makedirs(os.path.dirname(output_audio_path) or ".", exist_ok=True)
    sf.write(output_audio_path, audio, TARGET_SR, subtype="PCM_16")

    speech_seconds = sum(s.duration for s in segments)
    manifest = {
        "source_file": os.path.abspath(input_path),
        "processed_file": os.path.abspath(output_audio_path),
        "sample_rate": TARGET_SR,
        "original_duration_sec": round(original_duration, 3),
        "speech_duration_sec": round(speech_seconds, 3),
        "speech_ratio": round(speech_seconds / original_duration, 3) if original_duration else 0.0,
        "num_segments": len(segments),
        "segments": [{**asdict(s), "duration": s.duration} for s in segments],
    }
    with open(output_segments_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage 1: audio pre-processing (resample, denoise, VAD)")
    parser.add_argument("input", help="Path to input audio file (any format librosa can read)")
    parser.add_argument("-o", "--output-dir", default="stage1_out", help="Directory to write outputs")
    parser.add_argument("--skip-denoise", action="store_true", help="Skip the denoising step")
    parser.add_argument("--vad-aggressiveness", type=int, default=2, choices=[0, 1, 2, 3],
                         help="WebRTC VAD aggressiveness (0=lenient ... 3=aggressive)")
    args = parser.parse_args()

    base = os.path.splitext(os.path.basename(args.input))[0]
    output_audio_path = os.path.join(args.output_dir, f"{base}.16k.clean.wav")
    output_segments_path = os.path.join(args.output_dir, f"{base}.segments.json")

    manifest = run_stage1(
        args.input,
        output_audio_path,
        output_segments_path,
        skip_denoise=args.skip_denoise,
        vad_aggressiveness=args.vad_aggressiveness,
    )

    print(f"Processed audio -> {output_audio_path}")
    print(f"Segment manifest -> {output_segments_path}")
    print(f"Original duration : {manifest['original_duration_sec']}s")
    print(f"Speech duration    : {manifest['speech_duration_sec']}s "
          f"({manifest['speech_ratio'] * 100:.1f}% of total)")
    print(f"Speech segments    : {manifest['num_segments']}")


if __name__ == "__main__":
    main()
