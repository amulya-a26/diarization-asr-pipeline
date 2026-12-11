"""Score a diarization result against reference RTTM using Diarization Error Rate (DER).

DER = (missed speech + false alarm + speaker confusion) / total reference speech.
Lower is better. Speaker names don't need to match: the optimal 1-to-1 mapping
between hypothesis and reference speakers is found automatically.

Usage: python score_der.py reference.rttm hypothesis.json_or_rttm [--collar 0.25]
"""
import argparse, json
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate


def load_rttm(path):
    ann = Annotation()
    for line in open(path):
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            st, d = float(p[3]), float(p[4])
            ann[Segment(st, st + d)] = p[7]
    return ann


def load_json(path):
    m = json.load(open(path))
    segs = m["segments"] if isinstance(m, dict) else m
    ann = Annotation()
    for s in segs:
        ann[Segment(s["start"], s["end"])] = s["speaker"]
    return ann


def score(ref, hyp, collar=0.25, window=None):
    """Score DER inside `window` (start, end) if given, else the reference's own extent."""
    from pyannote.core import Timeline
    region = Segment(*window) if window else ref.get_timeline().extent()
    uem = Timeline([region])
    ref, hyp = ref.crop(uem), hyp.crop(uem)
    metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    d = metric(ref, hyp, uem=uem, detailed=True)
    total = d["total"]
    return {
        "DER_%": round(100 * d["diarization error rate"], 1),
        "missed_%": round(100 * d["missed detection"] / total, 1),
        "false_alarm_%": round(100 * d["false alarm"] / total, 1),
        "confusion_%": round(100 * d["confusion"] / total, 1),
        "ref_speech_sec": round(total, 1),
        "scored_region": (round(region.start, 1), round(region.end, 1)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reference"); ap.add_argument("hypothesis")
    ap.add_argument("--collar", type=float, default=0.25)
    ap.add_argument("--window", type=float, nargs=2, default=None, metavar=("START","END"))
    a = ap.parse_args()
    ref = load_rttm(a.reference)
    hyp = load_rttm(a.hypothesis) if a.hypothesis.endswith(".rttm") else load_json(a.hypothesis)
    for k, v in score(ref, hyp, a.collar, tuple(a.window) if a.window else None).items():
        print(f"{k:>16}: {v}")
