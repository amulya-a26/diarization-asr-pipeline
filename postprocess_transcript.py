"""
Clean an existing transcript WITHOUT re-running Whisper.
Fixes UNKNOWN words and mid-sentence speaker splits in <base>.joint.json.

Usage:
    python postprocess_transcript.py pipeline_output/stage5/ES2002a.Mix-Headset.16k.clean.joint.json
Writes <base>.final.joint.txt / .srt / .json next to the input.
"""
import json, os, sys
from stage5_align_merge import clean_turns, write_outputs

src = sys.argv[1]
data = json.load(open(src, encoding="utf-8"))
before = len(data["turns"])
turns = clean_turns(data["turns"])
meta = {k: v for k, v in data.items() if k != "turns"}
base = os.path.basename(src).replace(".joint.json", "") + ".final"
paths = write_outputs(turns, base, os.path.dirname(src) or ".", meta)
unk = sum(t["speaker"] == "UNKNOWN" for t in turns)
print(f"turns: {before} -> {len(turns)}  (UNKNOWN left: {unk})")
for p in paths:
    print("->", p)
