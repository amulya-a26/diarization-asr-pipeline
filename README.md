# Who said what: speaker diarization + transcription

Upload a meeting or interview recording and get a transcript where **every line is tagged to a speaker**, with a clickable timeline, search, editing, meeting analytics and exports (.txt, .srt, .json).

```
audio -> Stage 1 (resample, denoise, VAD)
      -> Stage 2 (pyannote-segmentation-3.0 + WeSpeaker ResNet34 diarization)
      -> Stage 3 (Faster-Whisper word timestamps + speaker merge)
      -> speaker-labelled, timestamped transcript
```

Backend: Python, Flask, gunicorn, sherpa-onnx, faster-whisper. Frontend: one static HTML file. No database. See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the full picture and **[DEPLOY.md](DEPLOY.md)** to put it online.

## Results (AMI ES2002a, 4 speakers, collar 0.25 s)

| System | DER | Missed | False alarm | Confusion |
|---|---|---|---|---|
| MFCC + pitch baseline (`stage2_diarization.py`) | 68.4% | 13.4% | 10.2% | 44.8% |
| Neural: pyannote-seg + WeSpeaker | **10.4%** | 6.1% | 2.4% | 1.9% |

DER = (missed speech + false alarm + speaker confusion) / reference speech. Lower is better.

## Features

* Drag-and-drop upload, live progress through the three stages
* Speaker timeline (click to seek), synced playback, search, hide a speaker
* **Meeting insights**: talk share, words per minute, speaker changes, reply gap, longest turn, who-speaks-after-whom matrix, most used words
* **Edit any line** and **rename speakers**; saved on the server and used in all exports
* **Words to expect** (names, jargon) to improve spelling
* **Reference RTTM** upload to compute DER right in the UI
* **Re-run** the same audio with other settings and compare
* History of past transcripts; optional password and auto-delete for public deployments

## Quick start

```bash
pip install -r requirements.txt
python app.py            # opens http://127.0.0.1:5000
```
Diarization models (~35 MB) and Whisper weights download on first use. For mp3/m4a/mp4 uploads install `ffmpeg`.

Command line:
```bash
python run_pipeline.py ES2002a.Mix-Headset.wav --num-speakers 4 --model-size small --reference ES2002a_reference.rttm
```
Outputs go to `pipeline_output/stage5/` as `.txt`, `.srt` and `.json`.

Run stages individually:
```bash
python stage1_preprocessing.py in.wav -o stage1_out
python stage2_diarization_neural.py stage1_out/in.16k.clean.wav -o stage2_out --num-speakers 4
python stage5_align_merge.py stage1_out/in.16k.clean.wav stage2_out/in.16k.clean.diarization.json -o stage5_out
python score_der.py reference.rttm stage2_out/in.16k.clean.rttm
```

## Docker

```bash
docker build -t who-said-what .
docker run -p 7860:7860 -v wsw-data:/app/data -e APP_PASSWORD=choose-one who-said-what
```

## Tests

```bash
pip install pytest && pytest -q
```

## Dataset

AMI Meeting Corpus, recording `ES2002a.Mix-Headset.wav` (about 21 minutes, 4 speakers, remote-control design kickoff meeting). Not included because of its size: https://groups.inf.ed.ac.uk/ami/corpus/

## Notes

* `stage3_asr.py` (per-segment ASR) is kept as a baseline. The final method, `stage5_align_merge.py`, assigns each word to exactly one speaker, so overlapping speech does not duplicate text and sentences are not cut.
* Without `--num-speakers` the speaker count is inferred from `--threshold` (higher = fewer speakers).
