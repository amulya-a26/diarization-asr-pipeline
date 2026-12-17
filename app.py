"""
Backend for the Joint Speaker Diarization + ASR pipeline.

    python app.py            ->  opens http://127.0.0.1:5000

Endpoints
    POST   /api/jobs                 upload audio + options, starts a job
    GET    /api/jobs                 list earlier jobs
    GET    /api/jobs/<id>            status / progress of one job
    GET    /api/jobs/<id>/result     speaker-labelled transcript (when done)
    GET    /api/jobs/<id>/audio      the uploaded audio (supports seeking)
    DELETE /api/jobs/<id>            remove a job and its files

    POST   /api/jobs/<id>/rerun      same audio, different settings
    GET    /api/jobs/<id>/edits      saved speaker names + corrected lines
    PUT    /api/jobs/<id>/edits      save speaker names + corrected lines
    GET    /api/config               what this server allows (models, limits)
    GET    /api/health               liveness probe for hosting platforms

Jobs run one at a time in a background thread (the pipeline is CPU heavy).
Everything is stored on disk under DATA_DIR/jobs/<id>/, so history survives restarts.

Environment variables (all optional)
    PORT / HOST          bind address (default 127.0.0.1:5000; the Docker image uses 0.0.0.0)
    DATA_DIR             where jobs are stored (default ./jobs's parent; mount a volume here)
    APP_PASSWORD         if set, the whole site asks for this password (user name: anything)
    ALLOWED_MODELS       comma list, e.g. "tiny,base,small" to stop visitors picking "medium"
    MAX_UPLOAD_MB        upload limit (default 200)
    JOB_TTL_HOURS        auto-delete jobs older than this (default 0 = keep forever)
"""
import json
import os
import shutil
import sys
import threading
import time
import traceback
import uuid
import hmac

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)                      # the stage*.py files live next to this file
DATA_DIR = os.environ.get("DATA_DIR", BASE)
JOBS_DIR = os.path.join(DATA_DIR, "jobs")
STATIC_DIR = os.path.join(BASE, "static")
ALLOWED_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mp4", ".aac", ".webm"}
ALL_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
_allowed = [m.strip() for m in os.environ.get("ALLOWED_MODELS", "").split(",") if m.strip()]
MODEL_SIZES = {m for m in ALL_MODELS if not _allowed or m in _allowed}
MAX_VOCAB = 300                                       # characters of "words to expect"
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 200))
JOB_TTL_HOURS = float(os.environ.get("JOB_TTL_HOURS", 0))
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")

os.makedirs(JOBS_DIR, exist_ok=True)
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 ** 2

JOBS = {}
JOBS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()                           # one pipeline at a time

PUBLIC_FIELDS = ["id", "filename", "status", "stage", "stage_name", "progress", "message",
                 "created", "started", "finished", "options", "error", "summary"]


# ---------------------------------------------------------------- helpers
def job_dir(jid):
    return os.path.join(JOBS_DIR, jid)


def save_job(job):
    with open(os.path.join(job_dir(job["id"]), "job.json"), "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)


def update(job, save=True, **fields):
    with JOBS_LOCK:
        job.update(fields)
        if save:
            save_job(job)


def public(job):
    d = {k: job.get(k) for k in PUBLIC_FIELDS}
    if job.get("started"):
        d["elapsed"] = round((job.get("finished") or time.time()) - job["started"], 1)
    else:
        d["elapsed"] = 0
    return d


def get_job_or_404(jid):
    job = JOBS.get(jid)
    if not job:
        abort(404, description="Transcript not found.")
    return job


def load_jobs():
    for jid in os.listdir(JOBS_DIR):
        p = os.path.join(JOBS_DIR, jid, "job.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                job = json.load(f)
        except Exception:
            continue
        if job.get("status") in ("queued", "running"):
            job.update(status="error", finished=time.time(),
                       error="The app was closed while this transcript was being made. Upload the file again.")
            with open(p, "w", encoding="utf-8") as f:
                json.dump(job, f, indent=2)
        JOBS[job["id"]] = job


def friendly_error(exc):
    name = type(exc).__name__
    text = str(exc)
    if "NoBackend" in name or "ffmpeg" in text.lower():
        return "This audio format could not be read. Convert it to WAV or MP3 and try again."
    if isinstance(exc, ImportError):
        return f"A required package is missing: {text}. Run: pip install -r requirements.txt"
    return text or name


def build_result(turns, duration, language, overlap_sec):
    stats = {}
    for t in turns:
        s = stats.setdefault(t["speaker"], {"id": t["speaker"], "talk_time": 0.0, "words": 0, "turns": 0})
        s["talk_time"] += max(0.0, t["end"] - t["start"])
        s["words"] += len(t["text"].split())
        s["turns"] += 1
    total = sum(s["talk_time"] for s in stats.values()) or 1.0
    speakers = sorted(stats.values(), key=lambda s: s["id"])
    for s in speakers:
        s["share"] = round(s["talk_time"] / total, 4)
        s["talk_time"] = round(s["talk_time"], 2)
    return {"duration": duration, "language": language, "overlap_sec": overlap_sec,
            "speakers": speakers, "turns": turns}


def parse_options(form):
    """Validate the settings shared by new uploads and re-runs. Returns (options, error)."""
    ns = (form.get("num_speakers") or "").strip()
    try:
        num_speakers = int(ns) if ns and ns != "auto" else None
    except ValueError:
        return None, "Number of speakers must be a whole number."
    if num_speakers is not None and not 1 <= num_speakers <= 12:
        return None, "Number of speakers must be between 1 and 12."
    model_size = form.get("model_size") or ("small" if "small" in MODEL_SIZES else sorted(MODEL_SIZES)[0])
    if model_size not in MODEL_SIZES:
        return None, "Unknown accuracy setting."
    language = (form.get("language") or "").strip().lower() or None
    if language and not (2 <= len(language) <= 3 and language.isalpha()):
        return None, "Unknown language code."
    vocab = " ".join((form.get("vocab") or "").split())
    if len(vocab) > MAX_VOCAB:
        return None, f"Keep the list of words to expect under {MAX_VOCAB} characters."
    try:
        ref_offset = float(form.get("ref_offset") or 0)
    except ValueError:
        return None, "The start time must be a number of seconds."
    if ref_offset < 0:
        return None, "The start time cannot be negative."
    return {"num_speakers": num_speakers, "model_size": model_size, "language": language,
            "skip_denoise": form.get("skip_denoise") in ("1", "true", "on"),
            "vocab": vocab, "ref_offset": ref_offset}, None


def compute_der(ref_path, hyp_rttm, offset, duration):
    """Diarization error rate against a reference RTTM. If the audio is a clip cut
    from a longer recording, `offset` is where the clip starts in that recording."""
    from pyannote.core import Annotation, Segment
    from score_der import load_rttm, score
    ref = load_rttm(ref_path)
    if len(ref) == 0:
        raise ValueError("The reference file has no SPEAKER lines.")
    hyp = load_rttm(hyp_rttm)
    shifted = Annotation()
    for seg, track, label in hyp.itertracks(yield_label=True):
        shifted[Segment(seg.start + offset, seg.end + offset), track] = label
    ext = ref.get_timeline().extent()
    start, end = max(offset, ext.start), min(offset + duration, ext.end)
    if end - start < 1.0:
        raise ValueError("The reference has no speech during this recording. Check the start time.")
    res = score(ref, shifted, window=(start, end))
    res["scored_region"] = list(res["scored_region"])
    return res


# ---------------------------------------------------------------- pipeline job
def run_job(jid):
    job = JOBS[jid]
    d = job_dir(jid)
    with RUN_LOCK:
        try:
            from stage1_preprocessing import run_stage1
            from stage2_diarization_neural import run_stage3
            from stage5_align_merge import run_stage5

            opts = job["options"]
            out = os.path.join(d, "pipeline")
            clean = os.path.join(out, "stage1", "clean.16k.wav")

            update(job, status="running", started=time.time(), stage=1, stage_name="Preparing audio",
                   progress=2, message="Resampling, reducing noise and finding speech")
            m1 = run_stage1(os.path.join(d, job["input_file"]), clean,
                            os.path.join(out, "stage1", "segments.json"),
                            skip_denoise=opts["skip_denoise"])

            update(job, stage=2, stage_name="Finding speakers", progress=12,
                   message="Working out who is speaking and when")
            m2 = run_stage3(clean, os.path.join(out, "stage2"), opts["num_speakers"], 0.5)

            der = der_error = None
            ref_path = os.path.join(d, "reference.rttm")
            if opts.get("has_reference") and os.path.isfile(ref_path):
                try:
                    der = compute_der(ref_path, m2["_output_paths"]["rttm"],
                                      opts.get("ref_offset", 0.0), m1["original_duration_sec"])
                except Exception as exc:                          # noqa: BLE001
                    der_error = str(exc)

            update(job, stage=3, stage_name="Transcribing", progress=30,
                   message="Loading the speech model. The first run downloads it, which can take a few minutes.")

            def on_progress(frac):
                update(job, save=False, progress=round(30 + 68 * frac, 1), message="Transcribing speech")

            (jp, _tp, _sp), turns = run_stage5(
                clean, m2["_output_paths"]["json"], os.path.join(out, "stage3"),
                opts["model_size"], "cpu", "int8", opts["language"], progress_cb=on_progress,
                vocab=opts.get("vocab"))

            with open(jp, encoding="utf-8") as f:
                language = json.load(f).get("language")
            result = build_result(turns, m1["original_duration_sec"], language, m2["overlap_speech_sec"])
            result["der"], result["der_error"] = der, der_error
            with open(os.path.join(d, "result.json"), "w", encoding="utf-8") as f:
                json.dump(result, f)

            update(job, status="done", stage=3, stage_name="Done", progress=100, message="Transcript ready",
                   finished=time.time(),
                   summary={"duration": result["duration"], "num_speakers": len(result["speakers"]),
                            "num_turns": len(turns), "language": language})
        except Exception as exc:                                   # noqa: BLE001
            with open(os.path.join(d, "error.log"), "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())
            update(job, status="error", finished=time.time(), error=friendly_error(exc))


# ---------------------------------------------------------------- access control
@app.before_request
def require_password():
    """Optional shared password (HTTP Basic). Keeps strangers from burning your CPU."""
    if not APP_PASSWORD or request.path == "/api/health":
        return None
    auth = request.authorization
    if auth and hmac.compare_digest((auth.password or "").encode(), APP_PASSWORD.encode()):
        return None
    return Response("Password required.", 401, {"WWW-Authenticate": 'Basic realm="Who said what"'})


# ---------------------------------------------------------------- housekeeping
def janitor():
    """Delete finished jobs older than JOB_TTL_HOURS (privacy + disk space on shared hosts)."""
    while True:
        time.sleep(600)
        cutoff = time.time() - JOB_TTL_HOURS * 3600
        with JOBS_LOCK:
            old = [j["id"] for j in JOBS.values()
                   if j["status"] in ("done", "error") and (j.get("finished") or j["created"]) < cutoff]
            for jid in old:
                JOBS.pop(jid, None)
        for jid in old:
            shutil.rmtree(job_dir(jid), ignore_errors=True)


# ---------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return jsonify(ok=True, jobs=len(JOBS), busy=RUN_LOCK.locked())


@app.get("/api/config")
def config():
    return jsonify(models=[m for m in ALL_MODELS if m in MODEL_SIZES], max_upload_mb=MAX_UPLOAD_MB,
                   ttl_hours=JOB_TTL_HOURS, busy=RUN_LOCK.locked())


@app.get("/")
def index():
    # Look for index.html in static/ first, then next to app.py
    for folder in (STATIC_DIR, BASE):
        if os.path.isfile(os.path.join(folder, "index.html")):
            return send_from_directory(folder, "index.html")
    return (f"<h3>index.html was not found</h3>"
            f"<p>Put <code>index.html</code> in this folder: <code>{STATIC_DIR}</code></p>"
            f"<p>Then refresh this page.</p>"), 404


def make_job(filename, ext, opts, save_audio, save_reference=None):
    """Create the job folder, store the audio (and reference), and start the worker thread."""
    jid = uuid.uuid4().hex[:12]
    os.makedirs(job_dir(jid))
    input_file = "input" + ext
    save_audio(os.path.join(job_dir(jid), input_file))
    has_reference = False
    if save_reference:
        save_reference(os.path.join(job_dir(jid), "reference.rttm"))
        has_reference = True
    job = {"id": jid, "filename": filename, "input_file": input_file,
           "status": "queued", "stage": 0, "stage_name": "Waiting", "progress": 0,
           "message": "Waiting for the previous transcript to finish" if RUN_LOCK.locked() else "Starting",
           "created": time.time(), "started": None, "finished": None, "error": None, "summary": None,
           "options": {**opts, "has_reference": has_reference}}
    with JOBS_LOCK:
        JOBS[jid] = job
        save_job(job)
    threading.Thread(target=run_job, args=(jid,), daemon=True).start()
    return jid


def read_reference_upload():
    """Return the uploaded reference RTTM as bytes, None if absent, or raise ValueError."""
    rf = request.files.get("reference")
    if not rf or not rf.filename:
        return None
    data = rf.read()
    if not any(line.startswith(b"SPEAKER") for line in data.splitlines()):
        raise ValueError("That reference file does not look like an RTTM file (no SPEAKER lines).")
    return data


def write_bytes(data):
    def _save(path):
        with open(path, "wb") as f:
            f.write(data)
    return _save


@app.post("/api/jobs")
def create_job():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Choose an audio file first."), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        return jsonify(error=f"{ext or 'That file'} is not a supported type. Use WAV, MP3, FLAC, OGG or M4A."), 400
    opts, err = parse_options(request.form)
    if err:
        return jsonify(error=err), 400
    try:
        ref = read_reference_upload()
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    jid = make_job(os.path.basename(f.filename), ext, opts, f.save, write_bytes(ref) if ref else None)
    return jsonify(id=jid), 201


@app.post("/api/jobs/<jid>/rerun")
def rerun_job(jid):
    """Process the same audio again with different settings (the original stays untouched)."""
    src = get_job_or_404(jid)
    form = request.form.to_dict()
    form.setdefault("ref_offset", str(src["options"].get("ref_offset", 0)))
    opts, err = parse_options(form)
    if err:
        return jsonify(error=err), 400
    try:
        ref = read_reference_upload()
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    src_audio = os.path.join(job_dir(jid), src["input_file"])
    src_ref = os.path.join(job_dir(jid), "reference.rttm")
    if ref:
        save_ref = write_bytes(ref)
    elif os.path.isfile(src_ref):
        save_ref = lambda path: shutil.copyfile(src_ref, path)       # noqa: E731
    else:
        save_ref = None
    ext = os.path.splitext(src["input_file"])[1]
    new_id = make_job(src["filename"], ext, opts, lambda path: shutil.copyfile(src_audio, path), save_ref)
    return jsonify(id=new_id), 201


@app.get("/api/jobs")
def list_jobs():
    jobs = sorted(JOBS.values(), key=lambda j: j["created"], reverse=True)
    return jsonify([public(j) for j in jobs])


@app.get("/api/jobs/<jid>")
def job_status(jid):
    return jsonify(public(get_job_or_404(jid)))


@app.get("/api/jobs/<jid>/result")
def job_result(jid):
    job = get_job_or_404(jid)
    if job["status"] != "done":
        return jsonify(error="This transcript is not ready yet."), 409
    return send_file(os.path.join(job_dir(jid), "result.json"), mimetype="application/json")


@app.get("/api/jobs/<jid>/audio")
def job_audio(jid):
    job = get_job_or_404(jid)
    return send_file(os.path.join(job_dir(jid), job["input_file"]), conditional=True)


@app.get("/api/jobs/<jid>/edits")
def get_edits(jid):
    get_job_or_404(jid)
    p = os.path.join(job_dir(jid), "edits.json")
    if not os.path.isfile(p):
        return jsonify(names={}, lines={})
    return send_file(p, mimetype="application/json")


@app.put("/api/jobs/<jid>/edits")
def put_edits(jid):
    """Store speaker names and corrected line text. `lines` maps turn index -> corrected text."""
    get_job_or_404(jid)
    body = request.get_json(silent=True) or {}
    names = {str(k): str(v)[:40] for k, v in (body.get("names") or {}).items()}
    lines = {str(k): str(v)[:5000] for k, v in (body.get("lines") or {}).items()
             if str(k).isdigit()}
    with open(os.path.join(job_dir(jid), "edits.json"), "w", encoding="utf-8") as f:
        json.dump({"names": names, "lines": lines}, f)
    return jsonify(ok=True)


@app.delete("/api/jobs/<jid>")
def delete_job(jid):
    job = get_job_or_404(jid)
    if job["status"] in ("queued", "running"):
        return jsonify(error="Wait for this transcript to finish before deleting it."), 409
    with JOBS_LOCK:
        JOBS.pop(jid, None)
    shutil.rmtree(job_dir(jid), ignore_errors=True)
    return jsonify(ok=True)


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith("/api/"):
        return jsonify(error=getattr(e, "description", "Not found.")), 404
    return e


@app.errorhandler(413)
def too_large(e):
    return jsonify(error="That file is too large. The limit is " + str(MAX_UPLOAD_MB) + " MB."), 413


load_jobs()
if JOB_TTL_HOURS > 0:
    threading.Thread(target=janitor, daemon=True).start()

if __name__ == "__main__":
    # Local use: opens your browser. On a server, set HOST=0.0.0.0 (or use gunicorn, see Dockerfile).
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 5000))
    if host in ("127.0.0.1", "localhost"):
        url = f"http://127.0.0.1:{port}"
        threading.Timer(1.2, lambda: __import__("webbrowser").open(url)).start()
        print(f"Open {url} in your browser. Press Ctrl+C to stop.")
    app.run(host=host, port=port, threaded=True, debug=False)
