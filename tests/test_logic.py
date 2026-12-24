"""Unit tests for the pure-Python parts of the pipeline (no models, no audio needed).

    pip install pytest flask pyannote.core pyannote.metrics numpy soundfile
    pytest -q
"""
import os
import sys
import tempfile

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())          # keep test jobs out of ./jobs
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import stage5_align_merge as s5
from stage2_diarization_neural import count_overlap_seconds, write_rttm, run_stage3, run_stage2


# ---------------------------------------------------------------- stage 5: merge
def test_run_stage3_alias_exists():
    # app.py and run_pipeline.py import this name; it must stay available
    assert run_stage3 is run_stage2


def test_word_goes_to_speaker_with_most_overlap():
    segs = [{"start": 0, "end": 2, "speaker": "A"}, {"start": 1.5, "end": 4, "speaker": "B"}]
    words = [{"start": 0.2, "end": 0.6, "word": "hi"},      # only A
             {"start": 1.6, "end": 2.4, "word": "there"},   # B overlaps 0.8 s, A only 0.4 s
             {"start": 3.0, "end": 3.4, "word": "you"}]     # only B
    got = [w["speaker"] for w in s5.assign_speakers(words, segs)]
    assert got == ["A", "B", "B"]


def test_word_in_gap_snaps_to_nearest_or_unknown():
    segs = [{"start": 0, "end": 1, "speaker": "A"}, {"start": 10, "end": 11, "speaker": "B"}]
    near = s5.assign_speakers([{"start": 1.1, "end": 1.3, "word": "x"}], segs)[0]["speaker"]
    far = s5.assign_speakers([{"start": 5, "end": 5.2, "word": "y"}], segs)[0]["speaker"]
    assert near == "A" and far == "UNKNOWN"


def test_group_turns_splits_on_speaker_change_and_long_pause():
    words = [{"start": 0, "end": 1, "word": "a", "speaker": "A"},
             {"start": 1.1, "end": 2, "word": "b", "speaker": "A"},
             {"start": 2.1, "end": 3, "word": "c", "speaker": "B"},
             {"start": 9.0, "end": 9.5, "word": "d", "speaker": "B"}]   # 6 s pause -> new turn
    turns = s5.group_turns(words)
    assert [(t["speaker"], t["text"]) for t in turns] == [("A", "a b"), ("B", "c"), ("B", "d")]


def test_clean_turns_folds_short_interruption_and_merges_same_speaker():
    turns = [{"start": 0, "end": 2, "speaker": "A", "text": "we should probably"},
             {"start": 2, "end": 2.3, "speaker": "B", "text": "yeah"},
             {"start": 2.4, "end": 4, "speaker": "A", "text": "ship it tomorrow."}]
    out = s5.clean_turns(turns)
    assert len(out) == 1 and out[0]["speaker"] == "A"
    assert out[0]["text"] == "we should probably yeah ship it tomorrow."


def test_unknown_words_are_attached_not_lost():
    turns = [{"start": 0, "end": 1, "speaker": "A", "text": "hello."},
             {"start": 1.1, "end": 1.4, "speaker": "UNKNOWN", "text": "um"},
             {"start": 1.5, "end": 3, "speaker": "B", "text": "hi there"}]
    out = s5.clean_turns(turns)
    assert all(t["speaker"] != "UNKNOWN" for t in out)
    assert "um" in " ".join(t["text"] for t in out)


def test_relabel_orders_speakers_by_talk_time():
    turns = [{"start": 0, "end": 1, "speaker": "X", "text": "a"},
             {"start": 1, "end": 10, "speaker": "Y", "text": "b"}]
    out = s5.relabel_by_talk_time(turns)
    assert [t["speaker"] for t in out] == ["SPEAKER_01", "SPEAKER_00"]


def test_build_prompt():
    assert s5.build_prompt("") is None
    assert s5.build_prompt("Laura, Andrew\nUI") == "Names and terms used in this recording: Laura, Andrew, UI."


# ---------------------------------------------------------------- stage 2 helpers
def test_overlap_seconds():
    segs = [{"start": 0, "end": 4, "speaker": "A"}, {"start": 3, "end": 6, "speaker": "B"}]
    assert abs(count_overlap_seconds(segs) - 1.0) < 1e-9
    assert count_overlap_seconds([{"start": 0, "end": 1, "speaker": "A"}]) == 0


def test_rttm_roundtrip_and_perfect_der(tmp_path):
    from score_der import load_rttm, score
    segs = [{"start": 0.0, "end": 5.0, "duration": 5.0, "speaker": "S0"},
            {"start": 5.0, "end": 9.0, "duration": 4.0, "speaker": "S1"}]
    p = tmp_path / "x.rttm"
    write_rttm(segs, "rec", str(p))
    ann = load_rttm(str(p))
    assert len(ann) == 2
    assert score(ann, ann)["DER_%"] == 0.0


# ---------------------------------------------------------------- web app
def test_parse_options_validation():
    import app
    ok, err = app.parse_options({"num_speakers": "4", "model_size": "small", "language": "EN", "vocab": " Laura,  Andrew "})
    assert err is None and ok["num_speakers"] == 4 and ok["language"] == "en" and ok["vocab"] == "Laura, Andrew"
    assert app.parse_options({"num_speakers": "99"})[1]
    assert app.parse_options({"num_speakers": "abc"})[1]
    assert app.parse_options({"model_size": "gigantic"})[1]
    assert app.parse_options({"language": "english"})[1]
    assert app.parse_options({"ref_offset": "-3"})[1]
    assert app.parse_options({"vocab": "x" * 400})[1]
    auto, _ = app.parse_options({"num_speakers": "auto"})
    assert auto["num_speakers"] is None


def test_build_result_shares_sum_to_one():
    import app
    turns = [{"start": 0, "end": 6, "speaker": "A", "text": "one two three"},
             {"start": 6, "end": 8, "speaker": "B", "text": "four"}]
    r = app.build_result(turns, 8.0, "en", 0.0)
    assert abs(sum(s["share"] for s in r["speakers"]) - 1.0) < 1e-3
    assert {s["id"]: s["words"] for s in r["speakers"]} == {"A": 3, "B": 1}


def test_api_health_config_and_edits_roundtrip():
    import app
    c = app.app.test_client()
    assert c.get("/api/health").get_json()["ok"] is True
    assert "small" in c.get("/api/config").get_json()["models"]
    assert c.post("/api/jobs").status_code == 400                       # no file
    assert c.get("/api/jobs/doesnotexist").status_code == 404
    # seed a finished job on disk and exercise the edits endpoints
    jid = "testjob00001"
    os.makedirs(app.job_dir(jid), exist_ok=True)
    app.JOBS[jid] = {"id": jid, "status": "done", "created": 0, "input_file": "input.wav", "filename": "x.wav", "options": {}}
    assert c.get(f"/api/jobs/{jid}/edits").get_json() == {"names": {}, "lines": {}}
    assert c.put(f"/api/jobs/{jid}/edits", json={"names": {"SPEAKER_00": "Laura"}, "lines": {"3": "fixed", "x": "ignored"}}).status_code == 200
    assert c.get(f"/api/jobs/{jid}/edits").get_json() == {"names": {"SPEAKER_00": "Laura"}, "lines": {"3": "fixed"}}


def test_password_protection(monkeypatch):
    import app
    monkeypatch.setattr(app, "APP_PASSWORD", "s3cret")
    c = app.app.test_client()
    assert c.get("/api/jobs").status_code == 401
    assert c.get("/api/health").status_code == 200                      # probes stay open
    import base64
    good = {"Authorization": "Basic " + base64.b64encode(b"me:s3cret").decode()}
    bad = {"Authorization": "Basic " + base64.b64encode(b"me:wrong").decode()}
    assert c.get("/api/jobs", headers=good).status_code == 200
    assert c.get("/api/jobs", headers=bad).status_code == 401
