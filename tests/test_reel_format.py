"""Reel türü: liste / karşılaştırma reel'lerinde görseller otomatik açılır ve analizde aranır."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["ANTHROPIC_API_KEY"] = ""

from fixtures import make_transcript  # noqa: E402
from vedit import pipeline, reels  # noqa: E402
from vedit.config import settings  # noqa: E402

settings.anthropic_api_key = ""
settings.backend_pref = "off"

SENTS = [(1.0 + k * 3.0, f"cümle {k} bir iki üç dört") for k in range(15)]


def test_format_sets_enrich_only_for_versus():
    """Liste reel'i fotoğraf değil, liste panosu kullanır (vedit.listboard); karşılaştırmada fotoğraf açık."""
    segs = make_transcript(SENTS)["segments"]
    data = {"reels": [{"start_id": 0, "end_id": 4, "title": "Frekans", "format": "game"},
                      {"start_id": 5, "end_id": 9, "title": "En iyi 5 şutör", "format": "list"},
                      {"start_id": 10, "end_id": 14, "title": "LeBron mu Jordan mı", "format": "versus"}]}
    out = reels.reels_from_decision(segs, data, 50.0)
    assert [(r.format, r.enrich) for r in out] == [("game", False), ("list", False), ("versus", True)]


def test_unknown_format_is_ignored():
    segs = make_transcript(SENTS)["segments"]
    out = reels.reels_from_decision(segs, {"reels": [{"start_id": 0, "end_id": 14, "format": "podcast"}]}, 50.0)
    assert out[0].format == "" and out[0].enrich is False


def test_split_prompt_asks_for_format():
    assert '"format": "game|list|versus|talk|other"' in reels.PROMPT and "versus" in reels.SYSTEM


def test_analyze_finds_visuals_only_for_list_reels(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "backend_pref", "api")
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x")
    job = pipeline.create_job(src, "reels", options={"claude": True, "diarize": False, "tighten": "off"})
    tr = make_transcript(SENTS, duration=50.0)
    (job.dir / "transcript.json").write_text(json.dumps(tr, ensure_ascii=False), encoding="utf-8")
    info = {"duration": 50.0, "has_video": False, "has_audio": False, "width": 0, "height": 0}
    monkeypatch.setattr(pipeline.media, "probe", lambda p: info)
    monkeypatch.setattr(pipeline, "detect_all", lambda *a, **k: [])
    game = reels.Reel(0.5, 15.0, "Frekans", id="reel01", format="game")
    lst = reels.Reel(15.5, 45.0, "En iyi 5 şutör", id="reel02", format="list", enrich=True)
    monkeypatch.setattr(pipeline, "split_reels", lambda *a, **k: ([game, lst], "claude"))
    asked = []

    def fake_find(transcript, reel, image_dir, progress=None):
        asked.append(reel["id"])
        return [{"id": "v1", "start": 20.0, "end": 23.0, "label": "Stephen Curry", "file": "v1.png"}], []
    monkeypatch.setattr(pipeline.visuals, "find_for_reel", fake_find)

    d = pipeline.analyze(job.id).data
    assert d["status"] == "ready", d.get("error")
    assert asked == ["reel02"]
    by_id = {r["id"]: r for r in d["reels"]}
    assert by_id["reel02"]["enrich_done"] and by_id["reel02"]["visuals"][0]["label"] == "Stephen Curry"
    assert not by_id["reel01"]["visuals"] and not by_id["reel01"]["enrich"]
