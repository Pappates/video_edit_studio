"""Altyazıda yabancı isim düzeltme: Whisper'ın Türkçe yazımı → doğru yazım, büyük harfte Türkçe kural yok."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["ANTHROPIC_API_KEY"] = ""

from fixtures import make_transcript  # noqa: E402
from vedit import captions, exporters, media, names, pipeline  # noqa: E402
from vedit.claude_client import ClaudeError  # noqa: E402
from vedit.config import settings  # noqa: E402

settings.anthropic_api_key = ""
settings.backend_pref = "off"

TR = [(1.0, "Desmond Bain mi diyorsun"), (5.0, "Rajan Rondo'nun kafası kırık"), (9.0, "Scotty Peep çok iyi"),
      (13.0, "Kevin Garnett'ı söyledim")]
FIXES = {"fixes": [{"heard": "Desmond Bain", "correct": "Desmond Bane"},
                   {"heard": "Rajan", "correct": "Rajon"},
                   {"heard": "Scotty Peep", "correct": "Scottie Pippen"}],
         "foreign": ["Kevin", "Garnett", "Rondo"]}


def _words(tr):
    return [w["word"] for s in tr["segments"] for w in s["words"]]


def test_apply_replaces_names_and_keeps_suffix_and_timing():
    tr = make_transcript(TR)
    out = names.apply(tr, FIXES)
    words = _words(out)
    assert words[:2] == ["Desmond", "Bane"]
    assert "Rajon" in words and "Rondo'nun" in words                    # ek korundu
    assert "Scottie" in words and "Pippen" in words
    assert _words(tr)[:2] == ["Desmond", "Bain"]                          # asıl transkript değişmedi
    seg = out["segments"][2]
    assert seg["text"].startswith("Scottie Pippen")
    assert seg["words"][0]["start"] == tr["segments"][2]["words"][0]["start"]


def test_apply_merges_when_word_count_differs():
    tr = make_transcript([(0.0, "bu adam Leybırn Ceyms gibi oynuyor")])
    out = names.apply(tr, {"fixes": [{"heard": "Leybırn Ceyms", "correct": "LeBron"}]})
    ws = out["segments"][0]["words"]
    src = tr["segments"][0]["words"]
    i = [w["word"] for w in ws].index("LeBron")
    assert ws[i]["start"] == src[2]["start"] and ws[i]["end"] == src[3]["end"]
    assert [w["word"] for w in ws] == ["bu", "adam", "LeBron", "gibi", "oynuyor"]


def test_apply_respects_span():
    tr = make_transcript(TR)
    out = names.apply(tr, FIXES, span=(4.0, 20.0))          # ilk segment reel dışında
    assert _words(out)[:2] == ["Desmond", "Bain"]
    assert "Rajon" in _words(out)


def test_foreign_names_are_not_turkish_uppercased():
    keys = names.foreign_keys(FIXES)
    assert {"kevin", "garnett", "rondo", "bane", "pippen", "scottie"} <= keys
    assert captions.upper_word("Kevin", keys) == "KEVIN"
    assert captions.upper_word("Garnett'ı", keys) == "GARNETT'I"
    assert captions.upper_word("Pippen", keys) == "PIPPEN"
    assert captions.upper_word("iyi", keys) == "İYİ"                     # Türkçe kelime Türkçe kuralla


def test_ask_filters_bad_entries(monkeypatch):
    monkeypatch.setattr(names, "call_json", lambda c, system="", **k: {
        "fixes": [{"heard": "Bain", "correct": "Bane", "confidence": 0.9},
                  {"heard": "iyi", "correct": "iyi"},                       # değişiklik yok
                  {"heard": "Rondo", "correct": "Rondo?", "confidence": 0.3},   # düşük güven
                  {"heard": "çok uzun bir yanlış ifade burada", "correct": "x"},
                  "bozuk"],
        "foreign": ["Kevin", "", 5]})
    res = names.ask(make_transcript(TR)["segments"], "NBA")
    assert res["fixes"] == [{"heard": "Bain", "correct": "Bane"}]
    assert res["foreign"] == ["Kevin", "5"]


def test_reel_name_fixes_returns_empty_on_error(monkeypatch):
    def boom(*a, **k):
        raise ClaudeError("yok")
    monkeypatch.setattr(names, "call_json", boom)
    assert names.reel_name_fixes(make_transcript(TR)["segments"], {"start": 0, "end": 20}) == {}


def test_render_uses_name_fixes_in_captions_and_srt(tmp_path, monkeypatch):
    """Uçtan uca: render isimleri bir kez sorar, reel'e saklar; SRT ve gömülü altyazı düzeltilmiş yazımla."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "backend_pref", "api")
    src = tmp_path / "shoot.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=navy:s=640x360:r=30:d=18",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=18",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    job = pipeline.create_job(src, "reels")
    tr = make_transcript(TR, duration=18.0)
    (job.dir / "transcript.json").write_text(json.dumps(tr, ensure_ascii=False), encoding="utf-8")
    reel = {"id": "reel01", "start": 0.5, "end": 17.0, "title": "NBA", "enabled": True, "clean": True}
    job.set(status="ready", media=media.probe(src), cuts=[], reels=[reel])
    calls = []
    asses = []

    def fake(content, system="", **kw):
        calls.append(system)
        return FIXES
    monkeypatch.setattr(names, "call_json", fake)
    real_build = captions.build_ass
    monkeypatch.setattr(pipeline.captions, "build_ass",
                        lambda *a, **k: asses.append(real_build(*a, **k)) or asses[-1])

    pipeline.render_reels(job.id, vertical="crop", style={"captions": "bold", "caption_pos": "bottom"})
    done = pipeline.Job(job.id).data
    assert done["status"] == "done", done.get("error") or done.get("message")
    srt = (job.out_dir / done["outputs"]["reels"]["reel01"]["srt"]).read_text(encoding="utf-8")
    assert "Desmond Bane" in srt and "Scottie Pippen" in srt and "Bain" not in srt
    assert "KEVIN" in asses[-1] and "PIPPEN" in asses[-1] and "KEVİN" not in asses[-1]
    assert pipeline.Job(job.id).reels[0].name_fixes["fixes"][0]["correct"] == "Desmond Bane"
    # İkinci render Claude'a yeniden sormaz
    pipeline.render_reels(job.id, vertical="crop", style={"captions": "bold", "caption_pos": "bottom"})
    assert len(calls) == 1


def test_detached_suffix_is_joined_in_captions():
    """Whisper'ın ayrı yazdığı ek ("Pippen 'ın") altyazıda önceki kelimeye bitişir."""
    tr = make_transcript([(0.0, "Scottie Pippen 'ın sert tarafı")])
    words = [w[2] for w in exporters.aligned_words(tr, [(0.0, 10.0)])]
    assert words == ["Scottie", "Pippen'ın", "sert", "tarafı"]


def test_merged_multiword_name_uppercases_per_word():
    keys = names.foreign_keys({"foreign": ["Shaquille"]})
    assert captions.upper_word("Shaquille O'Neal", keys) == "SHAQUILLE O'NEAL"
    assert captions.upper_word("iyi Shaquille", keys) == "İYİ SHAQUILLE"
