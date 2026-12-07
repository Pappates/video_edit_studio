"""Başlık 1-2-3 iyileştirmeleri için kapsamlı testler:
1) Konuşmacı-duyarlı tekrar, hafif sessizlik koruması, kısmi segment kesimi, mantık bütünlüğü kontrolü, prepare_reels bağlamı
2) Top-N tahmin panosu (gol vs. maça çıkan çelişki yakalama + otomatik düzeltme + 9:16 board yerleşim ve ffmpeg render)
3) Görsel doğrulama, transkript özel isim düzeltme, -14 LUFS loudnorm, reel bazlı XML/EDL dışa aktarma.
"""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["ANTHROPIC_API_KEY"] = ""

from fixtures import make_transcript  # noqa: E402
from vedit import board, captions, detector, layout, media, pipeline, reels, tighten, transcribe, visuals  # noqa: E402
from vedit.config import settings  # noqa: E402
from vedit.detector import Cut  # noqa: E402

settings.anthropic_api_key = ""
settings.backend_pref = "off"


# ---------------------------------------------------------------------------
# Başlık 1: Mantık bütünlüğü ve reel kısaltma düzeltmeleri
# ---------------------------------------------------------------------------
def test_detect_repeats_respects_different_speakers():
    tr = make_transcript([
        (0.5, "En çok gol atan oyuncu Alex de Souza."),
        (4.0, "En çok gol atan oyuncu Alex de Souza mı?"),
    ])
    tr["segments"][0]["speaker"] = "S1"
    tr["segments"][1]["speaker"] = "S2"
    assert detector.detect_repeats(tr["segments"]) == []

    # Aynı kişi tekrar ederse hâlâ yakalanır
    tr["segments"][1]["speaker"] = "S1"
    rep = detector.detect_repeats(tr["segments"])
    assert len(rep) == 1 and rep[0].kind == "repeat"


def test_soft_commands_disabled_without_claude():
    tr = make_transcript([
        (0.5, "Bence dördüncü sırada Lefter var."),
        (4.0, "Eyvah yanlış söyledim."),
        (6.5, "Tamam devam ediyorum."),
    ])
    cuts = detector.detect_all(tr, use_claude=False, use_silence=False)
    retakes = [c for c in cuts if c.kind == "retake"]
    assert retakes and retakes[0].confidence <= 0.55 and retakes[0].enabled is False


def test_tighten_light_defers_base_silence_cuts():
    tr = make_transcript([(0.5, "birinci cümle burada"), (3.5, "ikinci cümle burada")], duration=6.0)
    base = detector.detect_silences(tr["segments"], 6.0, min_sec=1.0, keep_sec=0.25)
    assert base and base[0].kind == "silence"
    reel = {"id": "reel01", "start": 0.3, "end": 5.5, "clean": True}
    res = tighten.tighten_reel(tr, reel, base, level="light", use_claude=False)
    reel_t = {**reel, **res}
    keeps = tighten.reel_keeps(reel_t, base)
    # Hafif modda genel temizliğin sıkı 0.25 sn sessizlik kesimi uygulanmamalı; ~0.5 sn nefes kalmalı
    gap_after = (keeps[1][0] - tr["segments"][0]["end"]) + (tr["segments"][1]["start"] - keeps[1][0])
    # İki kept bloğu arasındaki kesilen süre, genel 0.25 sn'lik kesimden daha kısa olmalı
    cut_dur = keeps[1][0] - keeps[0][1]
    raw_gap = tr["segments"][1]["start"] - tr["segments"][0]["end"]
    assert abs((raw_gap - cut_dur) - tighten.LEVELS["light"]["silence_keep"]) < 0.08


def test_tighten_word_level_partial_cut_and_coherence_revert(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript([
        (0.5, "Bugün Fenerbahçe golcülerini sayıyoruz."),
        (4.0, "Bir saniye bekle hemen söylüyorum ilk isim Alex."),
        (9.0, "İkinci sırada Aykut Kocaman var."),
        (13.0, "Aykut Kocaman efsaneydi gerçekten."),
    ])
    calls = []

    def fake_call_json(content, system="", **kw):
        calls.append(system)
        if len(calls) == 1:
            return {
                "cuts": [
                    {"start_id": 1, "end_id": 1, "start_word": "Bir saniye", "end_word": "bekle",
                     "kind": "waiting", "reason": "kısa bekleme", "confidence": 0.85},
                    {"start_id": 2, "end_id": 2, "kind": "slow", "reason": "fazla uzun", "confidence": 0.8},
                ],
                "summary": "bekleme kesildi",
            }
        # İkinci çağrı: mantık bütünlüğü kontrolü (#1 numaralı kesimi — Aykut Kocaman tanıtımını — geri açar)
        return {"revert": [{"idx": 1, "reason": "Sonraki cümle Aykut Kocaman'dan bahsediyor, bağlam kopuyor"}]}

    monkeypatch.setattr(tighten, "call_json", fake_call_json)
    reel = {"id": "reel01", "start": 0.3, "end": 16.0, "title": "FB Golcüler", "clean": True}
    res = tighten.tighten_reel(tr, reel, [], level="medium", use_claude=True)
    content = [c for c in res["tighten"] if c["kind"] != "silence"]
    assert len(content) == 2
    # İlk kesim sadece "Bir saniye bekle" kısmını kesmeli ("ilk isim Alex" kalmalı)
    w_bekle = tr["segments"][1]["words"][2]
    assert content[0]["enabled"] is True and content[0]["end"] <= w_bekle["end"] + 0.05
    assert content[0]["end"] < tr["segments"][1]["end"] - 0.5
    # İkinci kesim mantık kontrolüyle devre dışı bırakılmalı
    assert content[1]["enabled"] is False and "Mantık kontrolü" in content[1]["reason"]


def test_prepare_reels_passes_described_title_to_tighten(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x")
    job = pipeline.create_job(src, "reels", options={"manual": True, "claude": True})
    tr = make_transcript([(0.5, "Fenerbahçe en golcü 10 oyuncu"), (5.0, "Birinci sırada Alex var")])
    (job.dir / "transcript.json").write_text(json.dumps(tr, ensure_ascii=False), encoding="utf-8")
    job.set(status="ready", media={"duration": 10.0, "has_video": False, "has_audio": False}, cuts=[])
    pipeline.save_manual_reels(job.id, [{"start": 0.3, "end": 9.0}])
    monkeypatch.setattr(settings, "backend_pref", "api")
    monkeypatch.setattr(reels, "call_json", lambda c, system="", **k: {
        "title": "FB En Golcü 10", "hook": "Fenerbahçe en golcü 10 oyuncu", "summary": "golcüler", "caption": "x", "hashtags": []})
    seen_prompt = []
    monkeypatch.setattr(pipeline.tighten, "call_json", lambda c, system="", **k: seen_prompt.append(c[0]["text"]) or {"cuts": [], "summary": "ok"})
    monkeypatch.setattr(pipeline.media, "quiet_intervals", lambda *a, **k: [])
    pipeline.prepare_reels(job.id, None, "light")
    assert seen_prompt and "Reel: FB En Golcü 10" in seen_prompt[0]


# ---------------------------------------------------------------------------
# Başlık 2: Top-N Tahmin Panosu — doğrulama, otomatik düzeltme ve render
# ---------------------------------------------------------------------------
FB_TOP10 = [
    (0.5, "Fenerbahçe tarihinin en çok gol atan 10 oyuncusu başla abi."),
    (4.5, "Abi bir Alex'tir yes."),
    (8.0, "İki Aykut Kocaman doğru."),
    (11.5, "Altı Musa Sow evet."),
    (15.0, "Onuncu sırada Mert Nobre var."),
]


def test_board_detects_gol_vs_mac_contradiction_and_auto_repairs(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(FB_TOP10, duration=20.0)
    reel = {"id": "reel01", "start": 0.3, "end": 18.0, "title": "Fenerbahçe tarihinin en golcü 10 oyuncusu"}
    calls = []

    def fake_claude(prompt, system="", **kw):
        calls.append(prompt)
        if len(calls) == 1:
            # Simüle edilen gerçek hata: konuşma 'gol atan' ama Claude 'Maça Çıkan' yazıyor!
            return {
                "title": "FB En Çok Maça Çıkan 10",
                "topic_quote": "Fenerbahçe tarihinin en çok gol atan 10 oyuncusu",
                "count": 10,
                "items": [
                    {"rank": 1, "name": "Alex", "seg_id": 1, "anchor": "Alex'tir", "stat": "", "missed": False},
                    {"rank": 2, "name": "Aykut Kocaman", "seg_id": 2, "anchor": "Aykut Kocaman", "stat": "", "missed": False},
                    {"rank": 6, "name": "Moussa Sow", "seg_id": 3, "anchor": "Musa Sow", "stat": "", "missed": False},
                    {"rank": 10, "name": "Mert Nobre", "seg_id": 4, "anchor": "Mert Nobre", "stat": "", "missed": True},
                ],
            }
        # Otomatik düzeltme çağrısı
        return {"title": "FB En Çok Gol Atan 10", "topic_quote": "Fenerbahçe tarihinin en çok gol atan 10 oyuncusu"}

    monkeypatch.setattr(board, "call_json", fake_claude)
    b = board.generate_for_reel(tr, reel)
    assert len(calls) == 2                                      # çelişki yakalandı ve düzeltme çağrıldı
    assert b["title"] == "FB En Çok Gol Atan 10"
    assert b["warnings"] == []
    assert [it["rank"] for it in b["items"]] == [1, 2, 6, 10]
    assert b["items"][2]["name"] == "Moussa Sow"
    assert b["items"][3]["missed"] is True
    # Doğrudan validate_board kontrolü: hatalı başlık her zaman yakalanır
    bad = {**b, "title": "FB En Çok Maça Çıkan 10"}
    warns = board.validate_board(bad, tr["segments"], reel)
    assert any("kategori çelişkisi" in w for w in warns)


def test_board_layout_and_render_with_ffmpeg(tmp_path):
    fw, fh = 1280, 720
    src = tmp_path / "pod.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=0x00c000:s={fw // 2}x{fh}:r=30:d=5",
        "-f", "lavfi", "-i", f"color=c=0x0040ff:s={fw // 2}x{fh}:r=30:d=5",
        "-f", "lavfi", "-i", "sine=frequency=350:duration=5",
        "-filter_complex", "[0:v][1:v]hstack[v]",
        "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src),
    ], check=True)
    cams = [[0, 0, fw // 2, fh], [fw // 2, 0, fw // 2, fh]]
    lay = layout.plan("board", fw, fh, {"content": None, "cams": cams})
    assert lay["mode"] == "board" and len(lay["tiles"]) == 2
    assert lay["tiles"][0]["dst"][1] == 0 and lay["tiles"][1]["dst"][1] == 0
    assert lay["game_area"][1] == lay["tiles"][0]["dst"][3]

    tr = make_transcript([(0.5, "Biri Alex'tir yes"), (2.5, "Altı Moussa Sow")], duration=5.0)
    b = {
        "enabled": True, "title": "FB En Çok Gol Atan 10", "count": 10, "style": "cards",
        "items": [
            {"rank": 1, "name": "Alex de Souza", "reveal": 0.6, "stat": "171 gol", "missed": False},
            {"rank": 6, "name": "Moussa Sow", "reveal": 2.6, "stat": "", "missed": False},
            {"rank": 10, "name": "Mert Nobre", "reveal": 3.2, "stat": "", "missed": True},
        ],
    }
    ass = captions.build_ass(tr, [(0.0, 5.0)], 1080, 1920, style="bold", margin_v=lay["caption_margin"],
                             board=b, board_area=lay["game_area"])
    assert "FB En Çok Gol Atan 10" in ass and "Alex de Souza" in ass and "Moussa Sow" in ass and "10." in ass
    out = media.render_keeps(src, [(0.0, 5.0)], tmp_path / "board_reel.mp4", vertical="board",
                             workdir=tmp_path, ass_text=ass, layout_plan=lay, loudnorm=True)
    info = media.probe(out)
    assert (info["width"], info["height"]) == (1080, 1920) and abs(info["duration"] - 5.0) < 0.2


# ---------------------------------------------------------------------------
# Başlık 3: Görsel doğrulama, transkript düzeltme ve reel XML/EDL dışa aktarma
# ---------------------------------------------------------------------------
def test_visuals_filters_unrelated_wiki_and_blocks_auto_pexels_for_entity(monkeypatch, tmp_path):
    def fake_get_json(url, headers=None, timeout=20):
        return {"query": {"pages": [
            {"index": 1, "title": "Tamamen Alakasız Bir Makale", "thumbnail": {"source": "https://x/bad.jpg"}},
        ]}}
    monkeypatch.setattr(visuals, "_get_json", fake_get_json)
    assert visuals.search_wikipedia("Alex de Souza", "tr") == []

    monkeypatch.setattr(settings, "pexels_api_key", "dummy")
    monkeypatch.setattr(visuals, "search_wikipedia", lambda *a, **k: [])
    monkeypatch.setattr(visuals, "search_pexels", lambda *a, **k: [{"source": "pexels", "url": "https://p/1.jpg", "credit": "x"}])
    v = visuals.new_visual(0, 3, label="Alex de Souza", kind="person", wiki="Alex de Souza", stock="football player")
    errors = visuals.fill(v, tmp_path)
    assert v["file"] == "" and v["choice"] == -1                 # rastgele stok fotoğraf otomatik seçilmedi
    assert any("Wikipedia'da bulunamadı" in e for e in errors)
    assert len(v["candidates"]) == 1                             # aday yine listede (kullanıcı isterse ↻ seçebilir)


def test_visuals_overlay_plan_prevents_overlap_after_cut_remap(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"x")
    # İki görsel de kesilen [2, 10] aralığına düşüp 2.0 sn'ye kayıyor → üst üste binmemeli
    vs = [
        {"file": "a.jpg", "start": 3.0, "end": 12.0, "label": "A"},
        {"file": "b.jpg", "start": 5.0, "end": 14.0, "label": "B"},
    ]
    items = visuals.overlay_plan(vs, [(0.0, 2.0), (10.0, 16.0)], 1080, 1920, "top", tmp_path,
                                 probe_fn=lambda p: {"width": 800, "height": 600})
    for x, y in zip(items, items[1:]):
        assert x["end"] <= y["start"]


def test_transcript_replace_text_preserves_word_timestamps():
    tr = make_transcript([(1.0, "Altıncı sırada Musa Sow var!"), (6.0, "Musa Sow çok gol attı.")])
    orig_start = tr["segments"][0]["words"][2]["start"]
    orig_end = tr["segments"][0]["words"][3]["end"]
    tr2, n = transcribe.replace_text(tr, "Musa Sow", "Moussa Sow")
    assert n == 2
    assert tr2["segments"][0]["text"] == "Altıncı sırada Moussa Sow var!"
    assert tr2["segments"][0]["words"][2]["start"] == orig_start
    assert tr2["segments"][0]["words"][3]["end"] == orig_end


def test_export_reel_xml_and_edl(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x")
    job = pipeline.create_job(src, "reels")
    tr = make_transcript([(1.0, "birinci cümle"), (8.0, "ikinci cümle")], duration=20.0)
    (job.dir / "transcript.json").write_text(json.dumps(tr, ensure_ascii=False), encoding="utf-8")
    job.set(status="ready", media={"duration": 20.0, "fps": 30.0, "width": 1920, "height": 1080, "has_audio": True},
            cuts=[], reels=[{"id": "reel01", "start": 0.5, "end": 12.0, "title": "Test"}])
    files = pipeline.export_reel(job.id, "reel01")
    assert files["xml"].exists() and files["edl"].exists() and files["srt"].exists()
    app = importlib.import_module("server.app")
    resp = app.export_reel(job.id, "reel01", "xml")
    assert Path(resp.path).exists()
