"""Reel sınırları: kelimeye oturtma, puanlı adaylar, başlangıç kontrolü, uzun videoda pencereli bölme."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["ANTHROPIC_API_KEY"] = ""

from fixtures import make_transcript  # noqa: E402
from vedit import boundaries, reels  # noqa: E402
from vedit.config import settings  # noqa: E402

settings.anthropic_api_key = ""
settings.backend_pref = "off"


def _inside_word(words, t):
    return any(w["start"] + 0.01 < t < w["end"] - 0.01 for w in words)


# --- Kelimeye oturtma --------------------------------------------------------
def test_snap_start_never_cuts_a_word():
    words = boundaries.words_of(make_transcript([(0.0, "bir iki üç dört beş")])["segments"])
    mid = (words[2]["start"] + words[2]["end"]) / 2
    s = boundaries.snap_start(words, mid)                     # kelimenin ortası: kelime dahil edilir
    assert s <= words[2]["start"] and s >= words[1]["end"]
    s = boundaries.snap_start(words, mid, floor=mid)          # dahil edilemiyorsa atlanır
    assert s >= words[2]["end"] and s <= words[3]["start"]


def test_snap_end_never_cuts_a_word():
    words = boundaries.words_of(make_transcript([(0.0, "bir iki üç dört beş")])["segments"])
    mid = (words[2]["start"] + words[2]["end"]) / 2
    e = boundaries.snap_end(words, mid)
    assert e >= words[2]["end"] and e <= words[3]["start"]
    e = boundaries.snap_end(words, mid, ceil=mid)
    assert e <= words[2]["start"] and e >= words[1]["end"]


def test_overlapping_reels_do_not_start_mid_word(monkeypatch):
    """Claude iki reel'i çakıştırırsa ikincisi eskiden öncekinin bitişine (kelime ortası) kırpılıyordu."""
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript([(1.0 + k * 3.0, f"cümle {k} bir iki üç dört") for k in range(12)], duration=40)
    segs = tr["segments"]

    def fake(content, system="", **kw):
        if "BAŞLAMASI" in system or "BİTMESİ" in system:
            return {}
        return {"reels": [{"start_id": 0, "end_id": 6, "title": "A"}, {"start_id": 5, "end_id": 11, "title": "B"}]}

    monkeypatch.setattr(reels, "call_json", fake)
    out, _ = reels.split_reels("x.mp4", tr, {"duration": 40.0, "has_video": False})
    words = boundaries.words_of(segs)
    assert len(out) == 2 and out[0].end <= out[1].start
    for r in out:
        assert not _inside_word(words, r.start) and not _inside_word(words, r.end)


# --- Puanlı adaylar ----------------------------------------------------------
TWO = [(1.0, "selam arkadaşlar bugün kahve demlemeyi anlatacağım"),
       (5.0, "kahve taze çekilmiş olmalı kahve çekirdeği önemli"),
       (9.0, "kahve suyu doksan derece olsun kahve demlenir"),
       (13.0, "beğendiyseniz takip etmeyi unutmayın"),
       (16.0, "merhaba arkadaşlar şimdi bisiklet bakımına geçiyoruz"),
       (20.0, "bisiklet zinciri yağlanmalı bisiklet lastiği şişirilmeli"),
       (24.0, "bisiklet freni kontrol edilmeli bisiklet sürüşe hazır")]


def test_candidates_rank_real_boundary_highest():
    segs = make_transcript(TWO)["segments"]
    cands = boundaries.candidates(segs, min_score=0.0)
    best = max(cands, key=lambda c: c["score"])
    assert best["before_id"] == 4
    assert any("açılış" in w for w in best["why"]) and any("kapanış" in w for w in best["why"])
    assert "#4 öncesi" in boundaries.prompt_lines(cands)


def test_topic_shift_peaks_between_topics():
    segs = make_transcript(TWO)["segments"]
    shift = boundaries.topic_shift(segs, k=3)
    assert len(shift) == len(segs) - 1
    assert max(range(len(shift)), key=lambda i: shift[i]) in (2, 3)   # #3/#4 ya da #2/#3 arası


def test_heuristic_splits_on_opening_and_closing_without_long_pause():
    # İki reel arasında yalnızca ~1 sn duraklama var (eski sezgisel bölme ≥3 sn arıyordu)
    sents = [(1.0, "selam arkadaşlar bugün kahve demlemeyi anlatacağım")]
    sents += [(5.0 + j * 4.0, f"kahve çekirdeği taze olmalı kahve suyu sıcak {j}") for j in range(4)]
    sents += [(21.0, "beğendiyseniz takip etmeyi unutmayın")]
    sents += [(24.5, "merhaba arkadaşlar şimdi bisiklet bakımına geçiyoruz")]
    sents += [(28.5 + j * 4.0, f"bisiklet zinciri yağlanmalı bisiklet freni {j}") for j in range(4)]
    tr = make_transcript(sents, duration=46)
    second = next(s for s in tr["segments"] if s["text"].startswith("merhaba"))
    out, method = reels.split_reels("x.mp4", tr, {"duration": 46.0, "has_video": False})
    assert method == "heuristic" and len(out) == 2
    assert tr["segments"][second["id"] - 1]["end"] <= out[1].start <= second["start"]


# --- Başlangıç kontrolü --------------------------------------------------------
PREP = [(1.0, "hazır mısın kayıtta mı tamam"),
        (4.0, "üç iki bir"),
        (6.0, "selam arkadaşlar bugün size üç kahve sırrını anlatacağım"),
        (10.0, "birinci sır taze çekirdek kullanmak"),
        (14.0, "ikinci sır doğru su sıcaklığı"),
        (18.0, "üçüncü sır demleme süresi"),
        (22.0, "takip etmeyi unutmayın")]


def test_start_check_skips_prep_talk(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(PREP, duration=26)
    hook = 2

    def fake(content, system="", **kw):
        if "BAŞLAMASI" in system:
            assert "hazır mısın" in content[0]["text"]
            return {"start_id": hook, "changed": True, "reason": "kanca 'selam arkadaşlar' ile başlıyor"}
        if "BİTMESİ" in system:
            return {}
        return {"reels": [{"start_id": 0, "end_id": 6, "title": "Kahve sırları"}]}   # hazırlık dahil edilmiş

    monkeypatch.setattr(reels, "call_json", fake)
    out, _ = reels.split_reels("x.mp4", tr, {"duration": 26.0, "has_video": False})
    segs = tr["segments"]
    assert len(out) == 1
    assert segs[hook - 1]["end"] <= out[0].start <= segs[hook]["start"]
    assert "Başlangıç" in out[0].notes and out[0].hook.startswith("selam")


def test_start_check_never_goes_before_previous_reel(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(TWO, duration=30)

    def fake(content, system="", **kw):
        if "BAŞLAMASI" in system:
            return {"start_id": 0, "changed": True, "reason": "yanlış"}     # önceki reel'in içine
        if "BİTMESİ" in system:
            return {}
        return {"reels": [{"start_id": 0, "end_id": 3, "title": "Kahve"}, {"start_id": 4, "end_id": 6, "title": "Bisiklet"}]}

    monkeypatch.setattr(reels, "call_json", fake)
    out, _ = reels.split_reels("x.mp4", tr, {"duration": 30.0, "has_video": False})
    assert len(out) == 2 and out[0].end <= out[1].start
    assert out[1].start >= tr["segments"][3]["end"]


# --- Uzun videoda pencereli bölme ----------------------------------------------
def test_long_video_is_split_in_overlapping_windows(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    reel_len, n = 90.0, 20                                # 20 reel × 90 sn = 30 dk
    sents = []
    for k in range(n):
        sents += [(k * reel_len + 1.0 + j * 8.0, f"reel {k} cümle {j} bir iki üç") for j in range(10)]
    tr = make_transcript(sents, duration=n * reel_len)
    segs = tr["segments"]
    windows = []

    def fake(content, system="", **kw):
        if "BAŞLAMASI" in system or "BİTMESİ" in system:
            return {}
        ids = [s["id"] for s in segs if f"#{s['id']} [" in content[0]["text"]]
        lo, hi = segs[ids[0]]["start"], segs[ids[-1]]["end"]
        windows.append((lo, hi))
        out = []
        for k in range(n):                                # pencerede başı görülen her reel
            group = [s for s in segs if s["id"] in ids and s["text"].startswith(f"reel {k} ")]
            if group and group[0]["text"].startswith(f"reel {k} cümle 0"):
                out.append({"start_id": group[0]["id"], "end_id": group[-1]["id"], "title": f"R{k}",
                            "complete": group[-1]["text"].startswith(f"reel {k} cümle 9")})
        return {"reels": out}

    monkeypatch.setattr(reels, "call_json", fake)
    out, _ = reels.split_reels("x.mp4", tr, {"duration": n * reel_len, "has_video": False})
    assert len(windows) >= 3 and all(hi - lo <= reels.SPLIT_MAX_SINGLE_SEC for lo, hi in windows)
    assert [r.title for r in out] == [f"R{k}" for k in range(n)]      # hiçbiri kaybolmadı, tekrar yok
