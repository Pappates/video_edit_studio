"""Reel sıkılaştırma: sıkı sessizlik + Claude'un reel'e özel kesimleri (sahte Claude yanıtıyla)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["ANTHROPIC_API_KEY"] = ""

from fixtures import make_transcript  # noqa: E402
from vedit import tighten  # noqa: E402
from vedit.config import settings  # noqa: E402
from vedit.detector import Cut  # noqa: E402

settings.anthropic_api_key = ""
settings.backend_pref = "off"

# Wavelength benzeri reel: kanca, kategori yazma lojistiği, oyun, sonuç
GAME = [
    (0.5, "Bugün Wavelength oynuyoruz bakalım kim kazanacak"),       # 0 kanca
    (4.5, "dur şu kategoriyi yazayım kalem nerede"),                   # 1 lojistik
    (8.5, "tamam değiştirelim başka kategori olsun"),                  # 2 lojistik
    (14.0, "kategori sıcak soğuk ipucu olarak çorba diyorum"),        # 3 oyun (2 sn sessizlikten sonra)
    (18.0, "bence tam ortası değil biraz sıcak tarafı"),               # 4 oyun
    (22.0, "ve cevap doğru tam isabet inanılmaz"),                     # 5 sonuç
]
REEL = {"id": "reel01", "start": 0.3, "end": 26.0, "title": "Wavelength", "hook": "Bugün Wavelength oynuyoruz",
        "clean": True}


def test_tight_silences_inside_reel_only():
    tr = make_transcript(GAME)
    cuts = tighten.tight_silences(tr["segments"], REEL["start"], REEL["end"], "medium")
    # 3. ve 4. cümle arası (segs[2] bitişi → 14.0) uzun sessizlik kısaltılır, reel dışına taşmaz
    gap_start = tr["segments"][2]["end"]
    long_gap = [c for c in cuts if c.start > gap_start and c.end < 14.1]
    assert long_gap and all(c.kind == "silence" and c.source == "tighten" for c in cuts)
    assert all(REEL["start"] <= c.start and c.end <= REEL["end"] for c in cuts)
    kept_gap = 14.0 - gap_start - long_gap[0].duration
    assert abs(kept_gap - tighten.LEVELS["medium"]["silence_keep"]) < 0.05


def test_claude_cuts_map_segments_and_skip_already_cut(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(GAME)
    segs = tr["segments"]
    seen = {}

    def fake_call_json(content, system="", **kw):
        if "denetçisi" in system:     # akış kontrolü: değişiklik yok
            return {"restore": []}
        seen["prompt"] = content[0]["text"]
        seen["system"] = system
        seen["images"] = [b for b in content if b.get("type") == "image"]
        return {"cuts": [{"start_id": 1, "end_id": 2, "kind": "logistics", "reason": "Kategori yazma", "confidence": 0.9},
                         {"start_id": 0, "end_id": 5, "kind": "slow", "reason": "hepsi"},           # geçersiz: tüm reel
                         {"start_id": 42, "end_id": 43, "kind": "slow", "reason": "olmayan"},
                         {"start_id": 4, "end_id": 4, "kind": "slow", "reason": "zaten kesilmiş segment"},
                         {"start_id": 3, "end_id": 3, "kind": "redundant", "reason": "emin değil", "confidence": 0.3}],
                "summary": "Lojistik kesildi"}

    monkeypatch.setattr(tighten, "call_json", fake_call_json)
    # Genel temizlik 4. segmenti zaten kesmiş olsun → Claude'a gösterilmemeli
    base = [Cut(segs[4]["start"] - 0.05, segs[4]["end"] + 0.05, "retake", "baştan alındı")]
    res = tighten.tighten_reel(tr, REEL, base, "medium")
    assert "#4" not in seen["prompt"] and "#1" in seen["prompt"] and "Orta" in seen["prompt"]
    content = [c for c in res["tighten"] if c["kind"] != "silence"]
    assert len(content) == 2                                    # tüm-reel, olmayan id ve kesilmiş segment atıldı
    logi = content[0]
    assert logi["kind"] == "logistics" and logi["enabled"] and "kalem" in logi["text"]
    assert segs[0]["end"] <= logi["start"] <= segs[1]["start"] and segs[2]["end"] <= logi["end"] <= segs[3]["start"]
    assert content[1]["enabled"] is False                       # düşük güven: kapalı gelir
    assert res["tight_note"] == "Lojistik kesildi" and res["tight_level"] == "medium"
    assert res["tight_after"] < res["tight_before"] - 6


def test_without_claude_only_silences():
    tr = make_transcript(GAME)
    res = tighten.tighten_reel(tr, REEL, [], "aggressive")
    assert res["tighten"] and all(c["kind"] == "silence" for c in res["tighten"])
    assert "Claude bağlı değil" in res["tight_note"]


def test_reel_keeps_respects_clean_flag_and_toggles():
    base = [Cut(2.0, 3.0, "silence", "x")]
    reel = {"start": 0.0, "end": 10.0, "clean": True,
            "tighten": [Cut(5.0, 6.0, "logistics", "y").to_dict(), {**Cut(7.0, 8.0, "slow", "z").to_dict(), "enabled": False}]}
    assert tighten.reel_keeps(reel, base) == [(0.0, 2.0), (3.0, 5.0), (6.0, 10.0)]
    reel["clean"] = False
    assert tighten.reel_keeps(reel, base) == [(0.0, 5.0), (6.0, 10.0)]


# --- Ses seviyesiyle doğrulanan sessizlik, kırıntı temizliği, kareler ve içerik notu --------------
def test_tight_silence_spares_loud_gaps():
    """Kelime yok ama ses var (kahkaha/tepki): yalnızca gerçekten sessiz kısım kesilir."""
    tr = make_transcript(GAME)
    segs = tr["segments"]
    gap_a, gap_b = segs[2]["end"], segs[3]["start"]            # ~10.4 → 14.0
    quiet = [(gap_a + 2.0, gap_b)]                              # ilk 2 sn kahkaha, sonrası sessiz
    cuts = tighten.tight_silences(segs, REEL["start"], REEL["end"], "light", quiet)
    in_gap = [c for c in cuts if gap_a <= c.start < gap_b]
    assert in_gap and all(c.start >= gap_a + 2.0 for c in in_gap)   # kahkaha kesilmedi
    # Ses ölçümü yoksa (quiet=None) eski davranış: tüm boşluk adaydır
    assert any(c.start < gap_a + 1.0 for c in tighten.tight_silences(segs, REEL["start"], REEL["end"], "light"))


def test_refine_base_silence_cuts_splits_on_noise():
    base = [Cut(10.0, 16.0, "silence", "6 sn"), Cut(20.0, 21.0, "repeat", "tekrar")]
    out = tighten.refine_silence_cuts(base, [(10.0, 12.0), (14.0, 16.0)])
    assert [(c.start, c.end, c.kind) for c in out] == [(20.0, 21.0, "repeat"), (10.0, 12.0, "silence"),
                                                        (14.0, 16.0, "silence")] or \
           sorted((c.start, c.end) for c in out) == [(10.0, 12.0), (14.0, 16.0), (20.0, 21.0)]


def test_smooth_keeps_removes_slivers():
    keeps = [(0.0, 3.0), (3.05, 5.0), (5.5, 5.57), (6.0, 9.0)]
    assert tighten.smooth_keeps(keeps) == [(0.0, 5.0), (6.0, 9.0)]   # 0.05 sn'lik kesim yok, 0.07 sn'lik parça atıldı


def test_light_level_keeps_more_breath():
    lv = tighten.LEVELS
    assert lv["light"]["silence_keep"] >= 0.5 and lv["light"]["silence_min"] >= 1.2
    assert lv["light"]["silence_keep"] > lv["medium"]["silence_keep"] > lv["aggressive"]["silence_keep"]


def test_frames_and_context_reach_claude(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "backend_pref", "api")
    seen = {}

    def fake(content, system="", **kw):
        seen["content"], seen["system"] = content, system
        return {"cuts": [], "summary": ""}
    monkeypatch.setattr(tighten, "call_json", fake)
    img = tmp_path / "f.jpg"
    img.write_bytes(b"x")
    tighten.tighten_reel(make_transcript(GAME), REEL, [], "light", frames=[(5.0, img)],
                         context="Frekans oyunu: ibreyi yönlendirmek oyunun parçası")
    text = seen["content"][0]["text"]
    assert "İçerik notu (ekipten): Frekans oyunu" in text and "kareler geliyor" in text
    assert any(b.get("type") == "image" for b in seen["content"])
    assert "OYUNUN KENDİSİ" in seen["system"] and "sola doğru" in seen["system"]


# --- Genel temizliğin 'muhabbet' kesimleri kısaltılmış reel'de kısaltma adımına bırakılır -------------
def test_chatter_deferred_to_reel_tighten(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(GAME)
    segs = tr["segments"]
    # Genel temizlik 1. ve 2. segmenti (oyun içi lojistik/yön tarifi) "muhabbet" sanmış olsun
    chat = Cut(segs[1]["start"] - 0.05, segs[2]["end"] + 0.05, "chatter", "Claude: kamera/konum ayarı")
    seen = {}

    def fake(content, system="", **kw):
        seen["text"] = content[0]["text"]
        return {"cuts": [], "summary": "oyun konuşması, kesilmedi"}
    monkeypatch.setattr(tighten, "call_json", fake)
    res = tighten.tighten_reel(tr, REEL, [chat], "light")
    assert f"#1 " in seen["text"] and "genel temizlik 'muhabbet' dedi" in seen["text"]   # Claude görüyor
    reel = {**REEL, **res}
    keeps = tighten.reel_keeps(reel, [chat])
    mid = (segs[1]["start"] + segs[1]["end"]) / 2
    assert any(a <= mid <= b for a, b in keeps)                       # Claude kesmedi → reel'de kaldı
    # Kısaltılmamış reel'de genel temizliğin kararı eskisi gibi geçerli
    assert not any(a <= mid <= b for a, b in tighten.reel_keeps({**REEL, "tight_level": ""}, [chat]))


def test_chatter_kept_as_cut_when_claude_off():
    tr = make_transcript(GAME)
    segs = tr["segments"]
    chat = Cut(segs[1]["start"] - 0.05, segs[2]["end"] + 0.05, "chatter", "Claude: muhabbet")
    res = tighten.tighten_reel(tr, REEL, [chat], "light", use_claude=False)
    mid = (segs[1]["start"] + segs[1]["end"]) / 2
    assert not any(a <= mid <= b for a, b in tighten.reel_keeps({**REEL, **res}, [chat]))


# --- Yapı haritası, korunan cümleler, akış kontrolü ---------------------------------------------
def _fake(responses, seen=None):
    """Sisteme göre sahte Claude: kısaltma ve akış kontrolü ayrı yanıtlar."""
    def fn(content, system="", **kw):
        key = "verify" if "denetçisi" in system else "tighten"
        if seen is not None:
            seen.setdefault(key, []).append(content if isinstance(content, str) else content[0]["text"])
        return responses.get(key, {})
    return fn


def test_protected_beats_are_never_cut(monkeypatch):
    """Claude sonucu da içeren geniş bir kesim önerse bile kanca/doruk/sonuç kesilmez; kesim bölünür."""
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(GAME)
    segs = tr["segments"]
    monkeypatch.setattr(tighten, "call_json", _fake({"tighten": {
        "beats": [{"start_id": 0, "end_id": 0, "role": "hook"},
                  {"start_id": 1, "end_id": 2, "role": "filler"},
                  {"start_id": 3, "end_id": 3, "role": "development", "keep": "must"},
                  {"start_id": 4, "end_id": 4, "role": "development", "keep": "optional"},
                  {"start_id": 5, "end_id": 5, "role": "payoff"}],
        "cuts": [{"start_id": 0, "end_id": 2, "kind": "logistics", "reason": "giriş + yazma", "confidence": 0.9},
                 {"start_id": 3, "end_id": 5, "kind": "slow", "reason": "tur ve sonuç", "confidence": 0.9}]}}))
    res = tighten.tighten_reel(tr, REEL, [], "aggressive")
    content = [c for c in res["tighten"] if c["kind"] != "silence"]
    cut_ids = {k for c in content for k in c["seg_ids"]}
    assert cut_ids == {1, 2, 4}                                  # kanca #0, must #3, sonuç #5 kaldı
    assert all(not (c["start"] < segs[0]["end"] and c["end"] > segs[0]["start"]) for c in content)
    assert [b["role"] for b in res["tight_beats"]] == ["hook", "filler", "development", "development", "payoff"]


def test_first_and_last_segment_protected_without_beats(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(GAME)
    monkeypatch.setattr(tighten, "call_json", _fake({"tighten": {
        "cuts": [{"start_id": 0, "end_id": 1, "kind": "slow", "reason": "x", "confidence": 0.9},
                 {"start_id": 4, "end_id": 5, "kind": "slow", "reason": "y", "confidence": 0.9}]}}))
    res = tighten.tighten_reel(tr, REEL, [], "aggressive")
    cut_ids = {k for c in res["tighten"] if c["kind"] != "silence" for k in c["seg_ids"]}
    assert cut_ids == {1, 4}


def test_flow_check_restores_cut_that_breaks_the_story(monkeypatch):
    """Mantık kontrolü (verify_coherence), sonucu havada bırakan kesimi geri açar: silinmez, kapalı gelir."""
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(GAME)
    seen = {}
    cuts = {"cuts": [{"start_id": 1, "end_id": 2, "kind": "logistics", "reason": "yazma", "confidence": 0.9},
                     {"start_id": 3, "end_id": 4, "kind": "slow", "reason": "tur", "confidence": 0.9}]}
    monkeypatch.setattr(tighten, "call_json", _fake({"tighten": cuts, "verify": {"revert": []}}))
    res0 = tighten.tighten_reel(tr, REEL, [], "aggressive")
    # Claude'un kesim sırası: 0 = lojistik (#1-#2), 1 = tur (#3-#4)
    monkeypatch.setattr(tighten, "call_json", _fake({
        "tighten": cuts, "verify": {"revert": [{"idx": 1, "reason": "ipucu kesilince sonuç havada kalıyor"}]}}, seen))
    res = tighten.tighten_reel(tr, REEL, [], "aggressive")
    turn = next(c for c in res["tighten"] if c["kind"] == "slow")
    assert turn["enabled"] is False and "geri açtı" in turn["reason"]
    logi = next(c for c in res["tighten"] if c["kind"] == "logistics")
    assert logi["enabled"] is True
    body = seen["verify"][-1]
    assert "KESİLDİ" in body and "Cevaplar" not in body                  # kalan metin, kesilen yerler işaretli
    assert res["tight_after"] > res0["tight_after"]


def test_flow_check_failure_keeps_cuts(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(GAME)

    def fake(content, system="", **kw):
        if "denetçisi" in system:
            raise tighten.ClaudeError("zaman aşımı")
        return {"cuts": [{"start_id": 1, "end_id": 2, "kind": "logistics", "reason": "yazma", "confidence": 0.9}]}

    monkeypatch.setattr(tighten, "call_json", fake)
    res = tighten.tighten_reel(tr, REEL, [], "medium")
    assert any(c["kind"] == "logistics" and c["enabled"] for c in res["tighten"])


def test_general_repeat_cut_is_deferred_to_reel_context(monkeypatch):
    """Genel temizliğin 'tekrar' kesimi reel'e doğrudan uygulanmaz; Claude'a not olarak gösterilir."""
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(GAME)
    segs = tr["segments"]
    rep = Cut(segs[4]["start"] - 0.05, segs[4]["end"] + 0.05, "repeat", "Tekrar eden cümle")
    seen = {}
    monkeypatch.setattr(tighten, "call_json", _fake({"tighten": {"cuts": []}}, seen))
    tighten.tighten_reel(tr, REEL, [rep], "medium")
    assert "#4" in seen["tighten"][0] and "'tekrar' dedi" in seen["tighten"][0]
    assert tighten.reel_base_cuts({**REEL, "tight_level": "medium"}, [rep]) == []
    assert tighten.reel_base_cuts(REEL, [rep]) == [rep]                     # kısaltılmamış reel'de geçerli


def test_answerer_words_only_cut_for_logistics_or_repeat(monkeypatch):
    """Cevaplayanın (answerer) zorlandığı anlar 'yavaş' diye kesilmez; birebir tekrar kesilebilir."""
    monkeypatch.setattr(settings, "backend_pref", "api")
    quiz = [(0.5, "Lukaku nereden geldi nereye gitti"), (4.0, "Chelsea değil mi ipucu istiyorum"),
            (8.0, "ipucu tamam premier lig değil"), (12.0, "Inter Inter"), (15.0, "Inter Inter"),
            (18.0, "doğru Inter")]
    tr = make_transcript(quiz)
    for s in tr["segments"]:
        s["speaker"] = "S1" if s["id"] in (1, 3, 4) else "S2"
    reel = {**REEL, "end": 21.0}
    monkeypatch.setattr(tighten, "call_json", _fake({"tighten": {
        "answerer": "S1",
        "cuts": [{"start_id": 1, "end_id": 2, "kind": "slow", "reason": "uzun düşünme", "confidence": 0.9},
                 {"start_id": 4, "end_id": 4, "kind": "redundant", "reason": "birebir tekrar", "confidence": 0.9}]}}))
    res = tighten.tighten_reel(tr, reel, [], "aggressive")
    cut_ids = sorted(k for c in res["tighten"] if c["kind"] != "silence" for k in c["seg_ids"])
    assert cut_ids == [2, 4]          # #1 (cevaplayan, 'yavaş') korundu; #2 soranınki kesildi; #4 tekrar kesildi


def test_answerer_guard_relaxed_when_over_target(monkeypatch):
    """Orta yol: hedef süre aşılıyorsa cevaplayanın uzun takılması kısaltılabilir; 'must' segmentler kalır."""
    monkeypatch.setattr(settings, "backend_pref", "api")
    quiz = [(0.5, "Lukaku nereden geldi nereye gitti"), (4.0, "Chelsea değil mi dur dur bulacağım"),
            (8.0, "Napoli mi yok Napoli değil şey"), (12.0, "ipucu istiyorum"), (15.0, "ipucu İtalya"),
            (18.0, "Inter Inter"), (21.0, "doğru Inter")]
    tr = make_transcript(quiz)
    for s in tr["segments"]:
        s["speaker"] = "S1" if s["id"] in (1, 2, 3, 5) else "S2"
    reel = {**REEL, "end": 24.0}
    seen = {}
    resp = {"tighten": {"answerer": "S1",
                        "beats": [{"start_id": 3, "end_id": 5, "role": "development", "keep": "must"}],
                        "cuts": [{"start_id": 1, "end_id": 3, "kind": "slow", "reason": "uzun takılma",
                                  "confidence": 0.9}]}}
    monkeypatch.setattr(tighten, "call_json", _fake(resp, seen))
    res = tighten.tighten_reel(tr, reel, [], "medium", target_sec=10)
    cut_ids = sorted(k for c in res["tighten"] if c["kind"] != "silence" for k in c["seg_ids"])
    assert cut_ids == [1, 2]                     # takılma kısaldı; ipucu isteği (#3, must) kaldı
    assert "HEDEF SÜRE AŞILIYOR" in seen["tighten"][0]
    monkeypatch.setattr(tighten, "call_json", _fake(resp))
    res = tighten.tighten_reel(tr, reel, [], "medium")      # hedef yok: cevaplayan korunur
    assert not [c for c in res["tighten"] if c["kind"] != "silence"]


# --- Sonuç anı ve kesim ucundaki kısa söz -------------------------------------------------------
FREKANS = [(0.5, "kategori iyi şutör kötü şutör"), (4.0, "Desmond Bane mi sola doğru"),
           (8.0, "biraz daha evet yeterli"),                 # kilitleme sözü → ~3 sn sessizlik (sonuç ekranı)
           (14.0, "güzel böyle miydi ya"), (17.5, "yeni kategori geliyor hazır mısın"),
           (21.0, "tamam başlıyorum")]


def test_reveal_span_after_lock_word_in_game():
    tr = make_transcript(FREKANS)
    segs = tr["segments"]
    reel = {"start": 0.3, "end": 24.0, "format": "game"}
    spans = tighten.reveal_spans(segs, reel)
    yeterli_end = segs[2]["words"][-1]["end"]
    assert spans and abs(spans[0][0] - yeterli_end) < 0.01
    guzel = segs[3]["words"][0]["start"]
    assert any(a <= guzel + 1.0 <= b for a, b in spans)              # "güzel"in başı da korunur
    assert tighten.reveal_spans(segs, {**reel, "format": "list"}) == []   # yalnızca oyun reel'leri


def test_protected_span_survives_silence_and_content_cuts(monkeypatch):
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript(FREKANS)
    segs = tr["segments"]
    reel = {"id": "reel01", "start": 0.3, "end": 24.0, "title": "Frekans", "format": "game", "clean": True}
    # Claude "güzel böyle miydi ya"yı da yeni kategori lojistiğine katsın (gerçek hata)
    monkeypatch.setattr(tighten, "call_json", _fake({"tighten": {"cuts": [
        {"start_id": 3, "end_id": 4, "kind": "logistics", "reason": "yeni kategori hazırlığı", "confidence": 0.9}]}}))
    res = tighten.tighten_reel(tr, reel, [], "aggressive")
    keeps = tighten.reel_keeps({**reel, **res}, [])
    gap_mid = (segs[2]["end"] + segs[3]["start"]) / 2
    def kept(t):
        return any(a <= t <= b for a, b in keeps)
    assert kept(gap_mid)                                          # sonuç ekranı kesilmedi
    assert kept(segs[3]["words"][0]["start"] + 0.1)               # "güzel" duyuluyor
    assert not kept(segs[4]["start"] + 1.0)                       # lojistiğin geri kalanı yine kesik


def test_short_tail_of_content_cut_is_spared(monkeypatch):
    """'Tamam.' (Whisper'ın yanlış duyduğu ipucu) uzun bir düşünme kesiminin ucundaysa kesilmez."""
    monkeypatch.setattr(settings, "backend_pref", "api")
    tr = make_transcript([(0.5, "son tur iyi savunmacı kötü savunmacı"), (4.0, "kim denebilir ne diyebiliriz ya"),
                          (8.0, "çok zor çok zor baskı hissettik"), (11.6, "Tamam."),
                          (12.8, "kötü savunmacıya doğru")])
    monkeypatch.setattr(tighten, "call_json", _fake({"tighten": {"cuts": [
        {"start_id": 1, "end_id": 3, "kind": "waiting", "reason": "düşünme", "confidence": 0.9}]}}))
    res = tighten.tighten_reel(tr, {**REEL, "end": 16.0}, [], "aggressive")
    cut_ids = {k for c in res["tighten"] if c["kind"] != "silence" for k in c["seg_ids"]}
    assert cut_ids == {1, 2}


def test_with_protected_merges_ranges():
    keeps = [(0.0, 2.0), (5.0, 8.0)]
    assert tighten.with_protected(keeps, [(1.5, 3.0), (7.5, 9.0), (20, 30)], 0.0, 10.0) == [(0.0, 3.0), (5.0, 9.0)]


def test_lock_word_without_dial_context_is_ignored():
    """'iyi şutör kötü şutör tamam' (kategori onayı) sonuç anı sayılmaz; ibre yönlendirmesi gerekir."""
    tr = make_transcript([(0.5, "iyi şutör kötü şutör tamam"), (5.0, "Desmond Bane mi")])
    assert tighten.reveal_spans(tr["segments"], {"start": 0.3, "end": 9.0, "format": "game"}) == []


def test_dur_or_daha_alone_is_not_dial_context():
    tr = make_transcript([(0.5, "dur abi dur iyi savunmacı kötü savunmacı tamam"), (6.0, "savunmacı çeviriyorum")])
    assert tighten.reveal_spans(tr["segments"], {"start": 0.3, "end": 9.0, "format": "game"}) == []
    tr = make_transcript([(0.5, "biraz daha aşağı al tamam tamam"), (5.0, "çok güzel")])
    assert tighten.reveal_spans(tr["segments"], {"start": 0.3, "end": 9.0, "format": "game"})
