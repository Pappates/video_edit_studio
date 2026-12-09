"""Uzun bir çekimden birden çok reel'i ayırma.

Videoda reels'ler arasında belirgin bir işaret olmadığı varsayılır. Sınırlar üç sinyalle bulunur:
  1. Transkript: konu değişimi, giriş/kapanış kalıpları ("selam arkadaşlar", "takip etmeyi unutmayın")
  2. Duraklamalar: konuşmanın uzun süre kesildiği yerler
  3. Görüntü: sahne/kadraj/kıyafet/mekân değişimi (ffmpeg sahne tespiti + Claude vision)

Claude, numaralı transkript + aday sınırlar + zaman etiketli karelerle karar verir; segment
numarasıyla cevap verdiği için zamanlar uydurulmaz. API anahtarı yoksa sezgisel bölme yapılır.
"""
from __future__ import annotations

import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import boundaries, markers, media
from .claude_client import ClaudeError, call_json, image_block, text_block
from .claude_review import fmt_segment
from .config import settings

MAX_FRAMES = 48
MIN_REEL_SEC = 8.0
# Bundan uzun aralık tek Claude çağrısına verilmez: pencere pencere bölünür (dikkat dağılmasın,
# kare yoğunluğu düşmesin). Pencereler WINDOW_OVERLAP_SEC kadar üst üste biner.
SPLIT_WINDOW_SEC = 600.0
SPLIT_MAX_SINGLE_SEC = 840.0
WINDOW_OVERLAP_SEC = 120.0


@dataclass
class Reel:
    start: float
    end: float
    title: str = ""
    hook: str = ""
    summary: str = ""
    caption: str = ""
    hashtags: list[str] = field(default_factory=list)
    confidence: float = 0.7
    notes: str = ""
    enabled: bool = True
    clean: bool = True              # reel içindeki tekrar/sessizlikleri de kes
    id: str = ""
    seg_ids: list[int] = field(default_factory=list)
    source: str = "claude"
    visuals: list[dict] = field(default_factory=list)   # konuya göre görseller (vedit.visuals)
    # Reel'e özel sıkılaştırma (vedit.tighten): Cut sözlükleri ve özet
    tighten: list[dict] = field(default_factory=list)
    tight_level: str = ""
    tight_target: float | None = None
    tight_note: str = ""
    tight_before: float = 0.0
    tight_after: float = 0.0
    tight_beats: list[dict] = field(default_factory=list)   # kısaltmanın yapı haritası (kanca/gelişme/sonuç…)
    tight_protect: list = field(default_factory=list)       # hiçbir kesimin kırpmadığı aralıklar (oyunda sonuç anı)
    # Altyazı isim düzeltmesi (vedit.names): {"fixes": [{heard, correct}], "foreign": [...]}; boş = sorulmadı
    name_fixes: dict = field(default_factory=dict)
    # Reel türü (bölmede Claude seçer): game | list | versus | talk | other. versus → enrich (fotoğraf) açık,
    # list → tahmin panosu (vedit.board).
    format: str = ""
    marker: str = ""          # çekimde söylenen işaret ("2. reel", "yeni reel")
    retake: str = ""          # aynı numara sonra yeniden çekildiyse açıklama (bu reel kapalı gelir)
    # İçerik ekle: işaretliyse konuya göre görseller (oyuncu/takım resimleri, sıra numaraları) eklenir.
    # Oyun reel'lerinde kapalı bırakılır; kapalıysa görsel aranmaz ve render'a görsel konmaz.
    enrich: bool = False
    enrich_done: bool = False      # bu reel için görsel araması yapıldı (render tekrar aramasın)
    # Dikey yerleşim: "" otomatik (reel'in kendi karesine bakılır), "talk" sohbet (yalnızca yüzler),
    # "game" ekran/oyun + yüzler. Otomatik tespitin sonucu layout_regions'ta saklanır.
    layout_kind: str = ""
    layout_regions: dict = field(default_factory=dict)
    # Tahmin / Sıralama Panosu (vedit.board): {"enabled": bool, "title": str, "count": int, ...}
    board: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration"] = round(self.duration, 2)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Reel":
        r = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        if "enrich" not in d:          # eski işler: görseli bulunmuş reel'ler içerikli sayılır
            r.enrich = bool(r.visuals)
        return r


SYSTEM = """Sen bir sosyal medya video editörüsün. Sana tek bir ham çekim veriliyor; içinde arka arkaya çekilmiş
BİRDEN FAZLA bağımsız reel (dikey kısa video) var. Aralarında belirgin bir ayraç yok.

Görevin her reel'in nerede başlayıp bittiğini bulmak:
- Her reel kendi içinde bütün bir konu/mesajdır; genelde bir giriş (hook) ile başlar, bir kapanış/çağrı ile biter.
- Sınır ipuçları: konu değişimi, yeni bir selamlama/giriş, uzun duraklama, kadraj/mekân/kıyafet/ışık değişimi (karelere bak).
- Aynı reel birden fazla kez baştan çekilmişse, SON TAM denemeyi seç; önceki yarım denemeleri 'discarded'a koy.
- Reels arasındaki hazırlık konuşmaları, kamera ayarı, gülüşmeler 'discarded' olur.
- Aday sınırlar PUANLIDIR ve gerekçesi yazılıdır (işaret, açılış/kapanış kalıbı, duraklama P, sahne S,
  konu değişimi). Yüksek puanlı aday güçlü ipucudur ama tek başına karar değildir: içeriğe bak.
  Tek bir duraklama ya da sahne değişimi reel içinde de olur; iki güçlü sinyal birlikteyse sınır kesindir.
- start_id reel'in GERÇEK ilk cümlesi olmalı: kanca/açılış. Öncesindeki "hazır mısın", "kayıtta mı",
  "3 2 1", "tamam başlıyorum", kamera ayarı reel'e girmez. end_id kapanış/sonuç cümlesi olmalı.
- Yeniden çekilen reel'de genelde son TAM deneme en iyisidir; ama son deneme yarım kaldıysa ya da
  bozulduysa önceki tam denemeyi seç ve diğerlerini 'discarded'a koy.
- Bir reel genelde 15-90 sn'dir; 8 sn'den kısa parçalar reel değildir.
- Reel içindeki küçük takılmaları dert etme; onları ayrı bir adım temizliyor.
- "S1:", "S2:" etiketleri konuşmacıyı gösterir; kamera arkasından gelen kısa yönlendirmeler reel'e dahil değildir.
- OYUNLAR: Bir oyun reel'i (Frekans/Wavelength, quiz, tahmin oyunu vb.) BİRDEN FAZLA TUR içerir. Turlar
  arasında kategori değişir, "hazır mısın", "yeni kategori", "bakabilirsin" denir — bunlar YENİ REEL DEĞİLDİR,
  aynı oyunun devamıdır. Karelerde skor/tur sayacı (ör. "TUR 3", "6/10") devam ediyorsa oyun sürüyor.
  Bir tur sonucunu gösteren ekran oyunun sonu değildir. Reel, oyunun BİTİŞİYLE biter: kazanma/bitiş ekranı
  ("Başardınız", skor hedefe ulaştı), son tepkiler; ardından gelen "bir tane daha oynayalım mı" yeni
  hazırlıktır.
- REEL İŞARETLERİ: Ekip çekim sırasında "1. reel", "ikinci reel", "yeni reel", "sıradaki reele geçiyoruz" gibi
  işaretler söyler. Bunlar KESİN sınırdır: işaretten sonra yeni reel başlar. İşaret cümlesi reel'e dahil
  edilmez (start_id işaretten SONRAKİ segment olsun). Aynı numara birden fazla geçiyorsa o reel yeniden
  çekilmiştir: son tam denemeyi al, öncekileri 'discarded'a koy. İşaretler listesi aşağıda ayrıca verilir.

- REEL TÜRÜ ("format"): her reel için seç —
  "game": ekranda oynanan bir oyun (Frekans/Wavelength, quiz uygulaması, tahmin oyunu);
  "list": sıralama/liste ("ilk 5", "en iyi 10", "3 numara", bir kategorideki oyuncuları tek tek sayma);
  "versus": karşılaştırma/seçim ("o mu bu mu", "X mi Y mi", "hangisini seçerdin", iki oyuncu/takım kıyası);
  "talk": sohbet/anlatım; "other": hiçbiri. Liste ve karşılaştırmada konuşulan isimlerin görselleri reel'e
  eklenecek; bu yüzden ekranda oyun oynanmıyor ve kişiler/takımlar sayılıyor ya da kıyaslanıyorsa "list"
  ya da "versus" seç.

Yalnızca JSON döndür."""

ENRICH_FORMATS = {"versus"}   # bu türdeki reel'lere konuya göre görseller (fotoğraf) otomatik eklenir
BOARD_FORMATS = {"list"}      # bu türde fotoğraf yerine tahmin panosu otomatik üretilir (vedit.board)
FORMATS = ("game", "list", "versus", "talk", "other")

PROMPT = """Video süresi: {duration:.1f} sn

Transkript (#id [başlangıç-bitiş sn] metin):
{segments}

Aday sınırlar — "#id öncesi": o segmentten önce yeni reel başlayabilir; puan ne kadar yüksekse o kadar
olası (işaret, açılış/kapanış kalıbı, P=duraklama, S=sahne değişimi, konu↓=konu değişimi):
{candidates}

Konuşmacının söylediği reel işaretleri (kesin sınır; işaret cümlesi reel'e girmez):
{markers}

Ardından zaman etiketli kareler geliyor.

İstenen JSON:
{{
  "reels": [{{"start_id": <int>, "end_id": <int>, "title": "<kısa başlık>", "hook": "<ilk 3 sn'de söylenen kanca cümle>",
             "summary": "<1 cümle>", "caption": "<Instagram açıklaması, Türkçe, 1-3 cümle>",
             "hashtags": ["#..."], "confidence": <0-1>, "notes": "<sınır kararı gerekçesi>",
             "format": "game|list|versus|talk|other"}}],
  "discarded": [{{"start_id": <int>, "end_id": <int>, "reason": "<neden atıldı>"}}]
}}"""


def _candidates(segs: list[dict], scenes: list[float]) -> list[dict]:
    """Puanlı aday sınırlar (vedit.boundaries.candidates)."""
    return boundaries.candidates(segs, scenes, markers.find_markers(segs))


def _sample_times(duration: float, candidates: list[dict], start: float = 0.0) -> list[float]:
    """Claude'a gösterilecek kare zamanları; [start, duration] aralığında."""
    span = max(1.0, duration - start)
    step = max(6.0, span / (MAX_FRAMES * 0.6))
    times = [round(t, 1) for t in _frange(start + 1.0, duration - 0.5, step)]
    # En olası sınırların hemen sonrası (yeni kadrajı/kişiyi görmek için) — yüksek puanlılar önce
    budget = MAX_FRAMES - len(times)
    for t in [c["t"] for c in sorted(candidates, key=lambda c: -c["score"])]:
        if budget <= 0:
            break
        if all(abs(t + 0.8 - x) > step / 3 for x in times):
            times.append(round(min(duration - 0.2, t + 0.8), 1))
            budget -= 1
    return sorted(times)[:MAX_FRAMES]


def _frange(a: float, b: float, step: float):
    t = a
    while t <= b:
        yield t
        t += step


def _snap(segs: list[dict], s_id: int, e_id: int, duration: float) -> tuple[float, float]:
    by_id = {s["id"]: k for k, s in enumerate(segs)}
    i, j = by_id[s_id], by_id[e_id]
    prev_end = segs[i - 1]["end"] if i > 0 else 0.0
    next_start = segs[j + 1]["start"] if j + 1 < len(segs) else duration
    start = max(prev_end, segs[i]["start"] - 0.2)
    end = min(next_start, segs[j]["end"] + 0.4)
    return round(max(0.0, start), 3), round(min(duration or end, end), 3)


PARTIAL_NOTE = """
DİKKAT: Bu, uzun bir videonun yalnızca {start:.0f}–{end:.0f} sn arasıdır; video bu aralığın dışında devam ediyor.
- Aralığın başında, önceki bir reel'in sonu kalmış olabilir; reel'in başlangıcını görmüyorsan onu reel sayma.
- Aralığın sonundaki reel yarıda kesilmiş olabilir: kapanışı/çağrısı gelmeden bitiyorsa "complete": false yaz.
Her reel için "complete": true|false alanını ekle."""


def split_with_claude(video: str | Path, transcript: dict, info: dict, progress=None,
                      window: tuple[float, float] | None = None) -> list[Reel]:
    """window=(a, b): yalnızca bu aralığa bakılır (uzun videoda parça parça); yarım kalan reel atılır."""
    segs = transcript["segments"]
    duration = info["duration"]
    start, end = window or (0.0, duration)
    if segs and end - start > SPLIT_MAX_SINGLE_SEC:
        return _split_windowed(video, transcript, info, progress, start, end)
    partial = window is not None and (start > 0.5 or end < duration - 0.5)
    if progress:
        progress(0.1, "Sahne değişimleri aranıyor")
    scenes = media.scene_changes(video, start=start, end=end if partial else None) if info.get("has_video") else []
    cands = _candidates(segs, scenes)

    prompt = PROMPT.format(
        duration=duration,
        segments="\n".join(fmt_segment(s) for s in segs),
        candidates=boundaries.prompt_lines(cands),
        markers=markers.prompt_lines(markers.find_markers(segs)),
    )
    if partial:
        prompt += PARTIAL_NOTE.format(start=start, end=end)
    content: list[dict] = [text_block(prompt)]

    if info.get("has_video"):
        times = _sample_times(end, cands, start=start)
        with tempfile.TemporaryDirectory() as td:
            for n, t in enumerate(times):
                if progress:
                    progress(0.15 + 0.35 * n / max(1, len(times)), f"Kareler çıkarılıyor {n + 1}/{len(times)}")
                p = Path(td) / f"f{n:03d}.jpg"
                try:
                    media.extract_frame(video, t, p, width=384)
                except RuntimeError:
                    continue
                content += [text_block(f"Kare t={t:.1f} sn"), image_block(p)]
            if progress:
                progress(0.55, "Claude reels sınırlarını belirliyor")
            data = call_json(content, system=SYSTEM, max_tokens=max(settings.claude_max_tokens, 8000))
    else:
        data = call_json(content, system=SYSTEM)

    reels = reels_from_decision(segs, data, duration)
    if partial and end < duration - 0.5:
        # Aralığın sonuna dayanan reel'in devamı görülmedi; bir sonraki parçada yeniden bulunur
        reels = [r for r in reels if r.end < end - 1.0]
    return reels


def _split_windowed(video, transcript: dict, info: dict, progress, start: float, end: float) -> list[Reel]:
    """Uzun aralığı ~10 dk'lık, üst üste binen pencerelerle böler. Her pencerede yarım kalan son reel
    atılır; bir sonraki pencere son bulunan reel'in bitişinden başlar, böylece reel bütün olarak görülür.
    Reel bulunamayan pencerede WINDOW_OVERLAP_SEC geri gidilerek devam edilir (sınırdaki reel kaçmasın)."""
    segs = transcript["segments"]
    found: list[Reel] = []
    a = start
    while a < end - 1.0:
        b = min(end, a + SPLIT_WINDOW_SEC)
        if end - b < 120.0:          # kalan küçük parçayı ayrı pencereye bırakma
            b = end
        part = [s for s in segs if s["start"] >= a - 0.01 and s["start"] < b]
        if progress:
            progress(min(0.85, 0.05 + 0.8 * (a - start) / max(1.0, end - start)),
                     f"{a / 60:.0f}.–{b / 60:.0f}. dakika reels'e bölünüyor")
        new: list[Reel] = []
        if part:
            new = split_with_claude(video, {**transcript, "segments": part}, info, None,
                                    window=(a, b))
            new = [r for r in new if r.start >= a - 0.5]
        found += new
        if b >= end:
            break
        nxt = max((r.end for r in new), default=b - WINDOW_OVERLAP_SEC)
        a = max(nxt, a + 60.0)       # her turda en az 1 dk ilerle
    return _finish(found)


def reels_from_decision(segs: list[dict], data: dict, duration: float) -> list[Reel]:
    """Claude'un {"reels": [...]} kararını segment sınırlarına oturtulmuş Reel listesine çevirir.
    "complete": false işaretli (parça sonunda yarım kalan) reels alınmaz."""
    ids = {s["id"] for s in segs}
    reels: list[Reel] = []
    for r in data.get("reels", []):
        s_id, e_id = r.get("start_id"), r.get("end_id")
        if s_id not in ids or e_id not in ids or s_id > e_id or r.get("complete") is False:
            continue
        start, end = _snap(segs, s_id, e_id, duration)
        if end - start < MIN_REEL_SEC:
            continue
        fmt = r.get("format") if r.get("format") in FORMATS else ""
        reels.append(Reel(start, end, r.get("title", ""), r.get("hook", ""), r.get("summary", ""),
                          r.get("caption", ""), list(r.get("hashtags", []))[:15],
                          float(r.get("confidence", 0.7)), r.get("notes", ""),
                          seg_ids=list(range(s_id, e_id + 1)), format=fmt,
                          enrich=fmt in ENRICH_FORMATS))
    return _finish(reels)


def prepare_packet(video: str | Path, transcript: dict, info: dict, out_dir: str | Path) -> Path:
    """Skill modu: kareleri out_dir/frames altına çıkarır, Claude'un okuyacağı packet.md'yi yazar."""
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    segs = transcript["segments"]
    scenes = media.scene_changes(video) if info.get("has_video") else []
    cands = _candidates(segs, scenes)
    frame_lines = []
    if info.get("has_video"):
        for t in _sample_times(info["duration"], cands):
            p = frames_dir / f"t{t:07.1f}.jpg"
            try:
                media.extract_frame(video, t, p, width=384)
                frame_lines.append(f"- t={t:.1f} sn → frames/{p.name}")
            except RuntimeError:
                pass
    body = PROMPT.format(
        duration=info["duration"],
        segments="\n".join(fmt_segment(s) for s in segs),
        candidates=boundaries.prompt_lines(cands),
        markers=markers.prompt_lines(markers.find_markers(segs)),
    ).replace("Ardından zaman etiketli kareler geliyor.", "Kareler (görmek için dosyaları açın):\n" + "\n".join(frame_lines))
    packet = out_dir / "packet.md"
    packet.write_text("# Reels bölme paketi\n\n## Talimat\n\n" + SYSTEM + "\n\n" + body, encoding="utf-8")
    return packet


def split_heuristic(video: str | Path, transcript: dict, info: dict, min_gap: float = 3.0,
                    window: tuple[float, float] | None = None) -> list[Reel]:
    """API anahtarı yokken: uzun duraklama + sahne değişimi birlikteyse sınır kabul eder.
    window verilirse ve video devam ediyorsa, aralığın sonuna dayanan son grup yarım sayılıp atılır."""
    segs = transcript["segments"]
    if not segs:
        return []
    start, end = window or (0.0, info["duration"])
    partial = window is not None and end < info["duration"] - 0.5
    scenes = media.scene_changes(video, start=start, end=end if window else None) if info.get("has_video") else []
    marks = {m["seg_id"]: m for m in markers.find_markers(segs)}
    # Açılış/kapanış kalıbı + duraklama/sahne/konu değişimi birlikte güçlüyse de sınır (puan ≥ 2.5)
    strong = {c["before_id"] for c in boundaries.candidates(segs, scenes, list(marks.values()), min_score=2.5)}
    # (grup, işaretle mi başladı) — işaret kesin sınırdır; yalnızca işaretten oluşan segment gruba girmez
    groups: list[tuple[list[dict], bool]] = []
    cur: list[dict] = []
    hard = False
    prev = None
    for b in segs:
        mk = marks.get(b["id"])
        if prev is not None:
            gap = b["start"] - prev["end"]
            scene_near = any(prev["end"] - 0.5 <= t <= b["start"] + 0.5 for t in scenes)
            if mk or gap >= min_gap or (gap >= 1.2 and scene_near) or (gap >= 0.8 and b["id"] in strong):
                if cur:
                    groups.append((cur, hard))
                cur, hard = [], False
        if mk:
            hard = True
        if not (mk and mk["whole"]):
            cur.append(b)
        prev = b
    if cur:
        groups.append((cur, hard))

    # Çok kısa grupları komşusuna kat (işaretle başlayan grup önceki reel'e katılmaz)
    merged: list[list[dict]] = []
    for g, g_hard in groups:
        if merged and not g_hard and (g[-1]["end"] - g[0]["start"] < MIN_REEL_SEC * 1.5):
            merged[-1] += g
        else:
            merged.append(g)

    if partial and len(merged) > 0 and end - merged[-1][-1]["end"] < min_gap:
        merged.pop()  # sonrası görülmedi: reel burada bitiyor mu bilinmez
    reels = []
    for g in merged:
        start, end = _snap(segs, g[0]["id"], g[-1]["id"], info["duration"])
        reels.append(Reel(start, end, title=g[0]["text"][:60], hook=g[0]["text"], confidence=0.5,
                          notes="Sezgisel bölme (Claude API anahtarı yok) — sınırları kontrol edin",
                          source="heuristic", seg_ids=[s["id"] for s in g]))
    return _finish(reels)


def _finish(reels: list[Reel]) -> list[Reel]:
    reels.sort(key=lambda r: r.start)
    out: list[Reel] = []
    for r in reels:  # çakışmaları kırp
        if out and r.start < out[-1].end:
            r.start = out[-1].end
        if r.duration >= MIN_REEL_SEC:
            out.append(r)
    for n, r in enumerate(out, 1):
        r.id = f"reel{n:02d}"
    return out


def split_reels(video: str | Path, transcript: dict, info: dict, progress=None,
                window: tuple[float, float] | None = None) -> tuple[list[Reel], str]:
    """Reels listesi ve kullanılan yöntem ('claude' | 'heuristic' | 'heuristic-fallback').
    window=(a, b): transcript yalnızca bu aralığı kapsar; yarım kalan son reel listeye girmez."""
    if settings.has_claude:
        try:
            reels, method = split_with_claude(video, transcript, info, progress, window=window), "claude"
        except ClaudeError as e:
            if progress:
                progress(0.6, f"Claude hatası, sezgisel bölmeye geçildi: {e}")
            reels, method = split_heuristic(video, transcript, info, window=window), "heuristic-fallback"
    else:
        reels, method = split_heuristic(video, transcript, info, window=window), "heuristic"
    if method == "claude" and reels:
        limit = window[1] if window else info["duration"]
        floor = window[0] if window else 0.0
        reels = refine_starts(video, transcript["segments"], reels, info, floor, progress)
        reels = refine_ends(video, transcript["segments"], reels, info, limit, progress)
    reels = apply_markers(reels, transcript["segments"])
    return mark_retakes(snap_edges(reels, transcript["segments"])), method


def snap_edges(reels: list[Reel], segs: list[dict]) -> list[Reel]:
    """Son adım: her reel'in başını ve sonunu kelime arasına oturtur (vedit.boundaries). Çakışma kırpma,
    işaret düzeltme ve başlangıç/bitiş kontrolü sınırı kelimenin ortasına düşürebiliyordu; reel yarım
    kelimeyle başlamaz/bitmez. Komşu reel'e taşmaz. Kısa kalan reel olduğu gibi bırakılır."""
    words = boundaries.words_of(segs)
    if not words:
        return reels
    ordered = sorted(reels, key=lambda r: r.start)
    for n, r in enumerate(ordered):
        floor = ordered[n - 1].end if n > 0 else float("-inf")
        ceil = ordered[n + 1].start if n + 1 < len(ordered) else float("inf")
        s = boundaries.snap_start(words, r.start, floor)
        e = boundaries.snap_end(words, r.end, ceil)
        if e - s >= MIN_REEL_SEC:
            r.start, r.end = s, e
    return reels


START_SYSTEM = """Sen video editörüsün. Bir reel'in nerede BAŞLAMASI gerektiğini kontrol ediyorsun. Reel'in ilk
saniyeleri izleyiciyi tutan kancadır: reel doğrudan içeriğin ilk cümlesiyle (kanca/açılış/soru/oyunun
başlangıcı) başlamalı.

- Reel'e GİRMEZ: hazırlık ve çekim lojistiği ("hazır mısın", "kayıtta mı", "çekiyor mu", "3 2 1", "tamam
  başlıyorum", "kamera", "ışık"), "1. reel" / "yeni reel" gibi işaretler, önceki reel'in son sözleri ve
  tepkileri, reels arası muhabbet.
- Açılış birden çok kez denendiyse ("Selam arkadaşlar bugün... ay pardon. Selam arkadaşlar bugün...")
  reel SON TAM açılış denemesiyle başlar.
- Şu anki başlangıç kancayı/ilk cümleyi kesmişse (reel bir cümlenin ortasından ya da konunun ortasından
  başlıyorsa) başlangıcı geri al. Konuyu kuran cümle reel'in parçasıdır.
- Oyunlarda reel oyunun kurulduğu/ilk kategorinin söylendiği yerden başlar; kural anlatımı kısa ise dahil.
- Karelere bak: kadraj/kişi/kıyafet değişimi yeni reel'in başladığını gösterebilir.

Yalnızca JSON döndür."""

START_PROMPT = """Reel: {title}
Özet: {summary}
Reel şu an #{cur_id} ile başlıyor (t={start:.1f} sn) ve #{end_id} ile bitiyor.

Başlangıç çevresindeki transkript (#id [başlangıç-bitiş sn] metin):
{segments}

Ardından zaman etiketli kareler geliyor.

İstenen JSON: {{"start_id": <reel'in olması gereken ilk segmenti>, "changed": true|false,
  "reason": "<kısa Türkçe gerekçe: reel neden burada başlıyor>"}}"""

START_LOOKBACK_SEC = 45.0
START_LOOKAHEAD_SEC = 30.0


def refine_starts(video: str | Path, segs: list[dict], reels: list[Reel], info: dict,
                  floor: float = 0.0, progress=None) -> list[Reel]:
    """Her reel'in başlangıcını Claude'a bir kez daha sorar: başlangıçtan ~45 sn öncesi ve ~30 sn sonrası
    transkript + kareler. Bölme adımı tüm videoya bir bakışta karar verdiği için reel'i hazırlık
    konuşmasıyla ya da kancadan sonra başlatabiliyordu. Başlangıç önceki reel'in bitişinden geriye gitmez,
    reel 8 sn'den kısa kalacaksa değişmez; Claude hatasında reel olduğu gibi kalır."""
    if not segs:
        return reels
    ordered = sorted(reels, key=lambda r: r.start)
    by_id = {s["id"]: s for s in segs}
    order = {s["id"]: k for k, s in enumerate(segs)}
    for n, r in enumerate(ordered):
        prev_end = ordered[n - 1].end if n > 0 else floor
        lo = max(prev_end, r.start - START_LOOKBACK_SEC)
        hi = min(r.end, r.start + START_LOOKAHEAD_SEC)
        win = [s for s in segs if s["end"] > lo + 0.05 and s["start"] < hi]
        inside = [s for s in segs if s["start"] >= r.start - 0.3 and s["end"] <= r.end + 0.5]
        if len(win) < 2 or not inside:
            continue
        if progress:
            progress(0.85, f"{r.id or 'reel'}: başlangıç kontrol ediliyor")
        content: list[dict] = [text_block(START_PROMPT.format(
            title=r.title or "(başlıksız)", summary=r.summary or r.hook or "-", cur_id=inside[0]["id"],
            end_id=inside[-1]["id"], start=r.start, segments="\n".join(fmt_segment(s) for s in win)))]
        try:
            with tempfile.TemporaryDirectory(prefix="vedit_start_") as td:
                if info.get("has_video"):
                    a, b = max(lo, r.start - 20.0), min(hi, r.start + 10.0)
                    step = max(4.0, (b - a) / 5)
                    t, k = a, 0
                    while t <= b and k < 6:
                        p = Path(td) / f"s{k:02d}.jpg"
                        try:
                            media.extract_frame(video, t, p, width=512)
                            content += [text_block(f"Kare t={t:.1f} sn"), image_block(p)]
                        except RuntimeError:
                            pass
                        t, k = t + step, k + 1
                data = call_json(content, system=START_SYSTEM)
        except ClaudeError:
            continue
        start_id = data.get("start_id") if isinstance(data, dict) else None
        if start_id not in by_id or start_id not in {s["id"] for s in win}:
            continue
        k = order[start_id]
        seg = by_id[start_id]
        before = segs[k - 1]["end"] if k > 0 else 0.0
        new_start = round(max(prev_end, before, seg["start"] - 0.2), 3)
        if r.end - new_start < MIN_REEL_SEC or abs(new_start - r.start) < 0.5:
            continue
        reason = str(data.get("reason") or "")[:200]
        r.notes = (f"Başlangıç {r.start:.1f} → {new_start:.1f} sn düzeltildi: {reason}. " + (r.notes or "")).strip()
        r.start = new_start
        if seg.get("text"):
            r.hook = seg["text"][:300]   # kanca, reel'in yeni ilk cümlesi
    return reels


DESCRIBE_SYSTEM = """Sen sosyal medya editörüsün. Sınırlarını ekibin elle belirlediği TEK bir reel'in transkripti
veriliyor. Reel'e başlık, kanca ve Instagram/Shorts açıklaması yaz. Sınırları değiştirme.
KRİTİK: Başlık, özet ve açıklama SADECE konuşmacının gerçekten söylediği konuya ve kategoriye birebir bağlı olsun;
konuşmada geçmeyen istatistik, sıralama türü (ör. "gol atan" yerine "maça çıkan") veya bilgi UYDURMA/DEĞİŞTİRME.
Yalnızca JSON döndür."""

DESCRIBE_PROMPT = """Transkript (#id [başlangıç-bitiş sn] metin):
{segments}

İstenen JSON: {{"title": "<kısa başlık>", "hook": "<ilk 3 sn'de söylenen kanca cümle ya da en güçlü cümle>",
  "summary": "<1 cümle>", "caption": "<Instagram açıklaması, Türkçe, 1-3 cümle>", "hashtags": ["#..."]}}"""


def describe_reel(segs: list[dict], reel: dict) -> dict:
    """Elle işaretlenen reel için başlık/kanca/açıklama/hashtag. Claude hatasında boş döner (reel yine kullanılır)."""
    inside = [s for s in segs if s["end"] > reel["start"] and s["start"] < reel["end"]]
    if not inside:
        return {}
    try:
        data = call_json(DESCRIBE_PROMPT.format(segments="\n".join(fmt_segment(s) for s in inside)),
                         system=DESCRIBE_SYSTEM)
    except ClaudeError:
        return {}
    if not isinstance(data, dict):
        return {}
    out = {k: str(data.get(k) or "")[:500] for k in ("title", "hook", "summary", "caption") if data.get(k)}
    if isinstance(data.get("hashtags"), list):
        out["hashtags"] = [str(h) for h in data["hashtags"]][:15]
    out["seg_ids"] = [s["id"] for s in inside]
    return out


END_SYSTEM = """Sen video editörüsün. Bir reel'in nerede BİTMESİ gerektiğini kontrol ediyorsun. Reel bir
konu/oyun bütünüdür: erken biterse izleyici sonucu göremez, geç biterse ilgisiz konuşma girer.

- Oyunlarda reel oyunun BİTİŞİYLE biter: son turun sonucu, kazanma/bitiş ekranı ("Başardınız",
  "Kazandınız", "Oyun bitti", skor hedefe ulaştı) ve hemen ardından gelen KISA son tepki (birkaç saniye).
  Oyun bittikten sonraki uzun yorumlar, değerlendirmeler ve sohbet reel'e girmez. Turlar arasında
  kategori değişmesi, "hazır mısın", "yeni kategori", "bakabilirsin" gibi geçişler oyunun DEVAMIDIR.
- Konu anlatımında anlatım ve kapanış cümlesiyle biter.
- "Bir tane daha oynayalım mı", yeni kategori/konu seçme sohbeti, kamera ayarı, "ikinci reel" gibi işaretler
  SONRAKİ hazırlıktır; reel'e girmez.
- Karelere mutlaka bak: skor/tur sayacı (ör. "TUR 3", "6/10") sürüyorsa oyun bitmemiştir; bitiş ekranı
  belirleyicidir.

Yalnızca JSON döndür."""

END_PROMPT = """Reel: {title}
Özet: {summary}
Reel #{start_id} ile başlıyor; şu an #{cur_id} ile bitiyor (t={end:.1f} sn).

Bitiş çevresindeki transkript (#id [başlangıç-bitiş sn] metin):
{segments}

Ardından zaman etiketli kareler geliyor.

İstenen JSON: {{"end_id": <reel'in olması gereken son segmenti>, "changed": true|false,
  "reason": "<kısa Türkçe gerekçe: oyun/konu nerede bitiyor>"}}"""

END_LOOKAHEAD_SEC = 150.0


def refine_ends(video: str | Path, segs: list[dict], reels: list[Reel], info: dict,
                limit_end: float | None = None, progress=None) -> list[Reel]:
    """Her reel'in bitişini Claude'a bir kez daha sorar: bitişten sonraki ~2.5 dk'lık transkript ve oyun
    ekranının kareleriyle. Bölme adımı tüm videoya bir bakışta karar verdiği için turlar arası geçişi yeni
    reel sanıp oyunun son turunu/bitiş ekranını dışarıda bırakabiliyordu. Reel ancak sonraki reel'e kadar
    uzatılabilir; Claude hatasında reel olduğu gibi kalır."""
    if not segs:
        return reels
    limit_end = limit_end or info["duration"]
    ordered = sorted(reels, key=lambda r: r.start)
    by_id = {s["id"]: s for s in segs}
    order = {s["id"]: k for k, s in enumerate(segs)}
    for n, r in enumerate(ordered):
        nxt = ordered[n + 1].start if n + 1 < len(ordered) else limit_end
        hi = min(nxt, r.end + END_LOOKAHEAD_SEC, limit_end)
        lo = max(r.start, r.end - 40.0)
        win = [s for s in segs if s["end"] > lo and s["start"] < hi]
        inside = [s for s in segs if s["start"] >= r.start - 0.3 and s["end"] <= r.end + 0.5]
        if not win or not inside or not any(s["start"] >= r.end - 0.1 for s in win):
            continue   # sonrasında konuşma yok: uzatılacak bir şey yok
        if progress:
            progress(0.9, f"{r.id or 'reel'}: bitiş kontrol ediliyor")
        content: list[dict] = [text_block(END_PROMPT.format(
            title=r.title or "(başlıksız)", summary=r.summary or r.hook or "-", start_id=inside[0]["id"],
            cur_id=inside[-1]["id"], end=r.end, segments="\n".join(fmt_segment(s) for s in win)))]
        try:
            with tempfile.TemporaryDirectory(prefix="vedit_end_") as td:
                if info.get("has_video"):
                    a = max(r.start, r.end - 15.0)
                    step = max(8.0, (hi - a) / 9)
                    t, k = a, 0
                    while t <= hi and k < 10:
                        p = Path(td) / f"e{k:02d}.jpg"
                        try:
                            media.extract_frame(video, t, p, width=512)
                            content += [text_block(f"Kare t={t:.1f} sn"), image_block(p)]
                        except RuntimeError:
                            pass
                        t, k = t + step, k + 1
                data = call_json(content, system=END_SYSTEM)
        except ClaudeError:
            continue
        end_id = data.get("end_id") if isinstance(data, dict) else None
        if end_id not in by_id or order[end_id] < order[inside[0]["id"]]:
            continue
        seg = by_id[end_id]
        nxt_seg = segs[order[end_id] + 1] if order[end_id] + 1 < len(segs) else None
        new_end = round(min(seg["end"] + 0.4, nxt_seg["start"] if nxt_seg else seg["end"] + 0.4, nxt - 0.1), 3)
        if new_end - r.start < MIN_REEL_SEC or abs(new_end - r.end) < 0.5:
            continue
        if new_end > limit_end - 2.0 and limit_end < info["duration"] - 0.5:
            continue   # taranan parçanın sınırına dayandı: devamı görülmedi, sonraki parçada karar verilir
        reason = str(data.get("reason") or "")[:200]
        r.notes = (f"Bitiş {r.end:.1f} → {new_end:.1f} sn düzeltildi: {reason}. " + (r.notes or "")).strip()
        r.end = new_end
    return reels


def marker_number(reel: Reel) -> int | None:
    m = re.match(r"(\d+)\. reel", reel.marker or "")
    return int(m.group(1)) if m else None


def mark_retakes(reels: list[Reel]) -> list[Reel]:
    """Aynı numaralı işaretle birden çok reel varsa ("1. reel" bozuldu, sonra yine "1. reel"): son deneme
    seçili kalır, öncekiler silinmez ama kapalı gelir ve not düşülür; kullanıcı istediğini seçebilir."""
    last: dict[int, Reel] = {}
    for r in sorted(reels, key=lambda r: r.start):
        n = marker_number(r)
        if n is not None:
            last[n] = r
    count: dict[int, int] = {}
    for r in sorted(reels, key=lambda r: r.start):
        n = marker_number(r)
        if n is None:
            continue
        count[n] = count.get(n, 0) + 1
        if last[n] is not r:
            r.enabled = False
            r.retake = f"Önceki deneme ({count[n]}. çekim) — {r.marker} sonra yeniden çekildi; son deneme seçildi"
        elif count[n] > 1:
            r.retake = ""
    for n, r in last.items():
        if count.get(n, 0) > 1 and not r.retake and "kez çekilmiş" not in (r.notes or ""):
            r.notes = (f"{r.marker} {count[n]} kez çekilmiş; bu son deneme. " + (r.notes or "")).strip()
    return reels


def first_n(reels: list[Reel], n: int) -> list[Reel]:
    """İlk n reel (tekrar çekimlerin kapalı önceki denemeleri sayılmaz ama listede kalır)."""
    if not n:
        return reels
    chosen = [r for r in reels if r.enabled][:n]
    if not chosen:
        return []
    numbers = {marker_number(r) for r in chosen} - {None}
    last_end = max(r.end for r in chosen)
    return [r for r in reels if r in chosen or (not r.enabled and r.retake and marker_number(r) in numbers
                                                 and r.end <= last_end)]


def apply_markers(reels: list[Reel], segs: list[dict]) -> list[Reel]:
    """Söylenen reel işaretlerine göre reel kenarlarını düzeltir ve işareti reel'e yazar.

    - Reel yalnızca işaretten oluşan bir segmentle başlıyorsa başlangıç sonraki segmente kayar.
    - Reel sonraki reel'in işaretiyle bitiyorsa (Claude dahil ettiyse) bitiş işaretten öncesine çekilir.
    İşaret kelimeleri cümlenin içindeyse ayrıca kesim olarak çıkarılır (markers.marker_cuts).
    """
    marks = markers.find_markers(segs)
    if not marks:
        return reels
    whole = {m["seg_id"] for m in marks if m["whole"]}
    prev_end = float("-inf")
    for r in sorted(reels, key=lambda r: r.start):
        inside = [s for s in segs if s["end"] > r.start and s["start"] < r.end]
        while inside and inside[0]["id"] in whole and len(inside) > 1:
            nxt = inside[1]
            r.start = round(max(inside[0]["end"], nxt["start"] - 0.2), 3)
            inside = inside[1:]
        while inside and inside[-1]["id"] in whole and len(inside) > 1:
            prv = inside[-2]
            r.end = round(min(inside[-1]["start"], prv["end"] + 0.4), 3)
            inside = inside[:-1]
        # Reel'in işareti: kendisinden hemen önce (ya da ilk cümlesinde) söylenen işaret. Önceki reel'in
        # bitişinden önceki işaret o reel'e aittir — duraklamayla bölünmüş bir reel'in ikinci parçası
        # önceki numarayı devralırsa mark_retakes asıl reel'i "önceki deneme" sanıp kapatırdı.
        before = [m for m in marks if prev_end - 0.05 <= m["start"] <= r.start + 3.0 and m["end"] >= r.start - 30.0]
        if before:
            r.marker = before[-1]["label"]
        prev_end = max(prev_end, r.end)
    return reels
