"""Reels için Top-N / Tahmin Panosu (ör. "FB En Çok Gol Atan 10" — 1..10 boşlukların konuşma sırasında dolması).

Akış:
  1. Claude yalnızca reel'in KESİMDEN SONRA KALAN transkriptini, başlığını ve içerik notunu okuyarak
     pano başlığını, konuşmacının konuyu söylediği birebir alıntıyı (`topic_quote`) ve her sıranın
     açılış anını çıkarır.
  2. Programatik doğrulama (`validate_board`): pano başlığındaki istatistik/kategori (gol vs. maç sayısı,
     asist, bonservis vb.) konuşmacının açılışta söyledikleriyle çapraz kontrol edilir. Çelişki varsa
     Claude'dan tek adımlık otomatik düzeltme istenir ve yine uyuşmazlık kalırsa arayüzde uyarı gösterilir.
  3. Render: ASS vektör + metin katmanı olarak videoya gömülür (ek bağımlılık gerektirmez). Sıra numaraları
     sabit sütuna sağdan hizalanır (10. satır kaymaz), yeni bilinen isim kısa süre sarı parlayıp beyaza döner.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .claude_client import ClaudeError, call_json
from .claude_review import fmt_segment
from .config import settings
from .exporters import remap_forward
from .textnorm import fold

STYLES = ("cards", "classic")
FLASH_SEC = 1.6

# Konuşmadaki kategori/metrik ile pano başlığı arasındaki çelişkileri yakalamak için anahtar kelime grupları
_METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    "gol": ("gol", "golcu", "golcusu", "golleri", "goller", "skorer", "skor"),
    "mac": ("mac", "maca", "maclar", "forma", "formayi", "oynayan", "cikan"),
    "asist": ("asist", "asistci", "asistler"),
    "kupa": ("kupa", "sampiyon", "sampiyonluk"),
    "bonservis": ("bonservis", "transfer", "pahali", "milyon", "satis"),
    "kart": ("kirmizi", "sari", "kart"),
    "kurtaris": ("kurtaris", "penalti"),
}
_METRIC_TR = {
    "gol": "gol atan / en golcü",
    "mac": "maça çıkan / forma giyen",
    "asist": "asist yapan",
    "kupa": "kupa / şampiyonluk",
    "bonservis": "bonservis / transfer",
    "kart": "kart",
    "kurtaris": "kurtarış / penaltı",
}

SYSTEM = """Sen kısa video (Instagram Reels / YouTube Shorts) grafik editörüsün. Sana bir tahmin / sıralama /
Top-N listesi reel'inin transkripti veriliyor. Ekranda 1..N arası boşluklar olacak ve konuşmacılar doğru
tahmin ettikçe (veya sırayla açıkladıkça) o satır ekranda açılacak.

KRİTİK DOĞRULUK KURALLARI:
1. `topic_quote`: Konuşmacının listedeki konuyu/kategoriyi söylediği cümleyi transkriptten BİREBİR alıntıla.
2. `title`: Kısa, vurucu pano başlığı (en fazla 32 karakter, ör. "FB En Çok Gol Atan 10").
   Başlıktaki kategori/istatistik türü `topic_quote` ile BİREBİR AYNI OLMAK ZORUNDADIR!
   Konuşmacı "en çok gol atan" dediyse başlıkta "Gol" / "Golcü" geçmeli — ASLA kendi bilgine göre
   "Maça Çıkan", "Asist Yapan" vb. başka bir kategoriyle değiştirme!
3. `name`: Oyuncu / kişi / takım / öğe adını doğru ve temiz resmi yazımıyla yaz (ör. transkriptte Whisper
   "Musa Sow" yazdıysa `anchor: "Musa Sow"` ama `name: "Moussa Sow"`, "Elvir Boliç" → "Elvir Bolić").
4. `seg_id` ve `anchor`: Öğenin tahmin edilip DOĞRULANDIĞI (veya açıklandığı) ilk an. `anchor` o segmentte
   geçen kelimelerle aynı olmalı ki zamanı kod doğru bulsun.
5. Konuşmacı bilemeyip sunucu sonda açıkladıysa `"missed": true` yap.
6. Transkriptte hiç geçmeyen veya sırası belli olmayan satırları uydurma (boş kalır).

Yalnızca JSON döndür."""

PROMPT = """Reel başlığı: {title}
Kanca: {hook}{context}

Transkript (#id [başlangıç-bitiş sn] metin):
{segments}

İstenen JSON:
{{
  "title": "<kısa pano başlığı, maks 32 karakter>",
  "topic_quote": "<konuşmacının konuyu söylediği birebir cümle>",
  "count": <liste uzunluğu, ör. 10>,
  "items": [
    {{"rank": <1..N>, "name": "<doğru yazımlı isim>", "seg_id": <int>,
      "anchor": "<segmentte geçen kelimeler>", "stat": "<isteğe bağlı kısa bilgi, yoksa boş>",
      "missed": false}}
  ]
}}"""

REPAIR_PROMPT = """Oluşturduğun pano başlığında kategori uyuşmazlığı tespit edildi!

Konuşmacının açılış cümleleri:
{opening}

Senin yazdığın `topic_quote`: {topic_quote}
Senin yazdığın `title`: {bad_title}
Tespit edilen çelişki: {warnings}

Başlığı konuşmacının GERÇEKTEN söylediği kategoriye göre düzelt (en fazla 32 karakter).
Yalnızca JSON döndür: {{"title": "<düzeltilmiş başlık>", "topic_quote": "<birebir alıntı>"}}"""


def _anchor_time(seg: dict, anchor: str) -> float:
    """Segmentte anchor kelimelerinin başladığı an; bulunamazsa segmentin başı."""
    words = seg.get("words") or []
    target = fold(anchor or "")
    if not words or not target:
        return float(seg["start"])
    n = max(1, len(target.split()))
    best, best_t = 0.0, float(seg["start"])
    for i in range(max(1, len(words) - n + 1)):
        chunk = fold(" ".join(w["word"] for w in words[i:i + n]))
        if not chunk:
            continue
        r = SequenceMatcher(None, chunk, target).ratio()
        if r > best:
            best, best_t = r, float(words[i]["start"])
    return best_t if best >= 0.55 else float(seg["start"])


def extract_metrics(text: str) -> set[str]:
    """Metindeki istatistik/kategori gruplarını çıkarır (ör. 'en golcü' → {'gol'}, 'maça çıkan' → {'mac'})."""
    toks = fold(text or "").split()
    found: set[str] = set()
    for group, keys in _METRIC_GROUPS.items():
        for t in toks:
            if any(t == k or (len(k) >= 4 and t.startswith(k)) for k in keys):
                found.add(group)
                break
    return found


def _extract_list_number(text: str) -> int | None:
    """Açılış cümlesinde geçen 'ilk 10', '10 oyuncu', 'top 5' gibi liste sayısını bulur."""
    f = fold(text or "")
    for pat in (
        r"\b(?:ilk|top|en\s+iyi|en\s+cok|en\s+golcu)\s+(?:\w+\s+){0,3}(?P<n>[3-9]|1\d|20)\b",
        r"\b(?P<n>[3-9]|1\d|20)\s+(?:oyuncu|futbolcu|isim|takim|film|sarki|sehir|ulke|kisi|madde)\b",
    ):
        m = re.search(pat, f)
        if m:
            return int(m.group("n"))
    return None


def normalize_board(raw: dict | None) -> dict:
    """Pano sözlüğünü temiz, tutarlı bir yapıya oturtur."""
    if not isinstance(raw, dict):
        return {}
    count = int(raw.get("count") or 10)
    count = max(1, min(20, count))
    style = raw.get("style") if raw.get("style") in STYLES else "cards"
    items = []
    seen_ranks: set[int] = set()
    for it in raw.get("items") or []:
        if not isinstance(it, dict):
            continue
        try:
            rank = int(it.get("rank"))
        except (TypeError, ValueError):
            continue
        if rank < 1 or rank > count or rank in seen_ranks:
            continue
        seen_ranks.add(rank)
        rev = it.get("reveal")
        try:
            rev = round(float(rev), 3) if rev is not None and rev != "" else None
        except (TypeError, ValueError):
            rev = None
        items.append({
            "rank": rank,
            "name": str(it.get("name") or "").strip()[:48],
            "reveal": rev,
            "stat": str(it.get("stat") or "").strip()[:24],
            "missed": bool(it.get("missed", False)),
        })
    items.sort(key=lambda x: x["rank"])
    return {
        "enabled": bool(raw.get("enabled", False)),
        "title": str(raw.get("title") or "").strip()[:60],
        "topic_quote": str(raw.get("topic_quote") or "").strip()[:200],
        "count": count,
        "style": style,
        "items": items,
        "warnings": [str(w)[:240] for w in (raw.get("warnings") or []) if str(w).strip()],
        "source": str(raw.get("source") or "user"),
    }


def validate_board(board: dict, segs: list[dict], reel: dict | None = None) -> list[str]:
    """Pano başlığını ve maddelerini konuşma transkriptiyle çapraz doğrular.

    Özellikle 'en çok gol atan' konuşmasında başlığın 'maça çıkan' yazılması gibi LLM kategori
    halüsinasyonlarını deterministik olarak yakalar.
    """
    warnings: list[str] = []
    title = str(board.get("title") or "").strip()
    if not title:
        warnings.append("Pano başlığı boş — render'dan önce başlık yazın.")
        return warnings

    opening_text = " ".join(s.get("text", "") for s in segs[:6])
    quote = str(board.get("topic_quote") or "")
    reel_title = str((reel or {}).get("title") or "")
    # Öncelik konuşmanın açılışı ve birebir alıntı; orada metrik yoksa reel başlığına bak
    spoken_metrics = extract_metrics(opening_text) | extract_metrics(quote)
    if not spoken_metrics:
        spoken_metrics = extract_metrics(reel_title)
    title_metrics = extract_metrics(title)

    # 1) Doğrudan kategori çelişkisi (ör. konuşma 'gol', başlık 'mac')
    extra_in_title = title_metrics - spoken_metrics
    if spoken_metrics and extra_in_title:
        sp_txt = ", ".join(_METRIC_TR.get(m, m) for m in sorted(spoken_metrics))
        ti_txt = ", ".join(_METRIC_TR.get(m, m) for m in sorted(extra_in_title))
        warnings.append(
            f"Başlık kategori çelişkisi: Konuşmada '{sp_txt}' geçiyor ama pano başlığında '{ti_txt}' yazıyor!"
        )
    elif spoken_metrics and not (spoken_metrics & title_metrics):
        sp_txt = ", ".join(_METRIC_TR.get(m, m) for m in sorted(spoken_metrics))
        warnings.append(f"Pano başlığında konuşmadaki kategori ('{sp_txt}') geçmiyor — kontrol edin.")

    # 2) Liste uzunluğu tutarlılığı
    spoken_n = _extract_list_number(quote or opening_text)
    count = int(board.get("count") or 10)
    if spoken_n and spoken_n != count:
        warnings.append(f"Liste sayısı uyuşmuyor: konuşmada {spoken_n} geçiyor, panoda {count} satır var.")

    # 3) Madde kontrolleri
    items = board.get("items") or []
    if not items:
        warnings.append("Panoda henüz hiç madde yok.")
    elif reel:
        a, b = float(reel.get("start", 0.0)), float(reel.get("end", 0.0))
        oob = [it["rank"] for it in items if it.get("reveal") is not None and (it["reveal"] < a - 0.5 or it["reveal"] > b + 0.5)]
        if oob:
            warnings.append(f"Açılış zamanı reel dışına taşan satırlar: {', '.join('#' + str(r) for r in oob)}.")
    return warnings


def kept_reel_segments(transcript: dict, reel: dict, cuts=None) -> list[dict]:
    """Reel içindeki kesilmemiş segmentler (cuts verilmezse reel aralığındaki tüm segmentler)."""
    segs = [s for s in transcript.get("segments", []) if s["end"] > reel["start"] and s["start"] < reel["end"]]
    if cuts is None:
        return segs
    from . import tighten
    keeps = tighten.reel_keeps(reel, cuts)
    if not keeps:
        return segs
    kept = [s for s in segs if any(a <= (s["start"] + s["end"]) / 2 <= b for a, b in keeps)]
    return kept or segs


def generate_for_reel(transcript: dict, reel: dict, cuts=None, context: str = "") -> dict:
    """Reel transkriptinden doğrulamalı Top-N tahmin panosu üretir."""
    if not settings.has_claude:
        raise ClaudeError("Pano oluşturmak için Claude bağlantısı gerekiyor.")
    segs = kept_reel_segments(transcript, reel, cuts)
    if not segs:
        raise ValueError("Reel aralığında transkript bulunamadı.")
    ctx = f"\nİçerik notu: {context.strip()[:400]}" if context and context.strip() else ""
    prompt = PROMPT.format(
        title=reel.get("title") or "(başlıksız)",
        hook=reel.get("hook") or "-",
        context=ctx,
        segments="\n".join(fmt_segment(s) for s in segs),
    )
    data = call_json(prompt, system=SYSTEM)
    if not isinstance(data, dict):
        raise ClaudeError("Claude pano için geçerli JSON döndürmedi.")

    by_id = {s["id"]: s for s in segs}
    items = []
    for raw_it in data.get("items") or []:
        if not isinstance(raw_it, dict):
            continue
        seg = by_id.get(raw_it.get("seg_id"))
        reveal = None
        if seg is not None:
            reveal = max(float(reel["start"]), _anchor_time(seg, str(raw_it.get("anchor") or "")) - 0.1)
        items.append({
            "rank": raw_it.get("rank"),
            "name": raw_it.get("name") or "",
            "reveal": reveal,
            "stat": raw_it.get("stat") or "",
            "missed": bool(raw_it.get("missed", False)),
        })

    prev_style = (reel.get("board") or {}).get("style") or "cards"
    board = normalize_board({
        "enabled": True,
        "title": data.get("title") or reel.get("title") or "",
        "topic_quote": data.get("topic_quote") or "",
        "count": data.get("count") or max((it["rank"] for it in items if isinstance(it.get("rank"), int)), default=10),
        "style": prev_style,
        "items": items,
        "source": "claude",
    })
    warnings = validate_board(board, segs, reel)

    # Başlıkta açık kategori çelişkisi varsa tek adımlık otomatik düzeltme iste
    if any("kategori çelişkisi" in w for w in warnings):
        try:
            opening = "\n".join(fmt_segment(s) for s in segs[:6])
            fix = call_json(
                REPAIR_PROMPT.format(opening=opening, topic_quote=board["topic_quote"] or "-",
                                     bad_title=board["title"], warnings="; ".join(warnings)),
                system="Yalnızca istenen JSON'u döndür.",
            )
            if isinstance(fix, dict) and fix.get("title"):
                board["title"] = str(fix["title"]).strip()[:60]
                if fix.get("topic_quote"):
                    board["topic_quote"] = str(fix["topic_quote"]).strip()[:200]
                warnings = validate_board(board, segs, reel)
        except ClaudeError:
            pass

    board["warnings"] = warnings
    return board


# ---------------------------------------------------------------------------
# ASS render (ek bağımlılık olmadan libass ile vektör kartlar + hizalı liste)
# ---------------------------------------------------------------------------
def _esc(text: str) -> str:
    return str(text).replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def _ass_time(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def _rect_draw(w: int, h: int, r: int = 12) -> str:
    """ASS \\p1 yuvarlatılmış dikdörtgen vektör yolu (sol-üst 0,0)."""
    r = max(0, min(r, w // 4, h // 4))
    if r == 0:
        return f"m 0 0 l {w} 0 l {w} {h} l 0 {h}"
    return (f"m {r} 0 l {w - r} 0 b {w} 0 {w} 0 {w} {r} "
            f"l {w} {h - r} b {w} {h} {w} {h} {w - r} {h} "
            f"l {r} {h} b 0 {h} 0 {h} 0 {h - r} "
            f"l 0 {r} b 0 0 0 0 {r} 0")


def ass_styles(width: int, height: int, font: str) -> list[str]:
    """Tahmin panosu için ASS stil satırları (captions._header içine eklenir)."""
    title_sz = max(24, int(height * 0.025))
    item_sz = max(20, int(height * 0.021))
    stat_sz = max(16, int(height * 0.016))
    return [
        f"Style: BoardTitle,{font},{title_sz},&H0000D4FF,&H0000D4FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,3,1,8,20,20,20,1",
        f"Style: BoardNum,{font},{item_sz},&H0060D0FF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,9,20,20,20,1",
        f"Style: BoardItem,{font},{item_sz},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,7,20,20,20,1",
        f"Style: BoardStat,{font},{stat_sz},&H0080C8E0,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,9,20,20,20,1",
        f"Style: BoardDraw,{font},20,&H202C1818,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
    ]


def ass_events(board: dict | None, keeps: list[tuple[float, float]], width: int, height: int,
               area: tuple[int, int, int, int] | None = None,
               caption_reserve: int | None = None) -> list[str]:
    """Pano başlığı, 1..N satırları ve açılış animasyonlarını ASS Dialogue satırlarına çevirir."""
    b = normalize_board(board)
    if not b.get("enabled"):
        return []
    total = round(sum(end - start for start, end in keeps), 3)
    if total <= 0.1:
        return []

    ax, ay, aw, ah = area or (0, int(height * 0.34), width, int(height * 0.66))
    reserve = int(height * 0.19) if caption_reserve is None else caption_reserve
    usable_h = max(260, ah - reserve)
    t0, t_end = _ass_time(0.0), _ass_time(total)
    count = b["count"]
    style = b["style"]
    by_rank = {it["rank"]: it for it in b["items"]}

    lines: list[str] = []

    # 1) Başlık + ince altın ayraç çizgisi
    title = _esc(b["title"])
    ty = ay + int(max(18, usable_h * 0.025))
    title_fs = max(28, min(48, int(aw * (0.044 if len(title) <= 24 else 0.036))))
    if title:
        lines.append(
            f"Dialogue: 2,{t0},{t_end},BoardTitle,,0,0,0,,"
            f"{{\\an8\\pos({ax + aw // 2},{ty})\\fs{title_fs}\\c&H0000D4FF&}}{title}"
        )
    bar_w = int(aw * 0.62)
    bar_x = ax + (aw - bar_w) // 2
    bar_y = ty + title_fs + 14
    lines.append(
        f"Dialogue: 1,{t0},{t_end},BoardDraw,,0,0,0,,"
        f"{{\\an7\\pos({bar_x},{bar_y})\\bord0\\shad0\\c&H0000D4FF&\\1a&H55&\\p1}}{_rect_draw(bar_w, 4, 2)}{{\\p0}}"
    )

    # 2) Satır ızgarası (<=10 tek sütun, >10 iki sütun)
    cols = 1 if count <= 10 else 2
    rows_per_col = (count + cols - 1) // cols
    y_rows = bar_y + 24
    avail_rows_h = max(180, (ay + usable_h) - y_rows - 12)
    row_pitch = min(78 if cols == 1 else 68, max(34, avail_rows_h // max(1, rows_per_col)))
    card_h = max(28, row_pitch - 10)
    fs = max(22, min(40 if cols == 1 else 30, int(card_h * 0.60)))
    stat_fs = max(16, int(fs * 0.72))

    pad_x = int(aw * (0.09 if cols == 1 else 0.045))
    col_gap = 20 if cols == 2 else 0
    col_w = (aw - 2 * pad_x - col_gap * (cols - 1)) // cols
    num_col_w = int(fs * 2.1)
    blank = "____________" if cols == 1 else "________"

    for rank in range(1, count + 1):
        col_i = 0 if cols == 1 else (0 if rank <= rows_per_col else 1)
        row_i = (rank - 1) if col_i == 0 else (rank - 1 - rows_per_col)
        cx = ax + pad_x + col_i * (col_w + col_gap)
        cy = y_rows + row_i * row_pitch
        text_y = cy + max(2, (card_h - fs) // 2)

        it = by_rank.get(rank)
        rev_out = None
        if it and it.get("name") and it.get("reveal") is not None:
            rev_out = remap_forward(float(it["reveal"]), keeps)
            if rev_out is not None and rev_out >= total - 0.05:
                rev_out = None

        # Kart arka planı (style == "cards")
        if style == "cards":
            lines.append(
                f"Dialogue: 1,{t0},{t_end},BoardDraw,,0,0,0,,"
                f"{{\\an7\\pos({cx},{cy})\\bord1\\3c&H0048322A&\\3a&H60&\\shad0\\c&H002E181A&\\1a&H28&\\p1}}"
                f"{_rect_draw(col_w, card_h, 12)}{{\\p0}}"
            )
            if rev_out is not None:
                fl_end = min(total, rev_out + FLASH_SEC)
                fl_col = "&H00183864&" if it.get("missed") else "&H000C384A&"
                fl_bdr = "&H004892FF&" if it.get("missed") else "&H0000D4FF&"
                lines.append(
                    f"Dialogue: 2,{_ass_time(rev_out)},{_ass_time(fl_end)},BoardDraw,,0,0,0,,"
                    f"{{\\an7\\pos({cx},{cy})\\fad(80,350)\\bord2\\3c{fl_bdr}\\shad0\\c{fl_col}\\1a&H20&\\p1}}"
                    f"{_rect_draw(col_w, card_h, 12)}{{\\p0}}"
                )

        # Sıra numarası — sağdan hizalı (1. ve 10. noktadan milimetrik hizalanır)
        num_x = cx + num_col_w
        lines.append(
            f"Dialogue: 3,{t0},{t_end},BoardNum,,0,0,0,,"
            f"{{\\an9\\pos({num_x},{text_y})\\fs{fs}\\c&H0000D4FF&}}{rank}."
        )

        name_x = num_x + 18
        stat_x = cx + col_w - 18
        stat_y = cy + max(2, (card_h - stat_fs) // 2 + 2)

        if rev_out is None:
            # Hiç açılmayan satır: başından sonuna boş çizgi
            lines.append(
                f"Dialogue: 3,{t0},{t_end},BoardItem,,0,0,0,,"
                f"{{\\an7\\pos({name_x},{text_y})\\fs{fs}\\c&H0078605C&}}{blank}"
            )
            continue

        # Açılmadan önce boş çizgi
        if rev_out > 0.05:
            lines.append(
                f"Dialogue: 3,{t0},{_ass_time(rev_out)},BoardItem,,0,0,0,,"
                f"{{\\an7\\pos({name_x},{text_y})\\fs{fs}\\c&H0078605C&}}{blank}"
            )

        name_txt = _esc(it["name"])
        stat_txt = _esc(it.get("stat") or "")
        missed = bool(it.get("missed"))
        hi_col = "&H004892FF&" if missed else "&H0000D4FF&"
        settle_col = "&H007AB0FF&" if missed else "&H00FFFFFF&"
        fl_end = min(total, rev_out + FLASH_SEC)

        # Açılış anı (sarı/turuncu vurgu)
        lines.append(
            f"Dialogue: 4,{_ass_time(rev_out)},{_ass_time(fl_end)},BoardItem,,0,0,0,,"
            f"{{\\an7\\pos({name_x},{text_y})\\fs{fs}\\fad(120,0)\\c{hi_col}}}{name_txt}"
        )
        # Sonrası (beyaz / sabit)
        if fl_end < total - 0.02:
            lines.append(
                f"Dialogue: 4,{_ass_time(fl_end)},{t_end},BoardItem,,0,0,0,,"
                f"{{\\an7\\pos({name_x},{text_y})\\fs{fs}\\c{settle_col}}}{name_txt}"
            )
        if stat_txt:
            lines.append(
                f"Dialogue: 4,{_ass_time(rev_out)},{t_end},BoardStat,,0,0,0,,"
                f"{{\\an9\\pos({stat_x},{stat_y})\\fs{stat_fs}\\fad(150,0)\\c&H0080C8E0&}}{stat_txt}"
            )

    return lines


def foreign_names(board: dict | None) -> set[str]:
    """Panodaki özel isim kelimelerini döner (altyazıda yabancı büyük harf koruması için yardımcı)."""
    from .captions import _name_key
    b = normalize_board(board)
    if not b.get("enabled"):
        return set()
    # Türkçe harf içermeyen ama 'i' içeren yabancı isim köklerini (Alex, Moussa, Elvir, Bolić, Messi...) koru
    tr_chars = set("çğıöşüÇĞİÖŞÜ")
    out: set[str] = set()
    for it in b.get("items") or []:
        for tok in (it.get("name") or "").split():
            if not (set(tok) & tr_chars) and ("i" in tok.lower()):
                k = _name_key(tok)
                if k:
                    out.add(k)
    return out
