"""Reel sıkılaştırma: konu konu bölündükten sonra her reel'i kendi içinde olabildiğince kısaltır.

Genel temizlik (sessizlik, tekrar, komut, çekim dışı muhabbet) tüm ham videoya bakar ve reel'in ne
anlattığını bilmez. Burada Claude tek bir reel'in kalan transkriptini, reel'in başlığı ve kancasıyla görür
ve "hikâye bozulmadan kısalt" görevini alır: kategori yazma/değiştirme, kural açıklamasının uzayan kısmı,
bekleme, lojistik ve konu dışı laflar gider; oyunun can alıcı anları, espriler, önemli tepkiler kalır.
Ayrıca reel içindeki sessizlikler daha sıkı kesilir (kısa video tarzı hızlı geçiş).

Kesimler reel'in `tighten` listesinde Cut sözlükleri olarak saklanır; arayüzde tek tek açılıp kapatılabilir.
"""
from __future__ import annotations

from difflib import SequenceMatcher

from .claude_client import ClaudeError, call_json, image_block, text_block
from .claude_review import fmt_segment
from .config import settings
from .detector import Cut, keep_ranges
from .textnorm import fold

# silence_keep: kesilen sessizlikten geriye bırakılan süre (kelimenin sonu ve nefes payı). Whisper kelime
# bitişlerini erken verir; çok kısa bırakmak cümle sonlarını "kesilmiş" duyurur.
LEVELS: dict[str, dict] = {
    "light": {"name": "Hafif", "silence_min": 1.2, "silence_keep": 0.5,
              "rule": "Yalnızca açıkça gereksiz olanları kes: uzun bekleme, kategori/kağıt yazma-değiştirme, "
                      "ekip içi lojistik, konu dışı laflar. Oyunun/anlatının akışına dokunma; emin değilsen KESME."},
    "medium": {"name": "Orta", "silence_min": 0.8, "silence_keep": 0.35,
               "rule": "Lojistiğin hepsini kes; ayrıca uzayan açıklamaları, aynı tahminin birebir tekrarlarını, uzun "
                       "sessiz düşünmeyi ve tempoyu düşüren ara konuşmaları kısalt. Her turun/maddenin özü, "
                       "cevaplayanın tahminleri ve sonucu kalsın."},
    "aggressive": {"name": "Agresif", "silence_min": 0.6, "silence_keep": 0.25,
                   "rule": "Sadece hikâyeyi anlatmak için GEREKLİ olan kalsın: kanca, her adımın en kısa hali, "
                           "doruk/sonuç anı ve en iyi tepki. İzleyici anlamaya devam ettiği sürece cesurca kes."},
}
MIN_KEEP_SEC = 0.18    # bundan kısa kalan parça "kırpık hece" gibi duyulur → atılır ("Evet!" gibi tek kelimeler korunur)
MIN_CUT_SEC = 0.15     # bundan kısa kesim fark edilmez ama sesi bozar → yapılmaz
ENABLE_THRESH = {"light": 0.65, "medium": 0.55, "aggressive": 0.50}

SYSTEM = """Sen kısa video (Instagram Reels / TikTok / YouTube Shorts) editörüsün. Sana TEK bir reel'in transkripti
veriliyor; reel konu olarak ayrılmış. Görevin MANTIKSAL BÜTÜNLÜĞÜ VE KONUŞMA AKIŞINI BOZMADAN yalnızca gerçekten
gereksiz yerleri temizleyip videoyu akıcı hale getirmek.

ÖNCE YAPIYI ÇIKAR ("beats"), SONRA KES. Reel'in tüm segmentlerini sırayla rollere ayır:
- hook: ilk cümle/soru/kategori duyurusu — izleyiciyi tutan giriş. KESİLMEZ.
- setup: konuyu/oyunu/kuralı kuran bilgi. Sonraki bir anı anlamak için gerekiyorsa "keep": "must".
- development: gelişme — maddeler, turlar, tahminler, ipuçları. Her turun/maddenin ÖZÜ kalmalı; uzayan
  kısmı kesilebilir. Bir oyun turunun özü = kategori/soru + verilen ipucu (ör. söylenen oyuncu adı) +
  tahmin/hamle (ibreyi yönlendirme: "sağa doğru", "biraz daha yukarı", "dur" — en az kısa bir anı) +
  sonuç/puan. Bu dördünden biri kesilirse sonuç havada kalır: ipucu ve hamleyi "must" yap.
- climax: doruk — doğru cevap, kazanma, sürpriz, punchline. KESİLMEZ.
- payoff: sonuç ve hemen ardından gelen tepki ("başardık", "iyi iyi güzel", kahkaha). KESİLMEZ.
- cta: kapanış/çağrı ("yorumlarınızı bekliyoruz", "takip edin"). KESİLMEZ.
- filler: lojistik, bekleme, konu dışı — kesilebilir.
Kesimleri yalnızca filler'dan, keep="optional" setup'lardan ve development'ın uzayan kısımlarından seç.

SORU–CEVAP / TAHMİN OYUNLARI (Nereden Nereye, liste tahmini, quiz, "kim bu oyuncu"): reel'in izlenme sebebi
CEVAPLAYANIN DÜŞÜNMESİ VE TAHMİNLERİDİR. Direkt sonuca atlamak reel'in anlamını kaydırır.
- Cevaplayanın her tahmini ("Fransa liginden geliyor", "Sampdoria'dan sonra Sporting", "Galatasaray mı
  İstanbulspor mu?"), yanlış cevapları, "bilemedim/bilmiyorum"u ve doğru cevabı bulduğu an "must"tır.
- Tahmine giden akıl yürütmenin ÖZÜ kalır (neden o takımı düşündüğü — bir-iki cümle). Yalnızca aynı tahminin
  üçüncü-dördüncü kez tekrarı, uzun sessiz düşünme ve konu dışı laflar kısaltılabilir.
- Soruyu soranın ipucu ve onayı ("evet", "yok", "doğru") cevabın anlaşılması için gerekiyorsa kalır.
- Cevaplayanın ZORLANDIĞI anlar reel'in eğlencesidir: "Chelsea değil mi?", "dur dur bulacağım", "niye
  zorlandım", "ipucu istiyorum", yanlış tahminler — kesme. İpucu isteği, verilen ipucu ve ipucundan sonraki
  tahmin birlikte kalır (ipucu verilip isteği kesilirse cevap havada kalır).
- Emin değilsen cevaplayanın sözünü KESME.
- "answerer": soruları cevaplayan / tahmin eden kişinin konuşmacı etiketi (Frekans'ta ibreyi yönlendiren
  tahmin eden kişi). Bu kişinin sözlerinden yalnızca lojistik ve birebir tekrar kesilebilir — hedef süre
  aşılıyorsa istemdeki "HEDEF SÜRE AŞILIYOR" sırası geçerlidir (uzun takılmalar kısaltılabilir).

FREKANS / WAVELENGTH: iki rol var. İPUCU VEREN kişi (oyuncu ismi söyleyen) ipucunu bulmak için uzun düşünür
("kim olabilir", "dur bakayım", "şey… şimdi…", isim arama) — bu düşünme kısmını SIKI kes, yalnızca verdiği
ipucu (söylediği oyuncu adı) ve kısa bir gerekçe kalsın. TAHMİN EDEN kişinin ibreyi yönlendirmesi, tahmini ve
sonucu ise korunur. Oyun bitince (skor hedefe/10'a ulaştı, "Başardınız" ekranı) yalnızca hemen ardından gelen
kısa tepki (birkaç saniye) kalsın; sonrasındaki uzun yorumlar, değerlendirme ve sohbet kesilir.
Bir sonucun/tepkinin neye ait olduğu anlaşılmıyorsa, ona yol açan cümle de "must"tır (ör. "yedi puan"
dedikten sonra gelen "yes!" — tahmin ve puan kalmalı).

Kesilecek tipik şeyler:
- Oyun/çekim lojistiği: kategori, kart, kağıt yazma/değiştirme ("dur şunu yazayım", "hangi kategori olsun",
  "kalem nerede", "tamam değiştirelim"), sıra belirleme, puan sayma, kuralı uzun uzun anlatma.
- Bekleme ve dolgu: "hmm", "bir saniye", "düşüneyim" ile uzayan yerler, bir şey olmasını beklerken konuşulanlar.
- Konu dışı muhabbet, iç espriler, ekip arası konuşmalar.
- Aynı cümlenin birebir ikinci kez söylenmesi (farklı bir tahmin ya da yeni bir gerekçe tekrar DEĞİLDİR).

MANTIK BÜTÜNLÜĞÜ — ASLA KESİLMEYECEKLER:
- Kanca (reel'in ilk cümlesi/sorusu/konusu) ve sonuç/doruk anı ile en iyi tepki — reel'in neden izlendiği.
- Kurulum → Cevap / İpucu → Tahmin → Sonuç zinciri: bir soruyu, ipucunu, kuralı veya zamir göndergesini
  ("o", "bunu", "ikincisi", "orası") kesip cevabını bırakma; izleyici bağlamı kaybetmemeli.
- Liste / tahmin oyunlarında (ör. "ilk 10 oyuncu") açılış konusu, doğru tahminler, önemli yanlış tahmin tepkileri
  ve açıklanan cevaplar korunmalı.
- Komik ya da duygusal güçlü anlar.
- OYUNUN KENDİSİ: ekranda bir oyun/uygulama oynanıyorsa (karelere bak) "sola doğru", "biraz daha",
  "oralar", "şurası", sayı/derece söyleme, ipucu verme, tahmin ve hamleler oyunun parçasıdır — kamera
  ayarı ya da lojistik DEĞİLDİR. Bir konuşmanın lojistik mi oyun mu olduğundan emin değilsen kesme.
- Bir segmentin yalnızca başındaki/sonundaki birkaç kelime gereksizse (içinde önemli bilgi varsa) TÜM segmenti
  kesme; ya `start_word`/`end_word` ile sadece o kısmı kes ya da hiç kesme.

Bazı segmentlerin yanında ⟨genel temizlik 'muhabbet' dedi⟩ ya da ⟨genel temizlik 'tekrar' dedi⟩ notu olabilir:
bu, tüm videoya yalnızca metinle bakan ön temizliğin tahminidir; oyun içi konuşmayı muhabbet, oyunda doğal
olarak tekrarlanan sözleri ("yedi puan, yedi puan", aynı ipucunu tekrar söyleme) hata sanmış olabilir.
Kareye ve reel'in konusuna bakarak SEN karar ver: gerçekten gereksizse kes, akışın parçasıysa bırak.

Segmentlerde "S1:", "S2:" konuşmacıyı gösterir. Yalnızca segment numaralarıyla cevap ver; ardışık
segmentleri tek kesimde birleştir. Emin olmadığın yerlerde confidence'ı düşük ver (<0.55). Yalnızca JSON döndür."""

PROMPT = """Reel: {title}
Kanca: {hook}
Şu anki süre: {cur:.0f} sn{target}{context}

Seviye — {level_name}: {rule}

Kalan transkript (#id [başlangıç-bitiş sn] metin):
{segments}

İstenen JSON (beats tüm segmentleri sırayla, boşluksuz kapsasın):
{{"answerer": "<soruları cevaplayan / tahmin eden konuşmacının etiketi, ör. S1; soru-cevap yoksa null>",
  "beats": [{{"start_id": <int>, "end_id": <int>, "role": "hook|setup|development|climax|payoff|cta|filler",
             "keep": "must|optional", "note": "<çok kısa: bu kısım ne>"}}],
  "cuts": [{{"start_id": <int>, "end_id": <int>, "kind": "logistics|waiting|offtopic|redundant|slow",
            "reason": "<kısa Türkçe gerekçe>", "confidence": <0-1>,
            "start_word": "<isteğe bağlı: segmentin ortasından kesilecekse ilk kelime>",
            "end_word": "<isteğe bağlı: segmentin ortasında bitecekse son kelime>"}}],
  "summary": "<1 cümle: neyi kestin, ne kaldı>"}}{frames_note}"""

PROTECTED_ROLES = {"hook", "climax", "payoff", "cta"}
ANSWERER_CUTTABLE = {"logistics", "redundant"}   # cevaplayanın sözlerinde yalnızca bu türler kesilebilir
DEFAULT_TARGET_SEC = 150.0   # orta yol: Instagram/Shorts 3 dk sınırının altında, cevaplar korunarak

TARGET_RULE = """HEDEF SÜRE AŞILIYOR — hedefe inmek için bu SIRAYLA kes:
  1. lojistik, hazırlık, sorunun tekrar sorulması, soranın ara lafları;
  2. ipucu verenin düşünmesi (Frekans);
  3. cevaplayanın AYNI noktada uzun süre takıldığı yerler: takılmayı kısalt ama her sorunun şunları kalsın —
     ilk tahmini, ipucu isteği + verilen ipucu, cevabı bulduğu/bilemediği an ve tepkisi (bunları "must" yap);
  4. hâlâ uzunsa: aynı yanlış tahminin tekrarları, ikincil yorumlar.
Hiçbir sorunun cevabı/sonucu kesilmesin; soru sorulup doğrudan sonuca atlanmasın."""

VERIFY_SYSTEM = """Sen kısa video kurgu denetçisisin. Bir editörün önerdiği kesimler uygulandıktan sonra REEL'İN
KALAN METNİ sana veriliyor (kesilen yerler [KESİLDİ #k: ...] olarak işaretli).

Görevin İZLEYİCİ GÖZÜYLE mantık bütünlüğünü kontrol etmek:
- Kesilen bir yer yüzünden hemen arkasından gelen cümle anlamsız kalıyor mu? (ör. soru kesilip cevabı kalmış,
  "o / bunu / orası" gibi zamirin neye gönderme yaptığı gitmiş, kurulum veya ipucu kesilmiş)
- Bir tahmin/liste oyununda konu tanıtımı, doğru tahmin veya sonucun kendisi yanlışlıkla kesilmiş mi?
- Cevaplar: her sorudan sonra cevaplayanın tahmini/cevabı duyuluyor mu? Soru sorulup doğrudan "doğru!" ya da
  sonuca atlanıyorsa, cevabın ve tahminin bulunduğu kesimi geri aç. Cevaplayanın tahminleri reel'in özüdür.
- Cümle ortadan kopup tuhaf bir geçiş oluşmuş mu?

Sorunlu kesimleri `revert` listesine ekle (yalnızca gerçekten akışı/mantığı bozanları). Sorun yoksa boş liste dön.
Yalnızca JSON döndür."""

VERIFY_PROMPT = """Reel: {title} — Seviye: {level_name}{context}

Kesimler uygulandıktan sonraki akış:
{flow}

İstenen JSON:
{{"revert": [{{"idx": <kesim numarası int>, "reason": "<neden geri açılmalı>"}}]}}"""

KIND_TR = {"logistics": "lojistik", "waiting": "bekleme", "offtopic": "konu dışı", "redundant": "tekrar",
           "slow": "yavaş kısım", "silence": "sessizlik"}


def _reel_words(segs: list[dict], start: float, end: float) -> list[dict]:
    """Reel'e değen kelimeler — kenardan taşanlar dahil (sınır elle bir kelimenin ortasına konmuş olabilir)."""
    return sorted((w for s in segs for w in (s.get("words") or [{"start": s["start"], "end": s["end"], "word": s["text"]}])
                   if w["end"] > start and w["start"] < end), key=lambda w: w["start"])


def clip_to_quiet(a: float, b: float, quiet: list[tuple[float, float]] | None,
                  min_len: float = 0.2) -> list[tuple[float, float]]:
    """[a, b] aralığının gerçekten sessiz olan parçaları. quiet None ise (ses ölçülmediyse) aralık aynen döner.
    Transkriptte kelime yok diye kesilecek yer kahkaha/tepki/oyun sesi olabilir; yalnızca sessiz kısmı kesilir."""
    if quiet is None:
        return [(a, b)] if b - a >= min_len else []
    out = []
    for qa, qb in quiet:
        x, y = max(a, qa), min(b, qb)
        if y - x >= min_len:
            out.append((round(x, 3), round(y, 3)))
    return out


def refine_silence_cuts(cuts: list[Cut], quiet: list[tuple[float, float]], lo: float = float("-inf"),
                        hi: float = float("inf")) -> list[Cut]:
    """Genel temizliğin 'silence' kesimlerini [lo, hi] içinde gerçek sessizlikle sınırlar (bölebilir)."""
    out: list[Cut] = []
    for c in cuts:
        if c.kind != "silence" or c.end <= lo or c.start >= hi:
            out.append(c)
            continue
        for n, (a, b) in enumerate(clip_to_quiet(c.start, c.end, quiet)):
            out.append(Cut(a, b, "silence", c.reason, c.text, c.confidence, c.enabled, c.source,
                           c.id if n == 0 else f"{c.id}q{n}", c.seg_ids))
    return out


def tight_silences(segs: list[dict], start: float, end: float, level: str,
                   quiet: list[tuple[float, float]] | None = None) -> list[Cut]:
    """Reel içindeki konuşmasız aralıkları seviyeye göre sıkı keser.

    - Boşluk her zaman o ana kadar söylenmiş kelimelerin EN GEÇ bitişinden ölçülür; reel sınırından taşan
      ya da üst üste binen kelimelerin ucu kırpılmaz.
    - Bırakılan payın %60'ı kelimeden sonra (Whisper bitişi erken verir, cümle sonu kesilmesin), %40'ı
      sonraki kelimeden önce.
    - quiet verilirse yalnızca gerçekten sessiz kısım kesilir (kahkaha, tepki, oyun sesi korunur)."""
    lv = LEVELS[level]
    words = _reel_words(segs, start, end)
    if not words:
        return []
    min_sec, keep = lv["silence_min"], lv["silence_keep"]
    tail, lead = keep * 0.6, keep * 0.4
    cuts: list[Cut] = []

    def gap(a_edge: float, b_edge: float, at_start: bool, at_end: bool) -> None:
        if b_edge - a_edge < min_sec:
            return
        a = a_edge + (0.05 if at_start else tail)
        b = b_edge - (0.05 if at_end else lead)
        for x, y in clip_to_quiet(a, b, quiet, min_len=max(0.2, min_sec - keep)):
            cuts.append(Cut(x, y, "silence", f"{b_edge - a_edge:.1f} sn sessizlik → ~{keep} sn", "", 0.9,
                            source="tighten"))

    prev_end, first = start, True
    for w in words:
        gap(prev_end, w["start"], first, False)   # reel başındaki ölü süre (neredeyse) tamamen gider
        prev_end, first = max(prev_end, w["end"]), False
    gap(prev_end, end, False, True)               # reel sonundaki ölü süre (neredeyse) tamamen gider
    return cuts


def _word_edge(seg: dict, phrase: str, want_end: bool = False) -> float | None:
    """Segment içinde verilen kelime/ifadenin başlangıç veya bitiş zamanı (kısmi segment kesimi için)."""
    words = seg.get("words") or []
    target = fold(phrase or "")
    if not words or not target:
        return None
    n = max(1, len(target.split()))
    best_r, best_i = 0.0, -1
    for i in range(len(words) - n + 1):
        chunk = fold(" ".join(w["word"] for w in words[i:i + n]))
        if not chunk:
            continue
        r = SequenceMatcher(None, chunk, target).ratio()
        if r > best_r:
            best_r, best_i = r, i
    if best_r < 0.72 or best_i < 0:
        return None
    return words[best_i + n - 1]["end"] if want_end else words[best_i]["start"]


def _snap(segs_by_id: dict, ordered: list[dict], s_id: int, e_id: int,
          start_word: str = "", end_word: str = "") -> tuple[float, float]:
    """Kesimi kelime aralarına oturtur. start_word/end_word verilirse segmentin yalnızca o kısmını keser."""
    idx = {s["id"]: k for k, s in enumerate(ordered)}
    i, j = idx[s_id], idx[e_id]
    a, b = segs_by_id[s_id]["start"], segs_by_id[e_id]["end"]
    ws = _word_edge(segs_by_id[s_id], start_word, want_end=False) if start_word else None
    we = _word_edge(segs_by_id[e_id], end_word, want_end=True) if end_word else None
    if ws is not None and (we is None or ws < we):
        a = ws
    elif i > 0:
        a = max(ordered[i - 1]["end"], a - 0.06)
    if we is not None and we > a:
        b = we
    elif j + 1 < len(ordered):
        b = min(ordered[j + 1]["start"], b + 0.06)
    return round(a, 3), round(b, 3)


def verify_coherence(remaining: list[dict], cuts: list[Cut], reel: dict, context: str = "",
                     level: str = "medium") -> list[Cut]:
    """Kesimlerden sonra kalan metni izleyici gözüyle kontrol eder; mantığı bozan kesimleri devre dışı bırakır."""
    active = [(i, c) for i, c in enumerate(cuts) if c.enabled and c.seg_ids]
    if not active:
        return cuts
    by_seg: dict[int, int] = {}
    for i, c in active:
        for sid in c.seg_ids:
            by_seg[sid] = i
    flow_lines: list[str] = []
    shown_cut: set[int] = set()
    for s in remaining:
        ci = by_seg.get(s["id"])
        if ci is not None:
            if ci not in shown_cut:
                shown_cut.add(ci)
                c = cuts[ci]
                span = f"#{c.seg_ids[0]}" if len(c.seg_ids) == 1 else f"#{c.seg_ids[0]}-#{c.seg_ids[-1]}"
                flow_lines.append(f"[KESİLDİ #{ci} ({KIND_TR.get(c.kind, c.kind)}, {span}): \"{c.text[:160]}\"]")
        else:
            flow_lines.append(fmt_segment(s))
    ctx = f"\nİçerik notu: {context.strip()[:400]}" if context and context.strip() else ""
    lv_name = LEVELS.get(level, LEVELS["medium"])["name"]
    try:
        data = call_json([text_block(VERIFY_PROMPT.format(title=reel.get("title") or "(başlıksız)",
                                                          level_name=lv_name, context=ctx,
                                                          flow="\n".join(flow_lines)))], system=VERIFY_SYSTEM)
    except ClaudeError:
        return cuts
    reverts = data.get("revert") if isinstance(data, dict) else None
    if not isinstance(reverts, list):
        return cuts
    for rev in reverts:
        if not isinstance(rev, dict):
            continue
        idx = rev.get("idx")
        if isinstance(idx, int) and 0 <= idx < len(cuts) and cuts[idx].enabled:
            why = str(rev.get("reason") or "mantık bütünlüğü").strip()[:160]
            cuts[idx].enabled = False
            cuts[idx].confidence = min(cuts[idx].confidence, 0.4)
            cuts[idx].reason = f"⚠ Mantık kontrolü geri açtı ({why}) | {cuts[idx].reason}"[:240]
    return cuts


def claude_cuts(segs: list[dict], reel: dict, level: str, target_sec: float | None,
                base_keeps: list[tuple[float, float]], frames: list | None = None,
                context: str = "", flagged: list[Cut] | None = None) -> tuple[list[Cut], str]:
    """Claude'un reel'e özel kesimleri. base_keeps: genel temizlikten sonra kalan aralıklar.
    frames: [(t, jpg_yolu), ...] — Claude ekranda ne olduğunu görsün (oyun hamlesi ≠ lojistik).
    context: kullanıcının içerik notu (ör. "Frekans oyunu: ibreyi sağa/sola yönlendirmek oyunun parçası").
    flagged: genel temizliğin 'muhabbet' dediği yerler — segmentlerin yanında belirtilir, karar Claude'un."""
    flagged = flagged or []

    def line(s):
        f = next((c for c in flagged if c.start < s["end"] and s["start"] < c.end), None)
        label = DEFER_LABEL.get(f.kind, f.kind) if f else ""
        return fmt_segment(s) + (f"   ⟨genel temizlik '{label}' dedi: {f.reason[:60]}⟩" if f else "")
    def kept(s):
        mid = (s["start"] + s["end"]) / 2
        return any(a <= mid <= b for a, b in base_keeps)

    remaining = [s for s in segs if s["end"] > reel["start"] and s["start"] < reel["end"] and kept(s)]
    if len(remaining) < 2:
        return [], "", []
    cur = sum(b - a for a, b in base_keeps)
    lv = LEVELS[level]
    over = bool(target_sec and target_sec < cur)
    target = (f" — hedef: {target_sec:.0f} sn veya altı\n" + TARGET_RULE) if over else ""
    ctx = f"\nİçerik notu (ekipten): {context.strip()[:600]}" if context and context.strip() else ""
    frames = frames or []
    prompt = PROMPT.format(title=reel.get("title") or "(başlıksız)", hook=reel.get("hook") or "-", cur=cur,
                           target=target, context=ctx, level_name=lv["name"], rule=lv["rule"],
                           segments="\n".join(line(s) for s in remaining),
                           frames_note="\n\nArdından reel'den zaman etiketli kareler geliyor." if frames else "")
    content: list[dict] = [text_block(prompt)]
    for t, path in frames:
        content += [text_block(f"Kare t={t:.1f} sn"), image_block(path)]
    data = call_json(content, system=SYSTEM)
    data = data if isinstance(data, dict) else {}
    by_id = {s["id"]: s for s in remaining}
    ids = [s["id"] for s in remaining]
    beats = parse_beats(data.get("beats"), ids)
    protected = protected_ids(beats, ids)
    # Cevaplayan / tahmin eden kişinin sözleri: yalnızca lojistik ve birebir tekrar kesilebilir (talimat tek
    # başına yetmiyordu — cevaplayanın zorlandığı anlar "yavaş kısım" diye atılıp sonuç havada kalıyordu)
    answerer = str(data.get("answerer") or "").strip()
    # Hedef süre aşılıyorsa (orta yol): cevaplayanın uzun takılmaları kısaltılabilir; her sorunun özü
    # (ilk tahmin, ipucu isteği + ipucu, cevabı bulduğu an) Claude'un "must" beats'iyle korunur.
    answer_ids = {s["id"] for s in remaining if answerer and s.get("speaker") == answerer} if not over else set()
    out: list[Cut] = []
    thresh = ENABLE_THRESH.get(level, 0.55)
    for c in data.get("cuts", []):
        s_id, e_id = c.get("start_id"), c.get("end_id")
        if s_id not in by_id or e_id not in by_id or s_id > e_id:
            continue
        span = [k for k in ids if s_id <= k <= e_id]
        if len(span) == len(ids):
            continue   # reel'in tamamını kesmek geçersiz bir karar
        kind = c.get("kind") if c.get("kind") in KIND_TR else "slow"
        try:
            conf = float(c.get("confidence", 0.75))
        except (TypeError, ValueError):
            conf = 0.75
        reason = str(c.get("reason") or KIND_TR[kind])[:200]
        sw, ew = str(c.get("start_word") or ""), str(c.get("end_word") or "")
        # Korunan segmentler (kanca, doruk, sonuç, kapanış, "must") ve — lojistik/tekrar dışındaki kesimlerde —
        # cevaplayanın segmentleri kesimden çıkarılır; kesim bölünebilir
        guard = protected | (answer_ids if kind not in ANSWERER_CUTTABLE else set())
        for run in _runs([k for k in span if k not in guard], ids):
            run = _spare_short_tail(run, ids, by_id)
            if not run:
                continue
            # Kısmi kelime kesimi yalnızca kesimin kendi ilk/son segmentinde geçerli
            a, b = _snap(by_id, remaining, run[0], run[-1], sw if run[0] == s_id else "",
                         ew if run[-1] == e_id else "")
            if b - a < MIN_CUT_SEC:
                continue
            text = " ".join(by_id[k]["text"] for k in run)
            out.append(Cut(a, b, kind, reason, text[:400], conf, enabled=conf >= thresh, source="tighten",
                           seg_ids=run))
    if out:
        out = verify_coherence(remaining, out, reel, context, level)
    return out, str(data.get("summary", ""))[:300], beats


def parse_beats(raw, ids: list[int]) -> list[dict]:
    """Claude'un yapı haritası → [{start_id, end_id, role, keep, note}] (geçersizler atılır)."""
    out = []
    valid = set(ids)
    for b in raw if isinstance(raw, list) else []:
        if not isinstance(b, dict):
            continue
        s, e, role = b.get("start_id"), b.get("end_id"), b.get("role")
        if s not in valid or e not in valid or s > e or role not in ROLE_TR:
            continue
        out.append({"start_id": s, "end_id": e, "role": role,
                    "keep": "must" if b.get("keep") == "must" or role in PROTECTED_ROLES else "optional",
                    "note": str(b.get("note") or "")[:120]})
    return out


def protected_ids(beats: list[dict], ids: list[int]) -> set[int]:
    """Kesilmeyecek segmentler: korunan roller ve "must" işaretliler. Claude yapı vermese de reel'in kalan
    ilk segmenti (kanca) ve son segmenti (kapanış/tepki) korunur."""
    out = {ids[0], ids[-1]} if ids else set()
    for b in beats:
        if b["keep"] == "must":
            out |= {k for k in ids if b["start_id"] <= k <= b["end_id"]}
    return out


SHORT_TAIL_SEC = 1.2       # kesimin son segmenti bundan kısa ve
SHORT_TAIL_WORDS = 2       # en çok bu kadar kelimeyse,
SHORT_TAIL_GAP = 1.5       # ve ardından bu kadar içinde konuşma devam ediyorsa kesilmez


def _spare_short_tail(run: list[int], ids: list[int], by_id: dict) -> list[int]:
    """Kesimin ucundaki kısa söz kesilmez: içerik kesimi 1-2 kelimelik kısa bir sözle bitiyor ve hemen ardından
    konuşma devam ediyorsa o söz büyük ihtimalle bir sonraki ana aittir — örn. ipucu olarak söylenen isim.
    (Whisper "LaMelo Ball"u Türkçe modda "Tamam." diye yazmıştı; "düşünme" kesiminin son segmenti olunca ipucu
    kırpıldı.) Tek segmentlik kesimlere dokunulmaz."""
    if len(run) < 2:
        return run
    pos = {k: n for n, k in enumerate(ids)}
    last = by_id[run[-1]]
    nxt_pos = pos[run[-1]] + 1
    if nxt_pos >= len(ids):
        return run
    nxt = by_id[ids[nxt_pos]]
    short = (last["end"] - last["start"] <= SHORT_TAIL_SEC
             and len((last.get("text") or "").split()) <= SHORT_TAIL_WORDS)
    if short and nxt["start"] - last["end"] <= SHORT_TAIL_GAP:
        return run[:-1]
    return run


def _runs(selected: list[int], ids: list[int]) -> list[list[int]]:
    """Seçili segmentleri, ids sırasında ardışık olan gruplara ayırır."""
    pos = {k: n for n, k in enumerate(ids)}
    runs: list[list[int]] = []
    for k in selected:
        if runs and pos[k] == pos[runs[-1][-1]] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    return runs


ROLE_TR = {"hook": "kanca", "setup": "kurulum", "development": "gelişme", "climax": "doruk", "payoff": "sonuç",
           "cta": "kapanış", "filler": "dolgu"}


# Genel temizliğin (tüm ham videoya, yalnızca metinle bakan Claude ve sabit 0.35 sn sessizlik kesimi)
# bu türdeki kesimleri, kısaltılmış bir reel'de doğrudan uygulanmaz:
# - chatter / repeat: reel bağlamını ve kareleri gören kısaltma adımı karar verir (oyunda doğal tekrarlar,
#   oyun içi konuşma "muhabbet" sanılabiliyordu).
# - silence: tight_silences seçilen seviyeye göre (Hafif 0.5 sn / Orta 0.35 sn / Agresif 0.25 sn) keser;
#   genel sessizlik kesiminin Hafif modun nefes payını ezmesi önlenir.
DEFER_KINDS = {"chatter", "repeat", "silence"}
DEFER_LABEL = {"chatter": "muhabbet", "repeat": "tekrar"}
DEFER_AS = {"chatter": "offtopic", "repeat": "redundant"}   # Claude yoksa genel temizliğin kararı bu türle uygulanır


def reel_base_cuts(reel: dict, base_cuts: list[Cut], tightened: bool | None = None) -> list[Cut]:
    """Reel'e uygulanacak genel temizlik kesimleri. 'İçini temizle' kapalıysa hiçbiri; reel kısaltıldıysa
    (ya da kısaltılıyorsa) 'muhabbet' kesimleri kısaltma adımına bırakılır."""
    if not reel.get("clean", True):
        return []
    tightened = bool(reel.get("tight_level")) if tightened is None else tightened
    return [c for c in base_cuts if not (tightened and c.kind in DEFER_KINDS)]


def tighten_reel(transcript: dict, reel: dict, base_cuts: list[Cut], level: str = "medium",
                 target_sec: float | None = None, use_claude: bool = True,
                 quiet: list[tuple[float, float]] | None = None, frames: list | None = None,
                 context: str = "") -> dict:
    """Reel'in sıkılaştırma alanlarını hesaplar ve döner (reel sözlüğüne update edilecek).
    quiet: media.quiet_intervals() — verilirse sessizlik yalnızca gerçekten sessiz yerde kesilir."""
    level = level if level in LEVELS else "medium"
    segs = transcript["segments"]
    start, end = reel["start"], reel["end"]
    base = reel_base_cuts(reel, base_cuts, tightened=True)
    # 'chatter' ve 'repeat' kesimleri Claude'a not olarak gösterilir; 'silence' zaten tight_silences ile yeniden üretilir
    flagged = [c for c in base_cuts if c.kind in DEFER_LABEL and c.enabled and c.end > start and c.start < end] \
        if reel.get("clean", True) else []
    base_keeps = keep_ranges(base, 0.0, within=(start, end))
    before = sum(b - a for a, b in base_keeps)

    cuts = tight_silences(segs, start, end, level, quiet)
    note = ""
    beats: list[dict] = []
    if use_claude and settings.has_claude:
        try:
            cc, note, beats = claude_cuts(segs, reel, level, target_sec, base_keeps, frames, context, flagged)
            cuts += cc
        except ClaudeError as e:
            note = f"Claude hatası, yalnızca sessizlikler sıkılaştırıldı: {e}"
    else:
        note = "Claude bağlı değil — yalnızca sessizlikler sıkılaştırıldı"
        cuts += [Cut(c.start, c.end, DEFER_AS.get(c.kind, "offtopic"), f"Genel temizlik: {c.reason}"[:200], c.text,
                     c.confidence, c.enabled, "tighten") for c in flagged]   # Claude yoksa genel temizliğin kararı

    cuts.sort(key=lambda c: c.start)
    for n, c in enumerate(cuts, 1):
        c.id = f"t{n:03d}"
    protect = reveal_spans(segs, reel)
    after = sum(b - a for a, b in with_protected(smooth_keeps(keep_ranges(base + cuts, 0.0, within=(start, end))),
                                                  protect, start, end))
    return {"tighten": [c.to_dict() for c in cuts], "tight_level": level,
            "tight_target": target_sec or None, "tight_note": note, "tight_beats": beats,
            "tight_protect": protect, "tight_before": round(before, 1), "tight_after": round(after, 1)}



def smooth_keeps(keeps: list[tuple[float, float]], min_keep: float = MIN_KEEP_SEC,
                 min_cut: float = MIN_CUT_SEC) -> list[tuple[float, float]]:
    """Üst üste binen kesimlerin bıraktığı kırıntıları temizler:
    - iki kalan parça arasındaki kesim min_cut'tan kısaysa kesim yapılmaz (parçalar birleşir);
    - min_keep'ten kısa kalan parça atılır (0.07 sn'lik parça kırpık hece gibi duyulur)."""
    merged: list[list[float]] = []
    for a, b in keeps:
        if merged and a - merged[-1][1] < min_cut:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_keep]


def reel_keeps(reel: dict, base_cuts: list[Cut]) -> list[tuple[float, float]]:
    """Reel'in render'da kalacak aralıkları: genel temizlik ('içini temizle' açıksa) + sıkılaştırma.
    reel["tight_protect"] aralıkları (oyunda sonuç anı) hiçbir kesimle kırpılmaz."""
    cuts = reel_base_cuts(reel, base_cuts)
    cuts += [Cut.from_dict(c) for c in reel.get("tighten") or []]
    keeps = smooth_keeps(keep_ranges(cuts, 0.0, within=(reel["start"], reel["end"])))
    return with_protected(keeps, reel.get("tight_protect") or [], reel["start"], reel["end"])


def with_protected(keeps: list[tuple[float, float]], protect, start: float, end: float) -> list[tuple[float, float]]:
    """Kalan aralıklara korunan aralıkları ekler (birleşim; reel sınırında kırpılır)."""
    spans = sorted([(max(start, a), min(end, b)) for a, b in protect if b > start and a < end] + list(keeps))
    out: list[list[float]] = []
    for a, b in spans:
        if b <= a:
            continue
        if out and a <= out[-1][1] + 0.01:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in out]


# Oyunda tahmin eden kişi ibreyi bırakırken söylediği kilitleme sözleri (ASCII-katlanmış)
LOCK_WORDS = {"yeterli", "tamam", "kalsin", "birakiyorum", "biraktim", "birak", "sabitle", "okey", "tamamdir"}
LOCK_BIGRAMS = {("bu", "kadar"), ("burada", "kalsin"), ("burasi", "olsun")}
# Kilitleme sözü ancak öncesinde ibre yönlendirmesi varsa sayılır ("tamam" çok yaygın: kategori onayı, lojistik)
# Yalnızca gerçek yön sözleri: "biraz", "daha", "dur" tek başına yön bildirmez ("2004'ten daha sürpriz",
# "dur abi dur" turun başında da söylenir)
DIAL_WORDS = {"sola", "saga", "yukari", "asagi", "oralar", "orasi", "ucuna", "ortaya", "derece", "kaydir"}
DIAL_LOOKBACK_SEC = 8.0
REVEAL_MIN_GAP = 1.2       # kilitleme sözünden sonra en az bu kadar sessizlik varsa sonuç ekranı gösteriliyordur
REVEAL_HOLD = 2.5          # uzun sessizlikte sözden sonra korunacak süre
REACTION_HOLD = 1.5        # sonuç sonrası ilk tepkinin korunacak başı


def reveal_spans(segs: list[dict], reel: dict) -> list[tuple[float, float]]:
    """Oyun reel'lerinde sonuç anı: kilitleme sözünden ("yeterli", "tamam", "bu kadar") sonra gelen sessizlik
    (ekranda sonuç gösteriliyor) ve ardından gelen ilk tepkinin başı. Sessizlik kesimi bu anı 0.35 sn'ye
    indiriyor, içerik kesimi de tepkiyi ("güzel, böyle miydi ya") lojistik sanıp atıyordu."""
    if reel.get("format") != "game":
        return []
    from .textnorm import fold
    words = sorted((w for s in segs if s["end"] > reel["start"] and s["start"] < reel["end"]
                    for w in (s.get("words") or [])), key=lambda w: w["start"])
    keys = [fold(w["word"]) for w in words]
    out = []
    for i in range(len(words) - 1):
        lock = keys[i] in LOCK_WORDS or (i > 0 and (keys[i - 1], keys[i]) in LOCK_BIGRAMS)
        gap = words[i + 1]["start"] - words[i]["end"]
        if not lock or gap < REVEAL_MIN_GAP:
            continue
        t0 = words[i]["start"] - DIAL_LOOKBACK_SEC
        if not any(keys[j] in DIAL_WORDS for j in range(i - 1, -1, -1) if words[j]["start"] >= t0):
            continue                                # öncesinde ibre yönlendirmesi yok: sonuç anı değil
        a, nxt = words[i]["end"], words[i + 1]["start"]
        if gap <= REVEAL_HOLD + 1.5:
            out.append((a, nxt + REACTION_HOLD))
        else:                                       # uzun bekleme: sonucun ilk saniyeleri + tepkinin başı
            out += [(a, a + REVEAL_HOLD), (nxt - 0.1, nxt + REACTION_HOLD)]
    return [(round(a, 3), round(min(b, reel["end"]), 3)) for a, b in out]
