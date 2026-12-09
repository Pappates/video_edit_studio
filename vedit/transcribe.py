"""faster-whisper ile kelime düzeyinde zaman damgalı transkripsiyon.

Çıktı formatı (transcript.json):
{
  "language": "tr",
  "duration": 312.4,
  "segments": [
    {"id": 0, "start": 0.52, "end": 4.10, "text": "Merhaba arkadaşlar",
     "words": [{"start": 0.52, "end": 1.1, "word": "Merhaba", "prob": 0.98}, ...]}
  ]
}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Callable

from .config import settings

ProgressFn = Callable[[float, str], None]

# Kesim komutlarının Whisper tarafından doğru yazılma olasılığını artırır.
INITIAL_PROMPT = (
    "Türkçe video çekimi. Konuşmacılar bazen 'burayı kes', 'şurayı kes', 'baştan alıyorum', "
    "'tekrar alalım', 'bir daha çekelim', 'kurguda çıkar' gibi kurgu komutları söyler."
)

_model_cache: dict[tuple, object] = {}
_dll_dirs_added = False


def _add_cuda_dll_dirs() -> None:
    """Windows: pip ile kurulan nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL'lerini bulunabilir yapar.
    ctranslate2 bu DLL'leri PATH'te arar; pip paketleri onları site-packages/nvidia/*/bin altına koyar."""
    global _dll_dirs_added
    if _dll_dirs_added or sys.platform != "win32":
        return
    _dll_dirs_added = True
    try:
        import nvidia  # namespace paketi (requirements-gpu.txt)
    except ImportError:
        return
    for base in getattr(nvidia, "__path__", []):
        for bin_dir in Path(base).glob("*/bin"):
            if bin_dir.is_dir():
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def _load_model():
    _add_cuda_dll_dirs()
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - ortam bağımlı
        raise RuntimeError(
            "faster-whisper kurulu değil. `pip install faster-whisper` ile kurun."
        ) from exc

    device = settings.whisper_device
    compute = settings.whisper_compute_type
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"

    key = (settings.whisper_model, device, compute)
    if key not in _model_cache:
        try:
            _model_cache[key] = WhisperModel(settings.whisper_model, device=device, compute_type=compute)
        except Exception as exc:
            if device != "cuda" or settings.whisper_device == "cuda":
                raise
            # auto modunda GPU açılamadıysa (eksik cuBLAS/cuDNN vb.) CPU'ya düş
            print(f"[whisper] GPU kullanılamadı, CPU'ya geçiliyor: {exc}", file=sys.stderr)
            return _load_cpu_fallback(WhisperModel)
    return _model_cache[key]


def _load_cpu_fallback(WhisperModel):
    compute = settings.whisper_compute_type if settings.whisper_compute_type != "auto" else "int8"
    if compute == "float16":
        compute = "int8"
    key = (settings.whisper_model, "cpu", compute)
    if key not in _model_cache:
        _model_cache[key] = WhisperModel(settings.whisper_model, device="cpu", compute_type=compute)
    return _model_cache[key]


def _build_prompt(glossary: str = "") -> str:
    extra = ", ".join(p.strip() for p in (settings.whisper_prompt, glossary) if p and p.strip())
    if not extra:
        return INITIAL_PROMPT
    return f"{INITIAL_PROMPT} Özel isimler ve terimler: {extra[:500]}."


def transcribe_stream(media_path: str | Path, glossary: str = ""):
    """(dil, süre, segment üreteci). Whisper segmentleri sırayla, istenildikçe çözer; üreteç erken
    bırakılırsa videonun geri kalanı hiç işlenmez (uzun videoda 'ilk N reel' için)."""
    model = _load_model()
    seg_iter, info = model.transcribe(
        str(media_path),
        language=settings.language or None,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        initial_prompt=_build_prompt(glossary),
        condition_on_previous_text=False,  # tekrarlarda halüsinasyonu azaltır
        beam_size=5,
    )

    def gen():
        for seg in seg_iter:
            yield {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
                "words": [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word.strip(),
                           "prob": round(getattr(w, "probability", 1.0), 3)} for w in (seg.words or [])],
            }
    return info.language, float(getattr(info, "duration", 0.0) or 0.0), gen()


def transcribe(media_path: str | Path, out_json: str | Path | None = None,
               progress: ProgressFn | None = None, glossary: str = "") -> dict:
    """Videoyu/sesi yazıya döker. `out_json` varsa ve doluysa önbellekten okur."""
    if out_json and Path(out_json).exists():
        return json.loads(Path(out_json).read_text(encoding="utf-8"))

    language, duration, segs = transcribe_stream(media_path, glossary=glossary)
    segments = []
    for i, seg in enumerate(segs):
        segments.append({"id": i, **seg})
        if progress and duration:
            progress(min(seg["end"] / duration, 1.0), f"Transkripsiyon {seg['end']:.0f}/{duration:.0f} sn")

    result = {"language": language, "duration": duration, "segments": segments}
    result = resegment(result)
    if out_json:
        Path(out_json).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def resegment(transcript: dict, max_gap: float = 0.7, max_len: float = 12.0) -> dict:
    """Whisper segmentlerini kelime aralarındaki duraklamalara göre cümle benzeri birimlere böler.

    Tekrar tespiti için segmentlerin 'bir deneme = bir birim' olması önemlidir.
    Kelime bilgisi yoksa transkripti olduğu gibi döner.
    """
    words = [w for s in transcript["segments"] for w in s.get("words", [])]
    if not words:
        return transcript

    units: list[list[dict]] = [[words[0]]]
    for prev, cur in zip(words, words[1:]):
        unit = units[-1]
        gap = cur["start"] - prev["end"]
        ends_sentence = prev["word"].rstrip().endswith((".", "?", "!"))
        too_long = cur["end"] - unit[0]["start"] > max_len
        # Whisper noktalaması güvenilir: cümle sonu her zaman yeni birim başlatır (tekrar tespiti için önemli)
        if gap >= max_gap or (ends_sentence and len(unit) >= 2) or too_long:
            units.append([cur])
        else:
            unit.append(cur)

    segments = [
        {
            "id": i,
            "start": u[0]["start"],
            "end": u[-1]["end"],
            "text": " ".join(w["word"] for w in u).strip(),
            "words": u,
        }
        for i, u in enumerate(units)
    ]
    return {**transcript, "segments": segments}


def replace_text(transcript: dict, find: str, replace: str) -> tuple[dict, int]:
    """Transkriptte yanlış yazılmış özel isim/terimi kelime zamanlarını koruyarak değiştirir
    (ör. 'Musa Sow' → 'Moussa Sow'). Döner: (güncel transkript, değiştirilen eşleşme sayısı)."""
    import re
    from .textnorm import fold
    find = (find or "").strip()
    replace = (replace or "").strip()
    if not find or not replace:
        return transcript, 0
    f_toks = fold(find).split()
    r_toks = replace.split()
    if not f_toks:
        return transcript, 0
    count = 0
    for seg in transcript.get("segments", []):
        words = seg.get("words") or []
        if not words:
            new_txt, n = re.subn(re.escape(find), replace, seg.get("text", ""), flags=re.IGNORECASE)
            if n:
                seg["text"] = new_txt
                count += n
            continue
        i = 0
        changed = False
        while i <= len(words) - len(f_toks):
            chunk = [fold(w["word"]) for w in words[i:i + len(f_toks)]]
            if chunk == f_toks:
                span_a, span_b = words[i]["start"], words[i + len(f_toks) - 1]["end"]
                lead_p = re.match(r"^[^\w]+", words[i]["word"], flags=re.UNICODE)
                trail_p = re.search(r"[^\w]+$", words[i + len(f_toks) - 1]["word"], flags=re.UNICODE)
                spk = words[i].get("speaker")
                step = (span_b - span_a) / max(1, len(r_toks))
                new_words = []
                for k, rt in enumerate(r_toks):
                    w_txt = (lead_p.group(0) if k == 0 and lead_p else "") + rt + (trail_p.group(0) if k == len(r_toks) - 1 and trail_p else "")
                    w_obj = {"start": round(span_a + k * step, 3), "end": round(span_a + (k + 1) * step, 3),
                             "word": w_txt, "prob": 1.0}
                    if spk:
                        w_obj["speaker"] = spk
                    new_words.append(w_obj)
                words[i:i + len(f_toks)] = new_words
                i += len(new_words)
                count += 1
                changed = True
            else:
                i += 1
        if changed:
            seg["words"] = words
            seg["text"] = " ".join(w["word"] for w in words).strip()
    return transcript, count
