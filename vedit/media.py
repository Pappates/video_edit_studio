"""ffmpeg / ffprobe yardımcıları."""
from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from .config import settings

ProgressFn = Callable[[float, str], None]


def _bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} bulunamadı. ffmpeg kurulu ve PATH'te olmalı.")
    return path


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        [_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout
    data = json.loads(out)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    fps = 30.0
    if v and v.get("avg_frame_rate", "0/0") != "0/0":
        num, den = v["avg_frame_rate"].split("/")
        fps = float(num) / float(den) if float(den) else 30.0
    try:   # görsellerde (webp/gif/png) süre "N/A" olabilir ya da hiç olmayabilir
        duration = float(data["format"].get("duration", 0.0))
    except (TypeError, ValueError):
        duration = 0.0
    return {
        "duration": duration,
        "width": int(v["width"]) if v else 0,
        "height": int(v["height"]) if v else 0,
        "fps": round(fps, 3),
        "has_video": v is not None,
        "has_audio": a is not None,
        "sample_rate": int(a.get("sample_rate", 48000)) if a else 48000,
        "channels": int(a.get("channels", 2)) if a else 2,
    }


@functools.lru_cache(maxsize=1)
def _script_flag() -> str:
    """ffmpeg 7+ '-/filter_complex dosya', daha eskiler '-filter_complex_script dosya' kullanır."""
    out = subprocess.run([_bin("ffmpeg"), "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    m = re.search(r"ffmpeg version n?(\d+)", out)
    major = int(m.group(1)) if m else (8 if "version N-" in out else 6)  # git derlemeleri güncel kabul edilir
    return "-/filter_complex" if major >= 7 else "-filter_complex_script"


def _run_ffmpeg(args: list[str], total: float = 0.0, progress: ProgressFn | None = None, label: str = "",
                log_path: str | Path | None = None, cwd: str | Path | None = None) -> None:
    """ffmpeg'i çalıştırır; ilerlemeyi stdout'tan okur.

    stderr bir dosyaya yazılır, boruya DEĞİL: ffmpeg kodlamadan önce stderr'e uzun bir 'Stream mapping'
    listesi yazar (her kesim parçası için bir satır). Boru okunmazsa Windows'taki ~4 KB tampon dolar ve
    ffmpeg ile uygulama birbirini bekleyerek kilitlenir (render %0'da takılır).
    """
    cmd = [_bin("ffmpeg"), "-hide_banner", "-y", "-nostdin", "-progress", "pipe:1", "-nostats", *args]
    tmp_log = log_path is None
    if tmp_log:
        fd, log_path = tempfile.mkstemp(prefix="vedit_ffmpeg_", suffix=".log")
        os.close(fd)
    log_path = Path(log_path)
    pat = re.compile(r"out_time_us=(\d+)")
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL,
                                    text=True, encoding="utf-8", errors="replace",
                                    cwd=str(cwd) if cwd else None)
            assert proc.stdout is not None
            for line in proc.stdout:
                m = pat.match(line.strip())
                if m and progress and total > 0:
                    progress(min(int(m.group(1)) / 1e6 / total, 1.0), label)
            code = proc.wait()
        if code != 0:
            err = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg hatası (kod {code}):\n{err[-1500:]}")
    finally:
        if tmp_log:
            log_path.unlink(missing_ok=True)


def extract_audio(src: str | Path, dst: str | Path) -> Path:
    """Whisper için 16 kHz mono WAV."""
    _run_ffmpeg(["-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)])
    return Path(dst)


@functools.lru_cache(maxsize=1)
def _nvenc_available() -> bool:
    """Sistemde çalışan NVIDIA h264_nvenc kodlayıcı var mı (tek karelik hızlı test)."""
    try:
        r = subprocess.run(
            [_bin("ffmpeg"), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
             "-i", "color=c=black:s=256x256:r=30:d=0.1", "-frames:v", "1",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, timeout=10,
        )
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _use_nvenc() -> bool:
    enc = settings.video_encoder
    return enc == "nvenc" or (enc == "auto" and _nvenc_available())


def _encode_args(vertical: bool = False, force_cpu: bool = False) -> list[str]:
    if not force_cpu and _use_nvenc():
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(settings.video_crf),
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    return ["-c:v", "libx264", "-preset", settings.video_preset, "-crf", str(settings.video_crf),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]


def vertical_filter(width: int, height: int, mode: str = "crop") -> str:
    """9:16 dönüşümü. crop: ortadan kırp; blur: bulanık arka plan üstüne sığdır."""
    if mode == "blur":
        return ("split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:2[bg];"
                "[b]scale=1080:1920:force_original_aspect_ratio=decrease[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
    if width and height and width / height <= 9 / 16 + 0.01:
        return "scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2"
    return "crop=ih*9/16:ih,scale=1080:1920"


def output_size(info: dict, vertical: str | None) -> tuple[int, int]:
    """render_keeps'in üreteceği görüntü boyutu."""
    if vertical:
        return 1080, 1920
    return info.get("width") or 1080, info.get("height") or 1920


def _fit_filter(g: dict) -> str:
    sw, sh = g["scale"]
    if g["cover"]:
        return f"scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh}"
    fit = f"scale={sw}:{sh}"
    if g["border"]:
        bd = g["border"]
        fit += f",pad={sw + 2 * bd}:{sh + 2 * bd}:{bd}:{bd}:color=white"
    return fit


def prescale_overlays(items: list[dict], workdir: Path) -> list[dict]:
    """Her görseli bir kez son boyutuna (çerçeve dahil) ölçekleyip PNG yazar. Render sırasında görsel
    her karede yeniden ölçeklenmez; yalnızca yumuşak geçiş uygulanır. Ölçeklenemeyen görsel atlanmaz,
    eski yoldan (render içinde ölçekleme) devam eder."""
    out = []
    for k, it in enumerate(items):
        dst = workdir / f"ovl_{os.getpid()}_{k:02d}.png"
        try:
            _run_ffmpeg(["-i", str(Path(it["path"]).resolve()), "-frames:v", "1",
                         "-vf", f"{_fit_filter(it['geo'])},setsar=1,format=rgba", str(dst)])
            out.append({**it, "path": str(dst), "prescaled": True})
        except RuntimeError:
            out.append(it)
    return out


def overlay_graph(base: str, items: list[dict], first_input: int) -> tuple[str, str]:
    """Görsel kartlarını zamanında bindiren filtre zinciri. (zincir, son etiket) döner.

    Her görsel `-loop 1 -t <bitiş>` ile ayrı giriş olur; zaman damgası 0'dan başladığı için fade ve
    enable değerleri doğrudan çıktı zamanıdır.
    """
    parts, cur = [], base
    for k, it in enumerate(items):
        g = it["geo"]
        a, b = it["start"], it["end"]
        fd = min(0.25, (b - a) / 4)
        fit = "null" if it.get("prescaled") else _fit_filter(g)
        parts.append(f"[{first_input + k}:v]{fit},setsar=1,format=rgba,"
                     f"fade=t=in:st={a:.3f}:d={fd:.3f}:alpha=1,fade=t=out:st={b - fd:.3f}:d={fd:.3f}:alpha=1[img{k}];"
                     f"[{cur}][img{k}]overlay={g['x']}:{g['y']}:enable='between(t,{a:.3f},{b:.3f})':eof_action=pass[ov{k}];")
        cur = f"ov{k}"
    return "".join(parts), cur


def render_keeps(src: str | Path, keeps: list[tuple[float, float]], dst: str | Path,
                 progress: ProgressFn | None = None, vertical: str | None = None,
                 workdir: str | Path | None = None, audio_src: str | Path | None = None,
                 overlays: list[dict] | None = None, ass_text: str | None = None,
                 layout_plan: dict | None = None, loudnorm: bool | None = None) -> Path:
    """Kalacak aralıkları kare-hassas kesip birleştirir (trim + concat, yeniden kodlama).

    audio_src: kaynakla aynı zaman çizelgesinde işlenmiş ses (ör. kişi bazlı ses ayarı); verilirse
    ses bu dosyadan alınır.
    overlays: visuals.overlay_plan() çıktısı (çıktı zamanıyla görsel kartları).
    ass_text: videoya gömülecek ASS altyazı (captions.build_ass); görsellerin üstüne yazılır.
    layout_plan: layout.plan() — verilirse dikey görüntü bölgelerden dizilir (oyun + yüzler); vertical
    o zaman yalnızca "dikey çıktı" anlamına gelir.
    """
    if not keeps:
        raise ValueError("Kalacak aralık yok — tüm video kesilmiş görünüyor.")
    info = probe(src)
    has_a, has_v = info["has_audio"], info["has_video"]
    if audio_src:
        has_a = True
    a_in = "1:a" if audio_src else "0:a"
    # İlk kalan aralığın biraz öncesine atla: ör. 20. dakikadaki bir reel için baştan çözmeye gerek yok.
    # -ss girişten önce verildiğinde ffmpeg hassas arar ve zaman damgalarını 'offset' noktasından 0'a çeker.
    offset = max(0.0, min(a for a, _ in keeps) - 2.0)
    keeps = [(a - offset, b - offset) for a, b in keeps]
    lines = []
    labels = []
    for i, (a, b) in enumerate(keeps):
        if has_v:
            lines.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}];")
        if has_a:
            # kısa yumuşatma: kesim noktalarında 'tık' sesini önler
            fade = min(0.015, (b - a) / 4)
            lines.append(
                f"[{a_in}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:d={fade:.3f},afade=t=out:st={max(0.0, b - a - fade):.3f}:d={fade:.3f}[a{i}];")
        labels.append((f"[v{i}]" if has_v else "") + (f"[a{i}]" if has_a else ""))
    graph = "".join(lines) + "".join(labels) + \
        f"concat=n={len(keeps)}:v={int(has_v)}:a={int(has_a)}" + ("[outv]" if has_v else "") + ("[outa]" if has_a else "")
    do_loudnorm = settings.audio_loudnorm if loudnorm is None else bool(loudnorm)
    if has_a and do_loudnorm:
        graph = graph.replace("[outa]", "[ca]") + ";[ca]loudnorm=I=-14:TP=-1.5:LRA=11[outa]"
    wd = Path(workdir or Path(dst).parent).resolve()
    overlays = prescale_overlays(overlays, wd) if (has_v and overlays) else []
    temp_images = [Path(it["path"]) for it in overlays if it.get("prescaled")]
    ass_file = None
    if has_v and (vertical or overlays or ass_text or layout_plan):
        post, cur = [], "cv"
        graph = graph.replace("[outv]", "[cv]")
        if layout_plan:
            from .layout import graph as layout_graph
            post.append(";" + layout_graph("cv", "vv", layout_plan))
            cur = "vv"
        elif vertical:
            post.append(f";[cv]{vertical_filter(info['width'], info['height'], vertical)}[vv]")
            cur = "vv"
        if overlays:
            chain, cur = overlay_graph(cur, overlays, 2 if audio_src else 1)
            post.append(";" + chain.rstrip(";"))
        if ass_text:
            # Göreli dosya adı + cwd: Windows yollarındaki 'C:' filtre sözdiziminde kaçış gerektirir.
            ass_file = wd / f"subs_{os.getpid()}_{Path(dst).stem[-40:].encode('ascii', 'ignore').decode() or 'x'}.ass"
            ass_file = ass_file.with_name(re.sub(r"[^A-Za-z0-9_.-]", "_", ass_file.name))
            ass_file.write_text(ass_text, encoding="utf-8")
            post.append(f";[{cur}]ass={ass_file.name}[sv]")
            cur = "sv"
        graph += "".join(post) + f";[{cur}]null[outv]"

    script = wd / (Path(dst).stem + ".filtergraph.txt")
    script.write_text(graph, encoding="utf-8")
    maps = (["-map", "[outv]"] if has_v else []) + (["-map", "[outa]"] if has_a else [])
    total = sum(b - a for a, b in keeps)
    seek = ["-ss", f"{offset:.3f}"] if offset > 0 else []
    inputs = [*seek, "-i", str(Path(src).resolve())] + ([*seek, "-i", str(Path(audio_src).resolve())] if audio_src else [])
    for it in overlays or []:
        inputs += ["-loop", "1", "-framerate", "30", "-t", f"{it['end'] + 0.5:.3f}", "-i", str(Path(it["path"]).resolve())]
    try:
        try:
            _run_ffmpeg([*inputs, _script_flag(), str(script), *maps, *_encode_args(), str(Path(dst).resolve())],
                        total=total, progress=progress, label="Render",
                        log_path=wd / (Path(dst).stem + ".ffmpeg.log"), cwd=wd)
        except RuntimeError:
            if not _use_nvenc():
                raise
            # NVENC çalışma anında başarısız olursa otomatik CPU (libx264) yedek yoluna düş
            _run_ffmpeg([*inputs, _script_flag(), str(script), *maps, *_encode_args(force_cpu=True), str(Path(dst).resolve())],
                        total=total, progress=progress, label="Render (CPU)",
                        log_path=wd / (Path(dst).stem + ".ffmpeg.log"), cwd=wd)
    finally:
        if ass_file:
            ass_file.unlink(missing_ok=True)
        for p in temp_images:
            p.unlink(missing_ok=True)
    script.unlink(missing_ok=True)
    return Path(dst)


def extract_frame(src: str | Path, t: float, dst: str | Path, width: int = 512) -> Path:
    _run_ffmpeg(["-ss", f"{max(0.0, t):.3f}", "-i", str(src), "-frames:v", "1",
                 "-vf", f"scale={width}:-2", "-q:v", "4", str(dst)])
    return Path(dst)


def quiet_intervals(src: str | Path, start: float = 0.0, end: float | None = None,
                    noise_db: float | None = None, min_dur: float = 0.25) -> list[tuple[float, float]]:
    """Gerçekten sessiz aralıklar (ffmpeg silencedetect) — kaynak zamanıyla.

    Transkriptte kelime olmayan yer sessiz olmayabilir: kahkaha, tepki, oyun sesi, Whisper'ın yazmadığı
    konuşma. noise_db verilmezse eşik bölgenin ortalama ses seviyesine göre seçilir (ortalama − 18 dB,
    −55…−35 dB arası).
    """
    rng = (["-ss", f"{start:.3f}"] if start > 0 else []) + (["-t", f"{end - start:.3f}"] if end else [])
    if noise_db is None:
        err = subprocess.run([_bin("ffmpeg"), "-hide_banner", "-nostdin", *rng, "-i", str(src), "-vn",
                              "-af", "volumedetect", "-f", "null", "-"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
        m = re.search(r"mean_volume: (-?[\d.]+) dB", err)
        mean = float(m.group(1)) if m else -25.0
        noise_db = max(-55.0, min(-35.0, mean - 18.0))
    err = subprocess.run([_bin("ffmpeg"), "-hide_banner", "-nostdin", *rng, "-i", str(src), "-vn",
                          "-af", f"silencedetect=noise={noise_db:.1f}dB:d={min_dur:.2f}", "-f", "null", "-"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    out, cur = [], None
    for kind, val in re.findall(r"silence_(start|end): (-?[\d.]+)", err):
        t = float(val) + start
        if kind == "start":
            cur = max(start, t)
        elif cur is not None:
            out.append((round(cur, 3), round(t, 3)))
            cur = None
    if cur is not None:   # sessizlik bölgenin sonuna kadar sürüyor
        out.append((round(cur, 3), round(end if end else cur, 3)))
    return [(a, b) for a, b in out if b > a]


def scene_changes(src: str | Path, threshold: float = 0.32, scale_w: int = 320,
                  start: float = 0.0, end: float | None = None) -> list[float]:
    """Sahne/kadraj değişim anları (sn). Reels sınırlarını bulmak için aday üretir.
    start/end verilirse yalnızca o aralık çözülür (uzun videoda parça parça analiz)."""
    rng = (["-ss", f"{start:.3f}"] if start > 0 else []) + (["-t", f"{end - start:.3f}"] if end else [])
    cmd = [_bin("ffmpeg"), "-hide_banner", "-nostdin", *rng, "-i", str(src), "-an",
           "-vf", f"scale={scale_w}:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    return [round(float(m) + start, 3) for m in re.findall(r"pts_time:([0-9.]+)", err)]
