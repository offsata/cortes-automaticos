#!/usr/bin/env python3
"""Gera cortes verticais (9:16, 1080x1920) com legendas a partir de vídeos em lote."""
import csv
import json
import logging
import re
import subprocess
import sys
import time
import wave
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

import numpy as np
from faster_whisper import WhisperModel

BASE = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent

CFG = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
ENTRADA = (BASE / CFG["pasta_entrada"]).resolve()
SAIDA = (BASE / CFG["pasta_saida"]).resolve()
TMP = BASE / "tmp"
EXTENSOES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
REGEX_RISO = re.compile(r"\b(ha(ha)+|he(he)+|k{3,}|rs(rs)+)\b", re.IGNORECASE)
TERMINA = re.compile(r"[.!?…]$")

WEBCAM_CROP = tuple(CFG.get("webcam_crop", [796, 530, 3031, 930]))
WORKERS_RENDER = int(CFG.get("workers_render", 2))
BEAM_SIZE = int(CFG.get("beam_size", 1))
MIN_SCORE = float(CFG.get("min_score", 1.3))

LAYOUT_PADRAO = {
    "saida_largura": 1080,
    "saida_altura": 1920,
    "webcam_largura": 900,
    "webcam_altura": 540,
    "webcam_margem_topo": 60,
    "gameplay_y": 640,
    "gameplay_altura": 1280,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(BASE / "execucao.log", encoding="utf-8")],
)
log = logging.getLogger("cortes")


def extrair_audio(video: Path, wav: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
        check=True,
    )


def energia_por_segundo(wav: Path) -> np.ndarray:
    with wave.open(str(wav), "rb") as w:
        taxa = w.getframerate()
        canais = w.getnchannels()
        dados = w.readframes(w.getnframes())
    amostras = np.frombuffer(dados, dtype=np.int16).astype(np.float32)
    if canais > 1:
        amostras = amostras.reshape(-1, canais).mean(axis=1)
    total = len(amostras) // taxa
    if total == 0:
        return np.zeros(1, dtype=np.float32)
    blocos = amostras[: total * taxa].reshape(total, taxa)
    return np.sqrt((blocos ** 2).mean(axis=1))


def ler_wav_float(wav: Path) -> np.ndarray:
    with wave.open(str(wav), "rb") as w:
        dados = w.readframes(w.getnframes())
    return np.frombuffer(dados, dtype=np.int16).astype(np.float32) / 32768.0


def transcrever(modelo: WhisperModel, wav: Path):
    audio = ler_wav_float(wav)
    segmentos, _ = modelo.transcribe(
        audio,
        language="pt",
        beam_size=BEAM_SIZE,
        word_timestamps=True,
    )
    segs, palavras = [], []
    for s in segmentos:
        segs.append({"inicio": s.start, "fim": s.end, "texto": s.text.strip()})
        for p in (s.words or []):
            palavras.append({"inicio": p.start, "fim": p.end, "texto": p.word.strip()})
    return segs, palavras





def obter_fps(video: Path) -> str:
    """Retorna o frame rate do vídeo como string racional (ex.: '60/1')."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate",
        "-of", "default=nw=1:nk=1", str(video),
    ]
    resultado = subprocess.run(cmd, capture_output=True, text=True, check=True)
    valor = resultado.stdout.strip()
    if not valor or valor in ("0/0", "0"):
        return "60/1"
    return valor


def criar_marca(caminho: Path) -> None:
    fonte = ImageFont.truetype(str(BASE / "arialbd.ttf"), 44)
    texto = "QuaseDeuCertoCortes"
    x0, y0, x1, y1 = fonte.getbbox(texto)
    img = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((2 - x0, 2 - y0), texto, font=fonte,
                             fill=(255, 255, 255, 31))
    img.save(caminho)


def renderizar_corte(video, saida_mp4, geo, inicio, duracao, fps, layout=None) -> None:
    cw, ch, x, y = geo
    lay = {**LAYOUT_PADRAO, **(layout or {})}
    TMP.mkdir(exist_ok=True)
    marca = TMP / f"marca_{saida_mp4.stem}.png"
    criar_marca(marca)

    filtro = (
        f"[0:v]split=3[fundo_src][cam_src][jogo_src];"
        f"[fundo_src]scale=270:480:force_original_aspect_ratio=increase,"
        f"crop=270:480,boxblur=10:4,"
        f"scale={lay['saida_largura']}:{lay['saida_altura']},"
        f"eq=brightness=-0.10:saturation=0.70[fundo];"
        f"[cam_src]crop={cw}:{ch}:{x}:{y},"
        f"scale={lay['webcam_largura']}:{lay['webcam_altura']}:"
        f"force_original_aspect_ratio=decrease[cam0];"
        f"[cam0][1:v]overlay=(main_w-overlay_w)/2:main_h-overlay_h-20[cam];"
        f"[jogo_src]scale=-2:{lay['gameplay_altura']},"
        f"crop={lay['saida_largura']}:{lay['gameplay_altura']}[jogo];"
        f"[fundo][cam]overlay=(main_w-overlay_w)/2:{lay['webcam_margem_topo']}[t1];"
        f"[t1][jogo]overlay=0:{lay['gameplay_y']},fps={fps}[v]"
    )

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-nostats",
        "-ss", f"{inicio:.3f}", "-i", str(video),
        "-i", str(marca),
        "-filter_complex", filtro,
        "-map", "[v]", "-map", "0:a:0?",
        "-t", f"{duracao:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-r", fps,
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
        str(saida_mp4),
    ]

    try:
        subprocess.run(cmd, check=True, cwd=str(BASE))
    finally:
        marca.unlink(missing_ok=True)

def obter_duracao(video: Path) -> float:
    """Retorna a duração total do vídeo em segundos."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(video),
    ]
    resultado = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(resultado.stdout.strip())


def gerar_layout_vertical(video: Path, saida: Path | None = None) -> Path:
    """Aplica o layout vertical 9:16 (webcam, gameplay e marca d'água) sem cortar o vídeo."""
    saida = saida or (SAIDA / "layout" / f"{video.stem}_vertical.mp4")
    saida.parent.mkdir(parents=True, exist_ok=True)
    duracao = obter_duracao(video)
    fps = obter_fps(video)
    log.info("Gerando layout vertical de %s (%.1f s)...", video.name, duracao)
    renderizar_corte(video, saida, WEBCAM_CROP, 0.0, duracao, fps)
    log.info("Layout gerado: %s", saida)
    return saida






def avaliar(inicio, fim, trechos, palavras, inicios, rms, media, desvio):
    lo = bisect_left(inicios, inicio - 0.01)
    hi = bisect_right(inicios, fim + 0.01)
    ps = palavras[lo:hi]
    for p1, p2 in zip(ps, ps[1:]):
        if p2["inicio"] - p1["fim"] >= CFG["limite_silencio_s"]:
            return None
    e = rms[int(inicio): int(fim) + 1]
    if len(e) == 0:
        return None
    z = float((e.mean() - media) / desvio)
    var = float(e.std() / desvio)
    texto = " ".join(t["texto"] for t in trechos)
    exclam = sum(t["texto"].count("!") + t["texto"].count("?") for t in trechos)
    riso = len(list(REGEX_RISO.finditer(texto)))
    score = z + 0.5 * var + 0.3 * min(exclam, 6) + 0.8 * min(riso, 5)
    motivos = []
    if z > 0.5:
        motivos.append("energia de voz acima da média")
    if var > 0.5:
        motivos.append("variação forte de intensidade")
    if exclam:
        motivos.append(f"{exclam} falas enfáticas (! ou ?)")
    if riso:
        motivos.append(f"{riso} risada(s) na transcrição")
    return {
        "inicio": inicio, "fim": fim, "duracao": fim - inicio,
        "score": round(score, 3), "transcricao": texto,
        "motivo": "; ".join(motivos) or "trecho com conteúdo contínuo",
    }


def candidatos(segs, palavras, inicios, rms, media, desvio):
    res = []
    dmin, dmax = CFG["duracao_minima_s"], CFG["duracao_maxima_s"]
    for i, a in enumerate(segs):
        if i > 0 and not TERMINA.search(segs[i - 1]["texto"]):
            continue
        for j in range(i, len(segs)):
            b = segs[j]
            dur = b["fim"] - a["inicio"]
            if dur > dmax:
                break
            if dur < dmin:
                continue
            if not TERMINA.search(b["texto"]) and j != len(segs) - 1:
                continue
            c = avaliar(a["inicio"], b["fim"], segs[i:j + 1], palavras,
                        inicios, rms, media, desvio)
            if c:
                res.append(c)
    return res


def selecionar(cands, maximo):
    margem = CFG["margem_entre_cortes_s"]
    escolhidos = []
    for c in sorted(cands, key=lambda c: c["score"], reverse=True):
        conflito = any(
            not (c["fim"] + margem <= e["inicio"] or c["inicio"] >= e["fim"] + margem)
            for e in escolhidos
        )
        if conflito:
            continue
        escolhidos.append(c)
        if len(escolhidos) >= maximo:
            break
    return sorted(escolhidos, key=lambda c: c["inicio"])


def salvar_csv(pasta: Path, linhas) -> None:
    campos = ["arquivo_origem", "corte", "inicio_s", "fim_s", "duracao_s",
              "score", "motivo", "transcricao"]
    with open(pasta / "cortes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)


def processar_video(video: Path, modelo: WhisperModel) -> int:
    nome = video.stem
    pasta = SAIDA / nome
    pasta.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    wav = TMP / f"{nome}.wav"
    tempos = {}
    inicio_total = time.perf_counter()
    try:
        t = time.perf_counter()
        log.info("Extraindo áudio...")
        extrair_audio(video, wav)
        tempos["áudio"] = time.perf_counter() - t

        t = time.perf_counter()
        rms = energia_por_segundo(wav)
        media = float(rms.mean())
        desvio = float(rms.std()) or 1e-6
        log.info("Transcrevendo...")
        segs, palavras = transcrever(modelo, wav)
        inicios = [p["inicio"] for p in palavras]
        tempos["transcrição"] = time.perf_counter() - t

        t = time.perf_counter()
        cands = candidatos(segs, palavras, inicios, rms, media, desvio)
        cands = [c for c in cands if c["score"] >= MIN_SCORE]
        escolhidos = selecionar(cands, CFG["max_cortes_por_video"])
        for c in escolhidos:
            c["inicio"] = max(0, c["inicio"] - CFG["padding_antes_s"])
            c["fim"] = c["fim"] + CFG["padding_depois_s"]
            c["duracao"] = c["fim"] - c["inicio"]

        tempos["seleção"] = time.perf_counter() - t

        linhas = []
        if not escolhidos:
            log.warning("Nenhum trecho adequado encontrado em %s", video.name)
        else:
            t = time.perf_counter()
            tarefas = {}
            for n, c in enumerate(escolhidos, 1):
                mp4 = pasta / f"corte_{n:02d}.mp4"
                tarefas[n] = (c, mp4)

            log.info("Renderizando %d corte(s) com %d worker(s)...",
                     len(escolhidos), WORKERS_RENDER)
            fps = obter_fps(video)
            with ProcessPoolExecutor(max_workers=WORKERS_RENDER) as ex:
                futuros = {
                    ex.submit(renderizar_corte, video, mp4, WEBCAM_CROP,
                              c["inicio"], c["duracao"], fps): n
                    for n, (c, mp4) in tarefas.items()
                }
                for f in as_completed(futuros):
                    n = futuros[f]
                    f.result()
                    log.info("   Corte %02d concluído", n)


            tempos["renderização"] = time.perf_counter() - t

            for n in sorted(tarefas):
                c, mp4 = tarefas[n]
                linhas.append({
                    "arquivo_origem": video.name,
                    "corte": mp4.name,
                    "inicio_s": round(c["inicio"], 2),
                    "fim_s": round(c["fim"], 2),
                    "duracao_s": round(c["duracao"], 2),
                    "score": c["score"],
                    "motivo": c["motivo"],
                    "transcricao": c["transcricao"],
                })

        salvar_csv(pasta, linhas)

        tempos["total"] = time.perf_counter() - inicio_total
        log.info("Tempos: %s", " | ".join(f"{k}: {v:.1f}s" for k, v in tempos.items()))
        return len(escolhidos)
    finally:
        wav.unlink(missing_ok=True)


def main() -> None:
    ENTRADA.mkdir(exist_ok=True)
    SAIDA.mkdir(exist_ok=True)
    videos = sorted(p for p in ENTRADA.iterdir() if p.suffix.lower() in EXTENSOES)
    if not videos:
        log.warning("Nenhum vídeo encontrado em %s", ENTRADA)
        return

    log.info("Carregando modelo Whisper (%s)...", CFG["modelo_whisper"])
    modelo = WhisperModel(CFG["modelo_whisper"], device="auto", compute_type="int8")

    erros = 0
    for i, v in enumerate(videos, 1):
        log.info("[%d/%d] %s", i, len(videos), v.name)
        try:
            n = processar_video(v, modelo)
            log.info("   %d corte(s) gerado(s)", n)
        except Exception as e:
            erros += 1
            log.error("Falha em %s: %s", v.name, e, exc_info=True)

    log.info("Concluído: %d vídeo(s) processado(s), %d com erro.",
             len(videos) - erros, erros)


if __name__ == "__main__":
    main()


