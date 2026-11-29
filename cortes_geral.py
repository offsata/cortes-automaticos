import logging
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cortes
from layout_sem_webcam import _criar_marca

log = logging.getLogger("cortes")

FILTRO_GERAL = (
    "[0:v]scale=-2:1920,crop=1080:1920,fps=60[base];"
    "[base][1:v]overlay=(main_w-overlay_w)/2:(main_h-overlay_h)/2[v]"
)


def renderizar_corte_geral(video: Path, saida_mp4: Path, inicio: float, duracao: float) -> None:
    """Gera um corte 1080x1920 a 60 fps com o layout do Vertical Geral."""
    saida_mp4.parent.mkdir(parents=True, exist_ok=True)
    fd, caminho_marca = tempfile.mkstemp(prefix="marca_geral_", suffix=".png")
    os.close(fd)
    marca = Path(caminho_marca)
    try:
        _criar_marca(marca)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-nostats",
            "-ss", f"{inicio:.3f}", "-i", str(video),
            "-i", str(marca),
            "-t", f"{duracao:.3f}",
            "-filter_complex", FILTRO_GERAL,
            "-map", "[v]", "-map", "0:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-r", "60",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
            str(saida_mp4),
        ]
        subprocess.run(cmd, check=True)
    finally:
        marca.unlink(missing_ok=True)


def processar_video_geral(video: Path, modelo) -> int:
    """Mesma lógica de detecção do processar_video, com o layout do Vertical Geral."""
    nome = video.stem
    pasta = cortes.SAIDA / nome
    pasta.mkdir(parents=True, exist_ok=True)
    cortes.TMP.mkdir(exist_ok=True)
    wav = cortes.TMP / f"{nome}.wav"
    inicio_total = time.perf_counter()
    try:
        log.info("Extraindo áudio...")
        cortes.extrair_audio(video, wav)

        rms = cortes.energia_por_segundo(wav)
        media = float(rms.mean())
        desvio = float(rms.std()) or 1e-6
        log.info("Transcrevendo...")
        segs, palavras = cortes.transcrever(modelo, wav)
        inicios = [p["inicio"] for p in palavras]

        cands = cortes.candidatos(segs, palavras, inicios, rms, media, desvio)
        cands = [c for c in cands if c["score"] >= cortes.MIN_SCORE]
        escolhidos = cortes.selecionar(cands, cortes.CFG["max_cortes_por_video"])
        for c in escolhidos:
            c["inicio"] = max(0, c["inicio"] - cortes.CFG["padding_antes_s"])
            c["fim"] = c["fim"] + cortes.CFG["padding_depois_s"]
            c["duracao"] = c["fim"] - c["inicio"]

        linhas = []
        if not escolhidos:
            log.warning("Nenhum trecho adequado encontrado em %s", video.name)
        else:
            tarefas = {n: (c, pasta / f"corte_{n:02d}.mp4")
                       for n, c in enumerate(escolhidos, 1)}
            log.info("Renderizando %d corte(s) com %d worker(s)...",
                     len(escolhidos), cortes.WORKERS_RENDER)
            with ProcessPoolExecutor(max_workers=cortes.WORKERS_RENDER) as ex:
                futuros = {
                    ex.submit(renderizar_corte_geral, video, mp4,
                              c["inicio"], c["duracao"]): n
                    for n, (c, mp4) in tarefas.items()
                }
                for f in as_completed(futuros):
                    n = futuros[f]
                    f.result()
                    log.info("   Corte %02d concluído", n)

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

        cortes.salvar_csv(pasta, linhas)
        log.info("Tempo total: %.1f s", time.perf_counter() - inicio_total)
        return len(escolhidos)
    finally:
        wav.unlink(missing_ok=True)
