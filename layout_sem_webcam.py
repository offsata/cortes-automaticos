from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont


BASE = Path(__file__).resolve().parent


def _criar_marca(caminho: Path) -> None:
    """Gera o PNG da marca d'água com a mesma fonte e estilo usados em cortes.py."""
    fonte = ImageFont.truetype(str(BASE / "arialbd.ttf"), 44)
    texto = "QuaseDeuCertoCortes"
    x0, y0, x1, y1 = fonte.getbbox(texto)
    img = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((2 - x0, 2 - y0), texto, font=fonte,
                             fill=(255, 255, 255, 31))
    img.save(caminho)


def gerar_layout_sem_webcam(video_entrada, video_saida, ffmpeg="ffmpeg"):
    """Gera um vídeo 1080x1920 a 60 fps com gameplay preenchendo a tela e marca d'água centralizada."""
    video_entrada = Path(video_entrada)
    video_saida = Path(video_saida)
    video_saida.parent.mkdir(parents=True, exist_ok=True)

    marca = Path(tempfile.gettempdir()) / f"marca_{video_saida.stem}.png"
    _criar_marca(marca)

    filtro = (
        "[0:v]scale=-2:1920,crop=1080:1920,fps=60[base];"
        "[base][1:v]overlay=(main_w-overlay_w)/2:(main_h-overlay_h)/2[v]"
    )

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(video_entrada),
        "-i", str(marca),
        "-filter_complex", filtro,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-r", "60",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        str(video_saida),
    ]
    try:
        subprocess.run(cmd, check=True)
    finally:
        marca.unlink(missing_ok=True)
    return video_saida
