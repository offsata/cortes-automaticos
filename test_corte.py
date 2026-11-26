from pathlib import Path
from cortes import renderizar_corte, WEBCAM_CROP

video = Path(r"E:\cortes_automaticos\entrada\parte_00.mkv")
saida = Path(r"E:\cortes_automaticos\teste_marca.mp4")

renderizar_corte(video, saida, WEBCAM_CROP, 600, 30, "60/1")
print("OK:", saida)
