#!/usr/bin/env python3
"""Interface gráfica para gerar cortes verticais a partir de vídeos em lote."""
import json
import logging
import multiprocessing
import os
import queue
import threading
from pathlib import Path
from tkinter import ttk, filedialog, messagebox, Listbox, Text, StringVar
import tkinter as tk

import cortes  # reaproveita toda a lógica já testada
from layout_sem_webcam import gerar_layout_sem_webcam

from cortes_geral import processar_video_geral



BASE = cortes.BASE
CONFIG_PATH = BASE / "config.json"
EXTENSOES = cortes.EXTENSOES
log = logging.getLogger("cortes")

CAMPOS = [
    ("Duração mínima (s)", "duracao_minima_s", int),
    ("Duração máxima (s)", "duracao_maxima_s", int),
    ("Máximo de cortes por vídeo", "max_cortes_por_video", int),
    ("Score mínimo", "min_score", float),
    ("Limite de silêncio (s)", "limite_silencio_s", float),
    ("Margem entre cortes (s)", "margem_entre_cortes_s", float),
    ("Padding antes (s)", "padding_antes_s", float),
    ("Padding depois (s)", "padding_depois_s", float),
    ("Modelo Whisper", "modelo_whisper", str),
    ("Workers de renderização", "workers_render", int),
    ("Beam size", "beam_size", int),
]


class QueueHandler(logging.Handler):
    """Envia as mensagens de log para a fila da interface."""

    def __init__(self, fila: queue.Queue):
        super().__init__()
        self.fila = fila

    def emit(self, record):
        try:
            self.fila.put(("log", self.format(record)))
        except Exception:
            self.handleError(record)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Quase deu Certo - Gerador de Cortes")
        self.geometry("860x760")
        self.minsize(800, 680)

        self.fila = queue.Queue()
        self.trabalhando = False
        self.cancelar = threading.Event()
        self.videos = []

        self.entrada = StringVar(value=str(cortes.ENTRADA))
        self.saida = StringVar(value=str(cortes.SAIDA))
        self.campos_vars = {}

        self._montar_interface()
        self._carregar_campos()
        self.atualizar_lista()

        handler = QueueHandler(self.fila)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        log.addHandler(handler)

        self.protocol("WM_DELETE_WINDOW", self._ao_fechar)
        self.after(100, self._processar_fila)

    def _montar_interface(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(5, weight=1)

        frm_pastas = ttk.LabelFrame(self, text="Pastas", padding=8)
        frm_pastas.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 5))
        frm_pastas.columnconfigure(1, weight=1)
        ttk.Label(frm_pastas, text="Entrada:").grid(row=0, column=0, sticky="w")
        ttk.Entry(frm_pastas, textvariable=self.entrada).grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(frm_pastas, text="Procurar...",
                   command=lambda: self.escolher_pasta(self.entrada, True)).grid(row=0, column=2)
        ttk.Label(frm_pastas, text="Saída:").grid(row=1, column=0, sticky="w", pady=(5, 0))
        ttk.Entry(frm_pastas, textvariable=self.saida).grid(row=1, column=1, sticky="ew", padx=5, pady=(5, 0))
        ttk.Button(frm_pastas, text="Procurar...",
                   command=lambda: self.escolher_pasta(self.saida, False)).grid(row=1, column=2, pady=(5, 0))

        frm_videos = ttk.LabelFrame(self, text="Vídeos na pasta de entrada", padding=8)
        frm_videos.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)
        frm_videos.columnconfigure(0, weight=1)
        frm_videos.rowconfigure(0, weight=1)
        self.lista = Listbox(frm_videos, selectmode="extended", height=6, exportselection=False)
        self.lista.grid(row=0, column=0, sticky="nsew")
        scroll_lista = ttk.Scrollbar(frm_videos, orient="vertical", command=self.lista.yview)
        scroll_lista.grid(row=0, column=1, sticky="ns")
        self.lista.configure(yscrollcommand=scroll_lista.set)

        frm_botoes_lista = ttk.Frame(frm_videos)
        frm_botoes_lista.grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 0))
        ttk.Button(frm_botoes_lista, text="Atualizar lista", command=self.atualizar_lista).pack(side="left", padx=(0, 5))
        ttk.Button(frm_botoes_lista, text="Selecionar todos",
                   command=lambda: self.lista.select_set(0, "end")).pack(side="left", padx=5)
        ttk.Button(frm_botoes_lista, text="Limpar seleção",
                   command=lambda: self.lista.selection_clear(0, "end")).pack(side="left", padx=5)

        frm_cfg = ttk.LabelFrame(self, text="Configurações", padding=8)
        frm_cfg.grid(row=2, column=0, sticky="ew", padx=10, pady=5)
        for idx, (rotulo, chave, _tipo) in enumerate(CAMPOS):
            linha, coluna = divmod(idx, 2)
            ttk.Label(frm_cfg, text=rotulo).grid(row=linha, column=coluna * 2, sticky="w", padx=(0, 5), pady=2)
            var = StringVar()
            self.campos_vars[chave] = var
            ttk.Entry(frm_cfg, textvariable=var, width=14).grid(row=linha, column=coluna * 2 + 1,
                                                                 sticky="w", padx=(0, 20), pady=2)
        ttk.Button(frm_cfg, text="Salvar configurações", command=self.salvar_config).grid(
            row=(len(CAMPOS) + 1) // 2, column=0, columnspan=4, sticky="w", pady=(8, 0))

        frm_acoes = ttk.Frame(self, padding=(10, 5))
        frm_acoes.grid(row=3, column=0, sticky="ew")
        self.btn_iniciar = ttk.Button(frm_acoes, text="Cortes Auto Alanzoka", command=self.iniciar)
        self.btn_iniciar.pack(side="left", padx=(0, 5))
        self.btn_layout = ttk.Button(frm_acoes, text="Vertical Alanzoka", command=self.iniciar_layout)
        self.btn_layout.pack(side="left", padx=5)
        self.btn_layout_sem_webcam = ttk.Button(frm_acoes, text="Vertical Geral",
                                                command=self.iniciar_layout_sem_webcam)
        self.btn_layout_sem_webcam.pack(side="left", padx=5)

        self.btn_cortes_geral = ttk.Button(frm_acoes, text="Cortes Auto Geral",
                                           command=self.iniciar_cortes_geral)
        self.btn_cortes_geral.pack(side="left", padx=5)



        self.btn_cancelar = ttk.Button(frm_acoes, text="Cancelar (após o vídeo atual)",
                                       command=self.solicitar_cancelamento, state="disabled")
        self.btn_cancelar.pack(side="left", padx=5)
        ttk.Button(frm_acoes, text="Abrir pasta de saída", command=self.abrir_saida).pack(side="left", padx=5)

        frm_prog = ttk.Frame(self, padding=(10, 0))
        frm_prog.grid(row=4, column=0, sticky="ew")
        frm_prog.columnconfigure(1, weight=1)
        self.lbl_progresso = ttk.Label(frm_prog, text="Aguardando início.")
        self.lbl_progresso.grid(row=0, column=0, sticky="w", padx=(0, 10))
        self.barra = ttk.Progressbar(frm_prog, mode="determinate")
        self.barra.grid(row=0, column=1, sticky="ew")

        frm_log = ttk.LabelFrame(self, text="Log", padding=8)
        frm_log.grid(row=5, column=0, sticky="nsew", padx=10, pady=(5, 10))
        frm_log.columnconfigure(0, weight=1)
        frm_log.rowconfigure(0, weight=1)
        self.txt_log = Text(frm_log, height=10, wrap="word", state="disabled")
        self.txt_log.grid(row=0, column=0, sticky="nsew")
        scroll_log = ttk.Scrollbar(frm_log, orient="vertical", command=self.txt_log.yview)
        scroll_log.grid(row=0, column=1, sticky="ns")
        self.txt_log.configure(yscrollcommand=scroll_log.set)

    def escolher_pasta(self, var: StringVar, atualizar: bool):
        pasta = filedialog.askdirectory(initialdir=var.get() or str(BASE))
        if pasta:
            var.set(pasta)
            if atualizar:
                self.atualizar_lista()

    def atualizar_lista(self):
        pasta = Path(self.entrada.get())
        if pasta.exists():
            self.videos = sorted(p for p in pasta.iterdir()
                                 if p.is_file() and p.suffix.lower() in EXTENSOES)
        else:
            self.videos = []
        self.lista.delete(0, "end")
        for v in self.videos:
            self.lista.insert("end", v.name)
        if self.videos:
            self.lista.select_set(0, "end")

    def abrir_saida(self):
        pasta = Path(self.saida.get())
        pasta.mkdir(parents=True, exist_ok=True)
        os.startfile(pasta)  # específico do Windows

    def _carregar_campos(self):
        for _rotulo, chave, _tipo in CAMPOS:
            self.campos_vars[chave].set(str(cortes.CFG.get(chave, "")))

    def _ler_campos(self):
        dados = {}
        for rotulo, chave, tipo in CAMPOS:
            valor = self.campos_vars[chave].get().strip()
            try:
                dados[chave] = tipo(valor)
            except ValueError:
                messagebox.showerror("Valor inválido", f"Verifique o campo '{rotulo}'.")
                return None
        if dados["duracao_minima_s"] > dados["duracao_maxima_s"]:
            messagebox.showerror("Valor inválido", "A duração mínima não pode ser maior que a máxima.")
            return None
        return dados

    def _aplicar_config(self, dados: dict):
        cortes.CFG.update(dados)
        cortes.MIN_SCORE = float(dados["min_score"])
        cortes.WORKERS_RENDER = int(dados["workers_render"])
        cortes.BEAM_SIZE = int(dados["beam_size"])
        CONFIG_PATH.write_text(json.dumps(cortes.CFG, ensure_ascii=False, indent=2), encoding="utf-8")

    def salvar_config(self) -> bool:
        dados = self._ler_campos()
        if dados is None:
            return False
        self._aplicar_config(dados)
        log.info("Configurações salvas em config.json.")
        messagebox.showinfo("Configurações", "Configurações salvas.")
        return True

    def iniciar(self):
        if self.trabalhando:
            return
        if not self.salvar_config():
            return
        indices = self.lista.curselection()
        if not indices:
            messagebox.showwarning("Nenhum vídeo", "Selecione ao menos um vídeo na lista.")
            return

        videos = [self.videos[i] for i in indices]
        cortes.ENTRADA = Path(self.entrada.get())
        cortes.SAIDA = Path(self.saida.get())
        cortes.SAIDA.mkdir(parents=True, exist_ok=True)

        self.cancelar.clear()
        self.trabalhando = True
        self._definir_estado()
        self.btn_layout_sem_webcam.config(state="disabled" if ocupado else "normal")
        self.btn_cortes_geral.config(state="disabled" if ocupado else "normal")

        self.barra["maximum"] = len(videos)
        self.barra["value"] = 0
        self.lbl_progresso.config(text="Iniciando...")

        threading.Thread(target=self._worker, args=(videos,), daemon=True).start()

    def _worker(self, videos):
        try:
            log.info("Carregando modelo Whisper (%s)...", cortes.CFG["modelo_whisper"])
            modelo = cortes.WhisperModel(cortes.CFG["modelo_whisper"], device="auto", compute_type="int8")
            total = len(videos)
            ok = 0
            for i, v in enumerate(videos, 1):
                if self.cancelar.is_set():
                    log.warning("Processamento cancelado pelo usuário.")
                    break
                self.fila.put(("progresso", i, total))
                log.info("[%d/%d] %s", i, total, v.name)
                try:
                    n = cortes.processar_video(v, modelo)
                    log.info("   %d corte(s) gerado(s)", n)
                    ok += 1
                except Exception:
                    log.error("Falha em %s", v.name, exc_info=True)
            self.fila.put(("fim", f"Concluído: {ok} de {total} vídeo(s) processado(s)."))
        except Exception:
            log.error("Erro geral no processamento.", exc_info=True)
            self.fila.put(("fim", "Processamento interrompido por erro. Veja o log."))

    def iniciar_layout(self):
        if self.trabalhando:
            return
        indices = self.lista.curselection()
        if not indices:
            messagebox.showwarning("Nenhum vídeo", "Selecione ao menos um vídeo na lista.")
            return

        videos = [self.videos[i] for i in indices]
        cortes.SAIDA = Path(self.saida.get())
        cortes.SAIDA.mkdir(parents=True, exist_ok=True)

        self.cancelar.clear()
        self.trabalhando = True
        self._definir_estado()
        self.barra["maximum"] = len(videos)
        self.barra["value"] = 0
        self.lbl_progresso.config(text="Iniciando layout...")

        threading.Thread(target=self._worker_layout, args=(videos,), daemon=True).start()

    def _worker_layout(self, videos):
        try:
            total = len(videos)
            ok = 0
            for i, v in enumerate(videos, 1):
                if self.cancelar.is_set():
                    log.warning("Processamento cancelado pelo usuário.")
                    break
                self.fila.put(("progresso", i, total))
                log.info("[%d/%d] Layout: %s", i, total, v.name)
                try:
                    cortes.gerar_layout_vertical(v)
                    ok += 1
                except Exception:
                    log.error("Falha em %s", v.name, exc_info=True)
            self.fila.put(("fim", f"Layout concluído: {ok} de {total} vídeo(s)."))
        except Exception:
            log.error("Erro geral na geração de layout.", exc_info=True)
            self.fila.put(("fim", "Geração de layout interrompida por erro. Veja o log."))

    def iniciar_layout_sem_webcam(self):
        if self.trabalhando:
            return
        indices = self.lista.curselection()
        if not indices:
            messagebox.showwarning("Nenhum vídeo", "Selecione ao menos um vídeo na lista.")
            return

        videos = [self.videos[i] for i in indices]
        cortes.SAIDA = Path(self.saida.get())
        cortes.SAIDA.mkdir(parents=True, exist_ok=True)

        self.cancelar.clear()
        self.trabalhando = True
        self._definir_estado()
        self.barra["maximum"] = len(videos)
        self.barra["value"] = 0
        self.lbl_progresso.config(text="Iniciando layout sem webcam...")

        threading.Thread(target=self._worker_layout_sem_webcam, args=(videos,), daemon=True).start()

    def _worker_layout_sem_webcam(self, videos):
        try:
            total = len(videos)
            ok = 0
            for i, v in enumerate(videos, 1):
                if self.cancelar.is_set():
                    log.warning("Processamento cancelado pelo usuário.")
                    break
                self.fila.put(("progresso", i, total))
                log.info("[%d/%d] Layout sem webcam: %s", i, total, v.name)
                try:
                    destino = cortes.SAIDA / f"{v.stem}_vertical.mp4"
                    gerar_layout_sem_webcam(v, destino)
                    ok += 1
                except Exception:
                    log.error("Falha em %s", v.name, exc_info=True)
            self.fila.put(("fim", f"Layout sem webcam concluído: {ok} de {total} vídeo(s)."))
        except Exception:
            log.error("Erro geral na geração de layout sem webcam.", exc_info=True)
            self.fila.put(("fim", "Geração de layout interrompida por erro. Veja o log."))

    def iniciar_cortes_geral(self):
        if self.trabalhando:
            return
        if not self.salvar_config():
            return
        indices = self.lista.curselection()
        if not indices:
            messagebox.showwarning("Nenhum vídeo", "Selecione ao menos um vídeo na lista.")
            return

        videos = [self.videos[i] for i in indices]
        cortes.ENTRADA = Path(self.entrada.get())
        cortes.SAIDA = Path(self.saida.get())
        cortes.SAIDA.mkdir(parents=True, exist_ok=True)

        self.cancelar.clear()
        self.trabalhando = True
        self._definir_estado()
        self.barra["maximum"] = len(videos)
        self.barra["value"] = 0
        self.lbl_progresso.config(text="Iniciando cortes geral...")

        threading.Thread(target=self._worker_cortes_geral, args=(videos,), daemon=True).start()

    def _worker_cortes_geral(self, videos):
        try:
            log.info("Carregando modelo Whisper (%s)...", cortes.CFG["modelo_whisper"])
            modelo = cortes.WhisperModel(cortes.CFG["modelo_whisper"], device="auto", compute_type="int8")
            total = len(videos)
            ok = 0
            for i, v in enumerate(videos, 1):
                if self.cancelar.is_set():
                    log.warning("Processamento cancelado pelo usuário.")
                    break
                self.fila.put(("progresso", i, total))
                log.info("[%d/%d] Cortes geral: %s", i, total, v.name)
                try:
                    n = processar_video_geral(v, modelo)
                    log.info("   %d corte(s) gerado(s)", n)
                    ok += 1
                except Exception:
                    log.error("Falha em %s", v.name, exc_info=True)
            self.fila.put(("fim", f"Cortes geral concluído: {ok} de {total} vídeo(s) processado(s)."))
        except Exception:
            log.error("Erro geral nos cortes geral.", exc_info=True)
            self.fila.put(("fim", "Processamento interrompido por erro. Veja o log."))
        


    def solicitar_cancelamento(self):
        self.cancelar.set()
        self.btn_cancelar.config(state="disabled")
        log.warning("Cancelamento solicitado: o vídeo atual termina antes de parar.")

    def _definir_estado(self):
        ocupado = self.trabalhando
        self.btn_iniciar.config(state="disabled" if ocupado else "normal")
        self.btn_layout.config(state="disabled" if ocupado else "normal")
        self.btn_cancelar.config(state="normal" if ocupado else "disabled")


    def _processar_fila(self):
        while True:
            try:
                item = self.fila.get_nowait()
            except queue.Empty:
                break
            tipo = item[0]
            if tipo == "log":
                self._escrever_log(item[1])
            elif tipo == "progresso":
                _, atual, total = item
                self.barra["maximum"] = total
                self.barra["value"] = atual - 1
                self.lbl_progresso.config(text=f"Vídeo {atual} de {total}")
            elif tipo == "fim":
                self._finalizar(item[1])
        self.after(100, self._processar_fila)

    def _finalizar(self, mensagem: str):
        self.trabalhando = False
        self._definir_estado()
        self.barra["value"] = self.barra["maximum"]
        self.lbl_progresso.config(text=mensagem)
        messagebox.showinfo("Processamento", mensagem)

    def _escrever_log(self, texto: str):
        self.txt_log.config(state="normal")
        self.txt_log.insert("end", texto + "\n")
        self.txt_log.see("end")
        self.txt_log.config(state="disabled")

    def _ao_fechar(self):
        if self.trabalhando and not messagebox.askyesno(
                "Sair", "Há um processamento em andamento. Deseja sair mesmo assim?"):
            return
        self.destroy()


if __name__ == "__main__":
    multiprocessing.freeze_support()  # necessário depois para o PyInstaller
    App().mainloop()
