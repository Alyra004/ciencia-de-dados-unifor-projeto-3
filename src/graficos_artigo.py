"""Figuras compactas do artigo (docs/artigo.pdf): painéis das seis execuções finais.

  resultados/figuras/artigo/painel_curvas.png      perda e acurácia (treino e validação) por época, com o checkpoint
  resultados/figuras/artigo/painel_matrizes.png    matriz de confusão normalizada de cada execução, no TESTE
  resultados/figuras/artigo/painel_erros.png       seis erros de teste do modelo de maior F1 macro de validação

Uso (a partir da raiz do projeto): python src/graficos_artigo.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
SAIDA = RES / "figuras" / "artigo"
CLASSES = ("airport", "beach", "circular_farmland", "dense_residential", "desert", "forest", "harbor", "mountain", "river", "storage_tank")
FINAIS = [("MLP-A-128", "MLP-A-128_aug_opt_preliminar"), ("MLP-B-128", "MLP-B-128_aug_opt_preliminar"), ("ResNet18-128", "ResNet18-128_preliminar"),
          ("VGG16-128", "VGG16-128_preliminar"), ("ResNet18-256", "ResNet18-256_preliminar"), ("VGG16-256", "VGG16-256_preliminar")]
plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Serif"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.facecolor": "white"})
AZ, LJ = "#1f5fae", "#d9541e"


def curvas():
    exp = pd.read_csv(RES / "experimentos.csv").set_index("nome_execucao")
    fig, eixos = plt.subplots(4, 3, figsize=(6.4, 6.4), sharex=False)
    for k, (nome, run) in enumerate(FINAIS):
        h = pd.read_csv(RES / "historicos" / f"{run}_historico.csv")
        ep = int(exp.loc[run, "epoca_checkpoint"])
        bloco, col = divmod(k, 3)
        for linha, (met, rot) in enumerate((("perda", "Perda"), ("acuracia", "Acurácia"))):
            ax = eixos[bloco * 2 + linha, col]
            ax.plot(h["epoca"], h[f"{met}_treino"], color=AZ, lw=1.2, label="Treino")
            ax.plot(h["epoca"], h[f"{met}_validacao"], color=LJ, lw=1.2, label="Validação")
            ax.axvline(ep, color="#444", ls="--", lw=0.9)
            if linha == 0:
                ax.set_title(f"{nome} (checkpoint: época {ep})", fontsize=8, fontweight="bold")
            if col == 0:
                ax.set_ylabel(rot, fontsize=8)
            if bloco * 2 + linha in (1, 3):
                ax.set_xlabel("Época", fontsize=7.5)
            ax.tick_params(labelsize=7)
    eixos[0, 0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(h_pad=0.6, w_pad=0.7)
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA / "painel_curvas.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def matrizes():
    res = pd.read_csv(RES / "teste" / "resumo_teste.csv")
    fig, eixos = plt.subplots(2, 3, figsize=(6.4, 4.9))
    for ax, row in zip(eixos.flat, res.itertuples()):
        cm = pd.read_csv(RES / "matrizes_confusao" / f"{row.nome_execucao}_teste_cm.csv", index_col=0).values
        m = cm / cm.sum(1, keepdims=True)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(10), range(1, 11), fontsize=6.5)
        ax.set_yticks(range(10), range(1, 11), fontsize=6.5)
        for i in range(10):
            for j in range(10):
                if m[i, j] >= 0.1:
                    ax.text(j, i, f"{m[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=4.6, color="white" if m[i, j] > 0.5 else "black")
        ax.set_title(f"{row.execucao_final} (F1 = {row.f1_macro_teste:.3f})".replace(".", ","), fontsize=8, fontweight="bold")
        ax.set_xlabel("Classe prevista", fontsize=7)
        ax.set_ylabel("Classe real", fontsize=7)
    fig.tight_layout(h_pad=0.7, w_pad=0.5)
    fig.savefig(SAIDA / "painel_matrizes.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def erros():
    e = pd.read_csv(RES / "teste" / "erros_modelo_referencia.csv")
    fig, eixos = plt.subplots(2, 3, figsize=(6.4, 4.7))
    for ax, row in zip(eixos.flat, e.itertuples()):
        with Image.open(RAIZ / row.caminho_relativo) as img:
            ax.imshow(img.convert("RGB"))
        ax.axis("off")
        ax.set_title(f"({'abcdef'[row.Index]}) real: {row.classe_real}\nprevista: {row.classe_prevista} ({row.confianca:.3f})".replace(".", ","), fontsize=7.3)
    fig.tight_layout(h_pad=1.6, w_pad=0.3)
    fig.savefig(SAIDA / "painel_erros.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    curvas()
    matrizes()
    erros()
    print("figuras em", SAIDA)
