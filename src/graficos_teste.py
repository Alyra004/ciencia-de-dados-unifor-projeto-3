"""Gráficos da avaliação no TESTE das seis execuções finais (gerados por src/avaliar_teste.py).

Lê resultados/teste/, resultados/matrizes_confusao/*_teste_cm.csv e resultados/metricas_por_classe/*_teste.csv e grava em
resultados/figuras/teste/:
  teste_1_validacao_vs_teste.png     F1 macro de validação e de teste, lado a lado
  teste_2_f1_por_classe.png          F1 por classe no teste (seis execuções)
  teste_3_erros_modelo_referencia.png  até seis erros do modelo de maior F1 de validação, com classe real, prevista e confiança
  matrizes/{execucao}_teste_confusao.png  matriz de confusão (contagens e normalizada) de cada execução

Uso (a partir da raiz do projeto): python src/graficos_teste.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graficos_cnn import CLASSES, desenhar_cm, estilo, fmt  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
SAIDA = RES / "figuras" / "teste"
FONTE = "Fonte: elaborado pelos autores (NWPU-RESISC45, 10 classes). Dados de TESTE, avaliados uma única vez."
AZUL, LARANJA, CINZA = "#2a78d6", "#eb6834", "#8a8f98"


def salvar(fig, nome, dpi=150):
    fig.text(0.01, -0.045, FONTE, fontsize=8, color="#666")
    fig.savefig(SAIDA / nome, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    estilo()
    (SAIDA / "matrizes").mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(RES / "teste" / "resumo_teste.csv")
    cores = [CINZA, CINZA, AZUL, LARANJA, AZUL, LARANJA]

    # 1. validação contra teste
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(r))
    b1 = ax.bar(x - 0.2, r.f1_macro_validacao, 0.4, color="#c9ced6", label="Validação")
    b2 = ax.bar(x + 0.2, r.f1_macro_teste, 0.4, color=cores, label="Teste")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, fmt(b.get_height(), 3), ha="center", fontsize=8.5)
    for xi, v, t in zip(x, r.f1_macro_validacao, r.f1_macro_teste):
        ax.text(xi, 1.045, f"{(t - v) * 100:+.1f} pt".replace(".", ","), ha="center", fontsize=9, fontweight="bold", color="#2e9d6a" if t >= v else "#c0392b")
    ax.set_xticks(x, r.execucao_final)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1 macro")
    ax.set_title("F1 macro: validação (cinza) e teste (colorido) das seis execuções finais", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    salvar(fig, "teste_1_validacao_vs_teste.png")

    # 2. F1 por classe no teste
    m = pd.DataFrame({row.execucao_final: pd.read_csv(RES / "metricas_por_classe" / f"{row.nome_execucao}_teste.csv", index_col=0).loc[list(CLASSES), "f1-score"]
                      for row in r.itertuples()})
    fig, ax = plt.subplots(figsize=(10, 5.2))
    im = ax.imshow(m.values, cmap="YlGn", vmin=0.2, vmax=1.0, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=25, ha="right")
    ax.set_yticks(range(m.shape[0]), m.index)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, fmt(m.values[i, j], 2), ha="center", va="center", fontsize=8.5, color="black" if m.values[i, j] < 0.8 else "white")
    fig.colorbar(im, ax=ax, label="F1 da classe")
    ax.set_title("F1 por classe no teste (seis execuções finais)", fontweight="bold")
    salvar(fig, "teste_2_f1_por_classe.png")
    m.round(4).to_csv(SAIDA / "f1_por_classe_teste.csv")

    # 3. erros do modelo de referência
    e = pd.read_csv(RES / "teste" / "erros_modelo_referencia.csv")
    fig, eixos = plt.subplots(2, 3, figsize=(11, 7.6))
    for ax, row in zip(eixos.flat, e.itertuples()):
        with Image.open(RAIZ / row.caminho_relativo) as img:
            ax.imshow(img.convert("RGB"))
        ax.axis("off")
        ax.set_title(f"real: {row.classe_real}\nprevista: {row.classe_prevista} (confiança {fmt(row.confianca, 3)})", fontsize=9)
    for ax in list(eixos.flat)[len(e):]:
        ax.axis("off")
    fig.suptitle(f"{e.modelo.iloc[0]}: seis erros de teste de maior confiança (modelo de maior F1 de validação entre as seis)", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    salvar(fig, "teste_3_erros_modelo_referencia.png")

    # 4. matrizes de confusão
    for row in r.itertuples():
        cm = pd.read_csv(RES / "matrizes_confusao" / f"{row.nome_execucao}_teste_cm.csv", index_col=0).values
        fig, eixos = plt.subplots(1, 2, figsize=(13, 6.2))
        desenhar_cm(eixos[0], cm, False, "Contagens")
        desenhar_cm(eixos[1], cm, True, "Normalizada pela classe real (linhas somam 1)")
        fig.suptitle(f"{row.execucao_final} — matriz de confusão no TESTE (reais nas linhas, previstas nas colunas)\n"
                     f"F1 macro {fmt(row.f1_macro_teste, 4)} | acurácia {fmt(row.acuracia_teste, 4)}", fontweight="bold", fontsize=10)
        fig.tight_layout(rect=(0, 0.03, 1, 0.93))
        salvar(fig, f"matrizes/{row.nome_execucao}_teste_confusao.png", dpi=140)
    print("figuras em", SAIDA)


if __name__ == "__main__":
    main()
