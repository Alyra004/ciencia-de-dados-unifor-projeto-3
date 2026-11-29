"""Avalia no TESTE, uma única vez, o YOLO (bônus) treinado em notebooks/03_CNNs.ipynb, seção 7.

Lê resultados/yolo/yolo_cls_256/weights/best.pt (escolhido pela validação) e grava em resultados/yolo/:
  yolo_cls_256_teste_matriz_confusao.csv, yolo_cls_256_teste_metricas_por_classe.csv,
  yolo_cls_256_teste_previsoes.csv e yolo_cls_256_teste_resumo.json
Recusa rodar de novo se o resumo do teste já existir.

Uso (a partir da raiz do projeto): python src/avaliar_yolo_teste.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent
CLASSES = ("airport", "beach", "circular_farmland", "dense_residential", "desert",
           "forest", "harbor", "mountain", "river", "storage_tank")
IMGSZ, LOTE = 256, 32
SAIDA = RAIZ / "resultados" / "yolo"
EXEC = SAIDA / f"yolo_cls_{IMGSZ}"


def main():
    destino = SAIDA / f"yolo_cls_{IMGSZ}_teste_resumo.json"
    if destino.exists():
        sys.exit("O teste do YOLO já foi avaliado. Ele só pode ser avaliado uma vez.")
    modelo = YOLO(str(EXEC / "weights" / "best.pt"))
    part = pd.read_csv(RAIZ / "dados" / "splits" / "particoes.csv").sort_values("caminho_relativo")
    teste = part[part["particao"] == "teste"].reset_index(drop=True)
    prev = modelo.predict([str(RAIZ / c) for c in teste["caminho_relativo"]], imgsz=IMGSZ, batch=LOTE, verbose=False, device="cpu")
    previstas = [modelo.names[r.probs.top1] for r in prev]
    conf = [float(r.probs.top1conf) for r in prev]
    reais = teste["classe"].tolist()
    cm = confusion_matrix(reais, previstas, labels=list(CLASSES))
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(SAIDA / f"yolo_cls_{IMGSZ}_teste_matriz_confusao.csv")
    rel = classification_report(reais, previstas, labels=list(CLASSES), output_dict=True, zero_division=0)
    pd.DataFrame(rel).T.to_csv(SAIDA / f"yolo_cls_{IMGSZ}_teste_metricas_por_classe.csv")
    pd.DataFrame({"caminho_relativo": teste["caminho_relativo"], "classe_real": reais, "classe_prevista": previstas, "confianca": conf}).to_csv(
        SAIDA / f"yolo_cls_{IMGSZ}_teste_previsoes.csv", index=False)
    resumo = {"nome_execucao": f"YOLO26n-cls-{IMGSZ}_bonus", "n_imagens_teste": len(teste),
              "f1_macro_teste": round(float(f1_score(reais, previstas, labels=list(CLASSES), average="macro", zero_division=0)), 4),
              "acuracia_teste": round(float(accuracy_score(reais, previstas)), 4), "dispositivo": "cpu", "torch": torch.__version__}
    destino.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
