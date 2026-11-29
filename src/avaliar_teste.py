"""Avalia no CONJUNTO DE TESTE, uma única vez, os checkpoints das seis execuções finais.

As seis execuções (decisão do grupo, tomada só com a validação):
  MLP-A-128, MLP-B-128      aumento leve + hiperparâmetros do Optuna
  ResNet18 e VGG16, 128/256 aumento leve + hiperparâmetros iniciais (CNN A e CNN B)

Antes de tocar no teste, o script confere o pipeline na VALIDAÇÃO: cada checkpoint tem de reproduzir o F1 macro de validação
registrado no treino (tolerância de 0,003). Só então avalia o teste e grava:
  resultados/previsoes_teste.csv                     arquivo, classe real, prevista e confiança (seis modelos)
  resultados/matrizes_confusao/{execucao}_teste_cm.csv
  resultados/metricas_por_classe/{execucao}_teste.csv
  resultados/teste/resumo_teste.csv                  acurácia e F1 macro de cada execução final
  resultados/teste/erros_modelo_referencia.csv       até 6 erros do modelo de maior F1 macro de validação
Para garantir que o teste seja avaliado uma só vez, o script recusa rodar de novo se resultados/teste/resumo_teste.csv existir.

Uso (a partir da raiz do projeto): python src/avaliar_teste.py
"""
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
CLASSES = ("airport", "beach", "circular_farmland", "dense_residential", "desert",
           "forest", "harbor", "mountain", "river", "storage_tank")
DISPOSITIVO = torch.device("cpu")   # as 1.051 imagens de teste cabem na CPU; as previsões diferem da GPU em poucos casos, sem mudar F1 nem acurácia

# nome final, execução registrada em experimentos.csv, família, arquitetura, resolução, dropout (MLPs)
FINAIS = [
    ("MLP-A-128", "MLP-A-128_aug_opt_preliminar", "mlp", "A", 128, 0.3),
    ("MLP-B-128", "MLP-B-128_aug_opt_preliminar", "mlp", "B", 128, 0.2),
    ("ResNet18-128", "ResNet18-128_preliminar", "cnn", "ResNet18", 128, None),
    ("VGG16-128", "VGG16-128_preliminar", "cnn", "VGG16", 128, None),
    ("ResNet18-256", "ResNet18-256_preliminar", "cnn", "ResNet18", 256, None),
    ("VGG16-256", "VGG16-256_preliminar", "cnn", "VGG16", 256, None),
]


def carregar_classes():
    """Executa as células dos notebooks que definem as arquiteturas (mesmo código do treino)."""
    ns = {"torch": torch, "nn": nn, "RESOLUCAO": 128}
    nb = json.loads((RAIZ / "notebooks" / "03_CNNs.ipynb").read_text(encoding="utf-8"))
    for c in nb["cells"]:
        codigo = "".join(c["source"])
        if c["cell_type"] == "code" and re.search(r"^class \w+\(nn\.Module\)", codigo, re.M):
            with contextlib.redirect_stdout(io.StringIO()):
                exec(codigo, ns)
    nb = json.loads((RAIZ / "notebooks" / "02_mlp_preliminar.ipynb").read_text(encoding="utf-8"))
    for i in (8, 41):                                   # MLPA/MLPB e MLPA_HP/MLPB_HP
        with contextlib.redirect_stdout(io.StringIO()):
            exec("".join(nb["cells"][i]["source"]), ns)
    return ns


def carregar_imagens(tabela, res):
    arr = np.empty((len(tabela), 3, res, res), np.uint8)
    for i, caminho in enumerate(tabela["caminho_relativo"]):
        with Image.open(RAIZ / caminho) as img:
            arr[i] = np.asarray(img.convert("RGB").resize((res, res), Image.BILINEAR), dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(arr)


def prever(ns, execucao, familia, arq, dropout, X):
    cfg = json.loads((RES / "configs" / f"{execucao}.json").read_text(encoding="utf-8"))
    media = torch.tensor(cfg["normalizacao"]["media"], dtype=torch.float32).view(1, 3, 1, 1)
    desvio = torch.tensor(cfg["normalizacao"]["desvio"], dtype=torch.float32).view(1, 3, 1, 1)
    if familia == "mlp":
        modelo = ns["MLPA_HP"](dropout) if arq == "A" else ns["MLPB_HP"](dropout)
    else:
        modelo = ns[arq]()
    ck = torch.load(RAIZ / "modelos" / f"{execucao}.pt", map_location=DISPOSITIVO)
    modelo.load_state_dict(ck["state_dict"])
    modelo.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            xb = (X[i:i + 128].float() / 255.0 - media) / desvio
            probs.append(torch.softmax(modelo(xb), 1))
    return torch.cat(probs).numpy()


def main():
    destino = RES / "teste" / "resumo_teste.csv"
    if destino.exists():
        sys.exit("O teste já foi avaliado (resultados/teste/resumo_teste.csv existe). Ele só pode ser avaliado uma vez.")
    ns = carregar_classes()
    exp = pd.read_csv(RES / "experimentos.csv").set_index("nome_execucao")
    part = pd.read_csv(RAIZ / "dados" / "splits" / "particoes.csv").sort_values("caminho_relativo")
    val = part[part["particao"] == "validacao"].reset_index(drop=True)
    teste = part[part["particao"] == "teste"].reset_index(drop=True)
    rot = {c: i for i, c in enumerate(CLASSES)}
    y_val, y_te = val["classe"].map(rot).to_numpy(), teste["classe"].map(rot).to_numpy()
    print(f"validação: {len(val)} imagens | teste: {len(teste)} imagens | dispositivo: {DISPOSITIVO} | torch {torch.__version__}", flush=True)

    # 1) conferência do pipeline na VALIDAÇÃO (o teste ainda não foi tocado)
    from sklearn.metrics import f1_score
    cache_val, cache_te = {}, {}
    for nome, exe, fam, arq, res, dp in FINAIS:
        if res not in cache_val:
            cache_val[res] = carregar_imagens(val, res)
        p = prever(ns, exe, fam, arq, dp, cache_val[res])
        f1 = f1_score(y_val, p.argmax(1), average="macro")
        ref = float(exp.loc[exe, "f1_macro_validacao"])
        print(f"[conferência validação] {nome}: F1 {f1:.4f} (registrado no treino: {ref:.4f})", flush=True)
        if abs(f1 - ref) > 0.003:
            sys.exit(f"Pipeline não reproduz a validação de {nome}; teste NÃO avaliado.")
    print("Pipeline conferido na validação. Avaliando o teste (uma única vez)...", flush=True)

    # 2) teste
    (RES / "teste").mkdir(exist_ok=True)
    (RES / "matrizes_confusao").mkdir(exist_ok=True)
    (RES / "metricas_por_classe").mkdir(exist_ok=True)
    resumo, previsoes, probs_ref = [], [], {}
    for nome, exe, fam, arq, res, dp in FINAIS:
        if res not in cache_te:
            cache_te[res] = carregar_imagens(teste, res)
        p = prever(ns, exe, fam, arq, dp, cache_te[res])
        prev = p.argmax(1)
        cm = confusion_matrix(y_te, prev, labels=range(len(CLASSES)))
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(RES / "matrizes_confusao" / f"{exe}_teste_cm.csv")
        rel = classification_report(y_te, prev, labels=range(len(CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0)
        pd.DataFrame(rel).T.to_csv(RES / "metricas_por_classe" / f"{exe}_teste.csv")
        previsoes.append(pd.DataFrame({"nome_execucao": exe, "caminho_relativo": teste["caminho_relativo"], "classe_real": teste["classe"],
                                       "classe_prevista": [CLASSES[k] for k in prev], "confianca": p.max(1)}))
        resumo.append(dict(execucao_final=nome, nome_execucao=exe, n_imagens_teste=len(teste), acuracia_teste=float((prev == y_te).mean()),
                           f1_macro_teste=rel["macro avg"]["f1-score"], precisao_macro_teste=rel["macro avg"]["precision"], recall_macro_teste=rel["macro avg"]["recall"],
                           f1_macro_validacao=float(exp.loc[exe, "f1_macro_validacao"]), acuracia_validacao=float(exp.loc[exe, "acuracia_validacao"]),
                           dispositivo=str(DISPOSITIVO), torch=torch.__version__))
        probs_ref[nome] = (prev, p)
        print(f"{nome}: acurácia {resumo[-1]['acuracia_teste']:.4f} | F1 macro {resumo[-1]['f1_macro_teste']:.4f}", flush=True)
    pd.concat(previsoes, ignore_index=True).to_csv(RES / "previsoes_teste.csv", index=False)

    # 3) erros do modelo de maior F1 macro de validação entre as seis (até 6, os de maior confiança)
    ref = max(resumo, key=lambda r: r["f1_macro_validacao"])
    prev, p = probs_ref[ref["execucao_final"]]
    erros = pd.DataFrame({"modelo": ref["execucao_final"], "caminho_relativo": teste["caminho_relativo"], "classe_real": teste["classe"],
                          "classe_prevista": [CLASSES[k] for k in prev], "confianca": p.max(1)})
    erros = erros[erros["classe_real"] != erros["classe_prevista"]].sort_values("confianca", ascending=False)
    erros_tot = len(erros)
    erros.head(6).to_csv(RES / "teste" / "erros_modelo_referencia.csv", index=False)
    print(f"modelo de referência (maior F1 de validação): {ref['execucao_final']} | erros no teste: {erros_tot}", flush=True)
    pd.DataFrame(resumo).to_csv(destino, index=False)      # por último: marca o teste como já avaliado
    print("TESTE AVALIADO", flush=True)


if __name__ == "__main__":
    main()
