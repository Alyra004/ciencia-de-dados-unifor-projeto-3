"""Gera os slides do pitch (docs/pitch.pdf, 16:9, 20 slides para cerca de 20 minutos) e o roteiro (docs/pitch_roteiro.md).

Todas as tabelas saem dos CSVs do repositório (resultados/experimentos.csv, resultados/teste/resumo_teste.csv,
resultados/previsoes_teste.csv, resultados/yolo/*); as figuras são as já geradas em resultados/figuras/.
O PDF é feito com o Google Chrome em modo headless (HTML -> PDF).

Uso (a partir da raiz do projeto): python src/gerar_pitch.py
"""
import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
FIG = RES / "figuras"
SAIDA_PDF = RAIZ / "docs" / "pitch.pdf"
SAIDA_ROTEIRO = RAIZ / "docs" / "pitch_roteiro.md"
REPO = "github.com/Alyra004/ciencia-de-dados-unifor-projeto-3"


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def f1(x):
    return f"{x:.1f}".replace(".", ",")


def f1d(x):
    return f"{x:+.1f}".replace(".", ",")


def f2d(x):
    return f"{x:+.2f}".replace(".", ",")


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def milhar(n):
    return f"{int(n):,}".replace(",", ".")


# ----------------------------------------------------------------------------------------------- dados
exp = pd.read_csv(RES / "experimentos.csv").set_index("nome_execucao")
teste = pd.read_csv(RES / "teste" / "resumo_teste.csv").set_index("execucao_final")
prev = pd.read_csv(RES / "previsoes_teste.csv")
yolo_t = json.loads((RES / "yolo" / "yolo_cls_256_teste_resumo.json").read_text(encoding="utf-8"))


def mcnemar(a, b):
    """p exato (binomial bicaudal) entre dois conjuntos de previsões pareadas no teste."""
    pa = prev[prev.nome_execucao == a].sort_values("caminho_relativo").reset_index(drop=True)
    pb = prev[prev.nome_execucao == b].sort_values("caminho_relativo").reset_index(drop=True)
    ca, cb = pa.classe_real == pa.classe_prevista, pb.classe_real == pb.classe_prevista
    x, y = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return binomtest(min(x, y), x + y, 0.5).pvalue if x + y else 1.0


p_yolo = None
yp = pd.read_csv(RES / "yolo" / "yolo_cls_256_teste_previsoes.csv").sort_values("caminho_relativo").reset_index(drop=True)
vp = prev[prev.nome_execucao == "VGG16-256_preliminar"].sort_values("caminho_relativo").reset_index(drop=True)
cy, cv = yp.classe_real == yp.classe_prevista, vp.classe_real == vp.classe_prevista
p_yolo = binomtest(min(int((cv & ~cy).sum()), int((~cv & cy).sum())), int((cv & ~cy).sum() + (~cv & cy).sum()), 0.5).pvalue
P = {
    "mlp_ab": mcnemar("MLP-A-128_aug_opt_preliminar", "MLP-B-128_aug_opt_preliminar"),
    "vgg_resnet_128": mcnemar("VGG16-128_preliminar", "ResNet18-128_preliminar"),
    "vgg_resnet_256": mcnemar("VGG16-256_preliminar", "ResNet18-256_preliminar"),
    "res_resnet": mcnemar("ResNet18-128_preliminar", "ResNet18-256_preliminar"),
    "res_vgg": mcnemar("VGG16-128_preliminar", "VGG16-256_preliminar"),
}


def pv(p):
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


# ----------------------------------------------------------------------------------------------- tabela 1: todas as arquiteturas
def celula(nome):
    if nome not in exp.index:
        return None
    r = exp.loc[nome]
    return r.f1_macro_validacao, r.acuracia_validacao


ARQ = [  # rótulo, família, atenção, prefixo da execução, é MLP
    ("MLP-A", "MLP · 2 camadas", "—", "MLP-A", True),
    ("MLP-B", "MLP · 4 camadas", "—", "MLP-B", True),
    ("ResNet18 (CNN A)", "CNN residual", "sem", "ResNet18", False),
    ("ResNet18 + SE", "CNN residual", "SE", "ResNet18SE", False),
    ("ResNet18 + CBAM", "CNN residual", "CBAM", "ResNet18CBAM", False),
    ("ResNet18 + SE + CBAM", "CNN residual", "SE+CBAM", "ResNet18SECBAM", False),
    ("VGG16 (CNN B)", "CNN pilha", "sem", "VGG16", False),
    ("VGG16 + SE", "CNN pilha", "SE", "VGG16SE", False),
    ("VGG16 + CBAM", "CNN pilha", "CBAM", "VGG16CBAM", False),
    ("VGG16 + SE + CBAM", "CNN pilha", "SE+CBAM", "VGG16SECBAM", False),
]
linhas = []
for rot, fam, at, pre, mlp in ARQ:
    if mlp:
        c = {("128", "ini"): celula(f"{pre}-128_aug_preliminar"), ("128", "opt"): celula(f"{pre}-128_aug_opt_preliminar"), ("256", "ini"): None, ("256", "opt"): None}
        ref128 = exp.loc[f"{pre}-128_aug_preliminar"]
        t256 = None
        t128 = ref128.tempo_medio_epoca_s
    else:
        c = {("128", "ini"): celula(f"{pre}-128_preliminar"), ("128", "opt"): celula(f"{pre}-128_opt_preliminar"),
             ("256", "ini"): celula(f"{pre}-256_preliminar"), ("256", "opt"): celula(f"{pre}-256_opt_preliminar")}
        ref128 = exp.loc[f"{pre}-128_preliminar"]
        t128, t256 = ref128.tempo_medio_epoca_s, exp.loc[f"{pre}-256_preliminar"].tempo_medio_epoca_s
    linhas.append(dict(rot=rot, fam=fam, at=at, params=ref128.parametros, mb=ref128.tamanho_modelo_mb, c=c, t128=t128, t256=t256))
yl = exp.loc["YOLO26n-cls-256_bonus"]
melhor = {k: max(l["c"][k][0] for l in linhas if l["c"][k]) for k in (("128", "ini"), ("128", "opt"), ("256", "ini"), ("256", "opt"))}


def tabela_todas():
    cab = ("<tr><th rowspan=2>Arquitetura</th><th rowspan=2>Família</th><th rowspan=2>Parâmetros</th><th rowspan=2>MB</th>"
           "<th colspan=2>128 × 128</th><th colspan=2>256 × 256</th><th rowspan=2>s/época<br>128 → 256</th></tr>"
           "<tr><th>iniciais</th><th>Optuna</th><th>iniciais</th><th>Optuna</th></tr>")
    corpo = []
    for l in linhas:
        tds = []
        for k in (("128", "ini"), ("128", "opt"), ("256", "ini"), ("256", "opt")):
            v = l["c"][k]
            if v is None:
                tds.append("<td class=nd>—</td>")
            else:
                cls = " class=melhor" if abs(v[0] - melhor[k]) < 1e-9 else ""
                tds.append(f"<td{cls}>{f4(v[0])}<span class=ac> / {f4(v[1])}</span></td>")
        tempo = f"{l['t128']:.1f} → {l['t256']:.1f}".replace(".", ",") if l["t256"] else f"{l['t128']:.1f}".replace(".", ",")
        sep = " class=sep" if l["rot"] in ("ResNet18 (CNN A)", "VGG16 (CNN B)") else ""
        corpo.append(f"<tr{sep}><td class=l><b>{l['rot']}</b></td><td class=l>{l['fam']}</td><td>{milhar(l['params'])}</td><td>{f1(l['mb'])}"
                     f"</td>{''.join(tds)}<td>{tempo}</td></tr>")
    corpo.append(f"<tr class='yolo sep'><td class=l><b>YOLO26n-cls</b> (bônus)</td><td class=l>CNN pré-treinada</td><td>{milhar(yl.parametros)}</td><td>{f1(yl.tamanho_modelo_mb)}"
                 f"</td><td class=nd>—</td><td class=nd>—</td><td>{f4(yl.f1_macro_validacao)}<span class=ac> / {f4(yl.acuracia_validacao)}</span></td><td class=nd>—</td><td>{f1(yl.tempo_medio_epoca_s)}</td></tr>")
    return f"<table class=t1>{cab}{''.join(corpo)}</table>"


# ----------------------------------------------------------------------------------------------- tabela de atenção (SE e CBAM contra a base)
def tabela_atencao():
    cab = ("<tr><th rowspan=2>CNN</th><th rowspan=2>Atenção</th><th rowspan=2>Parâmetros<br>(acréscimo)</th><th colspan=2>128 × 128</th><th colspan=2>256 × 256</th>"
           "<th rowspan=2>Δ médio<br>(4 cenários)</th><th rowspan=2>s/época<br>256</th></tr><tr><th>iniciais</th><th>Optuna</th><th>iniciais</th><th>Optuna</th></tr>")
    chaves = (("128", "_preliminar"), ("128", "_opt_preliminar"), ("256", "_preliminar"), ("256", "_opt_preliminar"))
    corpo = []
    for fam, nome_fam in (("ResNet18", "ResNet18"), ("VGG16", "VGG16")):
        base = {c: exp.loc[f"{fam}-{c[0]}{c[1]}"].f1_macro_validacao for c in chaves}
        pb = exp.loc[f"{fam}-128_preliminar"].parametros
        for k, (suf, rot) in enumerate((("", "sem atenção"), ("SE", "SE"), ("CBAM", "CBAM"), ("SECBAM", "SE + CBAM"))):
            tds, deltas = [], []
            for c in chaves:
                v = exp.loc[f"{fam}{suf}-{c[0]}{c[1]}"].f1_macro_validacao
                d = (v - base[c]) * 100
                deltas.append(d)
                if suf == "":
                    tds.append(f"<td>{f4(v)}</td>")
                else:
                    tds.append(f"<td>{f4(v)} <span class='{'pos' if d >= 0 else 'neg'}'>({f1d(d)})</span></td>")
            r = exp.loc[f"{fam}{suf}-128_preliminar"]
            acr = "" if suf == "" else f" (+{(r.parametros / pb - 1) * 100:.1f}%)".replace(".", ",")
            media = "—" if suf == "" else f"<b class='{'pos' if sum(deltas) / 4 >= 0 else 'neg'}'>{f2d(sum(deltas) / 4)} pt</b>"
            t256 = exp.loc[f"{fam}{suf}-256_preliminar"].tempo_medio_epoca_s
            sep = " class=sep" if k == 0 and fam == "VGG16" else ""
            c1 = f"<td class=l rowspan=4><b>{nome_fam}</b></td>" if k == 0 else ""
            corpo.append(f"<tr{sep}>{c1}<td class=l>{rot}</td><td>{milhar(r.parametros)}<span class=ac>{acr}</span></td>{''.join(tds)}<td>{media}</td><td>{f1(t256)}</td></tr>")
    return f"<table class=t1>{cab}{''.join(corpo)}</table>"


# ----------------------------------------------------------------------------------------------- tabela 2: as seis execuções finais
FINAIS = [
    ("MLP-A-128", "MLP-A-128_aug_opt_preliminar", "Optuna: lr 1,15e-3 · wd 7,1e-6 · dropout 0,3 · lote 128"),
    ("MLP-B-128", "MLP-B-128_aug_opt_preliminar", "Optuna: lr 2,02e-4 · wd 2,0e-6 · dropout 0,2 · lote 128"),
    ("ResNet18-128", "ResNet18-128_preliminar", "iniciais: lr 1e-4 · wd 1e-4 · lote 64"),
    ("VGG16-128", "VGG16-128_preliminar", "iniciais: lr 1e-4 · wd 1e-4 · lote 64"),
    ("ResNet18-256", "ResNet18-256_preliminar", "iniciais: lr 1e-4 · wd 1e-4 · lote 64"),
    ("VGG16-256", "VGG16-256_preliminar", "iniciais: lr 1e-4 · wd 1e-4 · lote 64"),
]


def tabela_seis():
    cab = ("<tr><th>Execução</th><th>Hiperparâmetros (aumento leve)</th><th>Parâmetros</th><th>Época<br>ckpt / total</th><th>Tempo<br>total (s)</th>"
           "<th>F1 val.</th><th>F1 teste</th><th>Acurácia<br>teste</th><th>Teste − val.</th><th>Erros<br>(de 1.051)</th></tr>")
    maxt = max(teste.f1_macro_teste)
    corpo = []
    for nome, run, hp in FINAIS:
        r, t = exp.loc[run], teste.loc[nome]
        d = (t.f1_macro_teste - t.f1_macro_validacao) * 100
        cor = "pos" if d >= 0 else "neg"
        erros = round((1 - t.acuracia_teste) * 1051)
        melhor_cls = " class=melhor" if abs(t.f1_macro_teste - maxt) < 1e-9 else ""
        sep = " class=sep" if nome in ("ResNet18-128", "ResNet18-256") and False else ""
        corpo.append(f"<tr{sep}><td class=l><b>{nome}</b></td><td class='l hp'>{hp}</td><td>{milhar(r.parametros)}</td><td>{int(r.epoca_checkpoint)} / {int(r.epocas_executadas)}</td>"
                     f"<td>{r.tempo_total_s:.0f}</td><td>{f4(t.f1_macro_validacao)}</td><td{melhor_cls}><b>{f4(t.f1_macro_teste)}</b></td><td>{f4(t.acuracia_teste)}</td>"
                     f"<td class={cor}>{d:+.1f} pt</td><td>{erros}</td></tr>")
    yv = yl
    corpo.append(f"<tr class='yolo sep'><td class=l><b>YOLO26n-cls-256</b><br><span class=ac>bônus, pré-treinado</span></td><td class='l hp'>receita própria do Ultralytics</td><td>{milhar(yv.parametros)}</td>"
                 f"<td>{int(yv.epoca_checkpoint)} / {int(yv.epocas_executadas)}</td><td>{yv.tempo_total_s:.0f}</td><td>{f4(yv.f1_macro_validacao)}</td><td><b>{f4(yolo_t['f1_macro_teste'])}</b></td>"
                 f"<td>{f4(yolo_t['acuracia_teste'])}</td><td class=neg>{(yolo_t['f1_macro_teste'] - yv.f1_macro_validacao) * 100:+.1f} pt</td><td>{round((1 - yolo_t['acuracia_teste']) * 1051)}</td></tr>")
    return f"<table class=t2>{cab}{''.join(corpo)}</table>"


# ----------------------------------------------------------------------------------------------- slides
def img(rel, estilo=""):
    return f'<img src="{(RAIZ / rel).as_posix()}" style="{estilo}">'


def slide(titulo, corpo, num, sub=None, classe=""):
    s = f"<div class=sub>{sub}</div>" if sub else ""
    return (f"<section class='slide {classe}'><header><h2>{titulo}</h2>{s}</header><div class=corpo>{corpo}</div>"
            f"<footer><span>Projeto 3 · Classificação de cenas aéreas (NWPU-RESISC45)</span><span>{num}</span></footer></section>")


def bullets(itens):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in itens) + "</ul>"


def fx(itens, rotulo=None):
    h = (f"<div class=fxl>{rotulo}</div>" if rotulo else "") + "<div class=fx>"
    for i, (t, d, cor) in enumerate(itens):
        h += f"<div class='b {cor}'><b>{t}</b><span>{d}</span></div>"
        if i < len(itens) - 1:
            h += "<i>→</i>"
    return h + "</div>"


def cartao(rot, valor, nota=""):
    return f"<div class=card><div class=cv>{valor}</div><div class=cr>{rot}</div><div class=cn>{nota}</div></div>"


S = []
n = 0


def add(*a, **k):
    global n
    n += 1
    S.append(slide(*a, num=n, **k))


# 1 capa
n += 1
S.append(f"""<section class='slide capa'><div class=capa-in>
<div class=kicker>Redes Neurais e Deep Learning · Unidade III · Projeto 3</div>
<h1>Classificação de cenas aéreas com MLPs e CNNs</h1>
<div class=lead>NWPU-RESISC45 · 10 classes · 7.000 imagens · tudo treinado do zero em PyTorch</div>
<div class=equipe><div><b>João Igor Vidal de Andrade</b><br>CNNs</div><div><b>Sofya Oliveira</b><br>MLPs</div>
<div><b>Amanda Lira</b><br>Exploração e limpeza dos dados</div><div><b>Raquel Albuquerque Quirino</b><br>Exploração, documentos e artigo</div></div>
<div class=repo>{REPO}</div></div></section>""")

add("O que queríamos descobrir", f"""
<div class=duas><div>{bullets([
    "Dados: <b>7.000 imagens aéreas</b>, <b>10 classes</b> (700 por classe) do NWPU-RESISC45",
    "Comparar <b>duas MLPs</b> (A: 2 camadas, B: 4 camadas) e <b>duas CNNs</b> (ResNet18 e VGG16), tudo escrito do zero",
    "Medir o efeito da <b>resolução</b> (128 × 128 contra 256 × 256) em cada CNN",
    "Responder se o ganho <b>compensa o custo</b> e <b>quais classes</b> os modelos confundem, e por quê"])}</div>
<div class=perguntas><div class=ph>Perguntas do projeto</div>
<ol><li>Como MLP A/B e CNN A/B se comportam em 128 × 128?</li><li>A resolução ajudou cada CNN?</li><li>O ganho compensou o custo?</li>
<li>Que classes são confundidas e que aspecto visual explica?</li><li>Há sinais de sub ou sobreajuste?</li><li>Até onde isso generaliza?</li></ol></div></div>
<div class=cartoes>{cartao("modelos finais", "6", "2 MLPs + 2 CNNs, CNNs em 2 resoluções")}{cartao("treinos exploratórios", "125", "aumento, Optuna e atenção")}{cartao("avaliação no teste", "1×", "feita uma única vez")}{cartao("GPU", "A100", "a mesma para todos")}</div>""",
    sub="Problema e objetivo")

add("Dados: 7.000 imagens, 10 classes balanceadas", f"""
<div class=duasg><div class=g>{img('resultados/figuras/eda/eda_1_exemplos_classes.png', 'width:100%')}</div>
<div>{bullets([
    "<b>700 imagens por classe</b>, todas legíveis, 256 × 256, RGB; originais não foram alterados",
    "Partições <b>70 / 15 / 15</b> estratificadas, semente 42: <b>4.899 treino · 1.050 validação · 1.051 teste</b>",
    "Um único arquivo de partições (<code>particoes.csv</code>) usado por MLPs, CNNs e YOLO",
    "Normalização calculada <b>só no treino</b>; aumento de dados <b>só no treino</b>",
    "Escolhas (hiperparâmetros, parada, checkpoint) feitas só com a <b>validação</b>; teste intocado até o fim"])}</div></div>""",
    sub="Exploração e partições")

add("Limpeza e qualidade dos dados", f"""
<div class=tres><div>{img('resultados/figuras/eda/eda_2_ambiguidades.png', 'width:100%')}<div class=leg>Praia × rio e deserto × montanha: ambiguidades visuais que levantamos antes de treinar</div></div>
<div>{img('resultados/figuras/eda/eda_3_resolucao_128_vs_256.png', 'width:100%')}<div class=leg>A mesma cena em 128 e 256: em 128 somem detalhes finos (pistas, tanques, relevo)</div></div>
<div>{bullets([
    "<b>6 pares de duplicatas exatas</b> (MD5), todos em <code>airport</code>: ficam na <b>mesma partição</b> para não vazar",
    "Busca por hash perceptual: <b>5 pares de quase-duplicatas entre partições</b> (4 em <code>beach</code>, 1 em <code>mountain</code>). Limitação assumida, pode inflar um pouco essas classes",
    "Hipóteses antes do treino: confusão de <code>beach</code> × <code>river</code> e <code>desert</code> × <code>mountain</code>"])}</div></div>""",
    sub="Análise exploratória")

add("Como treinamos: o mesmo protocolo para todos", f"""
<div class=duas><div><table class=t3><tr><th>Item</th><th>Valor</th></tr>
<tr><td>Framework e hardware</td><td>PyTorch · <b>GPU A100 40 GB</b> (Colab), a mesma para todos</td></tr>
<tr><td>Pesos</td><td>novos, <b>sem pré-treinamento</b></td></tr>
<tr><td>Perda · otimizador</td><td>CrossEntropy · Adam</td></tr>
<tr><td>Limite de épocas</td><td><b>200</b></td></tr>
<tr><td>Parada antecipada</td><td><b>10 épocas</b> sem melhora do F1 macro de validação</td></tr>
<tr><td>Checkpoint</td><td>época com <b>maior F1 macro de validação</b></td></tr>
<tr><td>Aumento (finais)</td><td>leve: espelhar e girar 90°, só no treino</td></tr>
<tr><td>Semente</td><td>42 (determinístico)</td></tr></table></div>
<div><div class=ph>Métricas</div>{bullets([
    "<b>F1 macro</b> (principal, as classes são balanceadas), acurácia, matriz de confusão e F1 por classe",
    "Curvas de perda e acurácia (treino × validação) para ler sub e sobreajuste"])}
<div class=ph style="margin-top:14px">Busca de hiperparâmetros (Optuna): parte <u>exploratória</u></div>{bullets([
    "TPE, semente 42, poda por mediana; métrica: F1 macro de validação",
    "<b>MLP: 20 tentativas × até 60 épocas</b> · <b>CNN: 10 tentativas × até 30 épocas</b>",
    "Busca é separada dos seis treinos finais; o teste nunca entra"])}</div></div>""",
    sub="Protocolo de treino e métricas")

add("MLP-A × MLP-B: o que muda é a profundidade", f"""
{fx([("Entrada", "49.152<br>(128×128×3)", "cz"), ("512", "Linear · BN · ReLU · Dropout", "az"), ("128", "Linear · BN · ReLU · Dropout", "az"), ("Saída", "10 classes", "vd")], "MLP-A · 2 camadas escondidas · 25.234.570 parâmetros")}
{fx([("Entrada", "49.152<br>(128×128×3)", "cz"), ("512", "Linear · BN · ReLU · Dropout", "az"), ("256", "Linear · BN · ReLU · Dropout", "az"), ("128", "Linear · BN · ReLU · Dropout", "az"), ("64", "Linear · BN · ReLU · Dropout", "az"), ("Saída", "10 classes", "vd")], "MLP-B · 4 camadas escondidas · 25.341.386 parâmetros")}
{bullets([
    "A imagem vira um <b>vetor de 49.152 números</b>; cada camada: Linear → BatchNorm → ReLU → Dropout",
    "A primeira camada concentra quase todos os parâmetros (49.152 × 512 ≈ 25,2 M), então as duas MLPs têm quase o mesmo tamanho (≈ 96 MB)",
    "Hipótese: mais camadas combinam melhor os pixels, mas aumentam o risco de decorar o treino"])}""",
    sub="Arquiteturas · MLPs")

add("Como chegamos nas MLPs finais", f"""
<div class=pilha>{img('resultados/figuras/resumo/resumo_10_progressao_mlp.png')}
<div>{bullets([
    "Partimos de <b>F1 0,55 / 0,53</b> (sem aumento, hiperparâmetros nossos) e mudamos <b>uma coisa por vez</b>",
    "<b>Aumento de dados foi o maior salto:</b> +10,1 (A) e +7,2 pontos (B)",
    "Aumento forte com hiperparâmetros iniciais piorou: voltamos ao leve",
    "<b>Optuna</b>: menos dropout (0,3 e 0,2), menos weight decay, lote 128",
    "Escolhidas: <b>aumento leve + Optuna</b> → F1 val. <b>0,682 (A) e 0,700 (B)</b>"])}</div></div>""",
    sub="MLPs · progressão das configurações (validação)")

add("CNN A: ResNet18 (blocos residuais)", f"""
{fx([("Entrada", "3×128×128", "cz"), ("Stem", "Conv 7×7 /2 + MaxPool<br>64 · 32×32", "az"), ("Estágio 1", "2 blocos<br>64 · 32×32", "az"), ("Estágio 2", "2 blocos<br>128 · 16×16", "az"), ("Estágio 3", "2 blocos<br>256 · 8×8", "az"), ("Estágio 4", "2 blocos<br>512 · 4×4", "az"), ("Média global", "512", "lj"), ("Linear", "512 → 10", "vd")], "ResNet18 · 11.181.642 parâmetros (mapas em 128 × 128; em 256 × 256 são o dobro)")}
{fx([("x", "entrada do bloco", "cz"), ("Conv 3×3", "BatchNorm · ReLU", "az"), ("Conv 3×3", "BatchNorm", "az"), ("+ x", "soma com o atalho", "vd"), ("ReLU", "saída do bloco", "cz")], "Bloco residual: o atalho soma a entrada à saída das duas convoluções (Conv 1×1 quando o tamanho muda)")}
{bullets([
    "<b>8 blocos residuais</b>: o atalho facilita a propagação do gradiente e <b>estabiliza o treino</b>",
    "Agregação global antes da saída: <b>mesmo número de parâmetros em 128 e em 256</b>, como exige o projeto"])}""",
    sub="Arquiteturas · CNNs")

add("CNN B: VGG16 com BatchNorm (pilha de convoluções)", f"""
{fx([("Entrada", "3×128×128", "cz"), ("Bloco 1", "2× Conv 3×3<br>64 · 64×64", "az"), ("Bloco 2", "2× Conv 3×3<br>128 · 32×32", "az"), ("Bloco 3", "3× Conv 3×3<br>256 · 16×16", "az"), ("Bloco 4", "3× Conv 3×3<br>512 · 8×8", "az"), ("Bloco 5", "3× Conv 3×3<br>512 · 4×4", "az"), ("Média global", "512", "lj"), ("Linear", "512 → 10", "vd")], "VGG16 + BatchNorm · 14.724.042 parâmetros · cada bloco: Conv + BatchNorm + ReLU, terminando em MaxPool 2×2")}
{bullets([
    "<b>13 convoluções 3×3</b> em 5 blocos, sem atalhos: mais largas e profundas que a ResNet18",
    "Hipótese: o atalho da ResNet18 treina com mais estabilidade; a pilha da VGG16 pode extrair mais detalhe das texturas",
    "Extra: <b>SE</b> (repondera canais) e <b>CBAM</b> (canal + espaço) acoplados às duas CNNs, com +0,5% a +1,6% de parâmetros"])}""",
    sub="Arquiteturas · CNNs")

add("Todas as arquiteturas que treinamos (validação)", f"""
{tabela_todas()}
<div class=nota>F1 macro / acurácia no conjunto de <b>validação</b>, aumento leve, um treino por célula. “iniciais”: lr 1e-4, wd 1e-4, lote 64. Verde: melhor da coluna entre as treinadas do zero.
MLPs só em 128. O YOLO usa pré-treinamento e receita própria (bônus). Teste: veja o próximo slide.</div>""",
    sub="Tabela comparativa · 10 arquiteturas do zero + YOLO", classe="tabela")

add("As seis execuções finais: validação e teste", f"""
{tabela_seis()}
<div class=nota>Teste avaliado <b>uma única vez</b>, depois de congelar as escolhas com a validação (cada checkpoint reproduziu seu F1 de validação antes de tocar no teste).
CNNs em 128 e 256 com os mesmos hiperparâmetros (exigência do projeto); MLPs com os do Optuna. O YOLO entra só como bônus.</div>""",
    sub="Seis execuções obrigatórias (2 MLPs + 2 CNNs, CNNs em 128 e 256)", classe="tabela")

add("A validação previu o teste nas CNNs, mas foi otimista nas MLPs", f"""
<div class=pilha>{img('resultados/figuras/teste/teste_1_validacao_vs_teste.png')}
<div>{bullets([
    "<b>CNNs ficam 24 a 28 pontos acima das MLPs</b> em 128 × 128 (0,92 a 0,94 contra 0,66 a 0,68)",
    "Nas CNNs o teste difere da validação em só −0,9 a +0,6 ponto: <b>a escolha pela validação funcionou</b>",
    "Nas MLPs a MLP-B caiu <b>3,8 pontos</b> e passou a ficar abaixo da MLP-A, mas A × B não se separam (McNemar p = " + pv(P['mlp_ab']) + ")",
    "<b>VGG16 supera a ResNet18</b> em 128 (p = " + pv(P['vgg_resnet_128']) + ") e em 256 (p = " + pv(P['vgg_resnet_256']) + ")",
    "Melhor modelo obrigatório: <b>VGG16-256, F1 0,956</b> (46 erros em 1.051)"])}
<div class=nota>McNemar exato entre modelos pareados no mesmo teste. Intervalo binomial de 95%: cerca de ±1,2 a ±1,6 ponto.</div></div></div>""",
    sub="Resultados · validação × teste")

add("Resolução: ajuda, mas custa caro", f"""
<div class=pilha>{img('resultados/figuras/resumo/resumo_8_resolucao_custo.png', 'max-height:235px')}
<div class=duas style="margin-top:8px;gap:22px"><div><table class=t3 style="font-size:16px"><tr><th></th><th>128</th><th>256</th><th>Ganho</th><th>Tempo total</th></tr>
<tr><td>ResNet18 (teste)</td><td>0,9195</td><td>0,9346</td><td>+1,5 pt</td><td>2,3×</td></tr>
<tr><td>VGG16 (teste)</td><td>0,9398</td><td>0,9562</td><td>+1,6 pt</td><td>3,7×</td></tr>
<tr><td>ResNet18 (val.)</td><td>0,9132</td><td>0,9426</td><td>+2,9 pt</td><td>65 → 149 s</td></tr>
<tr><td>VGG16 (val.)</td><td>0,9488</td><td>0,9570</td><td>+0,8 pt</td><td>217 → 802 s</td></tr></table></div>
<div>{bullets([
    "<b>Resolução ajuda as duas CNNs</b> (mesmos parâmetros, só muda o tamanho dos mapas)",
    "No teste, só o ganho da VGG16 é distinguível do acaso (p = " + pv(P['res_vgg']) + "; ResNet18 p = " + pv(P['res_resnet']) + ")",
    "<b>ResNet18-256</b> treina em 149 s e chega perto da VGG16-128 (217 s)",
    "VGG16 em 256: 13 min por menos de 2 pontos, <b>compensa pouco</b>"])}</div></div></div>""",
    sub="Resultados · efeito da resolução e custo")

add("SE e CBAM: como entram nas nossas CNNs", f"""
{fx([("Mapas do bloco", "C × H × W", "cz"), ("Média global", "1 número por canal", "az"), ("Linear + ReLU", "C → C/16", "az"), ("Linear + Sigmoid", "C/16 → C", "az"), ("× pesos", "reescala cada canal", "vd")], "SE (Squeeze-and-Excitation) · atenção de canal: quais canais importam")}
{fx([("Mapas do bloco", "C × H × W", "cz"), ("Média e máximo", "globais por canal", "az"), ("MLP compartilhado", "C → C/16 → C", "az"), ("Soma + Sigmoid", "pesos de canal", "az"), ("Média e máx.<br>nos canais", "2 mapas H × W", "lj"), ("Conv 7×7 + Sigmoid", "pesos espaciais", "lj"), ("× pesos", "canal, depois posição", "vd")], "CBAM (Convolutional Block Attention Module) · atenção de canal e depois de espaço: quais canais e onde olhar")}
{bullets([
    "<b>ResNet18:</b> a atenção entra nos <b>8 blocos residuais</b>, no ramo das convoluções, antes da soma com o atalho",
    "<b>VGG16:</b> a atenção entra no fim de cada um dos <b>5 blocos</b>, antes do MaxPool",
    "Quatro versões de cada CNN: <b>sem atenção, SE, CBAM e SE + CBAM</b>, em 128 e 256, com hiperparâmetros iniciais e do Optuna (<b>8 modelos × 4 cenários</b>)",
    "Custo: de +0,5% a +1,6% de parâmetros; todas escritas do zero, sem pré-treinamento"])}""",
    sub="Atenção · arquitetura (experimento extra)")

add("Comparando nossos modelos: sem atenção × SE × CBAM × SE+CBAM", f"""
{tabela_atencao()}
<div class=nota>F1 macro de <b>validação</b>, aumento leve, um treino por célula. Entre parênteses, diferença em pontos contra a mesma CNN sem atenção, na mesma resolução e rodada de hiperparâmetros
(verde: melhora, vermelho: piora). As variantes com atenção são <b>experimento extra</b>: não entram nas seis finais e <b>não foram avaliadas no teste</b>.</div>
{bullets([
    "<b>VGG16:</b> cada variante melhora em só <b>1 de 4 cenários</b> (a SE em 256 com Optuna, +0,7); na média das quatro, SE −0,3, CBAM −0,5 e SE+CBAM −0,6 ponto",
    "<b>ResNet18:</b> a CBAM melhora em 3 de 4 cenários (média +0,6), mas a SE em 128 com valores iniciais caiu 3,7 pontos (treino parou na época 8): <b>efeito instável</b>"])}""",
    sub="Atenção · tabela comparativa (validação)", classe="tabela")

add("Atenção em 12 cenários: sem ganho consistente", f"""
<div class=pilha>{img('resultados/figuras/resumo/resumo_6_atencao_efeito_medio.png', 'max-height:300px')}
<div class=leg style="text-align:center">Efeito médio contra a mesma rede sem atenção, em 12 cenários (2 resoluções × 2 hiperparâmetros × 3 aumentos)</div>
<div>{bullets([
    "Só 0,5% a 1,6% a mais de parâmetros, mas o tempo por época da VGG16 em 256 sobe de <b>14,3 s</b> para até <b>22,3 s</b>",
    "<b>VGG16: a atenção não ajudou</b> (SE ≈ 0; CBAM e SE+CBAM −1,2 ponto em média)",
    "<b>ResNet18: +0,8 a +1,2 ponto em média, mas instável</b> (de −4,7 a +5,4)",
    "Melhor CNN geral usa SE (F1 val. 0,9695), mas é ~1,5 ponto em <i>uma</i> execução e some em outros cenários",
    "<b>Decisão:</b> finais sem atenção; atenção como resultado exploratório"])}</div></div>""",
    sub="Resultados · mecanismos de atenção (experimento extra)")

add("Quais classes confundem e o que o erro mostra", f"""
<div class=duas2><div>{img('resultados/figuras/artigo/painel_erros.png', 'width:100%')}
<div class=leg>Seis erros de maior confiança da VGG16-256 no teste (real, prevista e confiança)</div></div>
<div>{bullets([
    "<b>MLPs erram ~1/3 das imagens</b>: confundem <code>airport</code> × <code>storage_tank</code> (18 a 25 imagens) e <code>mountain</code> com <code>river</code> e <code>forest</code>. Sem noção de forma, dependem de cor e textura",
    "<b>CNNs erram 4% a 8%</b>, concentrados em poucos pares: <code>mountain</code> → <code>river</code> / <code>desert</code>, <code>river</code> e <code>airport</code>",
    "<code>forest</code>, <code>harbor</code>, <code>circular_farmland</code>, <code>dense_residential</code>: F1 de 0,96 a 0,99 nas CNNs",
    "Vários erros são <b>ambíguos até para uma pessoa</b> (barcos ao lado de mata, píer ao lado de praia), leitura visual nossa",
    "<code>desert</code> × <code>mountain</code> apareceu como previsto; praia × rio quase não"])}</div></div>""",
    sub="Resultados · erros e classes confundidas")

add("Bônus: YOLO pré-treinado contra a VGG16-256", f"""
<div class=duas><div><table class=t3><tr><th></th><th>VGG16-256<br>(do zero)</th><th>YOLO26n-cls-256<br>(pré-treinado)</th></tr>
<tr><td>F1 macro no teste</td><td>0,9562</td><td class=melhor><b>0,9800</b></td></tr>
<tr><td>Erros no teste</td><td>46</td><td class=melhor><b>21</b></td></tr>
<tr><td>Parâmetros</td><td>14,7 M</td><td>1,5 M (9,5× menos)</td></tr>
<tr><td>Modelo salvo</td><td>56 MB</td><td>3 MB (18× menor)</td></tr>
<tr><td>Tempo total</td><td>802 s</td><td>243 s (3,3× menos)</td></tr>
<tr><td>Pesos iniciais</td><td>novos</td><td>ImageNet</td></tr></table></div>
<div>{bullets([
    "Diferença de <b>2,4 pontos</b> no teste, distinguível do acaso (McNemar p = " + pv(p_yolo) + ")",
    "Comparamos com a <b>CNN obrigatória de maior F1 de validação</b> (VGG16-256)",
    "A comparação <b>não isola a arquitetura</b>: o YOLO traz pré-treinamento, otimizador e aumento diferentes dos nossos",
    "Mostra o valor do pré-treinamento, que o projeto só permite no bônus"])}</div></div>""",
    sub="Bônus · YOLO")

add("Limitações e conclusões", f"""
<div class=duas><div><div class=ph>Conclusões</div>{bullets([
    "<b>CNN ≫ MLP</b> em imagens aéreas: +24 a +28 pontos de F1 em 128 × 128",
    "<b>VGG16 > ResNet18</b>; <b>256 > 128</b> nas duas, com custo de 2,3× a 3,7× em tempo",
    "<b>Aumento de dados</b> pesou mais que o Optuna, e o Optuna só ajudou de verdade as MLPs",
    "Atenção SE/CBAM: <b>sem ganho consistente</b>",
    "Melhor obrigatório: <b>VGG16-256</b>, F1 de teste <b>0,956</b>"])}</div>
<div><div class=ph>Limitações</div>{bullets([
    "<b>Um treino por configuração</b> (semente 42): diferenças de ~1 ponto não são separáveis do ruído",
    "Busca de hiperparâmetros pequena (20 e 10 tentativas, poucas concluídas nas CNNs)",
    "5 pares de quase-duplicatas entre partições (<code>beach</code>, <code>mountain</code>)",
    "Não testamos outras regiões, sensores, estações ou ângulos: <b>generalização não garantida</b>"])}
<div class=ph style="margin-top:12px">Reprodutibilidade</div>{bullets([
    "Código, partições, configs, históricos, previsões e métricas no GitHub; avaliação sem retreinar"])}</div></div>""",
    sub="Fechamento")

n += 1
S.append(f"""<section class='slide capa fim'><div class=capa-in><h1>Obrigado!</h1><div class=lead>Perguntas?</div>
<div class=equipe><div><b>João Igor Vidal de Andrade</b></div><div><b>Sofya Oliveira</b></div><div><b>Amanda Lira</b></div><div><b>Raquel Albuquerque Quirino</b></div></div>
<div class=repo>{REPO}</div></div></section>""")

CSS = """
@page{size:1280px 720px;margin:0}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{font-family:'Liberation Sans','Helvetica Neue',Arial,sans-serif;color:#1b2430;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.slide{width:1280px;height:720px;position:relative;overflow:hidden;page-break-after:always;break-after:page;background:#fff;padding:26px 48px 0}
.slide header{border-left:8px solid #1f5fae;padding-left:16px;margin-bottom:12px}
h2{font-size:33px;margin:0;line-height:1.15;color:#12306b}
.sub{font-size:16px;color:#d9541e;font-weight:700;margin-top:3px;text-transform:uppercase;letter-spacing:.5px}
.corpo{font-size:22px;line-height:1.36}
footer{position:absolute;left:48px;right:48px;bottom:12px;display:flex;justify-content:space-between;font-size:12px;color:#8a93a0;border-top:1px solid #e1e5ea;padding-top:6px}
ul,ol{margin:6px 0 0;padding-left:24px}li{margin:8px 0}
b{color:#12306b}
code{font-family:'Liberation Mono',monospace;font-size:.88em;background:#eef2f8;padding:0 4px;border-radius:3px}
img{display:block}
.duas{display:grid;grid-template-columns:1fr 1fr;gap:28px;align-items:start}
.duas2{display:grid;grid-template-columns:1.25fr 1fr;gap:26px;align-items:start}
.duasg{display:grid;grid-template-columns:1.4fr 1fr;gap:28px;align-items:start}
.pilha img{max-height:310px;width:auto;max-width:100%;margin:0 auto}
.pilha ul{columns:2;column-gap:36px;margin-top:12px}.pilha .duas ul{columns:1;margin-top:0}.pilha li{break-inside:avoid}
.arqimg img{max-height:345px;width:auto;max-width:100%;margin:0 auto}
.tres{display:grid;grid-template-columns:1fr 1fr 1.05fr;gap:20px;align-items:start}
.tres li{font-size:19px}
.leg{font-size:14px;color:#5a6575;margin-top:4px}
.nota{font-size:15px;color:#5a6575;margin-top:10px;line-height:1.35}
.ph{font-size:20px;font-weight:700;color:#1f5fae;margin-bottom:2px}
.perguntas{background:#f3f6fb;border-radius:10px;padding:14px 18px}
.perguntas ol{font-size:20px}
.cartoes{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin-top:34px}
.card{background:#12306b;color:#fff;border-radius:12px;padding:24px 16px;text-align:center}
.cv{font-size:56px;font-weight:800;color:#ffd9c9}.cr{font-size:20px;font-weight:700}.cn{font-size:15px;opacity:.85}
table{border-collapse:collapse;width:100%}
th,td{border:1px solid #cfd6df;padding:5px 8px;text-align:center}
th{background:#12306b;color:#fff;font-weight:700}
td.l{text-align:left}
tr:nth-child(even) td{background:#f6f8fb}
.t1{font-size:16.5px}.t1 td,.t1 th{padding:8px 7px}
.t2{font-size:17px}.t2 td{padding:13px 8px}.t2 th{padding:9px 6px}
.t3{font-size:19px}.t3 td,.t3 th{padding:9px 10px}
.hp{font-size:14px;color:#34404f}
.ac{color:#7a8594;font-size:.84em;font-weight:400}
td.melhor{background:#dff3e3!important;font-weight:700;color:#14612c}
td.pos,.pos{color:#14612c;font-weight:700}td.neg,.neg{color:#b3361b;font-weight:700}td.nd{color:#aab2bd}
tr.sep td{border-top:3px solid #8da2c4}
tr.yolo td{background:#fff3e8!important}
.slide.tabela .corpo{font-size:16px}
.capa{background:linear-gradient(135deg,#0d2557,#1f5fae);color:#fff;padding:0;display:flex;align-items:center}
.capa-in{padding:0 90px}
.kicker{font-size:17px;letter-spacing:1.5px;text-transform:uppercase;color:#cfe0ff;margin-bottom:14px}
.capa h1{font-size:54px;line-height:1.1;margin:0 0 16px;color:#fff}
.lead{font-size:23px;color:#e6efff;margin-bottom:34px}
.equipe{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;font-size:16px;color:#dbe7ff;line-height:1.35}
.equipe b{color:#fff;font-size:18px}
.repo{margin-top:34px;font-size:16px;color:#ffd9c9;font-family:'Liberation Mono',monospace}
.fxl{font-size:20px;font-weight:700;color:#1f5fae;margin:26px 0 8px}
.fx{display:flex;align-items:stretch;gap:5px}
.fx .b{flex:1;border-radius:9px;padding:10px 4px;text-align:center;color:#fff;display:flex;flex-direction:column;justify-content:center;gap:4px;min-height:104px}
.fx .b b{font-size:21px;line-height:1.1;color:#fff}.fx .b span{font-size:15px;line-height:1.2;opacity:.95}
.fx i{font-style:normal;align-self:center;font-size:20px;color:#7a8594}
.fx .cz{background:#6b7686}.fx .az{background:#1f5fae}.fx .lj{background:#d9541e}.fx .vd{background:#2e8b57}
.fim .equipe{grid-template-columns:repeat(2,auto);justify-content:start;gap:8px 40px}
"""
html = f"<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'><title>Pitch - Projeto 3</title><style>{CSS}</style></head><body>{''.join(S)}</body></html>"

ROTEIRO = """# Roteiro do pitch (20 minutos)

Slides em `docs/pitch.pdf` (gerados por `src/gerar_pitch.py`). **Atenção:** o PDF do projeto pede pitch de **10 a 15 minutos**; este roteiro soma cerca de 19,5 minutos de fala para chegar aos 20 pedidos. Se o tempo real for o do PDF, corte os slides marcados com (opcional).

A coluna "Quem fala" é uma **sugestão** baseada na divisão de tarefas; ajustem. O PDF exige participação equilibrada e que todos dominem as decisões, então todos devem saber responder sobre qualquer slide.

| # | Slide | Tempo | Quem fala (sugestão) | Ideia principal |
|---|---|---|---|---|
| 1 | Capa | 0:30 | Raquel | apresentar a equipe e o tema |
| 2 | O que queríamos descobrir | 0:45 | Raquel | as quatro arquiteturas, a resolução e as perguntas do projeto |
| 3 | Dados | 1:00 | Amanda | 7.000 imagens, 10 classes, partições 70/15/15, sem vazamento |
| 4 | Limpeza e qualidade | 0:45 | Amanda | 6 duplicatas exatas, 5 quase-duplicatas, ambiguidades, 128 × 256 |
| 5 | Protocolo | 1:00 | João | mesmo protocolo para todos; Optuna é exploratório e separado |
| 6 | MLP-A × MLP-B | 1:00 | Sofya | profundidade 2 × 4 camadas, 25 M de parâmetros |
| 7 | Progressão das MLPs | 1:00 | Sofya | de 0,55 a 0,70: aumento de dados e Optuna |
| 8 | ResNet18 | 0:45 | João | blocos residuais, 11,2 M |
| 9 | VGG16 | 0:45 | João | pilha de convoluções, 14,7 M, hipótese A × B |
| 10 | Tabela de todas as arquiteturas | 1:45 | Sofya e João | 10 arquiteturas + YOLO, 128 e 256, iniciais e Optuna |
| 11 | Tabela das seis finais | 1:45 | João | validação e teste, erros, tempo; teste avaliado uma vez |
| 12 | Validação × teste | 1:00 | Sofya | CNN ≫ MLP, validação otimista na MLP-B, VGG > ResNet |
| 13 | Resolução e custo | 1:15 | João | ganho +1,5 e +1,6 pt, custo 2,3× e 3,7× |
| 14 | SE e CBAM: como entram nas CNNs | 0:45 | João | atenção de canal (SE) e de canal + espaço (CBAM), onde entram na ResNet18 e na VGG16 |
| 15 | Tabela: sem atenção × SE × CBAM × SE+CBAM | 1:15 | João | F1 de validação nos 4 cenários, diferença contra a base, custo (opcional) |
| 16 | Atenção em 12 cenários | 0:45 | João | sem ganho consistente; decisão de manter as finais sem atenção (opcional) |
| 17 | Erros e classes confundidas | 1:30 | Amanda | pares confundidos, ambiguidade visual |
| 18 | Bônus YOLO | 0:45 | Raquel | pré-treinamento, 0,980 contra 0,956 (opcional) |
| 19 | Limitações e conclusões | 1:15 | Raquel | resumir e assumir os limites |
| 20 | Obrigado | 0:15 | todos | perguntas |

Total: cerca de 19 minutos e meio (sem os slides opcionais, cerca de 17).

## Números para saber de cor

- Dados: 7.000 imagens, 10 classes, 4.899 / 1.050 / 1.051; 6 duplicatas exatas (todas em `airport`), 5 quase-duplicatas entre partições.
- Protocolo: Adam, 200 épocas no máximo, parada com 10 épocas sem melhora do F1 macro de validação, semente 42, A100.
- Teste (F1 macro): MLP-A 0,678 · MLP-B 0,662 · ResNet18-128 0,920 · VGG16-128 0,940 · ResNet18-256 0,935 · **VGG16-256 0,956** · YOLO 0,980 (bônus).
- Resolução: ResNet18 +1,5 pt (2,3× o tempo), VGG16 +1,6 pt (3,7× o tempo).
- Optuna: 20 tentativas (MLP) e 10 (CNN); ajudou muito as MLPs (+3,4 e +9,8 pt na validação) e quase nada as CNNs.
- Atenção: VGG16 não melhora; ResNet18 melhora em média, mas varia de −4,7 a +5,4 (nos 4 cenários da tabela: CBAM +0,6 na ResNet18; as demais variantes ficam entre −0,6 e −0,3 em média).

## Perguntas prováveis e respostas curtas

- **Por que o teste só foi usado no fim?** Para a escolha dos modelos não depender dele; avaliamos uma vez e o script recusa rodar de novo.
- **Por que a MLP-B caiu no teste?** A validação foi otimista porque a escolhemos como a melhor entre muitas configurações; no teste A e B não se separam (McNemar p = 0,255).
- **Por que as CNNs finais não usam os hiperparâmetros do Optuna?** O projeto exige os mesmos hiperparâmetros em 128 e 256, e o Optuna deu valores diferentes por resolução; além disso, nas CNNs ele quase não mudou o resultado.
- **O YOLO é melhor que a VGG16?** No teste sim (0,980 contra 0,956), mas a comparação não isola a arquitetura: ele é pré-treinado e usa outra receita.
- **Os resultados valem para outras regiões?** Não sabemos: só testamos estas partições do RESISC45.
- **Por que F1 macro?** As classes são balanceadas (700 cada) e o F1 macro trata todas as classes igualmente; reportamos a acurácia junto.
"""

if __name__ == "__main__":
    SAIDA_PDF.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        h = Path(d) / "pitch.html"
        h.write_text(html, encoding="utf-8")
        subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--allow-file-access-from-files", "--no-pdf-header-footer",
                        f"--print-to-pdf={SAIDA_PDF}", f"file://{h}"], check=True, capture_output=True)
    SAIDA_ROTEIRO.write_text(ROTEIRO, encoding="utf-8")
    print("slides:", n, "->", SAIDA_PDF)
