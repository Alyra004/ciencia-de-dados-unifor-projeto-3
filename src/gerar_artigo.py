"""Gera docs/artigo.pdf (artigo em formato ABNT, até 10 páginas) a partir dos resultados do projeto.

Os números vêm de resultados/experimentos.csv, resultados/teste/, resultados/previsoes_teste.csv e resultados/optuna/;
as figuras, de resultados/figuras/ (painéis em resultados/figuras/artigo/, gerados por src/graficos_artigo.py).
O HTML é impresso em PDF pelo Google Chrome (modo headless).

Uso (a partir da raiz do projeto): python src/gerar_artigo.py
"""
import shutil
import subprocess
import tempfile
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
SAIDA = RAIZ / "docs" / "artigo.pdf"
REPO = "https://github.com/Alyra004/ciencia-de-dados-unifor-projeto-3"
exp = pd.read_csv(RES / "experimentos.csv").set_index("nome_execucao")
teste = pd.read_csv(RES / "teste" / "resumo_teste.csv").set_index("execucao_final")
CLASSES = ("airport", "beach", "circular_farmland", "dense_residential", "desert", "forest", "harbor", "mountain", "river", "storage_tank")
FINAIS = {"MLP-A-128": "MLP-A-128_aug_opt_preliminar", "MLP-B-128": "MLP-B-128_aug_opt_preliminar", "ResNet18-128": "ResNet18-128_preliminar",
          "VGG16-128": "VGG16-128_preliminar", "ResNet18-256": "ResNet18-256_preliminar", "VGG16-256": "VGG16-256_preliminar"}


def f(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def mi(v):
    return f"{int(v):,}".replace(",", ".")


def pt(v):
    return f"{v * 100:+.1f}".replace(".", ",")


# ---- McNemar exato (pares de modelos no mesmo teste) ----
prev = pd.read_csv(RES / "previsoes_teste.csv")
acerto = {n: (g.sort_values("caminho_relativo").pipe(lambda d: (d.classe_real == d.classe_prevista).to_numpy())) for n, g in prev.groupby("nome_execucao")}


def mcnemar(a, b):
    x, y = acerto[FINAIS[a]], acerto[FINAIS[b]]
    n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
    k = n10 + n01
    p = min(1.0, 2 * sum(comb(k, i) for i in range(min(n10, n01) + 1)) / 2 ** k) if k else 1.0
    return p


def pv(p):
    return "< 0,001" if p < 0.001 else f(p, 3)


P_RES = {"R": mcnemar("ResNet18-128", "ResNet18-256"), "V": mcnemar("VGG16-128", "VGG16-256"), "A128": mcnemar("ResNet18-128", "VGG16-128"),
         "A256": mcnemar("ResNet18-256", "VGG16-256"), "M": mcnemar("MLP-A-128", "MLP-B-128")}
ERROS = {k: int(round((1 - teste.loc[k, "acuracia_teste"]) * 1051)) for k in FINAIS}

# ---- numeração de tabelas, quadros e figuras ----
NUM = {"Tabela": 0, "Quadro": 0, "Figura": 0}


def legenda(tipo, titulo, fonte):
    NUM[tipo] += 1
    return f'<p class="leg">{tipo} {NUM[tipo]} – {titulo}</p>', f'<p class="fonte">Fonte: {fonte}</p>'


def tabela(titulo, cab, linhas, fonte, destaque=(), nota=""):
    a, b = legenda("Tabela", titulo, fonte)
    h = f'<table class="tab"><thead><tr>' + "".join(f"<th>{c}</th>" for c in cab) + "</tr></thead><tbody>"
    for i, l in enumerate(linhas):
        h += f'<tr class="{"d" if i in destaque else ""}">' + "".join(f"<td>{c}</td>" for c in l) + "</tr>"
    return f'<div class="bloco">{a}{h}</tbody></table>{b}{nota}</div>'


def quadro(titulo, cab, linhas, fonte):
    a, b = legenda("Quadro", titulo, fonte)
    h = '<table class="qd"><thead><tr>' + "".join(f"<th>{c}</th>" for c in cab) + "</tr></thead><tbody>"
    for l in linhas:
        h += "<tr>" + "".join(f"<td>{c}</td>" for c in l) + "</tr>"
    return f'<div class="bloco">{a}{h}</tbody></table>{b}</div>'


def figura(titulo, rel, fonte, largura="100%"):
    a, b = legenda("Figura", titulo, fonte)
    return f'<div class="bloco fig">{a}<img src="{(RAIZ / rel).as_uri()}" style="width:{largura}">{b}</div>'


AUT = "elaborado pelos autores"
S = []

# ---------------------------------------------------------------- cabeçalho, resumo, abstract
S.append(f"""<header class="cab"><h1>CLASSIFICAÇÃO DE CENAS AÉREAS COM MLP E CNN: EFEITO DA ARQUITETURA E DA RESOLUÇÃO SOBRE DESEMPENHO E CUSTO NO NWPU-RESISC45</h1>
<p class="aut">João Igor Vidal de Andrade<sup>1</sup>; Raquel Albuquerque Quirino<sup>1</sup>; Amanda Lira<sup>1</sup>; Sofya Oliveira<sup>1</sup></p>
<p class="afil"><sup>1</sup> Universidade de Fortaleza (Unifor), disciplina de Ciência de Dados, Projeto 3 – Classificação de Cenas Aéreas com Redes Neurais.<br>
Código, partições, resultados e figuras: <b>{REPO}</b></p></header>
<div class="resumo"><p><b>Resumo:</b> Este trabalho compara duas redes totalmente conectadas (MLP-A e MLP-B) e duas redes convolucionais (ResNet18 e VGG16, escritas do zero) na classificação de dez classes de cenas aéreas
do NWPU-RESISC45 (7.000 imagens) e mede o efeito de elevar a resolução de 128 × 128 para 256 × 256 sobre desempenho e custo. As partições (70/15/15, semente 42) foram estratificadas e protegidas contra duplicatas exatas;
todas as escolhas usaram só o F1 macro de validação e o teste foi avaliado uma única vez. Os seis treinos finais rodaram na mesma GPU A100. No teste, as MLPs obtiveram F1 macro de {f(teste.loc['MLP-A-128','f1_macro_teste'])} e {f(teste.loc['MLP-B-128','f1_macro_teste'])};
as CNNs, {f(teste.loc['ResNet18-128','f1_macro_teste'])} (ResNet18) e {f(teste.loc['VGG16-128','f1_macro_teste'])} (VGG16) em 128 × 128 e {f(teste.loc['ResNet18-256','f1_macro_teste'])} e {f(teste.loc['VGG16-256','f1_macro_teste'])} em 256 × 256.
Elevar a resolução aumentou o F1 em 1,5 ponto (ResNet18) e 1,6 ponto (VGG16), com tempo total 2,3 e 3,7 vezes maior; o ganho foi estatisticamente distinguível só na VGG16. A busca de hiperparâmetros melhorou as MLPs (+3,4 e +9,8 pontos na validação)
e quase não alterou as CNNs, e os mecanismos de atenção tiveram efeito irregular. Os erros concentram-se em montanha, rio e aeroporto. Um YOLO pré-treinado (bônus) alcançou F1 macro de 0,980 no teste.
Cada configuração foi treinada uma vez, de modo que diferenças pequenas não indicam superioridade.</p>
<p><b>Palavras-chave:</b> Classificação de cenas aéreas. Redes neurais convolucionais. Perceptron multicamadas. Resolução de imagem. NWPU-RESISC45.</p>
<p class="abs"><b>Abstract:</b> This work compares two fully connected networks (MLP-A and MLP-B) and two convolutional networks (ResNet18 and VGG16, trained from scratch) on ten aerial scene classes of NWPU-RESISC45 (7,000 images), and measures how raising the
input resolution from 128 × 128 to 256 × 256 affects performance and cost. Splits were stratified and protected against exact duplicates; every choice used only the validation macro F1 and the test set was evaluated once. On the test set, the MLPs reached macro F1 of
{f(teste.loc['MLP-A-128','f1_macro_teste'])} and {f(teste.loc['MLP-B-128','f1_macro_teste'])}, and the CNNs reached {f(teste.loc['ResNet18-128','f1_macro_teste'])} and {f(teste.loc['VGG16-128','f1_macro_teste'])} at 128 × 128 and {f(teste.loc['ResNet18-256','f1_macro_teste'])} and {f(teste.loc['VGG16-256','f1_macro_teste'])} at 256 × 256.
Higher resolution improved macro F1 by 1.5 (ResNet18) and 1.6 points (VGG16) at 2.3 and 3.7 times the training time. Hyperparameter search helped the MLPs but barely changed the CNNs; attention modules had an irregular effect. Each configuration was trained once.
<br><b>Keywords:</b> Aerial scene classification. Convolutional neural networks. Multilayer perceptron. Image resolution. NWPU-RESISC45.</p></div>""")

# ---------------------------------------------------------------- 1 introdução
S.append("""<h2>1 INTRODUÇÃO</h2>
<p>Classificar a cena de uma imagem aérea (aeroporto, floresta, porto etc.) é uma tarefa básica de sensoriamento remoto, usada em monitoramento urbano e ambiental. O conjunto NWPU-RESISC45 reúne 31.500 imagens de 45 classes de cena e serve de referência para esse problema (CHENG; HAN; LU, 2017).
Imagens aéreas têm textura, cor e geometria que variam de uma classe para outra, mas também classes visualmente próximas, como deserto e montanha ou rio e floresta.</p>
<p>Duas famílias de redes neurais são candidatas naturais: o perceptron multicamadas (MLP), que recebe os pixels em um vetor e perde a organização espacial, e a rede convolucional (CNN), que aplica filtros compartilhados sobre a imagem e preserva essa organização (LECUN <i>et al</i>., 1998; GOODFELLOW; BENGIO; COURVILLE, 2016).
Entre as CNNs, interessam uma rede com atalhos residuais, a ResNet (HE <i>et al</i>., 2016), e uma pilha simples de convoluções, a VGG (SIMONYAN; ZISSERMAN, 2015). A resolução da entrada é outro fator: imagens maiores trazem mais detalhe, mas aumentam o custo de cada época.</p>
<p>Este trabalho investiga <b>como a arquitetura e a resolução afetam a classificação de dez classes de cenas aéreas e quais ganhos justificam o custo computacional</b>. Os objetivos específicos são: (i) comparar duas MLPs e duas CNNs em 128 × 128; (ii) medir o efeito de passar as mesmas CNNs para 256 × 256;
(iii) relacionar desempenho a custo (parâmetros, tempo e épocas); e (iv) identificar as classes confundidas e o que as curvas indicam sobre subajuste e sobreajuste. As hipóteses são que a CNN supera a MLP com folga e que a resolução maior ajuda mais as classes que dependem de detalhe fino.
Como extensão, ajustou-se um YOLO pré-treinado para classificação, usado como referência de teto.</p>""")

# ---------------------------------------------------------------- 2 metodologia
cl_img = figura("Exemplos das dez classes do recorte do NWPU-RESISC45 (uma imagem aleatória por classe)", "resultados/figuras/eda/eda_1_exemplos_classes.png", f"{AUT}, a partir do NWPU-RESISC45 (CHENG; HAN; LU, 2017)", "78%")
S.append(f"""<h2>2 METODOLOGIA</h2>
<h3>2.1 Dados e partições</h3>
<p>Do conjunto original, mantiveram-se somente as dez classes definidas no projeto (<i>airport</i>, <i>beach</i>, <i>circular_farmland</i>, <i>dense_residential</i>, <i>desert</i>, <i>forest</i>, <i>harbor</i>, <i>mountain</i>, <i>river</i> e <i>storage_tank</i>),
totalizando 7.000 imagens RGB de 256 × 256, 700 por classe, obtidas de um espelho do conjunto no Kaggle (KAGGLE, 2026). A ordem das classes é fixa em todos os modelos, métricas e matrizes. Todas as imagens foram lidas sem erro e têm três canais.</p>
{cl_img}
<p>A divisão em treino, validação e teste (70%, 15% e 15%) foi estratificada por classe, com semente 42 e caminhos ordenados antes do sorteio, resultando em 4.899, 1.050 e 1.051 imagens. Como a verificação por <i>hash</i> MD5 achou seis pares de cópias exatas (todos em <i>airport</i>),
o sorteio foi feito sobre os <i>hashes</i>, de modo que cada par ficou na mesma partição (por isso <i>airport</i> tem 489, 105 e 106 imagens e as demais, 490, 105 e 105). Uma verificação posterior por <i>hash</i> perceptual achou cinco pares de quase-duplicatas entre partições (quatro em <i>beach</i> e um em <i>mountain</i>), que não foram corrigidos e são tratados como limitação.
A mesma divisão foi usada em todos os experimentos. Média e desvio por canal foram calculados só no treino e reaplicados à validação e ao teste, e o aumento de dados atuou somente no treino.</p>
<h3>2.2 Pré-processamento e aumento de dados</h3>
<p>Cada imagem foi convertida para RGB, redimensionada a partir do original (interpolação bilinear) para 128 × 128 ou mantida em 256 × 256, dividida por 255 e normalizada por canal. Nas MLPs, a imagem 128 × 128 × 3 vira um vetor de 49.152 valores; nas CNNs, entra como tensor 3 × <i>R</i> × <i>R</i>.
O aumento de dados das execuções finais é leve: espelhamentos horizontal e vertical e rotações de 0°, 90°, 180° ou 270°, sorteados por imagem.</p>
<h3>2.3 Arquiteturas</h3>
<p>Foram definidas quatro arquiteturas distintas, escritas do zero em PyTorch (PASZKE <i>et al</i>., 2019) e treinadas sem pré-treinamento (Quadro 1). As duas MLPs diferem em profundidade e as duas CNNs, em organização. Nas CNNs, uma média global dos mapas de características precede a camada de saída, de modo que o número de parâmetros é o mesmo em 128 e em 256.
Todas as camadas escondidas usam normalização em lote (IOFFE; SZEGEDY, 2015); as MLPs usam também <i>dropout</i> (SRIVASTAVA <i>et al</i>., 2014).</p>""")
S.append(quadro("Arquiteturas das seis execuções finais", ["Modelo", "Descrição", "Parâmetros", "Hipótese"], [
    ("<b>MLP-A</b>", "49.152 → 512 → 128 → 10; Linear, BatchNorm, ReLU e <i>dropout</i> em cada camada escondida", mi(exp.loc[FINAIS["MLP-A-128"], "parametros"]), "rede mais simples, menor risco de decorar o treino"),
    ("<b>MLP-B</b>", "49.152 → 512 → 256 → 128 → 64 → 10; mesmos blocos", mi(exp.loc[FINAIS["MLP-B-128"], "parametros"]), "mais profundidade combina melhor os pixels, com mais risco de sobreajuste"),
    ("<b>CNN A: ResNet18</b>", "<i>stem</i> 7×7 com <i>pooling</i>, 4 estágios (64, 128, 256 e 512 canais) com 8 blocos residuais de duas convoluções 3×3 e atalho (HE <i>et al</i>., 2016), média global e camada linear", mi(exp.loc[FINAIS["ResNet18-128"], "parametros"]), "atalhos estabilizam o treino com menos parâmetros e operações"),
    ("<b>CNN B: VGG16</b>", "13 convoluções 3×3 com BatchNorm em 5 blocos (64, 128, 256, 512 e 512 canais), cada um com <i>max pooling</i> 2×2 (SIMONYAN; ZISSERMAN, 2015), média global e camada linear", mi(exp.loc[FINAIS["VGG16-128"], "parametros"]), "pilha mais larga extrai mais detalhe das texturas, a custo maior")],
    f"{AUT}, com base em He <i>et al</i>. (2016) e Simonyan e Zisserman (2015)."))
S.append(f"""<h3>2.4 Protocolo de treino</h3>
<p>Todos os modelos usaram entropia cruzada, o otimizador Adam (KINGMA; BA, 2015), limite de 200 épocas, parada antecipada após 10 épocas sem melhora do F1 macro de validação, e guardaram o <i>checkpoint</i> da época de maior F1 macro de validação. A semente foi 42 (com <i>cuDNN</i> determinístico) e o hardware, uma GPU NVIDIA A100 de 40 GB (Google Colab), com PyTorch 2.14.1 e CUDA 13.
As MLPs finais usam os hiperparâmetros da busca descrita na seção 2.6; as CNNs usam valores iniciais fixos, iguais nas duas resoluções, como o projeto exige para isolar o efeito da resolução (Quadro 2). O custo foi medido no laço de treino e validação de cada época, sem o carregamento dos dados.</p>""")
hp = lambda k: exp.loc[FINAIS[k]]
S.append(quadro("Hiperparâmetros das seis execuções finais (todas com aumento leve)", ["Execução", "Taxa de aprendizagem", "<i>Weight decay</i>", "<i>Dropout</i>", "Lote", "Origem dos valores"], [
    ("MLP-A-128", "1,15 × 10<sup>-3</sup>", "7,1 × 10<sup>-6</sup>", "0,3", "128", "busca (Optuna)"), ("MLP-B-128", "2,02 × 10<sup>-4</sup>", "2,0 × 10<sup>-6</sup>", "0,2", "128", "busca (Optuna)"),
    ("ResNet18 e VGG16, 128 e 256", "1 × 10<sup>-4</sup>", "1 × 10<sup>-4</sup>", "–", "64", "valores iniciais da equipe")], f"{AUT} (resultados/configs/ no repositório)."))
S.append(f"""<h3>2.5 Métricas</h3>
<p>A métrica principal é o F1 macro (média do F1 das dez classes, sem ponderar pelo tamanho da classe), usada para escolher <i>checkpoints</i>, parada e hiperparâmetros. Reportam-se também a acurácia, a precisão, o <i>recall</i> e o F1 por classe, com <i>zero_division</i> = 0 (sem ocorrência), a matriz de confusão (reais nas linhas, previstas nas colunas),
a perda e a acurácia por época e o custo (parâmetros, tamanho do modelo salvo, épocas, tempo total e por época). As métricas foram calculadas com a biblioteca <i>scikit-learn</i> (PEDREGOSA <i>et al</i>., 2011). Como o teste tem 1.051 imagens, a incerteza amostral de uma acurácia próxima de 0,95 é de cerca de ±1,2 ponto (intervalo de 95%), e comparações entre pares de modelos
no mesmo teste foram feitas pelo teste exato de McNemar.</p>
<h3>2.6 Busca de hiperparâmetros (fase exploratória)</h3>
<p>Uma busca com o Optuna (AKIBA <i>et al</i>., 2019), com amostrador TPE (BERGSTRA <i>et al</i>., 2011), semente 42 e poda pela mediana, maximizou o F1 macro de validação. Para cada MLP foram 20 tentativas de até 60 épocas, variando taxa de aprendizagem (10<sup>-5</sup> a 3 × 10<sup>-3</sup>), <i>weight decay</i> (10<sup>-6</sup> a 10<sup>-2</sup>), <i>dropout</i> (0,2 a 0,7) e lote (32, 64 ou 128);
para cada CNN (sem atenção), 10 tentativas de até 30 épocas, sem <i>dropout</i>. Essa busca é <b>adicional e separada das seis execuções finais</b>, assim como os outros 108 treinos de CNN e 10 de MLP (variantes com atenção, outros aumentos e outros hiperparâmetros) usados para orientar as escolhas. Os valores das CNNs mudaram entre 128 e 256, por isso não foram usados nas execuções finais.</p>
<h3>2.7 Avaliação no teste e uso de inteligência artificial</h3>
<p>O teste foi avaliado uma única vez, depois de congelar as escolhas, com os <i>checkpoints</i> das seis execuções finais. Antes disso, o mesmo código reproduziu, na validação, o F1 macro registrado no treino de cada <i>checkpoint</i> (diferença máxima de 0,001) e as 7.000 imagens foram conferidas por MD5 contra o inventário original. A avaliação rodou em CPU.
Um assistente de inteligência artificial (Claude Code) apoiou a escrita de código, a execução dos experimentos e a redação; a equipe responde pelas decisões, análises e conclusões. O código, as partições, as configurações, os históricos, as previsões, as métricas e as figuras estão no repositório indicado na primeira página.</p>""")

# ---------------------------------------------------------------- 3 resultados
ordem = ["MLP-A-128", "MLP-B-128", "ResNet18-128", "VGG16-128", "ResNet18-256", "VGG16-256"]
S.append("<h2>3 RESULTADOS</h2><h3>3.1 Desempenho no teste</h3>")
S.append("<p>A Tabela 1 traz o desempenho das seis execuções finais no teste, ao lado do F1 macro de validação que orientou as escolhas.</p>")
S.append(tabela("Desempenho das seis execuções finais no conjunto de teste (1.051 imagens)", ["Execução", "Acurácia", "F1 macro", "Precisão macro", "<i>Recall</i> macro", "Erros", "F1 macro na validação"],
                [(k, f(teste.loc[k, "acuracia_teste"]), f"<b>{f(teste.loc[k, 'f1_macro_teste'])}</b>", f(teste.loc[k, "precisao_macro_teste"]), f(teste.loc[k, "recall_macro_teste"]), ERROS[k], f(teste.loc[k, "f1_macro_validacao"])) for k in ordem],
                f"{AUT}, a partir de resultados/teste/resumo_teste.csv. Avaliação única, uma execução por modelo.", destaque=(5,)))
S.append(f"""<p>As CNNs superam as MLPs em 128 × 128 por 24 a 28 pontos de F1 macro. Entre as MLPs, a MLP-A (F1 {f(teste.loc['MLP-A-128','f1_macro_teste'])}) e a MLP-B ({f(teste.loc['MLP-B-128','f1_macro_teste'])}) não se distinguem (McNemar, <i>p</i> = {pv(P_RES['M'])}); na validação a ordem era inversa (0,700 contra 0,682).
Entre as CNNs, a VGG16 supera a ResNet18 em 128 (<i>p</i> = {pv(P_RES['A128'])}) e em 256 (<i>p</i> = {pv(P_RES['A256'])}). A VGG16-256 teve o maior F1 macro, de validação e de teste ({f(teste.loc['VGG16-256','f1_macro_teste'])}), com {ERROS['VGG16-256']} erros em 1.051 imagens. Nas CNNs, o F1 de teste ficou entre 0,9 ponto abaixo e 0,6 ponto acima do de validação; na MLP-B, 3,8 pontos abaixo.</p>
<h3>3.2 Custo</h3>""")
S.append(tabela("Custo das seis execuções finais (GPU A100, tempo medido no laço de treino e validação)", ["Execução", "Parâmetros", "Modelo (MB)", "Épocas (<i>checkpoint</i>)", "Tempo total (s)", "s por época", "Lote"],
                [(k, mi(hp(k).parametros), f(hp(k).tamanho_modelo_mb, 1), f"{int(hp(k).epocas_executadas)} ({int(hp(k).epoca_checkpoint)})", f"{hp(k).tempo_total_s:.0f}".replace(".", ","), f(hp(k).tempo_medio_epoca_s, 2), int(hp(k).tamanho_lote)) for k in ordem],
                f"{AUT}, a partir de resultados/experimentos.csv. Hardware: NVIDIA A100-SXM4-40GB; PyTorch 2.14.1 com CUDA 13."))
S.append(f"""<p>Subir de 128 para 256 não muda o número de parâmetros, mas multiplica o tempo por época por {f(hp('ResNet18-256').tempo_medio_epoca_s / hp('ResNet18-128').tempo_medio_epoca_s, 1)} na ResNet18 e por {f(hp('VGG16-256').tempo_medio_epoca_s / hp('VGG16-128').tempo_medio_epoca_s, 1)} na VGG16 (tempo total: {f(hp('ResNet18-256').tempo_total_s / hp('ResNet18-128').tempo_total_s, 1)} e {f(hp('VGG16-256').tempo_total_s / hp('VGG16-128').tempo_total_s, 1)} vezes).
A VGG16 custa de {f(hp('VGG16-128').tempo_medio_epoca_s / hp('ResNet18-128').tempo_medio_epoca_s, 1)} a {f(hp('VGG16-256').tempo_medio_epoca_s / hp('ResNet18-256').tempo_medio_epoca_s, 1)} vezes mais por época que a ResNet18, com {round((hp('VGG16-128').parametros / hp('ResNet18-128').parametros - 1) * 100)}% mais parâmetros.</p>""")
S.append(figura("Perda e acurácia de treino e de validação por época das seis execuções finais; a linha tracejada marca o <i>checkpoint</i>", "resultados/figuras/artigo/painel_curvas.png", f"{AUT}, a partir de resultados/historicos/.", "92%"))
S.append("""<h3>3.3 Curvas de aprendizagem</h3>
<p>As curvas (Figura 2) mostram dois padrões. Nas MLPs, a acurácia de treino é baixa até no <i>checkpoint</i> (0,735 na MLP-A e 0,795 na MLP-B), e a perda de validação (0,886 e 0,911) fica acima da de treino (0,773 e 0,613), com lacuna maior na MLP-B: há limite da arquitetura, com sobreajuste crescente na rede mais profunda.
Nas CNNs, a ResNet18-128 sobreajusta (acurácia de treino 0,974 contra 0,913 de validação; perda de 0,085 contra 0,276), e a lacuna cai para cerca de 2 pontos em 256. A VGG16 quase não tem lacuna, provavelmente porque a acurácia de treino é medida com o aumento ligado. Os <i>checkpoints</i> ficaram entre as épocas 42 e 84, bem antes do limite de 200,
e a validação das CNNs oscila de época para época; na ResNet18-128, a perda de validação sobe nas últimas épocas, quando a parada antecipada encerrou o treino.</p>""")
pc = pd.DataFrame({k: pd.read_csv(RES / "metricas_por_classe" / f"{FINAIS[k]}_teste.csv", index_col=0).loc[list(CLASSES), "f1-score"] for k in ordem})
S.append("<h3>3.4 Classes e matrizes de confusão</h3>")
S.append(tabela("F1 por classe no teste das seis execuções finais", ["Classe"] + ordem, [(f"{i + 1} {c}", *[f(v) for v in pc.loc[c]]) for i, c in enumerate(CLASSES)],
                f"{AUT}, a partir de resultados/metricas_por_classe/. O número antes do nome é o índice usado nas matrizes."))
S.append(figura("Matrizes de confusão normalizadas pela classe real no teste (linhas: classe real; colunas: classe prevista; índices como na Tabela 3; células abaixo de 0,10 sem rótulo)", "resultados/figuras/artigo/painel_matrizes.png", f"{AUT}, a partir de resultados/matrizes_confusao/.", "88%"))
S.append("""<p>A classe <i>mountain</i> é a mais difícil para quase todos os modelos (F1 de 0,82 a 0,92 nas CNNs; 0,39 a 0,42 nas MLPs), seguida de <i>river</i> e <i>airport</i>. Nas MLPs, <i>airport</i> e <i>storage_tank</i> se trocam em 18 a 25 imagens por sentido e <i>mountain</i> se mistura com <i>river</i> e <i>forest</i>.
Nas CNNs, os maiores pares são <i>mountain</i> → <i>desert</i> (9 imagens na ResNet18-128 e 4 na VGG16-256) e <i>mountain</i> → <i>river</i> (5 a 8 nas outras três CNNs). A hipótese levantada na exploração, de que <i>beach</i> e <i>river</i> se confundiriam, não se confirmou (no máximo três imagens por par de classes em cada modelo).</p>""")
S.append("""<h3>3.5 Resolução, otimização e atenção</h3>""")
S.append(f"""<p><b>Resolução.</b> Em 256 × 256, o F1 macro de teste subiu 1,5 ponto na ResNet18 ({f(teste.loc['ResNet18-128','f1_macro_teste'])} → {f(teste.loc['ResNet18-256','f1_macro_teste'])}) e 1,6 ponto na VGG16 ({f(teste.loc['VGG16-128','f1_macro_teste'])} → {f(teste.loc['VGG16-256','f1_macro_teste'])}); os erros caíram de {ERROS['ResNet18-128']} para {ERROS['ResNet18-256']} e de {ERROS['VGG16-128']} para {ERROS['VGG16-256']}.
O teste de McNemar indica diferença distinguível na VGG16 (<i>p</i> = {pv(P_RES['V'])}), mas não na ResNet18 (<i>p</i> = {pv(P_RES['R'])}). Na validação os ganhos eram de 2,9 e 0,8 ponto: a conclusão de que a resolução ajuda se mantém, mas qual rede ganha mais mudou, o que mostra o limite de um treino por configuração.</p>""")
sem = []
for nm, a, b in [("MLP-A-128", "MLP-A-128_aug_preliminar", "MLP-A-128_aug_opt_preliminar"), ("MLP-B-128", "MLP-B-128_aug_preliminar", "MLP-B-128_aug_opt_preliminar"),
                 ("ResNet18-128", "ResNet18-128_preliminar", "ResNet18-128_opt_preliminar"), ("ResNet18-256", "ResNet18-256_preliminar", "ResNet18-256_opt_preliminar"),
                 ("VGG16-128", "VGG16-128_preliminar", "VGG16-128_opt_preliminar"), ("VGG16-256", "VGG16-256_preliminar", "VGG16-256_opt_preliminar")]:
    d = exp.loc[b, "f1_macro_validacao"] - exp.loc[a, "f1_macro_validacao"]
    sem.append((nm, f(exp.loc[a, "f1_macro_validacao"]), f(exp.loc[b, "f1_macro_validacao"]), (pt(d) if abs(d) >= 0.0005 else "0,0") + " pt"))
S.append(tabela("F1 macro de validação sem e com os hiperparâmetros da busca (aumento leve nas duas colunas)", ["Modelo", "Valores iniciais", "Valores da busca", "Diferença"], sem,
                f"{AUT}, a partir de resultados/experimentos.csv (treinos exploratórios)."))
att = pd.read_csv(RES / "figuras" / "resumo" / "atencao_efeito.csv")
ar = att.set_index(["familia", "variante"])
S.append(f"""<p><b>Otimização.</b> A busca melhorou muito as MLPs (+3,4 e +9,8 pontos) e quase não mudou as CNNs (de −0,7 a +0,3 ponto; Tabela 4). As MLPs são sensíveis a taxa de aprendizagem, <i>weight decay</i> e <i>dropout</i> (a busca preferiu menos <i>dropout</i>, 0,3 e 0,2, em vez de 0,5, e <i>weight decay</i> menor), enquanto os valores iniciais das CNNs já eram adequados à normalização em lote e ao Adam.
O aumento de dados foi o fator de maior efeito nas MLPs (+10,1 e +7,2 pontos de validação, de sem aumento para o leve).</p>
<p><b>Atenção (exploratório).</b> Módulos SE (HU; SHEN; SUN, 2018) e CBAM (WOO <i>et al</i>., 2018), isolados e juntos, foram acrescentados às duas CNNs (+0,5% a +1,6% de parâmetros) e comparados com a rede sem atenção em 12 pares (duas resoluções, duas rodadas de hiperparâmetros e três receitas de aumento). Na VGG16 não houve ganho (SE: {pt(ar.loc[('VGG16', 'SE'), 'efeito_medio'])} ponto em média; CBAM: {pt(ar.loc[('VGG16', 'CBAM'), 'efeito_medio'])}; SE + CBAM: {pt(ar.loc[('VGG16', 'SE + CBAM'), 'efeito_medio'])}).
Na ResNet18 o efeito médio foi positivo ({pt(ar.loc[('ResNet18', 'SE'), 'efeito_medio'])} a {pt(ar.loc[('ResNet18', 'SE + CBAM'), 'efeito_medio'])} ponto), mas instável: de {pt(att[att.familia == 'ResNet18'].pior.min())} a {pt(att[att.familia == 'ResNet18'].melhor.max())} pontos entre pares, e o tempo por época da VGG16-256 sobe de 14,3 s para até 22,3 s.
Por isso as execuções finais não usam atenção.</p>""")
S.append("<h3>3.6 Análise dos erros</h3>")
S.append(figura(f"Seis erros de teste de maior confiança do modelo de maior F1 macro de validação (VGG16-256); título: classe real e classe prevista (confiança)", "resultados/figuras/artigo/painel_erros.png", f"{AUT}, a partir de resultados/teste/erros_modelo_referencia.csv e do NWPU-RESISC45.", "80%"))
S.append(f"""<p>A VGG16-256 errou {ERROS['VGG16-256']} das 1.051 imagens de teste (4,4%). Entre os seis erros de maior confiança (Figura 4), alguns são ambíguos até para um observador: em (c), uma baía com barcos junto à mata (real <i>forest</i>, prevista <i>harbor</i>); em (b), um píer com barcos pequenos (real <i>harbor</i>, prevista <i>beach</i>); em (a), um aeroporto com pistas e áreas curvas (prevista <i>circular_farmland</i>);
em (d), relevo árido de aspecto desértico (real <i>mountain</i>). Esta leitura visual é dos autores e não incluiu a checagem do rótulo original de cada imagem, de modo que parte desses erros pode refletir ruído de rótulo.</p>
<h3>3.7 Extensão: YOLO pré-treinado</h3>""")
y = pd.read_json(RES / "yolo" / "yolo_cls_256_teste_resumo.json", typ="series")
ys = pd.read_json(RES / "yolo" / "yolo_cls_256_resumo.json", typ="series")
vg = hp("VGG16-256")
S.append(tabela("YOLO pré-treinado e a CNN obrigatória de maior F1 macro de validação (VGG16-256)", ["", "VGG16-256 (do zero)", "YOLO26n-cls-256 (pré-treinado)"], [
    ("F1 macro e acurácia no teste", f"{f(teste.loc['VGG16-256','f1_macro_teste'])} / {f(teste.loc['VGG16-256','acuracia_teste'])}", f"<b>{f(y['f1_macro_teste'])} / {f(y['acuracia_teste'])}</b>"),
    ("Erros no teste (de 1.051)", ERROS["VGG16-256"], int(round((1 - y['acuracia_teste']) * 1051))), ("Parâmetros", mi(vg.parametros), mi(ys["parametros"])), ("Modelo salvo (MB)", f(vg.tamanho_modelo_mb, 1), f(ys["tamanho_modelo_mb"], 1)),
    ("Épocas (<i>checkpoint</i>)", f"{int(vg.epocas_executadas)} ({int(vg.epoca_checkpoint)})", f"{int(ys['epocas_executadas'])} ({int(ys['epoca_melhor_acuracia'])})"), ("Tempo total (s) / por época (s)", f"{vg.tempo_total_s:.0f} / {f(vg.tempo_medio_epoca_s, 2)}", f"{ys['tempo_total_s']:.0f} / {f(ys['tempo_medio_epoca_s'], 2)}")],
    f"{AUT}, a partir de resultados/yolo/ e resultados/experimentos.csv. YOLO: Ultralytics 8.4.216 (JOCHER; QIU; CHAURASIA, 2023), 256 × 256, até 50 épocas, lote 32."))
S.append("""<p>O YOLO26n-cls, ajustado a partir de pesos pré-treinados no ImageNet (DENG <i>et al</i>., 2009), com as mesmas partições e a mesma avaliação única, obteve F1 macro de 0,980 no teste, 2,4 pontos acima da VGG16-256, com 9,5 vezes menos parâmetros e 3,3 vezes menos tempo. A comparação não isola a arquitetura:
ele difere das CNNs do projeto no pré-treinamento, no otimizador, no aumento (RandAugment, HSV, translação, escala e apagamento) e na normalização. Seus 21 erros concentram-se em <i>dense_residential</i> → <i>harbor</i> (5 imagens) e <i>mountain</i> → <i>desert</i> (3).</p>""")

# ---------------------------------------------------------------- 4 discussão
S.append(f"""<h2>4 DISCUSSÃO</h2>
<p><b>MLP-A/B e CNN-A/B em 128 × 128.</b> A diferença de arquitetura entre MLP e CNN pesa muito mais que qualquer ajuste dentro da família: as CNNs ficam 24 a 28 pontos acima das MLPs. A MLP trata a imagem como um vetor e depende de cor e textura médias, o que explica a confusão entre <i>airport</i> e <i>storage_tank</i> e a baixa acurácia até no treino.
A profundidade extra da MLP-B não ajudou de forma consistente: a ordem entre A e B se inverteu entre validação e teste, e a diferença no teste não é significativa (<i>p</i> = {pv(P_RES['M'])}). Já a VGG16 superou a ResNet18 em 128 (+2,0 pontos de F1, <i>p</i> = {pv(P_RES['A128'])}), a um custo 3,4 vezes maior por época.</p>
<p><b>Efeito da resolução.</b> Em 256 × 256 as duas CNNs melhoraram (+1,5 e +1,6 pontos) e reduziram os erros em 18% (ResNet18) e 28% (VGG16), com o mesmo número de parâmetros. O ganho é compatível com a ideia de que detalhes finos (pistas, tanques, formas de relevo) se perdem ao reduzir a imagem: no teste, o F1 de <i>airport</i> subiu 5,9 pontos na ResNet18 e 3,4 na VGG16, e os maiores ganhos seguintes foram <i>desert</i> (+4,4) e <i>storage_tank</i> (+3,8) na ResNet18 e <i>mountain</i> (+4,5) e <i>river</i> (+2,9) na VGG16.
Como o intervalo de 95% de cada acurácia é de ±1,2 a ±1,6 ponto e a diferença é distinguível só na VGG16, tratamos o efeito como positivo, mas de tamanho incerto.</p>
<p><b>Os ganhos compensam o custo?</b> Depende do uso. A ResNet18-256 (F1 {f(teste.loc['ResNet18-256','f1_macro_teste'])}, {hp('ResNet18-256').tempo_total_s:.0f} s) alcança praticamente o desempenho da VGG16-128 ({f(teste.loc['VGG16-128','f1_macro_teste'])}, {hp('VGG16-128').tempo_total_s:.0f} s) em menos tempo, sendo a opção mais econômica de nível intermediário (diferença não significativa, McNemar <i>p</i> = 0,625).
A VGG16-256 é a mais precisa, mas custa 3,7 vezes o tempo da VGG16-128 por 1,6 ponto a mais. Como o custo absoluto é baixo (cerca de 13 minutos de treino), a resolução maior compensa quando o erro é caro; para triagem ou uso em dispositivos limitados, a VGG16-128 ou a ResNet18-256 bastam.</p>
<p><b>Classes confundidas e aspectos visuais.</b> <i>Mountain</i>, <i>river</i> e <i>airport</i> concentram os erros. Como possível explicação, montanhas áridas e desertos compartilham textura e cor de solo exposto, e o relevo só se distingue pelo padrão de sombras; rios sob copa de árvores se parecem com mata; superfícies pavimentadas extensas e tanques isolados lembram partes de aeroportos.
<i>Forest</i>, <i>harbor</i>, <i>circular_farmland</i> e <i>dense_residential</i>, com geometria ou textura marcante, têm F1 alto nas CNNs.</p>
<p><b>Subajuste e sobreajuste.</b> As MLPs mostram limite de capacidade de representação (acurácia de treino baixa) combinado a sobreajuste na MLP-B; a ResNet18-128 sobreajusta, e a resolução maior reduz a lacuna; a VGG16 generaliza bem sob aumento leve. A parada antecipada atuou bem antes de 200 épocas em todos os treinos.</p>
<p><b>Limites de generalização.</b> Os resultados descrevem apenas estas partições do NWPU-RESISC45 e não foram testados em outras regiões, sensores, estações ou ângulos de captura. Cada configuração foi treinada uma vez, sem medir variação entre sementes; a escolha pela validação foi otimista nas MLPs (queda de 3,8 pontos no teste da MLP-B);
há cinco pares de quase-duplicatas entre partições; a busca de hiperparâmetros foi pequena (3 a 4 tentativas concluídas por busca nas CNNs); e parte dos erros pode ser ruído de rótulo. A comparação com o YOLO descreve condições distintas e não prova superioridade de arquitetura.</p>
<h2>5 CONCLUSÃO</h2>
<p>Em dez classes de cenas aéreas, a arquitetura foi o fator de maior efeito: as CNNs ficaram 24 a 28 pontos de F1 macro acima das MLPs em 128 × 128 (0,919 e 0,940 contra 0,678 e 0,662). Elevar a resolução para 256 × 256 melhorou as duas CNNs em 1,5 e 1,6 ponto, com 2,3 e 3,7 vezes o tempo de treino, e foi distinguível só na VGG16. A VGG16-256 foi o melhor modelo obrigatório (F1 macro de 0,956 no teste).
A busca de hiperparâmetros ajudou as MLPs e não as CNNs, e os mecanismos de atenção não trouxeram ganho consistente. Os erros concentram-se em <i>mountain</i>, <i>river</i> e <i>airport</i>, classes que dependem de relevo, forma alongada e detalhe fino. O YOLO pré-treinado (bônus) atingiu 0,980 no teste, o que reforça o peso do pré-treinamento.
Como trabalhos futuros, propõem-se repetir os treinos com várias sementes, corrigir as quase-duplicatas, ampliar a busca de hiperparâmetros e verificar os rótulos dos erros de maior confiança.</p>""")

# ---------------------------------------------------------------- referências
REFS = [
    "AKIBA, T. <i>et al</i>. Optuna: a next-generation hyperparameter optimization framework. In: ACM SIGKDD INTERNATIONAL CONFERENCE ON KNOWLEDGE DISCOVERY &amp; DATA MINING, 25., 2019, Anchorage. <b>Proceedings</b> [...]. New York: ACM, 2019. p. 2623–2631.",
    "BERGSTRA, J. <i>et al</i>. Algorithms for hyper-parameter optimization. In: NEURAL INFORMATION PROCESSING SYSTEMS, 24., 2011, Granada. <b>Advances in neural information processing systems</b> [...]. Red Hook: Curran Associates, 2011. p. 2546–2554.",
    "CHENG, G.; HAN, J.; LU, X. Remote sensing image scene classification: benchmark and state of the art. <b>Proceedings of the IEEE</b>, [<i>s. l.</i>], v. 105, n. 10, p. 1865–1883, 2017.",
    "DENG, J. <i>et al</i>. ImageNet: a large-scale hierarchical image database. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2009, Miami. <b>Proceedings</b> [...]. Piscataway: IEEE, 2009. p. 248–255.",
    "GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. <b>Deep learning</b>. Cambridge: MIT Press, 2016.",
    "HE, K. <i>et al</i>. Deep residual learning for image recognition. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2016, Las Vegas. <b>Proceedings</b> [...]. Piscataway: IEEE, 2016. p. 770–778.",
    "HU, J.; SHEN, L.; SUN, G. Squeeze-and-excitation networks. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2018, Salt Lake City. <b>Proceedings</b> [...]. Piscataway: IEEE, 2018. p. 7132–7141.",
    "IOFFE, S.; SZEGEDY, C. Batch normalization: accelerating deep network training by reducing internal covariate shift. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 32., 2015, Lille. <b>Proceedings</b> [...]. [<i>S. l.</i>]: PMLR, 2015. p. 448–456.",
    "JOCHER, G.; QIU, J.; CHAURASIA, A. <b>Ultralytics YOLO</b>. Versão 8.4.216. [<i>S. l.</i>]: Ultralytics, 2023. Disponível em: https://github.com/ultralytics/ultralytics. Acesso em: 29 nov. 2026.",
    "KAGGLE. <b>NWPU-RESISC45</b>: espelho do conjunto de dados (usuário aqibrehmanpirzada). [<i>S. l.</i>]: Kaggle, 2026. Disponível em: https://www.kaggle.com/datasets/aqibrehmanpirzada/nwpuresisc45. Acesso em: 29 nov. 2026.",
    "KINGMA, D. P.; BA, J. Adam: a method for stochastic optimization. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 3., 2015, San Diego. <b>Proceedings</b> [...]. [<i>S. l.</i>]: ICLR, 2015.",
    "LECUN, Y. <i>et al</i>. Gradient-based learning applied to document recognition. <b>Proceedings of the IEEE</b>, [<i>s. l.</i>], v. 86, n. 11, p. 2278–2324, 1998.",
    "PASZKE, A. <i>et al</i>. PyTorch: an imperative style, high-performance deep learning library. In: NEURAL INFORMATION PROCESSING SYSTEMS, 33., 2019, Vancouver. <b>Advances in neural information processing systems</b> [...]. Red Hook: Curran Associates, 2019. p. 8024–8035.",
    "PEDREGOSA, F. <i>et al</i>. Scikit-learn: machine learning in Python. <b>Journal of Machine Learning Research</b>, [<i>s. l.</i>], v. 12, p. 2825–2830, 2011.",
    "SIMONYAN, K.; ZISSERMAN, A. Very deep convolutional networks for large-scale image recognition. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 3., 2015, San Diego. <b>Proceedings</b> [...]. [<i>S. l.</i>]: ICLR, 2015.",
    "SRIVASTAVA, N. <i>et al</i>. Dropout: a simple way to prevent neural networks from overfitting. <b>Journal of Machine Learning Research</b>, [<i>s. l.</i>], v. 15, n. 56, p. 1929–1958, 2014.",
    "WOO, S. <i>et al</i>. CBAM: convolutional block attention module. In: EUROPEAN CONFERENCE ON COMPUTER VISION, 15., 2018, Munique. <b>Proceedings</b> [...]. Cham: Springer, 2018. p. 3–19.",
]
S.append("<h2 class='ref'>REFERÊNCIAS</h2>" + "".join(f"<p class='r'>{r}</p>" for r in REFS))

CSS = """
@page { size: A4; margin: 3cm 2cm 2cm 3cm; @top-right { content: counter(page); font: 10pt 'Liberation Serif', 'Times New Roman', serif } }
* { box-sizing: border-box; margin: 0; padding: 0 }
html, body { font-family: 'Liberation Serif', 'Times New Roman', Times, serif; font-size: 11pt; line-height: 1.22; color: #000; text-align: justify; hyphens: auto; -webkit-print-color-adjust: exact; print-color-adjust: exact }
p { margin: 0 0 5pt; text-indent: 1.25cm }
.cab h1 { font-size: 13pt; text-align: center; margin: 0 0 8pt; line-height: 1.2 }
.aut { text-indent: 0; text-align: right; font-size: 11pt; margin-bottom: 3pt } .afil { text-indent: 0; text-align: right; font-size: 9.5pt; margin-bottom: 8pt }
.resumo { margin: 4pt 0 6pt; font-size: 10pt; line-height: 1.18; text-align: justify } .resumo p { text-indent: 0; margin-bottom: 3pt } .resumo .abs { font-size: 9.5pt }
h2 { font-size: 11pt; font-weight: bold; margin: 9pt 0 4pt; break-after: avoid; text-align: left } h2.ref { margin-top: 10pt }
h3 { font-size: 11pt; font-weight: bold; margin: 6pt 0 3pt; break-after: avoid; text-align: left }
.bloco { margin: 5pt 0 6pt; break-inside: avoid; text-indent: 0 }
.leg { font-size: 10pt; text-align: center; text-indent: 0; font-weight: normal; margin: 0 0 2pt; line-height: 1.15 } .fonte { font-size: 9pt; text-indent: 0; text-align: center; margin: 2pt 0 0; line-height: 1.1 }
.fig img { display: block; margin: 0 auto; max-width: 100% }
table { border-collapse: collapse; width: 100%; font-size: 9pt; line-height: 1.12; text-align: center }
table.tab { border-top: 1.2pt solid #000; border-bottom: 1.2pt solid #000 } table.tab th { border-bottom: 0.8pt solid #000; padding: 2pt 3pt; font-weight: bold } table.tab td { padding: 1.5pt 3pt }
table.tab tr.d td { font-weight: bold }
table.qd, table.qd th, table.qd td { border: 0.8pt solid #000 } table.qd th { padding: 2pt 3pt } table.qd td { padding: 2pt 3pt; text-align: left; vertical-align: top } table.qd td:nth-child(3) { text-align: center }
.r { text-indent: 0; text-align: left; font-size: 10pt; line-height: 1.15; margin-bottom: 5pt }
sup { font-size: 7pt; line-height: 0 }
"""
HTML = f"<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'><title>Classificação de cenas aéreas com MLP e CNN</title><style>{CSS}</style></head><body>{''.join(S)}</body></html>"


def main():
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        raise SystemExit("Chrome/Chromium não encontrado para imprimir o PDF")
    with tempfile.TemporaryDirectory() as d:
        html = Path(d) / "artigo.html"
        html.write_text(HTML, encoding="utf-8")
        SAIDA.parent.mkdir(exist_ok=True)
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--allow-file-access-from-files", "--no-pdf-header-footer",
                        f"--print-to-pdf={SAIDA}", html.as_uri()], check=True, capture_output=True, timeout=180)
    print("PDF:", SAIDA)


if __name__ == "__main__":
    main()
