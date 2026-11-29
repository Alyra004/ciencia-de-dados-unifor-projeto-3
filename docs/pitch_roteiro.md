# Roteiro do pitch (20 minutos)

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
