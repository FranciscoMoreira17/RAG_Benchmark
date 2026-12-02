# Estudo 3 — Análise dos resultados (Estudo3.xlsx)

> Notas de leitura para retomar o trabalho em sessões futuras. Fonte: folha `comparacao` de
> `Estudo3.xlsx` (gerada por `avaliacao.py --comparar`). Também verifiquei os JSON de avaliação
> da pasta. **Versão 2 (2026-11-30):** as condições estrutural foram corridas de novo com
> `top_k = 100`, como as restantes (ficheiros `estrutural-qwen-*_20261130_*`). A versão anterior
> tinha `top_k = 5` e uma curva hit@k inválida (ver §1).
> **Só há dados de retrieval.** As secções 5, 5b e 6 e `tokens_ctx` estão vazias. `n_exec = 1`.
> Ver também `../Estudo1/Estudo1.md` e `../Estudo2/Estudo2.md`.

## 0. Pergunta do estudo e desenho

**Unidade de indexação e representação do segmento**, sempre com Qwen3-Embedding-0.6B (janela
2048). Pergunta: qual a melhor granularidade (documento inteiro, artigos ou "maior unidade que
cabe") e se acrescentar contexto ao segmento (cabeçalho do diploma, frontmatter, grafo de
citações) ajuda.

| Condição | O que é |
|---|---|
| `documento-qwen-*` | **Sem segmentação**: 1 ponto = 1 documento. O denso é truncado a 2048 tokens; o BM25 vê o documento inteiro. |
| `UnitLevelSegmentationQwen-*` | ULS "orig": segmentação estrutural DRE, sem teto (é a mesma corrida dos Estudos 1 e 2). |
| `ULSQwenV2-*` | ULS v2 (`dre_segmentador_v2`): **a maior unidade estrutural que cabe na janela**. É o documento inteiro se couber; senão grupos de artigos; senão divide pela numeração interna. Nos ramos 2 e 3 cada segmento leva um **cabeçalho do diploma** no texto embebido e no BM25. Teto 2048. |
| `estrutural-qwen-enriquecido` | Segmentação estrutural + **frontmatter por regex** (tipo/número/data, entidade, assunto) prefixado ao texto, ao estilo do Contextual Retrieval mas sem LLM. Só híbrido. |
| `estrutural-qwen-enriquecido_grafo` | O anterior + **expansão por grafo de citações** (até 3 diplomas citados). |

Os três primeiros correm em denso / esparso / hibrido (RRF, prefetch 50).

Pares a priori (tabela 9): ULS vs documento e V2 vs ULS em cada modo; V2-h vs documento-h;
estrutural-enriquecido vs ULS-h. **O grafo não foi testado contra o enriquecido** (e não faz
sentido testá-lo no retrieval, ver §3.5).

## 1. Notas metodológicas

- **A nova corrida com top_k = 100 resolveu a comparabilidade.** A curva hit@k do estrutural
  passou a ser real (0.63 / 0.77 / 0.82 / 0.89 / 0.91) e o `docs_distintos_min` passou de 1 para
  6.
- **O hit@5 não mudou** (0.82 com top_k 5 e com top_k 100); o MRR passou de 0.704 para 0.709. A
  "desvantagem" do top_k = 5 que a v1 deste ficheiro previa era, na prática, irrelevante para o
  hit@5.
- **No retrieval, o grafo é neutro por construção.** `_montar(..., intercalar=False)`, usado por
  `recuperar()`, põe as expansões **depois** de todos os resultados híbridos. Com top_k 100 ficam
  na posição 101 ou depois e nunca entram no top-k de documentos. O grafo só mexe no
  `responder()` (`intercalar=True`), ou seja, **na geração**.
  - Enriquecido e grafo diferem só em 2 perguntas (ID_042 e ID_113), que trocam o 1.º e o 2.º
    lugar **em sentidos opostos**. É ruído de execução (empates no RRF ou variação numérica),
    não um efeito do grafo. Dá uma ideia da variabilidade entre corridas: ±0.005 no MRR.
- Mantém-se: `context_budget_tokens` é 4096 no estrutural e 6000 na ULS-Qwen. Não afeta o
  retrieval, mas vai afetar a geração e convém igualar antes de a correr.
- O campo `embedding` do `config` diz "intfloat/multilingual-e5-small" em **todas** as condições
  (snapshot global de `config.py`). O embedder real vê-se em `collection` (todas `*_qwen`).

## 2. Tabela-resumo (original, n=100)

hit@5 / MRR / nDCG@5 (hit@20 entre parênteses):

| Unidade | denso | esparso | hibrido |
|---|---|---|---|
| documento | 0.72 / .603 / .632 (.87) | **0.73** / .630 / .655 (.85) | 0.81 / .693 / .722 (.91) |
| ULS orig | 0.72 / .608 / .636 (.88) | 0.81 / .698 / .726 (.88) | 0.82 / .701 / .731 (.91) |
| ULS v2 (+cabeçalho) | 0.72 / .599 / .629 (.84) | 0.79 / .700 / .722 (.87) | **0.83** / .702 / .734 (**.92**) |
| estrutural enriquecido | — | — | 0.82 / **.709** / **.737** (.91) |
| estrutural + grafo | — | — | 0.82 / .704 / .733 (.91) |

**Tudo o que é híbrido está em 0.81 a 0.83 de hit@5 e 0.693 a 0.709 de MRR, dentro do IC
(±0.08). Neste estudo não há vencedor.** Nominalmente: o estrutural-enriquecido tem o melhor
MRR/nDCG e o V2-h o melhor hit@5 e hit@20, mas as diferenças são de 1 a 2 perguntas.

## 3. Conclusões principais

### 3.1 A unidade de indexação quase não importa no denso nem no híbrido
- **Denso**: documento = ULS = V2 = 0.72, com 1 / 1 e 2 / 2 perguntas discordantes, p = 1.
  - A previsão a priori era que o documento inteiro saísse pior, porque o truncamento a 2048
    tokens corta os articulados. **No subconjunto original não aconteceu.** A maioria dos
    documentos do conjunto deve caber (ou ter a informação relevante) nos primeiros 2048 tokens.
  - A previsão **confirma-se no articulado** (§4.1).
- **Híbrido**: 0.81 / 0.82 / 0.83, p = 1 em todos os pares.

### 3.2 No BM25 a unidade conta: o documento inteiro perde
- documento-esparso 0.73 vs ULS-esparso 0.81: 12 / 4 discordantes, p = 0.077 sem correção, Holm
  0.61. Δ MRR +0.068 (p 0.011 sem correção, Holm 0.086). **É a maior diferença do estudo, mas não
  é significativa com Holm.**
- A queda está toda no **factual** (0.82 vs 0.92; factual|facil 0.76 vs 0.96). Em documentos
  longos, a normalização de comprimento do BM25 dilui os termos raros (identificadores).
- O híbrido compensa: o documento passa de 0.73 (esparso) e 0.72 (denso) para **0.81**. Os dois
  ramos são complementares quando ambos são medíocres.

### 3.3 V2 com cabeçalho ≈ ULS orig no original
- Denso 0.72 = 0.72; esparso 0.79 vs 0.81 (1 / 3); híbrido 0.83 vs 0.82 (2 / 1). Tudo p ≥ 0.6.
- O V2-h tem o **melhor hit@5 nominal (0.83) e o melhor hit@20 (0.92)**.
- O cabeçalho ajuda o BM25 no factual (V2 esparso: factual 0.94, factual|facil **1.00**) e
  prejudica no semântico (0.64 vs 0.70). O saldo é nulo no original; ganha no articulado (§4.1).
- `docs_distintos_min` no híbrido: V2 30, ULS orig 13. Os segmentos do V2 são maiores, por isso
  há menos concentração em vários pedaços do mesmo documento, o que é bom para a diversidade de
  candidatos na geração.

### 3.4 Enriquecimento por frontmatter ≈ ULS-híbrido
- Com o top_k igualado: 0.82 vs 0.82, **2 / 2**, p = 1; Δ MRR +0.008 (p 0.73), Δ nDCG +0.006.
- Por tipo: factual 0.92 = 0.92 (MRR 0.844 vs 0.835); semântica 0.72 = 0.72 (MRR 0.574 vs
  0.567). A vantagem semântica que a v1 deste ficheiro sugeria (MRR 0.587) **desapareceu**: era
  ruído da corrida antiga.
- ⇒ **No retrieval, o frontmatter não acrescenta nada mensurável à segmentação estrutural.** É
  coerente com o V2: os dois mecanismos de "contexto no segmento" (cabeçalho e frontmatter) dão
  ganhos nulos no original e ganhos pequenos e não significativos no articulado.
- Uma explicação plausível é que o BM25 e o Qwen já captam o tipo, o número e a entidade a partir
  do próprio texto do diploma. O prefixo é redundante para encontrar o *documento*. Pode ainda ter
  valor na geração, porque dá ao LLM a identificação do diploma em cada pedaço.

### 3.5 Grafo de citações: não é avaliável no retrieval
- Pelo motivo de §1, os números do `_grafo` são os do enriquecido mais ruído. **Não reportar o
  grafo como "sem efeito"**: reportar que *não é mensurável por métricas de retrieval ao nível do
  documento-alvo*, e que o efeito tem de ser avaliado na geração (contexto com os diplomas
  citados) ou com uma métrica que conte os documentos citados como relevantes.

## 4. Cortes por estrato

### 4.1 Subconjunto articulado (n=30): é aqui que as unidades se distinguem
| | denso | esparso | hibrido |
|---|---|---|---|
| documento | **0.63** (MRR .575) | 0.80 (.642) | 0.83 (.731) |
| ULS orig | 0.83 (.757) | 0.77 (**.577**) | 0.80 (.672) |
| ULS v2 | 0.77 (.686) | **0.87** (.736) | 0.83 (.739) |
| estrutural enriq. | — | — | **0.87** (.747), hit@10 **0.97** |
| estrutural + grafo | — | — | 0.87 (.764) |

- **O truncamento do documento penaliza o denso nos articulados**: ULS-denso 0.83 vs
  documento-denso 0.63, 7 / 1, p = 0.07; Δ MRR +0.18 (p 0.040 sem correção), Holm 0.28. É a
  previsão principal do estudo, na direção certa, mas sem potência com n=30.
- **O cabeçalho do V2 resolve o problema do BM25 nos articulados**: V2-esparso MRR 0.736 vs
  ULS-esparso 0.577 (Δ +0.16, p 0.028 sem correção, Holm 0.22); hit@1 de 0.47 para 0.63.
- **O enriquecido é o melhor híbrido no articulado**: 0.87 vs 0.80 do ULS-h (2 / 0, p 0.5),
  Δ MRR +0.075 (p 0.25). O sinal é o mesmo do V2 (contexto do diploma ajuda nos articulados),
  mas continua sem significância.
- Nada é significativo depois de Holm.

### 4.2 Tipo
- Factual: máximo 0.94 (V2 esparso e híbrido). O documento fica sistematicamente mais baixo
  (0.82 em denso e esparso, 0.90 no híbrido). O enriquecido fica em 0.92, com o melhor MRR
  factual entre os híbridos (0.844).
- Semântica: **0.72 é o teto**, atingido por todas as condições híbridas e pelo estrutural.
  Nenhuma representação o ultrapassa.

### 4.3 Camada
- Repete-se o padrão dos estudos anteriores: os densos dão dificil ≥ facil (documento-denso 0.78
  vs 0.66). O documento-hibrido é o caso mais extremo: **0.88 vs 0.74**, e 0.84 vs 0.60 em
  semântica|dificil vs semântica|facil.
- O esparso V2 tem dificil < facil (0.74 vs 0.84), como o BM25 nos outros estudos. O enriquecido
  fica igual nas duas camadas (0.82 / 0.82).
- Continua a suspeita de que a "camada" mede dificuldade **lexical** (Estudo1.md §3.2).

### 4.4 Curva hit@k
- Teto em k=20: 0.84 a 0.92. Melhor V2-h (0.92); depois ULS-h, documento-h e estrutural (0.91).
- O estrutural é o melhor em k=10 (0.89, empatado com documento-h; ULS-h 0.88).
- documento-esparso tem o pior teto (0.85) e V2-denso o pior teto denso (0.84).

## 5. Testes emparelhados (resumo)
- **Nenhum par é significativo em nenhum subconjunto** depois de Holm (todos os p_holm ≥ 0.086).
- Efeitos com p < 0.05 **sem correção** (indicações, não resultados):
  - original: ULS-esparso > documento-esparso, MRR (p 0.011) e nDCG (p 0.012);
  - articulado: ULS-denso > documento-denso, MRR (p 0.040) e nDCG (p 0.035);
  - articulado: V2-esparso > ULS-esparso, MRR (p 0.028) e nDCG (p 0.031);
  - total: ULS-denso > documento-denso, MRR (p 0.023) e nDCG (p 0.026).
- estrutural-enriquecido vs ULS-h: original 2/2 (p 1), articulado 2/0 (p 0.5), total 4/2
  (p 0.69). Nulo.
- Conclusão estatística: **no retrieval de documentos com Qwen + híbrido, nem a unidade de
  indexação nem o enriquecimento do segmento fazem diferença.** Os efeitos só aparecem nos modos
  isolados e nos articulados, com amostras pequenas.

## 6. Custo / execução
- 130 perguntas por condição, 0 erros, sem geração.
- Latência de retrieval: estrutural 0.33 s e grafo 0.38 s (top_k 100; as consultas extra do grafo
  somam cerca de 0.05 s); restantes entre 0.12 e 0.22 s. Tudo é interativo e há ruído de máquina
  (ver estudos anteriores).
- Não medido mas relevante: o **documento** tem o índice mais barato (1 ponto por documento), o
  V2 fica no meio e a ULS orig e o estrutural geram mais segmentos. Com o desempenho híbrido
  empatado, os critérios de escolha passam a ser o custo de indexação e o **comprimento e a
  qualidade do contexto na geração**.

## 7. Próximos passos
1. **Correr a geração.** É o único sítio onde o grafo pode mostrar efeito e onde o
   cabeçalho/frontmatter (identificação do diploma em cada pedaço) pode ajudar o LLM. Igualar
   antes o `context_budget_tokens` (4096 vs 6000).
2. Acrescentar aos pares: enriquecido vs V2-h (são duas formas de "contexto no segmento") e,
   já na geração, grafo vs enriquecido.
3. Aumentar o subconjunto articulado. É onde estão todos os efeitos de unidade e de contexto, e
   n=30 não tem potência.
4. Para escolher a configuração base do resto da tese: com o retrieval empatado, V2-h ou
   estrutural-enriquecido. O V2 tem os segmentos maiores e mais diversidade de documentos; o
   estrutural permite o grafo. A decisão deve vir da geração.

## 8. Frase-síntese para a tese
> Com o Qwen3-Embedding e retrieval híbrido, a unidade de indexação (documento inteiro,
> segmentação estrutural ou a maior unidade que cabe na janela) e o enriquecimento do segmento
> com metadados (cabeçalho ou frontmatter extraído por regex) não alteram de forma significativa
> o retrieval ao nível do documento (hit@5 0.81 a 0.83, MRR 0.69 a 0.71). As diferenças aparecem
> só nos modos isolados: o BM25 sobre documentos inteiros perde ~8 pontos nas perguntas factuais,
> e o denso sobre documentos truncados perde ~20 pontos nos articulados. A fusão híbrida compensa
> ambas. A expansão por grafo de citações atua sobre o contexto de geração e não é mensurável por
> métricas de retrieval.
