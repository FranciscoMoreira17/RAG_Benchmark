# Estudo 1 — Análise dos resultados (Estudo1.xlsx)

> Notas de leitura para retomar o trabalho em sessões futuras. Fonte: folha `comparacao` de
> `Estudo1.xlsx` (gerada por `avaliacao.py --comparar`), estado a 2026-11-30.
> **Só há dados de retrieval.** As secções 5, 5b e 6 (juiz LLM e métricas clássicas) estão vazias,
> e `tokens_ctx` também. Todas as condições têm `n_exec = 1`, por isso `hit@5_sd_exec = 0` não
> significa nada.

## 0. O que foi comparado

Unidade avaliada = **documento** (guid). k = 5. Há 130 perguntas: **original** (100, a base das
tabelas 1–4) e **articulado** (30, tabela 8). As originais dividem-se em `tipo`
(factual/lookup vs semantica, 50/50) e em `camada` (facil vs dificil, 50/50), o que dá células
de 25 perguntas.

24 condições = 4 pipelines × embedders × modo de retrieval:

| Pipeline | Chunking | Modos | Embedders |
|---|---|---|---|
| UnitLevelSegmentation (ULS) | segmentação por unidades do DRE (E5 e Serafim com teto de 512; a variante Qwen "orig" sem teto) | denso / esparso / hibrido | E5, Qwen, Serafim |
| overlap | janela fixa de 1200 chars com overlap, sem olhar à estrutura | denso / esparso / hibrido | E5, Qwen, Serafim |
| langchain | RecursiveCharacterTextSplitter 1000/200 | só denso | E5, Qwen, Serafim |
| llamaindex | SentenceSplitter 1024 **tokens**/200 | só denso | E5, Qwen, Serafim |

- E5 = `intfloat/multilingual-e5-small` (384d, 512 tok). Nos nomes das condições não tem sufixo.
- Qwen = `Qwen/Qwen3-Embedding-0.6B` (1024d).
- Serafim = `PORTULAN/serafim-335m-portuguese-pt-sentence-encoder-ir` (1024d), **afinado a 128
  tokens** e aqui usado com `max_seq = 512`.
- Esparso = BM25 (`Qdrant/bm25`, português, IDF no Qdrant). Hibrido = RRF entre denso e BM25,
  com prefetch de 50 por ramo.
- Nota sobre nomes: ULS-E5 aparece como `UnitLevelSegmentation-<modo>`, ULS-Qwen como
  `UnitLevelSegmentationQwen-<modo>` e ULS-Serafim como `UnitLevelSegmentation-serafim-<modo>`.

## 1. Tabela-resumo (subconjunto original, n=100)

hit@5 / MRR:

| Pipeline | E5 | Serafim | Qwen |
|---|---|---|---|
| ULS denso | 0.51 / .384 | 0.41 / .320 | **0.72 / .608** |
| ULS esparso | 0.80 / .696 | 0.80 / .701 | 0.81 / .698 |
| ULS hibrido | 0.74 / .639 | 0.76 / .627 | **0.82 / .701** ← melhor global |
| overlap denso | 0.37 / .297 | 0.45 / .360 | 0.64 / .545 |
| overlap esparso | 0.76 / .689 | 0.75 / .682 | 0.76 / .684 |
| overlap hibrido | 0.73 / .581 | 0.75 / .615 | 0.79 / .657 |
| langchain (denso) | 0.36 / .303 | 0.46 / .382 | 0.63 / .543 |
| llamaindex (denso) | 0.47 / .356 | 0.39 / .323 | 0.69 / .580 |

Os IC95 do hit@5 têm cerca de ±0.08–0.10 de largura (n=100). Diferenças abaixo de ~0.08 quase
nunca são significativas sozinhas.

## 2. Conclusões principais

### 2.1 O BM25 é o baseline a bater, e é muito forte
- O esparso fica em 0.75–0.81 de hit@5 com qualquer chunking e ganha a **todos** os densos,
  incluindo o Qwen (0.72).
- Em factual/lookup chega a **0.92** (MRR ≈ 0.86). O corpus DRE está cheio de identificadores
  (números, entidades, NIPC), e é aí que a correspondência exata manda.
- Mesmo nas perguntas **semantica** o BM25 (0.58–0.70) ganha aos densos E5/Serafim (0.28–0.42) e
  empata ou ganha ao Qwen denso (0.50–0.60). Ou as perguntas "semânticas" ainda partilham muito
  vocabulário com o documento, ou os embedders pequenos lidam mal com texto jurídico longo.
- Como o BM25 não depende do embedder, as linhas "esparso" de E5/Serafim/Qwen deviam ser iguais.
  Diferem em ±0.01 (1 pergunta) e um pouco no MRR. No overlap o chunking é idêntico (1200 chars),
  por isso isto é **ruído de desempate/ordem**. No ULS-Qwen a segmentação é outra (sem teto).
  Não interpretar estas diferenças.

### 2.2 O híbrido só ajuda quando o denso é bom
- **Denso fraco (E5, Serafim): o híbrido fica abaixo do esparso.** ULS-E5 0.74 vs 0.80,
  overlap-E5 0.73 vs 0.76. O RRF mistura ruído e baixa sobretudo o **hit@1 e o MRR**
  (overlap-E5: hit@1 0.47 vs 0.64; MRR 0.58 vs 0.69).
- **Denso forte (Qwen): o híbrido ≈ esparso, com um ganho pequeno.** ULS 0.82 vs 0.81 (McNemar
  p=1), overlap 0.79 vs 0.76.
- Para a tese: o híbrido é o modo mais **robusto** com o Qwen (o melhor ou quase em todos os
  cortes), mas não há evidência de que bata o BM25 puro. O que se pode defender com dados é que
  *o retrieval semântico não acrescenta valor significativo ao BM25 neste corpus, ao nível do
  hit@5*. O ganho do híbrido aparece no **semântico** (ULS-Qwen: 0.72 vs 0.70 do esparso;
  overlap-Qwen: 0.68 vs 0.60) e no hit@20 (0.91, o máximo).
- `docs_distintos_min` é muito baixo nos híbridos (overlap: 5–7; ULS: 13–16), contra 24–39 no
  esparso. A fusão concentra o ranking em poucos documentos (vários chunks do mesmo doc ocupam
  as posições). Vale a pena ver se isto prejudica os candidatos para a geração.

### 2.3 O embedder pesa mais do que o chunking ou o framework
- **O Qwen domina no denso**, em todos os pipelines (+0.17 a +0.31 de hit@5 sobre E5/Serafim).
  É a única diferença sistematicamente significativa com Holm (ver §4).
- Média do hit@5 denso nos 4 pipelines: E5 0.43, Serafim 0.43, Qwen 0.67. **No agregado o
  Serafim não é melhor do que o E5**, apesar de ser maior (335M vs 118M) e específico para PT.
- Mas há um padrão claro **Serafim vs E5 que depende do tamanho do chunk**:
  - chunks curtos (langchain 1000 chars: 0.46 vs 0.36; overlap 1200 chars: 0.45 vs 0.37) → o
    **Serafim ganha**;
  - chunks longos (ULS até 512 tok: 0.41 vs 0.51; llamaindex 1024 tok: 0.39 vs 0.47) → o
    **Serafim perde**.
  - Hipótese: o Serafim foi afinado a 128 tokens. Alargar a janela para 512 não o ensina a
    representar textos longos. Para testar: Serafim com `max_seq` 128/256 e chunks mais curtos.
    O Serafim 900M já está registado em `embedders.py`, mas não entra neste estudo.
- O Serafim tem o mesmo problema do E5: no híbrido, o seu ramo denso não acrescenta nada ao BM25
  (0.76 / 0.75 vs 0.80 / 0.75).

### 2.4 Chunking: ULS ≥ overlap, mas sem significância
- Com o mesmo embedder e o mesmo modo, o ULS ganha ao overlap em quase tudo: denso Qwen 0.72 vs
  0.64, E5 0.51 vs 0.37; esparso 0.80 vs 0.76; híbrido Qwen 0.82 vs 0.79. A exceção é o Serafim
  denso (0.41 vs 0.45; ver §2.3).
- Nos testes, nenhuma comparação ULS vs overlap passa Holm. O caso mais forte é o denso Qwen:
  McNemar p=0.057, MRR p=0.037 sem correção, Holm 0.22–0.40.
- No subconjunto articulado a diferença desaparece ou inverte-se (overlap-Qwen-híbrido 0.87 vs
  ULS 0.80, n=30).

### 2.5 Frameworks "nativas" (LangChain, LlamaIndex) ficam atrás
- Só têm modo denso e ficam abaixo do ULS do mesmo embedder. Com Qwen: langchain 0.63 e
  llamaindex 0.69, contra 0.72 no ULS denso e 0.82 no ULS híbrido.
- **Significativo com Holm:** ULSQwen-hibrido > langchain-qwen (p_holm 0.0034) e ULSQwen-esparso
  > langchain-qwen (p_holm 0.014). O LlamaIndex não foi testado.
- O LlamaIndex fica à frente do LangChain com E5 e Qwen, mas atrás com o Serafim, o que é
  coerente com o problema dos chunks longos de §2.3.

## 3. Cortes por estrato

### 3.1 Tipo (factual/lookup vs semantica)
- Todas as condições acertam mais em factual. Melhor factual: os esparsos (0.92). Melhor
  semântica: **ULSQwen-hibrido 0.72**, seguido de ULSQwen-esparso 0.70 e dos ULS esparsos 0.68.
- Os densos fracos ficam quase iguais nos dois tipos (Serafim-ULS 0.42/0.40), ou seja, falham
  por igual. O E5 cai muito no semântico (overlap-denso 0.28, langchain 0.26).

### 3.2 Camada (facil vs dificil) — padrão estranho, a investigar
- Com o **E5 denso**, "dificil" < "facil", como se espera (ULS 0.46 vs 0.56; langchain 0.24 vs
  0.48; overlap 0.28 vs 0.46).
- Com **Serafim e Qwen denso**, o "dificil" sai **melhor** (Serafim-ULS 0.48 vs 0.34; Qwen-ULS
  0.76 vs 0.68; langchain-qwen 0.66 vs 0.60).
- O esparso quase não se mexe (0.82 vs 0.78; overlap 0.76/0.76).
- Leitura: a etiqueta "camada" parece medir **dificuldade lexical** (menos sobreposição de
  termos, por exemplo paráfrase), não dificuldade real. Isso prejudica o E5 e quase não toca nos
  outros. Convém rever como a camada foi atribuída no dataset antes de dizer na tese que mede
  dificuldade.
- Tipo × camada (n=25): overlap-Qwen-híbrido chega a hit@5 = 1.00 em factual/facil. O
  "semantica|dificil" é onde o híbrido Qwen mais se afasta (0.76 vs 0.68 do esparso).

### 3.3 Curva hit@k (original)
- Os esparsos saturam em ~0.88 em k=20. O melhor teto é ULSQwen-hibrido com **0.91**.
- Logo, **~9–12% das perguntas não aparecem no top-20 em nenhuma condição**. Vale a pena listar
  essas perguntas: podem ser problemas do dataset (alvo errado, documento em falta) e não do
  retrieval.
- E5 denso no overlap: 0.47 em k=20, ou seja, mais de metade das perguntas nunca encontra o
  documento. É o pior caso do estudo.
- Do k=5 ao k=20 o esparso ganha ~+0.08 e o Qwen denso +0.16. O denso tem a resposta mais em
  baixo no ranking: um reranker sobre o top-20 denso ou híbrido seria a extensão natural.

### 3.4 Subconjunto articulado (n=30, tabela 8)
- **Aqui o denso fica perto ou acima do esparso**:
  - ULSQwen-denso: hit@1 0.73, hit@5 0.83, MRR 0.757, o melhor MRR do articulado;
  - esparsos: hit@1 ≈ 0.47, hit@5 ≈ 0.77, mas hit@20 = 1.00.
  - O BM25 encontra sempre o documento, mas coloca-o mal no ranking.
- Todos os densos melhoram muito do original para o articulado (overlap-E5 0.37 → 0.63; ULS-E5
  0.51 → 0.67).
- O híbrido ULS-Qwen baixa o MRR face ao denso puro (Δ −0.084, p 0.042 sem correção, Holm 0.46).
- Com n=30 nada é significativo. Serve como indicação de que **o tipo de pergunta muda o
  vencedor** (lexical → BM25; estrutura/artigo → denso).
- Total (130) = mistura ponderada. Só é informativo.

## 4. Testes emparelhados (tabela 9; Holm por subconjunto)

**Significativos no original** (coluna `signif_hit`, McNemar com Holm < 0.05):

| A vs B | hit@5 | A✓B✗ / B✓A✗ | p_holm McNemar |
|---|---|---|---|
| ULSQwen-denso vs ULS-E5-denso | 0.72 vs 0.51 | 25 / 4 | 0.0012 |
| ULSQwen-denso vs ULS-Serafim-denso | 0.72 vs 0.41 | 33 / 2 | <0.001 |
| ULSQwen-hibrido vs langchain-qwen | 0.82 vs 0.63 | 23 / 4 | 0.0034 |
| ULSQwen-esparso vs langchain-qwen | 0.81 vs 0.63 | 24 / 6 | 0.014 |

**Significativos só nas métricas de ranking** (a coluna `signif_hit` diz "não", mas o MRR/nDCG
com Holm < 0.05). Merece ser referido:
- ULSQwen-hibrido vs ULSQwen-denso: hit Holm 0.057, MRR Holm **0.011**, nDCG Holm **0.0022**.
- ULSQwen-hibrido vs ULS-E5-hibrido: nDCG Holm **0.037** (hit Holm 0.0625, 8/0 discordantes,
  quase lá).
- ULSQwen-hibrido vs ULS-Serafim-hibrido: nDCG Holm **0.022**; no total, nDCG Holm 0.043.

**Não significativos** (não afirmar diferenças):
- híbrido vs esparso (Qwen): 3/2 discordantes, p=1;
- ULS vs overlap, em qualquer modo;
- Serafim vs E5 (denso 12/22, p_holm 0.61; híbrido 5/3, p=1);
- todos os testes do articulado (n=30).

**Total (130):** só os mesmos quatro "sim" do original (Qwen-denso vs E5/Serafim e ULSQwen vs
langchain-qwen).

Lacunas nos pares definidos a priori: não há testes de Serafim fora do ULS, de llamaindex, nem
de esparso vs denso com E5/Serafim. Esta última comparação daria significância evidente e
sustentaria a afirmação "o BM25 ganha ao denso fraco".

## 5. Custo / execução
- 130 perguntas por condição, 0 erros.
- Latência de retrieval entre 0.056 e 0.244 s, toda desprezável. O Qwen é ~2× mais lento do que
  o E5 por causa do embedding da query.
- Há ruído claro: o esparso não usa o embedder e mesmo assim varia entre 0.078 e 0.186 s
  consoante a corrida. **Não usar a latência como resultado.** No máximo serve para dizer que
  todas cabem em tempo interativo.
- `lat_geracao_s = 0` e `tokens_ctx` vazio: as corridas foram só de retrieval.

## 6. O que falta / próximos passos sugeridos
1. **Geração** (juiz LLM: faithfulness, relevancy, correctness) e métricas clássicas: todas
   vazias.
2. Listar as ~10% de perguntas falhadas no top-20 por todas as condições e rever o dataset.
3. Rever a definição de `camada` (§3.2).
4. Serafim com janela curta (128/256) para confirmar a hipótese do comprimento do chunk; e
   eventualmente o Serafim 900M.
5. Acrescentar aos pares a priori: esparso vs denso (E5), ULS-Serafim vs overlap-Serafim e
   llamaindex-qwen vs ULS-Qwen.
6. Reranker sobre o top-20 (o hit@20 do híbrido Qwen é 0.91 e o hit@5 é 0.82: há margem).
7. `n_exec = 1`: o retrieval é determinístico, por isso chega para o retrieval. A geração vai
   precisar de repetições.

## 7. Frase-síntese para a tese
> No corpus DRE, o BM25 sozinho (hit@5 ≈ 0.80) supera todos os recuperadores densos testados,
> incluindo o melhor (Qwen3-0.6B, 0.72). A fusão híbrida só iguala ou ultrapassa ligeiramente o
> BM25 quando o embedder denso é forte, e sem significância no hit@5. Com embedders mais fracos
> (E5-small, Serafim-335M) chega a degradar o ranking. A escolha do embedder é o único fator com
> efeito estatisticamente significativo e consistente. A segmentação por unidades (ULS) tende a
> superar o chunking fixo e as frameworks nativas, mas só a diferença face ao LangChain é
> significativa.
