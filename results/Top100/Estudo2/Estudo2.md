# Estudo 2 — Análise dos resultados (Estudo2.xlsx)

> Notas de leitura para retomar o trabalho em sessões futuras. Fonte: folha `comparacao` de
> `Estudo2.xlsx` (gerada por `avaliacao.py --comparar`), estado a 2026-11-30.
> **Só há dados de retrieval.** As secções 5, 5b e 6 (juiz LLM e métricas clássicas) e
> `tokens_ctx` estão vazias. `n_exec = 1` em tudo. Ver também `../Estudo1/Estudo1.md`: 9 das 12
> condições são as mesmas corridas do Estudo 1 (mesmos ficheiros JSON), por isso os números
> coincidem.

## 0. Pergunta do estudo e desenho

**Isolar o efeito do embedder dentro da ULS, separando "capacidade do modelo" de "janela de
contexto".** No Estudo 1 o Qwen ganhava ao E5, mas a comparação não era justa: o Qwen "orig"
corria com `max_seq` 2048 e segmentação **sem teto**, e o E5 tinha 512.

Condições (todas ULS, cada uma em denso / esparso / hibrido; BM25 = `Qdrant/bm25` PT; híbrido =
RRF, prefetch 50):

| Rótulo | Embedder | Janela / segmentação |
|---|---|---|
| `UnitLevelSegmentation-*` | E5-small (384d) | 512, segmentos com teto de 512 |
| `UnitLevelSegmentation-serafim-*` | Serafim-335M-IR (1024d) | 512 (o modelo foi afinado a 128), teto de 512 |
| `UnitLevelSegmentationQwen-*` ("orig") | Qwen3-Embedding-0.6B (1024d) | max_seq 2048, segmentação **sem teto** |
| `UnitLevelSegmentationQwen512-*` | Qwen3-Embedding-0.6B | max_seq 512, segmentos com teto de 512 (`TETO_TOKENS = 512`) |

Pares a priori (tabela 9, **só denso**):
1. Qwen512 vs E5 → capacidade, com a mesma janela.
2. Qwen orig vs Qwen512 → janela.
3. Qwen512 vs Serafim → capacidade a 512 (controlo).
4. Serafim vs E5 → os dois modelos a 512.

⚠️ O par "janela" (orig vs 512) muda **duas coisas ao mesmo tempo**: o `max_seq` do embedder e
a segmentação (com ou sem teto). O que se mede é "configuração longa vs curta", não a janela
isolada. O teto de 512 é medido com o tokenizer de cada embedder, por isso os segmentos de E5,
Serafim e Qwen512 também não são exatamente iguais. Isso explica as diferenças mínimas entre as
linhas esparso.

## 1. Tabela-resumo (original, n=100)

hit@5 / MRR / nDCG@5:

| Embedder | denso | esparso | hibrido |
|---|---|---|---|
| E5 (512) | 0.51 / .384 / .416 | 0.80 / .696 / .722 | 0.74 / .639 / .664 |
| Serafim (512) | 0.41 / .320 / .342 | 0.80 / .701 / .726 | 0.76 / .627 / .660 |
| Qwen orig (2048) | **0.72** / .608 / .636 | 0.81 / .698 / .726 | 0.82 / .701 / .731 |
| Qwen512 | 0.70 / **.614** / .636 | 0.81 / .693 / .722 | **0.82 / .720 / .746** |

**ULS-Qwen512-hibrido é a melhor condição ao nível do ranking em todos os estudos até agora**:
MRR 0.720, nDCG@5 0.746, hit@1 0.65 e hit@3 0.79, os valores mais altos. O hit@5 (0.82) é igual
ao do Qwen orig.

## 2. Conclusões principais

### 2.1 Capacidade: o Qwen ganha mesmo com a janela igual (significativo)
- Qwen512-denso vs E5-denso: **0.70 vs 0.51**, 23 / 4 discordantes, p_holm = 0.0009 (MRR e nDCG
  Holm 0.0004). Também é significativo no total (130).
- Qwen512-denso vs Serafim-denso: **0.70 vs 0.41**, 33 / 4, p_holm < 0.001.
- ⇒ **A vantagem do Qwen vem do modelo, não da janela de 2048.** Responde à objeção que o
  Estudo 1 deixava em aberto.

### 2.2 Janela: 2048 / sem teto vs 512 não faz diferença
- Qwen orig vs Qwen512 (denso): 0.72 vs 0.70, só **4 / 2** discordantes, p = 0.69. Δ MRR −0.006
  e Δ nDCG +0.0006, nulos.
- O Qwen orig fica um pouco melhor nas posições fundas (hit@10 0.82 vs 0.76; hit@20 0.88 vs
  0.85) e o Qwen512 um pouco melhor no topo (hit@1 0.56 vs 0.54). Não foi testado e tem pouca
  expressão.
- No **híbrido** o Qwen512 é ligeiramente melhor (MRR +0.019, hit@1 +0.03). Não está nos pares a
  priori, portanto não se pode afirmar.
- ⇒ **Recomendação prática: usar Qwen a 512.** O desempenho é igual, os segmentos são comparáveis
  aos dos outros embedders (desenho mais limpo) e o custo de indexação é menor. Se o Estudo 3 e
  seguintes usarem a ULS-Qwen, o Qwen512 é a base mais defensável.
  - Nota de custo: a latência do Qwen512 (0.146 a 0.194 s) até sai *maior* do que a do orig, mas
    a latência tem ruído (ver §5) e não serve de argumento.

### 2.3 Serafim vs E5 a 512: não há diferença significativa e a tendência favorece o E5
- 0.41 vs 0.51, 12 / 22, p_holm 0.24 (original); 0.47 vs 0.55 no total, p_holm 0.31.
- Com a janela igualada, o Serafim (3× maior, específico para PT) **não ganha** ao E5-small na
  ULS. É coerente com a hipótese do Estudo 1: o Serafim foi afinado a 128 tokens e os segmentos
  ULS chegam a 512, e aí ele degrada-se. **Este estudo não testa a hipótese**, porque não há
  nenhuma condição Serafim a 128/256.
- O controlo "Qwen512 vs Serafim" é o maior efeito do estudo (+0.29). Mas, pela mesma razão, não
  é uma comparação de capacidade "a 512" equivalente à do E5: o Serafim está a trabalhar fora do
  regime em que foi afinado.

### 2.4 Esparso e híbrido (descritivo, sem testes)
- Esparso: 0.80 a 0.81 em todas as variantes. Como esperado, não depende do embedder; as
  diferenças vêm da segmentação e de empates.
- Híbrido: segue a qualidade do denso. Com E5/Serafim fica **abaixo** do esparso (0.74 / 0.76 vs
  0.80) e com Qwen (orig ou 512) fica ligeiramente acima (0.82). É o mesmo padrão do Estudo 1.
- Em factual/lookup, o Qwen512-hibrido chega a **0.94** (MRR 0.865), acima do esparso (0.92), e a
  **1.00** em factual|facil (MRR 0.93).

## 3. Cortes por estrato

### 3.1 Tipo
| | factual hit@5 | semantica hit@5 |
|---|---|---|
| E5 denso | 0.64 | 0.38 |
| Serafim denso | 0.42 | 0.40 |
| Qwen orig denso | 0.84 | 0.60 |
| Qwen512 denso | 0.82 | 0.58 |
| esparso (todos) | 0.92 | 0.68 a 0.70 |
| Qwen orig hibrido | 0.92 | **0.72** |
| Qwen512 hibrido | **0.94** | 0.70 |

- O Serafim é praticamente igual nos dois tipos e fraco em ambos. No factual fica muito abaixo do
  E5 (0.42 vs 0.64), e é aí que perde a comparação global. No semântico empata (0.40 vs 0.38).
  Leitura possível: o Serafim não "agarra" identificadores ou números quando o segmento é longo.

### 3.2 Camada
- Repete-se o padrão estranho do Estudo 1: E5 denso dificil < facil (0.46 vs 0.56); Serafim
  (0.48 vs 0.34), Qwen orig (0.76 vs 0.68) e Qwen512 (0.72 vs 0.68) têm dificil ≥ facil.
- Esparso: 0.82 a 0.84 vs 0.78, quase estável.
- Mantém-se a suspeita de que a "camada" mede dificuldade **lexical**. Ver Estudo1.md §3.2.

### 3.3 Curva hit@k
- Teto em k=20: 0.88 a 0.91 em todas as condições fortes. Continuam a existir cerca de 10% de
  perguntas que ninguém encontra.
- Denso E5 0.68 e Serafim 0.65 em k=20: a diferença face ao Qwen (0.85 a 0.88) não é só de
  ordenação, também é de recall profundo.

### 3.4 Articulado (n=30)
- Todos os densos sobem muito em relação ao original: E5 0.67, Serafim 0.67, Qwen512 0.80,
  Qwen orig **0.83** (MRR 0.757, o melhor do articulado).
- O esparso tem hit@20 = 1.00, mas hit@1 é só 0.47.
- Qwen512-hibrido no articulado: hit@1 0.63, MRR 0.706. Ao contrário do Qwen orig, aqui o
  híbrido quase não perde para o denso (Qwen orig: 0.672 híbrido vs 0.757 denso).
- Nenhum teste é significativo no articulado (Qwen512 vs E5: 6 / 2, p_holm 0.875). n é pequeno
  demais.

## 4. Testes emparelhados (resumo)

| Subconj. | Par | hit@5 | discord. | p_holm hit / MRR / nDCG | Sig. |
|---|---|---|---|---|---|
| original | Qwen512-d vs E5-d | .70 vs .51 | 23/4 | .0009 / .0004 / .0004 | **sim** |
| original | Qwen-d vs Qwen512-d | .72 vs .70 | 4/2 | .69 / .81 / .98 | não |
| original | Qwen512-d vs Serafim-d | .70 vs .41 | 33/4 | <.001 / .0004 / .0004 | **sim** |
| original | Serafim-d vs E5-d | .41 vs .51 | 12/22 | .24 / .31 / .24 | não |
| articulado | (4 pares) | — | — | todos ≥ .40 | não |
| total | Qwen512-d vs E5-d | .72 vs .55 | 29/6 | .0004 em todas | **sim** |
| total | Qwen512-d vs Serafim-d | .72 vs .47 | 38/5 | <.001 / .0004 / .0004 | **sim** |
| total | Qwen-d vs Qwen512-d | .75 vs .72 | 5/2 | .45 / .81 / .60 | não |
| total | Serafim-d vs E5-d | .47 vs .55 | 15/25 | .31 / .40 / .30 | não |

Os resultados são limpos e coerentes: **capacidade sim, janela não, Serafim ≈ E5 (ou pior)**.

## 5. Custo / execução
- 130 perguntas por condição, 0 erros, sem geração (`lat_geracao_s = 0`).
- Latência de retrieval entre 0.066 (E5) e 0.194 s. O esparso varia entre 0.078 e 0.194 s
  conforme a corrida, embora não use o embedder: é **ruído de máquina, não um resultado**.

## 6. Lacunas e próximos passos
1. Não houve testes no **híbrido** (Qwen512-h vs Qwen-h, e Qwen512-h vs esparso). Se o Qwen512
   passar a ser a configuração base, convém acrescentar estes pares.
2. Para separar a janela da segmentação: Qwen com max_seq 2048 **e** segmentos com teto de 512
   (ou o contrário).
3. Serafim a 128 ou 256 tokens, com segmentos mais curtos, para testar a hipótese de §2.3.
   Eventualmente o Serafim-900M.
4. Geração e juiz LLM continuam por fazer.

## 7. Frase-síntese para a tese
> Com a janela de contexto igualada a 512 tokens, o Qwen3-Embedding-0.6B mantém uma vantagem
> grande e significativa sobre o E5-small (hit@5 0.70 vs 0.51, p_Holm < 0.001) e sobre o
> Serafim-335M (0.41). Alargar a janela para 2048 tokens sem teto de segmentação não traz ganho
> mensurável (0.72 vs 0.70, p = 0.69). O efeito vem da capacidade do modelo, não da janela.
> O Serafim, apesar de ser específico para o português, não supera o E5 nesta configuração de
> segmentos longos.
