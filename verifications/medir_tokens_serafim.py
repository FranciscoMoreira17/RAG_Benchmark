"""
medir_tokens_serafim.py — Quantas unidades passam a janela do Serafim?
=====================================================================
Conta, com o tokenizador do Serafim (PORTULAN/serafim-335m-...-ir), quantos
textos de cada condição excedem 128 tokens (janela de treino do modelo) e
512 tokens (janela usada no benchmark, limite do BERT).

Unidades medidas (as mesmas que cada *_multi vetoriza):
  - langchain : RecursiveCharacterTextSplitter 1000/200 (rag_langchainMulti)
  - ULS       : dre_segmentador.segmentar_corpus, por ramo (bloco/artigo/janela)
  - overlap   : janelas de 1200 chars, passo 1020, mín. 40 (rag_overlapMulti)

Só carrega o tokenizador — não carrega o modelo, não usa GPU, não toca no Qdrant.

    python verifications/medir_tokens_serafim.py
    python verifications/medir_tokens_serafim.py --n 500     # amostra
"""
import argparse
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELO = "PORTULAN/serafim-335m-portuguese-pt-sentence-encoder-ir"
JANELAS = (128, 512)
SEED = 42

# Cópia dos parâmetros/algoritmo de rag_overlapMulti.segmentar_cego.
# (Importar o módulo carregaria config ⇒ E5 + cliente Qdrant.)
OVL_JANELA, OVL_PASSO, OVL_MIN = 1200, 1020, 40
# Parâmetros de rag_langchainMulti.
LC_CHUNK, LC_OVERLAP = 1000, 200


def janelas_overlap(texto: str) -> list[str]:
    segs, i = [], 0
    while i < len(texto):
        j = texto[i:i + OVL_JANELA].strip()
        if len(j) >= OVL_MIN:
            segs.append(j)
        i += OVL_PASSO
    if not segs and texto.strip():
        segs = [texto.strip()]
    return segs


def percentil(s: list[int], p: int) -> int:
    return s[min(len(s) - 1, int(p / 100 * len(s)))]


def linha(nome: str, vals: list[int]) -> None:
    if not vals:
        print(f"  {nome:<18} (vazio)")
        return
    s = sorted(vals)
    acima = "  ".join(
        f">{w}: {sum(v > w for v in s):>6} ({sum(v > w for v in s) / len(s):>4.0%})"
        for w in JANELAS
    )
    print(f"  {nome:<18} n={len(s):>6}  med={percentil(s, 50):>5}  "
          f"p90={percentil(s, 90):>5}  p99={percentil(s, 99):>6}  "
          f"max={s[-1]:>7}  |  {acima}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="amostra de documentos")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from dre_loader import carregar_corpus_dre
    from dre_segmentador import segmentar_corpus

    print(f"A carregar tokenizador {MODELO}...")
    tok = AutoTokenizer.from_pretrained(MODELO)

    def n_tok(t: str) -> int:
        return len(tok(t, add_special_tokens=True, truncation=False)["input_ids"])

    docs = carregar_corpus_dre(relatorio=False)
    if args.n:
        docs = random.Random(SEED).sample(docs, min(args.n, len(docs)))
    print(f"Documentos: {len(docs)}\n")

    # langchain
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=LC_CHUNK, chunk_overlap=LC_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    lc = [n_tok(c) for d in docs for c in splitter.split_text(d["texto"])]

    # ULS por ramo
    segs, _ = segmentar_corpus(docs)
    uls = defaultdict(list)
    for s in segs:
        n = n_tok(s["texto"])
        uls["total"].append(n)
        uls[s.get("nivel_segmentacao", "?")].append(n)

    # overlap
    ovl = [n_tok(j) for d in docs for j in janelas_overlap(d["texto"])]

    print("=== Tokens (Serafim) por unidade vetorizada ===")
    linha("documento inteiro", [n_tok(d["texto"]) for d in docs])
    linha("langchain", lc)
    linha("ULS (total)", uls.pop("total"))
    for ramo, vals in sorted(uls.items()):
        linha(f"  ULS/{ramo}", vals)
    linha("overlap", ovl)
    print("\nNota: com max_seq 512 o sentence-transformers trunca o que passa de 512.")


if __name__ == "__main__":
    main()
