"""
testar_geradores.py — verifica os geradores de generators.py antes de um run

    python verifications/testar_geradores.py                      # todos os Ollama
    python verifications/testar_geradores.py gemma4-26b deepseek-r1
    python verifications/testar_geradores.py --url http://172.20.10.15:11434

Para cada gerador: pergunta com ~4000 tokens de contexto (o orçamento real)
e a resposta escondida no fim. Mostra a resposta, os tokens, o tempo e se
houve raciocínio (think) separado da resposta.
"""
import os
import sys
import argparse

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

p = argparse.ArgumentParser()
p.add_argument("geradores", nargs="*", help="chaves de GERADORES (omissão: todos os Ollama)")
p.add_argument("--url", help="sobrepõe OLLAMA_GEN_URL")
args = p.parse_args()
if args.url:
    os.environ["OLLAMA_GEN_URL"] = args.url

from config import SYSTEM_PROMPT, contar_tokens, CONTEXT_BUDGET_TOKENS   # noqa: E402
from generators import GERADORES, gerar                                  # noqa: E402

# Contexto ≈ orçamento: texto de enchimento + o facto pedido no fim
# (no fim é o caso mais difícil para contextos longos).
ENCHIMENTO = ("Artigo {n}.º — As entidades referidas no presente diploma ficam obrigadas a "
              "comunicar à autoridade competente, no prazo legalmente previsto, todas as "
              "alterações relevantes aos elementos constantes do respetivo registo. ")
FACTO = ("--- FONTE (Portaria 999/2026) ---\nArtigo 7.º — O prazo para apresentação de "
         "candidaturas ao programa Vale Verde é de 45 dias úteis a contar da publicação.")
blocos, n = [], 1
while contar_tokens("\n".join(blocos)) < CONTEXT_BUDGET_TOKENS - 200:
    blocos.append(ENCHIMENTO.format(n=n))
    n += 1
contexto = "--- FONTE (Decreto-Lei 1/2026) ---\n" + "".join(blocos) + "\n\n" + FACTO
pergunta = "Qual é o prazo para apresentar candidaturas ao programa Vale Verde?"
user = f"CONTEXTO LEGAL:\n{contexto}\n\nPERGUNTA: {pergunta}"
print(f"Contexto: {contar_tokens(contexto)} tokens (contador do orçamento)\n")

chaves = args.geradores or [k for k, s in GERADORES.items() if s.provider == "ollama"]
for chave in chaves:
    spec = GERADORES[chave]
    print(f"=== {chave}  ({spec.provider} / {spec.modelo})")
    try:
        r = gerar(spec, SYSTEM_PROMPT, user)
    except SystemExit as e:
        print(f"  {e}\n")
        continue
    ok = "45" in r["resposta"]
    vel = r["tokens_saida"] / r["tempo_geracao_s"] if r["tempo_geracao_s"] else 0
    print(f"  Resposta: {r['resposta']}")
    print(f"  Correta: {'sim' if ok else 'NÃO'} | tempo {r['tempo_geracao_s']:.1f}s "
          f"| tokens in {r['tokens_entrada']} / out {r['tokens_saida']} (~{vel:.0f} tok/s) "
          f"| fim={r['fim']}")
    if r["raciocinio"]:
        print(f"  Raciocínio: {len(r['raciocinio'])} chars (guardado à parte, não vai para o juiz)")
    print()
