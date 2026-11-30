"""
generators.py — Registo dos modelos geradores (LLM que escreve a resposta)
=========================================================================
Cada entrada de GERADORES pode ser escolhida na CLI:

    python runner.py --framework uls_multi --embedder qwen --gerador gemma4-26b

Para acrescentar um gerador novo basta UMA linha em GERADORES:

    "llama3-8b": _ollama("llama3-8b", "llama3.1:8b"),
    "outro":     _groq("outro", "meta-llama/llama-4-scout-17b-16e-instruct"),

  - chave  = valor de --gerador (e sufixo do nome_run: "-g<chave>")
  - modelo = nome exato no provider (no Ollama: o que aparece em /api/tags)
  - think  = True / False / None (None = não envia o parâmetro)

Todos os geradores partilham temperatura (GEN_TEMPERATURE = 0) e prompt de sistema;
o que varia entre condições é só o modelo.

Interface única:  gerar(spec, system, user) -> dict
    resposta, raciocinio, tokens_entrada, tokens_saida, tempo_geracao_s, fim

O Ollama é chamado pela API nativa (/api/chat), e não pela compatível
com OpenAI (/v1), porque só a nativa aceita options.num_ctx e think.
"""

import os
import re
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from config import (
    GEN_MODEL,
    GEN_TEMPERATURE,
    GEN_MAX_TOKENS,
    GEN_NUM_CTX,
    SLEEP_ENTRE_QUERIES,
    get_groq_client,
)

OLLAMA_GEN_URL = os.getenv("OLLAMA_GEN_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = 300        # o 1.º pedido carrega o modelo para a GPU
OLLAMA_TENTATIVAS = 2

# Modelos de raciocínio gastam tokens a pensar antes de responder:
# com GEN_MAX_TOKENS (1000) podem acabar sem resposta.
THINK_MAX_TOKENS = 4096
THINK_NUM_CTX = 12288


@dataclass(frozen=True)
class GeradorSpec:
    chave: str              # valor de --gerador
    provider: str           # "groq" | "ollama"
    modelo: str             # nome no provider
    think: bool | None      # None = não enviar
    max_tokens: int         # max_tokens (Groq) / num_predict (Ollama)
    num_ctx: int | None     # só Ollama
    sleep_s: float          # pausa entre queries (rate limit)

    @property
    def tag(self) -> str:
        return self.chave


def _groq(chave: str, modelo: str, max_tokens: int = GEN_MAX_TOKENS) -> GeradorSpec:
    return GeradorSpec(chave, "groq", modelo, None, max_tokens, None, SLEEP_ENTRE_QUERIES)


def _ollama(chave: str, modelo: str, think: bool | None = False) -> GeradorSpec:
    pensa = think is True
    return GeradorSpec(
        chave, "ollama", modelo, think,
        THINK_MAX_TOKENS if pensa else GEN_MAX_TOKENS,
        THINK_NUM_CTX if pensa else GEN_NUM_CTX,
        0.0,
    )


GERADOR_OMISSAO = "groq-qwen"

GERADORES: dict[str, GeradorSpec] = {
    # Comportamento anterior (Groq, GEN_MODEL do .env). Sem sufixo no nome_run.
    "groq-qwen": _groq("groq-qwen", GEN_MODEL),
    # Estudo 4 — Ollama remoto (OLLAMA_GEN_URL)
    "gemma4-26b":  _ollama("gemma4-26b", "gemma4:26b"),
    "qwen3.8-27b": _ollama("qwen3.8-27b", "qwen3.8:27b"),
    "deepseek-r1": _ollama("deepseek-r1", "deepseek-r1:32b", think=True),
}


def get_gerador_spec(chave: str | None = None) -> GeradorSpec:
    chave = chave or GERADOR_OMISSAO
    if chave not in GERADORES:
        raise ValueError(f"Gerador '{chave}' desconhecido. Disponíveis: {list(GERADORES)}")
    return GERADORES[chave]


def sufixo_run(spec: GeradorSpec) -> str:
    """'' para o gerador de omissão (nomes antigos intactos); '-g<chave>' nos outros."""
    return "" if spec.chave == GERADOR_OMISSAO else f"-g{spec.tag}"


def descricao_gerador(spec: GeradorSpec) -> dict:
    """Para o snapshot de configuração dos resultados."""
    d = {
        "gerador": spec.chave,
        "gen_provider": spec.provider,
        "gen_model": spec.modelo,
        "gen_temperature": GEN_TEMPERATURE,
        "gen_max_tokens": spec.max_tokens,
    }
    if spec.provider == "ollama":
        d["gen_think"] = spec.think
        d["gen_num_ctx"] = spec.num_ctx
        d["ollama_url"] = OLLAMA_GEN_URL
    return d


# =====================================================================
# Ollama
# =====================================================================
def _ollama_get(caminho: str, timeout: float = 15):
    with urllib.request.urlopen(OLLAMA_GEN_URL + caminho, timeout=timeout) as r:
        return json.loads(r.read())


def _ollama_post(caminho: str, dados: dict, timeout: float = OLLAMA_TIMEOUT):
    req = urllib.request.Request(
        OLLAMA_GEN_URL + caminho, data=json.dumps(dados).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# Por modelo: think efetivo (None se o modelo não suportar thinking).
_think_efetivo: dict[str, bool | None] = {}


def verificar_ollama(spec: GeradorSpec) -> None:
    """Servidor responde? Modelo existe? Suporta thinking? Falha cedo."""
    if spec.modelo in _think_efetivo:
        return
    try:
        versao = _ollama_get("/api/version").get("version")
    except urllib.error.URLError as e:
        raise SystemExit(f"[gerador] Sem ligação ao Ollama em {OLLAMA_GEN_URL}: {e.reason}\n"
                         f"          Definir OLLAMA_GEN_URL no .env.")
    modelos = [m["name"] for m in _ollama_get("/api/tags").get("models", [])]
    if spec.modelo not in modelos:
        raise SystemExit(f"[gerador] Modelo '{spec.modelo}' não existe em {OLLAMA_GEN_URL}.\n"
                         f"          Disponíveis: {modelos}")

    think = spec.think
    if think is not None:
        caps = _ollama_post("/api/show", {"model": spec.modelo}, timeout=30).get("capabilities") or []
        if "thinking" not in caps:
            print(f"  [gerador] {spec.modelo} não suporta thinking → parâmetro 'think' não enviado")
            think = None
    _think_efetivo[spec.modelo] = think
    print(f"  [gerador] Ollama {versao} @ {OLLAMA_GEN_URL} | {spec.modelo} "
          f"| think={think} | num_ctx={spec.num_ctx} | num_predict={spec.max_tokens}")


_RE_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _gerar_ollama(spec: GeradorSpec, messages: list[dict]) -> dict:
    verificar_ollama(spec)
    dados = {
        "model": spec.modelo,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": GEN_TEMPERATURE,
            "num_ctx": spec.num_ctx,
            "num_predict": spec.max_tokens,
        },
    }
    think = _think_efetivo.get(spec.modelo)
    if think is not None:
        dados["think"] = think

    ultimo_erro = None
    for tentativa in range(1, OLLAMA_TENTATIVAS + 1):
        try:
            r = _ollama_post("/api/chat", dados)
            break
        except (urllib.error.URLError, TimeoutError) as e:
            ultimo_erro = e
            print(f"    [gerador] erro Ollama (tentativa {tentativa}): {e}")
            time.sleep(5)
    else:
        raise RuntimeError(f"Ollama falhou: {ultimo_erro}")

    msg = r.get("message", {})
    conteudo = msg.get("content", "") or ""
    raciocinio = msg.get("thinking", "") or ""
    # Rede de segurança: think embutido no content (versões/modelos antigos)
    embutido = _RE_THINK.findall(conteudo)
    if embutido:
        raciocinio = raciocinio or "\n".join(embutido)
        conteudo = _RE_THINK.sub("", conteudo)

    t_in, t_out = r.get("prompt_eval_count", 0), r.get("eval_count", 0)
    fim = r.get("done_reason", "")
    if t_in + t_out >= spec.num_ctx:
        print(f"    [gerador] AVISO: {t_in}+{t_out} tokens ≥ num_ctx {spec.num_ctx} (contexto cortado?)")
    if fim == "length":
        print(f"    [gerador] AVISO: atingiu num_predict={spec.max_tokens} (resposta incompleta?)")

    return {
        "resposta": conteudo.strip(),
        "raciocinio": raciocinio.strip(),
        "tokens_entrada": t_in,
        "tokens_saida": t_out,
        "fim": fim,
    }


# =====================================================================
# Groq
# =====================================================================
_groq_client = None


def _gerar_groq(spec: GeradorSpec, messages: list[dict]) -> dict:
    global _groq_client
    if _groq_client is None:
        _groq_client = get_groq_client()
    resp = _groq_client.chat.completions.create(
        model=spec.modelo, messages=messages,
        temperature=GEN_TEMPERATURE, max_tokens=spec.max_tokens,
    )
    uso = getattr(resp, "usage", None)
    return {
        "resposta": resp.choices[0].message.content,
        "raciocinio": "",
        "tokens_entrada": getattr(uso, "prompt_tokens", 0) if uso else 0,
        "tokens_saida": getattr(uso, "completion_tokens", 0) if uso else 0,
        "fim": resp.choices[0].finish_reason or "",
    }


_PROVIDERS = {"groq": _gerar_groq, "ollama": _gerar_ollama}


def gerar(spec: GeradorSpec, system: str, user: str) -> dict:
    """Gera uma resposta. Igual para todas as frameworks."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    t0 = time.time()
    out = _PROVIDERS[spec.provider](spec, messages)
    out["tempo_geracao_s"] = time.time() - t0
    out["gerador"] = spec.chave
    return out
