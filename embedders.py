"""
embedders.py — Registo dos modelos de embedding
================================================
Cada entrada de EMBEDDERS é um modelo que pode ser escolhido na CLI:

    python runner.py --framework langchain_multi --embedder qwen

Para acrescentar um modelo novo:
  1. Escrever uma função-fábrica que devolva um objeto com
         embed_documents(list[str]) -> list[list[float]]
         embed_query(str) -> list[float]
     (a mesma interface do E5Embedder e do Qwen3Embedder).
  2. Registar uma EmbedderSpec em EMBEDDERS.

A `tag` entra no fingerprint do índice e no nome da condição/collection,
por isso tem de ser única por modelo e não deve mudar depois de ingerir.
"""

from dataclasses import dataclass
from typing import Callable

from config import EMBEDDING_MODEL_NAME, EMBEDDING_DIM, QWEN_MODEL, QWEN_DIM, QWEN_TAG


@dataclass(frozen=True)
class EmbedderSpec:
    chave: str                      # valor de --embedder
    tag: str                        # etiqueta curta (fingerprint, descrição)
    modelo: str                     # identificador do modelo (HuggingFace)
    dim: int                        # dimensão dos vetores densos
    fabrica: Callable[[], object]   # cria o embedder (só chamada quando é usado)
    em_todas: bool = True           # incluído em "runner.py --framework todas"


# ── Fábricas (import tardio: o modelo só é carregado se for escolhido) ──
def _e5():
    from config import embedding_model
    return embedding_model


def _qwen():
    return Qwen3Embedder()


def _serafim():
    return SerafimEmbedder()


def _serafim900():
    return SerafimEmbedder(SERAFIM900_MODEL, batch=SERAFIM900_BATCH)



QWEN_MAX_SEQ = 2048
QWEN_BATCH = 4


class Qwen3Embedder:

    def __init__(self, model_name: str = QWEN_MODEL, max_seq: int = QWEN_MAX_SEQ):
        import torch
        from sentence_transformers import SentenceTransformer

        self._torch = torch
        usa_cuda = torch.cuda.is_available()
        model_kwargs = {"attn_implementation": "eager"}
        if usa_cuda:
            model_kwargs["torch_dtype"] = torch.float16
        device = "cuda" if usa_cuda else "cpu"

        self.model = SentenceTransformer(model_name, device=device,
                                         model_kwargs=model_kwargs)
        self.model.max_seq_length = max_seq
        self.model.tokenizer.model_max_length = max_seq
        self.max_seq = max_seq
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"  [Qwen3] {model_name} | dim {self.dim} | device {device} "
              f"| dtype {next(self.model.parameters()).dtype} | max_seq {max_seq}")

    def contar_tokens(self, texto: str) -> int:
        return len(self.model.tokenizer(texto, add_special_tokens=True,
                                        truncation=False)["input_ids"])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._torch.no_grad():
            vecs = self.model.encode(
                texts, batch_size=QWEN_BATCH, normalize_embeddings=True,
                show_progress_bar=True, convert_to_numpy=True,
            )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        with self._torch.no_grad():
            vec = self.model.encode(
                [text], prompt_name="query", normalize_embeddings=True,
                convert_to_numpy=True,
            )
        return vec[0].tolist()


# ── Serafim 335M IR (PORTULAN) ──────────────────────────────
SERAFIM_MODEL = "PORTULAN/serafim-335m-portuguese-pt-sentence-encoder-ir"
SERAFIM_DIM = 1024
SERAFIM_MAX_SEQ = 512
SERAFIM_TAG = f"serafim-335m-ir-{SERAFIM_MAX_SEQ}"
SERAFIM_BATCH = 32

# ── Serafim 900M IR (PORTULAN) ──────────────────────────────
# DeBERTa-v2 (Albertina 900M); mean pooling; 1536 dim; afinado a 128,
# 512 posições — mesma janela alargada do 335M.
SERAFIM900_MODEL = "PORTULAN/serafim-900m-portuguese-pt-sentence-encoder-ir"
SERAFIM900_DIM = 1536
SERAFIM900_TAG = f"serafim-900m-ir-{SERAFIM_MAX_SEQ}"
SERAFIM900_BATCH = 16


class SerafimEmbedder:

    def __init__(self, model_name: str = SERAFIM_MODEL, max_seq: int = SERAFIM_MAX_SEQ,
                 batch: int = SERAFIM_BATCH):
        import torch
        from sentence_transformers import SentenceTransformer

        self._torch = torch
        self.batch = batch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq          # omissão do modelo: 128
        self.model.tokenizer.model_max_length = max_seq
        self.max_seq = max_seq
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"  [Serafim] {model_name} | dim {self.dim} | device {device} "
              f"| max_seq {max_seq}")

    def contar_tokens(self, texto: str) -> int:
        return len(self.model.tokenizer(texto, add_special_tokens=True,
                                        truncation=False)["input_ids"])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._torch.no_grad():
            vecs = self.model.encode(
                texts, batch_size=self.batch, normalize_embeddings=True,
                show_progress_bar=True, convert_to_numpy=True,
            )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        with self._torch.no_grad():
            vec = self.model.encode(
                [text], normalize_embeddings=True, convert_to_numpy=True,
            )
        return vec[0].tolist()


EMBEDDERS: dict[str, EmbedderSpec] = {
    "e5": EmbedderSpec("e5", "e5", EMBEDDING_MODEL_NAME, EMBEDDING_DIM, _e5),
    "qwen": EmbedderSpec("qwen", QWEN_TAG, QWEN_MODEL, QWEN_DIM, _qwen),
    # Fora do "todas" até o utilizador decidir (ingestão longa nos 5 *_multi).
    "serafim": EmbedderSpec("serafim", SERAFIM_TAG, SERAFIM_MODEL, SERAFIM_DIM,
                            _serafim, em_todas=False),
    "serafim900": EmbedderSpec("serafim900", SERAFIM900_TAG, SERAFIM900_MODEL,
                               SERAFIM900_DIM, _serafim900, em_todas=False),
}


_cache: dict[str, object] = {}


def get_embedder_spec(chave: str) -> EmbedderSpec:
    if chave not in EMBEDDERS:
        raise ValueError(f"Embedder '{chave}' desconhecido. Disponíveis: {list(EMBEDDERS)}")
    return EMBEDDERS[chave]


def carregar_embedder(chave: str):
    """Instância do embedder (criada uma vez por processo)."""
    if chave not in _cache:
        _cache[chave] = get_embedder_spec(chave).fabrica()
    return _cache[chave]
