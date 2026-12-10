# component: search_tools
# role: react_tool_suite_retrieval_engine
# consumes: guardian/shared/llm_client.py, guardian/shared/model_host/role_bindings.py,
#           guardian/shared/safe_expression.py
# produces: graph_hop_rewards
# db_role: none

"""Self-contained ReAct tool suite: text_search,
visual_search, lookup, summarize, python_interpreter.

Operates over an injected in-memory corpus (list of {"qid", "title",
"text"} dicts) rather than a live Wikidata5M/Wiki6M index, keeping
retrieval deterministic and reproducible without any external API call —
production wiring loads a real corpus into the same SearchEngine
constructor. Dense/"visual" similarity uses a deterministic hashing-trick
embedding by default (embed_fn is injectable, mirroring the constructor
injection pattern already used by LLMClient's transport and
VramScheduler's redis_client) since no embedding model is wired into this
repo yet. python_interpreter and UnsafeExpressionError live in
safe_expression and are re-exported here.
"""

import hashlib
import math
import re
from collections import Counter
from typing import Callable, List, Optional

from guardian.shared.constants import L_OBS_MAX_CHARS
from guardian.shared.model_host.role_bindings import ROLE_WORKER, role_model_key
from guardian.shared.safe_expression import (  # noqa: F401  (re-exported)
    UnsafeExpressionError,
    python_interpreter,
)

_EMBED_DIM = 64
_BM25_K1 = 1.5
_BM25_B = 0.75

# Placeholder corpus standing in for a real ingested Wikidata5M/Wiki6M
# index (none exists in this repo yet) — the single source of truth for
# every consumer (query_pipeline's E2E demo) that
# needs a small, deterministic corpus to run against.
DEFAULT_MOCK_CORPUS = [
    {
        "qid": "Q937",
        "title": "Albert Einstein",
        "text": (
            "Albert Einstein developed the theory of relativity, one of the "
            "two pillars of modern physics."
        ),
    },
    {
        "qid": "Q7186",
        "title": "Marie Curie",
        "text": (
            "Marie Curie conducted pioneering research on radioactivity and won two Nobel Prizes."
        ),
    },
    {
        "qid": "Q28865",
        "title": "Python (programming language)",
        "text": (
            "Python is a high-level programming language widely used for "
            "software development and scripting."
        ),
    },
    {
        "qid": "Q_TEST_CACHE",
        "title": "Cache eviction policies",
        "text": (
            "Cache eviction policies decide which entries to remove when a "
            "cache reaches capacity. Least Recently Used (LRU) evicts the "
            "entry that has gone the longest without being accessed. In "
            "distributed vector indexes, LRU eviction is commonly applied "
            "per-partition so that cold vector shards are dropped from "
            "memory before hot ones, reducing eviction-triggered latency "
            "spikes during high query load on a tenant cluster."
        ),
    },
    {
        "qid": "Q_TEST_VECTORDB",
        "title": "Vector databases and embeddings",
        "text": (
            "A vector database stores high-dimensional embeddings and "
            "supports approximate nearest-neighbor search so that "
            "semantically similar items can be retrieved quickly. Vector "
            "indexes trade exact recall for speed, typically using "
            "graph-based or clustering-based index structures."
        ),
    },
    {
        "qid": "Q_TEST_RAG",
        "title": "Retrieval-augmented generation",
        "text": (
            "Retrieval-augmented generation (RAG) combines a retrieval step "
            "over an external knowledge source with a language model's "
            "generation step, grounding the model's output in retrieved "
            "documents rather than relying only on parameters learned "
            "during training."
        ),
    },
    {
        "qid": "Q_TEST_MULTIAGENT",
        "title": "Multi-agent systems",
        "text": (
            "A multi-agent system is composed of multiple interacting "
            "autonomous agents that each perceive their environment and "
            "take actions toward individual or shared goals, coordinating "
            "through communication, negotiation, or shared state."
        ),
    },
]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _hash_embed(text: str, dim: int = _EMBED_DIM) -> List[float]:
    vector = [0.0] * dim
    for token in _tokenize(text):
        bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
        vector[bucket] += 1.0
    return vector


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _minmax_normalize(values: List[float]) -> List[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


class SearchEngine:
    """Self-contained search world simulation over an injected corpus."""

    def __init__(
        self,
        corpus: List[dict],
        llm_client=None,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
    ):
        self.corpus = corpus
        self.llm_client = llm_client
        self.embed_fn = embed_fn or _hash_embed

        self._doc_tokens = [_tokenize(e["text"]) for e in corpus]
        self._doc_lens = [len(toks) for toks in self._doc_tokens]
        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 0.0
        self._n_docs = len(corpus)
        self._df: Counter = Counter()
        for toks in self._doc_tokens:
            for tok in set(toks):
                self._df[tok] += 1
        self._qid_index = {e["qid"]: e for e in corpus}
        # Precomputed once here rather than recomputed on every
        # text_search/visual_search call, the same way _doc_tokens/_df
        # already are — with a real (non-mock) corpus this turns an
        # O(corpus_size) embed_fn call per request into a one-time cost.
        self._doc_embeddings = [self.embed_fn(e["text"]) for e in corpus]

    def _bm25_score(self, query_tokens: List[str], doc_idx: int) -> float:
        score = 0.0
        doc_len = self._doc_lens[doc_idx]
        tf_counts = Counter(self._doc_tokens[doc_idx])
        for term in query_tokens:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1)
            tf = tf_counts.get(term, 0)
            denom = tf + _BM25_K1 * (
                1 - _BM25_B + _BM25_B * (doc_len / self._avgdl if self._avgdl else 1)
            )
            if denom:
                score += idf * (tf * (_BM25_K1 + 1)) / denom
        return score

    def text_search(self, query: str, top_k: int = 5, dense_weight: float = 0.5) -> List[dict]:
        """Hybrid BM25 + dense hashing-embedding retrieval over the corpus."""
        if self._n_docs == 0:
            return []
        query_tokens = _tokenize(query)
        bm25_scores = [self._bm25_score(query_tokens, i) for i in range(self._n_docs)]

        query_vec = self.embed_fn(query)
        dense_scores = [_cosine_similarity(query_vec, doc_emb) for doc_emb in self._doc_embeddings]

        norm_bm25 = _minmax_normalize(bm25_scores)
        norm_dense = _minmax_normalize(dense_scores)
        combined = [
            (1 - dense_weight) * b + dense_weight * d
            for b, d in zip(norm_bm25, norm_dense, strict=True)
        ]
        ranked_idx = sorted(range(self._n_docs), key=lambda i: combined[i], reverse=True)[:top_k]
        return [
            {
                "qid": self.corpus[i]["qid"],
                "title": self.corpus[i]["title"],
                "snippet": self.corpus[i]["text"][:L_OBS_MAX_CHARS],
            }
            for i in ranked_idx
        ]

    def visual_search(self, query_embedding: List[float], top_k: int = 5) -> List[dict]:
        """Cosine-similarity retrieval against per-entity "region" embeddings.
        Standing in for a real vision pipeline (none is wired into this repo
        yet), entity embeddings are computed with the same injectable
        embed_fn as text_search."""
        if self._n_docs == 0:
            return []
        scores = [_cosine_similarity(query_embedding, doc_emb) for doc_emb in self._doc_embeddings]
        ranked_idx = sorted(range(self._n_docs), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {
                "qid": self.corpus[i]["qid"],
                "title": self.corpus[i]["title"],
                "similarity": scores[i],
            }
            for i in ranked_idx
        ]

    def lookup(self, qid: str) -> str:
        """Retrieve full text for a specific entity QID, truncated to
        L_obs=4000 characters at the ingestion boundary."""
        entity = self._qid_index[qid]
        return entity["text"][:L_OBS_MAX_CHARS]

    def summarize(self, text: str, query: str, model: Optional[str] = None) -> str:
        """summarize_response()'s text, truncated to L_obs, for a tool
        observation. A caller that records the step (intercept_step's
        provenance, result metadata) takes summarize_response() instead."""
        return self.summarize_response(text, query, model).content[:L_OBS_MAX_CHARS]

    def summarize_response(self, text: str, query: str, model: Optional[str] = None, sampling=None):
        """Extract query-relevant sentences via the vendor-agnostic LLM
        client, per Law #4 ("all summarization... steps dispatch via
        guardian/shared/llm_client.py"), as the worker role (D-09): governed by
        the model host (Phase 3 S8, llm_client.role_completion), which
        resolves the role with its own "roles" binding and serves that model.
        model is the key HERA core requests: by default the worker role's
        default binding (S5, model_host/role_bindings.py), the measured
        worker (HERA-024-SUB-5). The LLMResponse's .provenance is the host's
        record of the execution, served_key included. There's no other path:
        without the model host, the call is refused, never run locally.
        sampling (P4-S4) is the request's explicit sampling fields."""
        if self.llm_client is None:
            raise RuntimeError("summarize requires a configured llm_client")
        if model is None:
            model = role_model_key(ROLE_WORKER)
        messages = [
            {
                "role": "user",
                "content": (
                    f"Extract the sentences from the following document that are "
                    f'most relevant to the query "{query}". Document:\n{text}'
                ),
            }
        ]
        return self.llm_client.role_completion(ROLE_WORKER, messages, model, sampling=sampling)


# Single shared instance over DEFAULT_MOCK_CORPUS for every consumer that
# just needs "the" default demo search engine (query_pipeline's E2E
# demo) — previously each built its own SearchEngine
# over identical data, duplicating the BM25/embedding index for what was
# already documented as "the single source of truth."
DEFAULT_SEARCH_ENGINE = SearchEngine(corpus=DEFAULT_MOCK_CORPUS)
