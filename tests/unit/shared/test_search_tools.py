"""Unit tests for the ReAct tool suite (guardian/shared/search_tools.py)."""

import json

import fakeredis
import pytest

from guardian.shared.llm_client import LLMClient
from guardian.shared.search_tools import SearchEngine, UnsafeExpressionError, python_interpreter

CORPUS = [
    {
        "qid": "Q1",
        "title": "Albert Einstein",
        "text": "Albert Einstein developed the theory of relativity and worked in physics.",
    },
    {
        "qid": "Q2",
        "title": "Marie Curie",
        "text": (
            "Marie Curie conducted pioneering research on radioactivity in physics and chemistry."
        ),
    },
    {
        "qid": "Q3",
        "title": "Python Programming",
        "text": "Python is a popular programming language used for software development.",
    },
]


@pytest.fixture
def engine():
    return SearchEngine(corpus=CORPUS)


class TestTextSearch:
    def test_ranks_most_relevant_entity_first(self, engine):
        results = engine.text_search("relativity physics", top_k=2)
        assert results[0]["qid"] == "Q1"

    def test_returns_at_most_top_k_results(self, engine):
        results = engine.text_search("physics", top_k=1)
        assert len(results) == 1

    def test_truncates_snippet_to_4000_chars(self):
        long_text = "physics " * 1000  # well over 4000 chars
        engine = SearchEngine(corpus=[{"qid": "Q9", "title": "Long", "text": long_text}])
        results = engine.text_search("physics", top_k=1)
        assert len(results[0]["snippet"]) == 4000


class TestLookup:
    def test_returns_full_text_for_known_qid(self, engine):
        assert engine.lookup("Q2") == CORPUS[1]["text"]

    def test_truncates_to_4000_chars(self):
        long_text = "x" * 5000
        engine = SearchEngine(corpus=[{"qid": "Q9", "title": "Long", "text": long_text}])
        assert len(engine.lookup("Q9")) == 4000

    def test_raises_key_error_for_unknown_qid(self, engine):
        with pytest.raises(KeyError):
            engine.lookup("Q999")


class TestVisualSearch:
    def test_ranks_entity_with_most_overlapping_vocabulary_first(self, engine):
        query_embedding = engine.embed_fn("software development programming language")
        results = engine.visual_search(query_embedding, top_k=1)
        assert results[0]["qid"] == "Q3"


class TestSummarize:
    HOST = "http://localhost:8090"

    def test_calls_llm_client_and_returns_truncated_content(self):
        """Phase 3 S8: summarize is the worker role's call, through the model
        host, which answers with its provenance; the text is cut to L_obs."""
        from guardian.shared.model_host.identity import (
            ModelIdentity,
            RuntimeIdentity,
            ServingConfig,
        )
        from guardian.shared.model_host.provenance import ExecutionProvenance
        from guardian.shared.model_host.role_wire import PROVENANCE_HEADER, provenance_header
        from guardian.shared.model_reservations import WORKER_RESERVATION

        worker = WORKER_RESERVATION.model_key
        record = ExecutionProvenance(
            "worker",
            worker,
            worker,
            ModelIdentity("ab" * 32),
            ServingConfig(32768, "f16", "gen"),
            RuntimeIdentity("llama-server"),
            "verified",
        )

        def transport(url, body_bytes, headers):
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "x" * 5000}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                }
            ).encode("utf-8")
            return 200, body, {PROVENANCE_HEADER: provenance_header(record)}

        llm_client = LLMClient(
            fakeredis.FakeStrictRedis(),
            base_url=self.HOST,
            transport=transport,
            model_host_url=self.HOST,
        )
        engine = SearchEngine(corpus=CORPUS, llm_client=llm_client)
        summary = engine.summarize(text="some long document text", query="q")
        assert len(summary) == 4000
        response = engine.summarize_response(text="some long document text", query="q")
        assert response.provenance == record

    def test_raises_without_configured_llm_client(self, engine):
        with pytest.raises(RuntimeError):
            engine.summarize(text="doc", query="q")

    @pytest.mark.parametrize("base_url", ["http://localhost:1234", "https://api.openai.com"])
    def test_summarize_is_never_served_outside_the_model_host(self, base_url):
        """Phase 3 S8 replaces HERA-024-SUB-5's local worker call (a VRAM
        reservation and a direct llama-server request): any endpoint but the
        model host is refused before anything is sent or reserved."""
        from guardian.shared.hardware_scheduler import HardwareScheduler

        redis_client = fakeredis.FakeStrictRedis()
        sent = []
        llm_client = LLMClient(
            redis_client,
            base_url=base_url,
            api_key="k",
            transport=lambda *a: sent.append(a),
            model_host_url=self.HOST,
        )
        engine = SearchEngine(corpus=CORPUS, llm_client=llm_client)

        with pytest.raises(ValueError, match="only through the model host"):
            engine.summarize(text="doc", query="q")
        assert sent == [] and HardwareScheduler(redis_client).get_active_reservations() == {}


class TestPythonInterpreter:
    def test_evaluates_arithmetic(self):
        assert python_interpreter("2 + 3 * 4") == 14

    def test_evaluates_string_concatenation(self):
        assert python_interpreter("'ab' + 'cd'") == "abcd"

    def test_evaluates_len_builtin(self):
        assert python_interpreter("len('hello')") == 5

    def test_evaluates_string_slicing(self):
        assert python_interpreter("'hello'[1:3]") == "el"

    def test_evaluates_comparison(self):
        assert python_interpreter("2 < 3") is True

    def test_rejects_dunder_import(self):
        with pytest.raises(UnsafeExpressionError):
            python_interpreter("__import__('os')")

    def test_rejects_attribute_access(self):
        with pytest.raises(UnsafeExpressionError):
            python_interpreter("(1).__class__")

    def test_rejects_name_reference(self):
        with pytest.raises(UnsafeExpressionError):
            python_interpreter("os.system('ls')")

    def test_rejects_invalid_syntax(self):
        with pytest.raises(UnsafeExpressionError):
            python_interpreter("2 +")

    def test_allows_reasonable_exponentiation(self):
        assert python_interpreter("2**10") == 1024

    def test_rejects_nested_exponentiation_dos(self):
        """9**9**9 (right-associative: 9**(9**9)) would otherwise compute
        an astronomically large integer, hanging the process — this is
        the exact DoS the restricted evaluator's own docstring claimed
        not to need a subprocess/container sandbox for."""
        with pytest.raises(UnsafeExpressionError):
            python_interpreter("9**9**9")

    def test_rejects_exponent_above_max(self):
        with pytest.raises(UnsafeExpressionError):
            python_interpreter("2**2000")

    def test_rejects_large_string_multiplication(self):
        with pytest.raises(UnsafeExpressionError):
            python_interpreter("'x' * 1000000")
