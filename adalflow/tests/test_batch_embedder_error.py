r"""Tests for error handling in BatchEmbedder and ToEmbeddings.

``on_batch_error`` defaults to ``"skip"``: a failed batch is loud-warned and
kept as an empty placeholder preserving positions. ``"raise"`` aborts.
"""

import logging

import pytest

from adalflow.components.data_process.data_components import ToEmbeddings
from adalflow.core import Embedder, ModelClient
from adalflow.core.embedder import BatchEmbedder
from adalflow.core.types import Embedding, EmbedderOutput


class Document:
    def __init__(self, text: str):
        self.text = text
        self.vector = None


class FlakyEmbeddingClient(ModelClient):
    def __init__(self, fail_texts=(), drop_texts=()):
        self.fail_texts = set(fail_texts)
        self.drop_texts = set(drop_texts)
        self._counter = 0

    def convert_inputs_to_api_kwargs(self, input, model_kwargs=None, model_type=None):
        return {"input": input}

    def call(self, api_kwargs={}, model_type=None):
        inputs = list(api_kwargs["input"])
        if any(t in self.fail_texts for t in inputs):
            raise ValueError(f"embedding API down: {inputs[0]!r}")
        data = []
        for t in inputs:
            if t in self.drop_texts:
                continue
            data.append(Embedding(embedding=[float(self._counter), 1.0], index=len(data)))
            self._counter += 1
        return {"data": data}

    def parse_embedding_response(self, response):
        out = EmbedderOutput()
        out.data = list(response["data"])
        return out

    async def acall(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError


def make_embedder(**client_kwargs):
    return Embedder(model_client=FlakyEmbeddingClient(**client_kwargs))


def build_docs(texts):
    return [Document(text=t) for t in texts]


BATCH_SIZE = 3


class TestBatchEmbedderErrors:
    @pytest.mark.parametrize("mode_kwarg", [{}, {"on_batch_error": "skip"}])
    def test_failed_batch_warns_and_keeps_position(self, mode_kwarg, caplog):
        texts = ["boom", "ok-a", "ok-b", "ok-c", "ok-d", "ok-e"]
        embedder = make_embedder(fail_texts={"boom"})
        be = BatchEmbedder(embedder=embedder, batch_size=BATCH_SIZE, **mode_kwarg)
        outputs = be.call(input=texts)
        assert len(outputs) == 2  # failed batch stays as empty placeholder
        total = sum(len(o.data) for o in outputs)
        assert total == 3
        warning = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("batch [0:3]" in r.message for r in warning)

    def test_failed_batch_raises_with_correct_batch_range_when_configured(self):
        texts = ["ok-a", "ok-b", "ok-c", "ok-d", "boom", "ok-e"]
        embedder = make_embedder(fail_texts={"boom"})
        be = BatchEmbedder(
            embedder=embedder,
            batch_size=BATCH_SIZE,
            on_batch_error="raise",
        )
        with pytest.raises(RuntimeError) as exc:
            be.call(input=texts)
        assert "batch [3:6]" in str(exc.value)

    @pytest.mark.parametrize(
        "mode_kwarg",
        [{}, {"on_batch_error": "skip"}, {"on_batch_error": "raise"}],
    )
    def test_length_mismatch_always_raises(self, mode_kwarg):
        texts = ["a", "b", "dropme"]
        embedder = make_embedder(drop_texts={"dropme"})
        be = BatchEmbedder(embedder=embedder, batch_size=BATCH_SIZE, **mode_kwarg)
        with pytest.raises(RuntimeError) as exc:
            be.call(input=texts)
        assert "returned" in str(exc.value)

    def test_invalid_on_batch_error_rejected(self):
        with pytest.raises(ValueError):
            BatchEmbedder(
                embedder=make_embedder(),
                batch_size=BATCH_SIZE,
                on_batch_error="explode",
            )


class TestToEmbeddingsErrors:
    @pytest.mark.parametrize("mode_kwarg", [{}, {"on_batch_error": "skip"}])
    def test_to_embeddings_warns_no_crash_no_silent_drop(self, mode_kwarg, caplog):
        docs = build_docs(["boom", "ok-a", "ok-b", "ok-c", "ok-d", "ok-e"])
        to_emb = ToEmbeddings(
            embedder=make_embedder(fail_texts={"boom"}),
            batch_size=BATCH_SIZE,
            **mode_kwarg,
        )
        result = to_emb(input=docs)
        for i in range(3):
            assert result[i].vector is None
            assert result[i].text == ["boom", "ok-a", "ok-b"][i]
        assert result[3].vector == [0.0, 1.0]
        assert result[4].vector == [1.0, 1.0]
        assert result[5].vector == [2.0, 1.0]
        warning = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert warning

    def test_to_embeddings_raises_when_configured(self):
        docs = build_docs(["ok-a", "ok-b", "boom", "ok-c", "ok-d", "ok-e"])
        to_emb = ToEmbeddings(
            embedder=make_embedder(fail_texts={"boom"}),
            batch_size=BATCH_SIZE,
            on_batch_error="raise",
        )
        with pytest.raises(RuntimeError) as exc:
            to_emb(input=docs)
        assert "batch [0:3]" in str(exc.value)

    def test_to_embeddings_happy_path_unchanged(self):
        docs = build_docs(["a", "b", "c", "d", "e", "f"])
        to_emb = ToEmbeddings(embedder=make_embedder(), batch_size=BATCH_SIZE)
        result = to_emb(input=docs)
        for i, chunk in enumerate(result):
            assert chunk.vector == [float(i), 1.0]
