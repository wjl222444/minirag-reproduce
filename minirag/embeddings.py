"""Local ONNX MiniLM embeddings for the MiniRAG reproduction.

The paper's lightweight setting uses `sentence-transformers/all-MiniLM-L6-v2`
(384 dimensions). To keep the project usable on a modest Windows machine without
PyTorch/CUDA, we run the same model through ONNX Runtime on CPU.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Sequence

import numpy as np


class OnnxMiniLM:
    def __init__(
        self,
        model_dir: str | Path = "models/all-MiniLM-L6-v2-onnx",
        max_length: int = 512,
        num_threads: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        tokenizer_path = self.model_dir / "tokenizer.json"
        onnx_path = self.model_dir / "onnx" / "model.onnx"
        if not tokenizer_path.exists() or not onnx_path.exists():
            raise FileNotFoundError(
                f"MiniLM ONNX files not found under {self.model_dir}. "
                "Run scripts/download_embedding_model.py first."
            )
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.embedding_dim = 384
        self.max_length = max_length
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = 0
        pad_token = self.tokenizer.id_to_token(pad_id) or "[PAD]"
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        so = ort.SessionOptions()
        if num_threads:
            so.intra_op_num_threads = int(num_threads)
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {node.name for node in self.session.get_inputs()}
        self.output_names = [node.name for node in self.session.get_outputs()]
        self._lock = threading.Lock()

    def _encode(self, texts: Sequence[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        encodings = self.tokenizer.encode_batch(list(texts))
        input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.asarray(
            [e.attention_mask for e in encodings], dtype=np.int64
        )
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        return {k: v for k, v in feeds.items() if k in self.input_names}, attention_mask

    def embed(self, texts: str | Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        with self._lock:
            feeds, attention_mask = self._encode(texts)
            outputs = self.session.run(self.output_names, feeds)
        token_embeddings = next(
            (out for out in outputs if out.ndim == 3), outputs[0]
        )
        mask = attention_mask[..., None].astype(token_embeddings.dtype)
        pooled = (token_embeddings * mask).sum(axis=1) / np.clip(
            mask.sum(axis=1), a_min=1e-9, a_max=None
        )
        # L2 normalisation does not change cosine ranking, but keeps the stored
        # vectors comparable in scale to common sentence-transformer pipelines.
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        pooled = pooled / np.clip(norms, a_min=1e-12, a_max=None)
        return pooled.astype(np.float32)


def make_embedding_func(embedder: OnnxMiniLM):
    """Wrap the synchronous ONNX embedder in MiniRAG's EmbeddingFunc contract."""

    from .utils import EmbeddingFunc

    async def _embed(texts):
        return await asyncio.to_thread(embedder.embed, texts)

    return EmbeddingFunc(
        embedding_dim=embedder.embedding_dim,
        max_token_size=embedder.max_length,
        func=_embed,
    )
