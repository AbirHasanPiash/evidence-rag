"""Turn text into 1,024-dimensional unit vectors with a local open model."""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL = "Qwen/Qwen3-Embedding-0.6B"


class Embedder:
    def __init__(self, name: str = MODEL, batch_size: int = 16) -> None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            name, device=device, processor_kwargs={"padding_side": "left"}
        )

    def documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 200,
        )

    def queries(self, texts: list[str]) -> np.ndarray:
        # The model card asks for this prompt on queries, and for none on documents.
        return self.model.encode(
            texts,
            prompt_name="query",
            batch_size=self.batch_size,
            normalize_embeddings=True,
        )
