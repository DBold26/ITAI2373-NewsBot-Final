import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from config.settings import MODELS_DIR, EMBEDDINGS_PATH, EMBEDDING_MODEL_NAME


class SemanticSearchEngine:
    """
    Encodes news articles into dense vector embeddings using Sentence-Transformers
    and retrieves semantically similar articles via cosine similarity.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.encoder = None
        self.embeddings = None
        self.documents = []
        self.metadata = []

    def _load_encoder(self):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.model_name)

    def build_index(self, documents: list, metadata: list = None, force_recompute: bool = False):
        """Encode corpus documents and cache embeddings to disk for fast startup."""
        self._load_encoder()
        self.documents = list(documents)
        self.metadata = metadata if metadata is not None else [{"id": i} for i in range(len(documents))]

        if not force_recompute and os.path.exists(EMBEDDINGS_PATH):
            cached = np.load(EMBEDDINGS_PATH)
            if len(cached) == len(self.documents):
                self.embeddings = cached
                return

        os.makedirs(MODELS_DIR, exist_ok=True)
        self.embeddings = self.encoder.encode(
            self.documents,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        np.save(EMBEDDINGS_PATH, self.embeddings)

    def search(self, query: str, top_k: int = 5, category_filter: str = None) -> list:
        """Find top-k articles most semantically related to a natural-language query."""
        if self.embeddings is None or len(self.documents) == 0:
            return []

        self._load_encoder()
        query_vec = self.encoder.encode([query], convert_to_numpy=True)
        scores = cosine_similarity(query_vec, self.embeddings)[0]
        ranked_indices = np.argsort(scores)[::-1]

        results = []
        for idx in ranked_indices:
            meta = self.metadata[idx]
            if category_filter and meta.get("category", "").lower() != category_filter.lower():
                continue
            results.append({
                "index": int(idx),
                "similarity": round(float(scores[idx]), 4),
                "text_preview": self.documents[idx][:280] + "...",
                "metadata": meta,
            })
            if len(results) >= top_k:
                break

        return results