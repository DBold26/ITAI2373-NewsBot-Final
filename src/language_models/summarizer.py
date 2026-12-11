import numpy as np
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from src.data_processing.text_preprocessor import ensure_nltk_resources


class IntelligentSummarizer:
    """
    Generates concise article summaries ('brief', 'balanced', 'detailed') and
    key takeaway headlines using TF-IDF extractive sentence ranking with optional
    transformer-based abstractive refinement.
    """

    LENGTH_MAP = {
        "brief": 2,
        "balanced": 3,
        "detailed": 5,
    }

    def __init__(self, use_transformer: bool = False):
        ensure_nltk_resources()
        self.use_transformer = use_transformer
        self.abstractive_pipe = None
        if use_transformer:
            try:
                from transformers import pipeline
                self.abstractive_pipe = pipeline("summarization", model="t5-small")
            except Exception:
                self.abstractive_pipe = None

    def summarize(self, text: str, summary_type: str = "balanced") -> dict:
        """Summarize an article and return summary text, compression ratio, and key headline."""
        if not text or not text.strip():
            return {"summary": "", "headline": "", "compression_ratio": 0.0, "method": "none"}

        sentences = [s.strip() for s in sent_tokenize(text) if len(s.strip()) > 15]
        target_sentences = self.LENGTH_MAP.get(summary_type, 3)

        if len(sentences) <= target_sentences:
            summary_text = " ".join(sentences)
            headline = sentences[0] if sentences else text[:80]
            return {
                "summary": summary_text,
                "headline": headline,
                "compression_ratio": 1.0,
                "method": "passthrough",
            }

        # Score sentences using TF-IDF importance
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(sentences)
        sentence_scores = np.asarray(tfidf_matrix.sum(axis=1)).ravel()

        # Slightly boost lead sentence (standard journalistic inverted-pyramid structure)
        sentence_scores[0] *= 1.25

        top_indices = sorted(np.argsort(sentence_scores)[::-1][:target_sentences])
        extractive_summary = " ".join(sentences[i] for i in top_indices)

        # Top single sentence serves as generated key takeaway headline
        best_idx = int(np.argmax(sentence_scores))
        headline = sentences[best_idx]

        method = "extractive_tfidf"
        final_summary = extractive_summary

        # Optional abstractive refinement when transformer mode is enabled
        if self.abstractive_pipe is not None:
            try:
                out = self.abstractive_pipe(
                    extractive_summary[:1024],
                    max_length=120,
                    min_length=30,
                    do_sample=False,
                )
                final_summary = out[0]["summary_text"]
                method = "hybrid_tfidf_t5"
            except Exception:
                pass

        compression = round(len(final_summary) / max(len(text), 1), 3)
        return {
            "summary": final_summary,
            "headline": headline,
            "compression_ratio": compression,
            "method": method,
        }