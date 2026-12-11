import os
import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from src.data_processing.text_preprocessor import TextPreprocessor
from config.settings import (
    MODELS_DIR,
    RESULTS_DIR,
    LDA_MODEL_PATH,
    LDA_VECTORIZER_PATH,
    N_TOPICS,
    RANDOM_STATE,
)


class TopicModeler:
    """
    Discovers latent themes across the news corpus using Latent Dirichlet Allocation (LDA)
    and assigns dominant topics to incoming articles.
    """

    def __init__(self, n_topics: int = N_TOPICS):
        self.n_topics = n_topics
        self.preprocessor = TextPreprocessor()
        self.vectorizer = CountVectorizer(
            max_df=0.90,
            min_df=5,
            max_features=3000,
            stop_words="english",
        )
        self.lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=RANDOM_STATE,
            learning_method="online",
        )
        self.topic_labels = {}
        self.is_fitted = False

    def fit(self, raw_texts: list):
        """Train LDA topic model on the document corpus."""
        cleaned = [self.preprocessor.preprocess_for_ml(t) for t in raw_texts]
        doc_term_matrix = self.vectorizer.fit_transform(cleaned)
        self.lda.fit(doc_term_matrix)
        self.is_fitted = True

        # Generate human-readable labels from top 3 keywords per topic
        for topic_idx in range(self.n_topics):
            top_words = self.get_topic_words(topic_idx, n_words=3)
            self.topic_labels[topic_idx] = f"Topic {topic_idx + 1}: {', '.join(top_words)}"

    def get_topic_words(self, topic_id: int, n_words: int = 8) -> list:
        """Return top keywords associated with a given topic ID."""
        feature_names = self.vectorizer.get_feature_names_out()
        topic_weights = self.lda.components_[topic_id]
        top_indices = topic_weights.argsort()[::-1][:n_words]
        return [str(feature_names[i]) for i in top_indices]

    def get_all_topics(self, n_words: int = 8) -> list:
        """Return structured summary of all discovered topics."""
        return [
            {
                "topic_id": idx,
                "label": self.topic_labels.get(idx, f"Topic {idx + 1}"),
                "top_words": self.get_topic_words(idx, n_words=n_words),
            }
            for idx in range(self.n_topics)
        ]

    def get_article_topics(self, article_text: str, top_k: int = 3) -> list:
        """Predict top latent topics and weights for a single article."""
        if not self.is_fitted:
            raise RuntimeError("TopicModeler must be fitted or loaded before inference.")

        cleaned = self.preprocessor.preprocess_for_ml(article_text)
        dtm = self.vectorizer.transform([cleaned])
        dist = self.lda.transform(dtm)[0]
        top_indices = np.argsort(dist)[::-1][:top_k]

        return [
            {
                "topic_id": int(idx),
                "label": self.topic_labels.get(int(idx), f"Topic {idx + 1}"),
                "weight": round(float(dist[idx]), 4),
                "keywords": self.get_topic_words(int(idx), n_words=5),
            }
            for idx in top_indices
        ]

    def save_interactive_visualization(self, raw_texts: list, filename: str = "lda_topics.html") -> str:
        """Export an interactive pyLDAvis HTML dashboard to results/."""
        import pyLDAvis
        import pyLDAvis.lda_model

        os.makedirs(RESULTS_DIR, exist_ok=True)
        cleaned = [self.preprocessor.preprocess_for_ml(t) for t in raw_texts]
        dtm = self.vectorizer.transform(cleaned)
        panel = pyLDAvis.lda_model.prepare(self.lda, dtm, self.vectorizer, mds="tsne")
        output_path = os.path.join(RESULTS_DIR, filename)
        pyLDAvis.save_html(panel, output_path)
        return output_path

    def save(self):
        """Persist trained LDA model and vectorizer."""
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(self.lda, LDA_MODEL_PATH)
        joblib.dump(self.vectorizer, LDA_VECTORIZER_PATH)

    def load(self) -> bool:
        """Load saved LDA artifacts if available."""
        if os.path.exists(LDA_MODEL_PATH) and os.path.exists(LDA_VECTORIZER_PATH):
            self.lda = joblib.load(LDA_MODEL_PATH)
            self.vectorizer = joblib.load(LDA_VECTORIZER_PATH)
            self.is_fitted = True
            for topic_idx in range(self.n_topics):
                top_words = self.get_topic_words(topic_idx, n_words=3)
                self.topic_labels[topic_idx] = f"Topic {topic_idx + 1}: {', '.join(top_words)}"
            return True
        return False