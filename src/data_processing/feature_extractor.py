import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from config.settings import MAX_TFIDF_FEATURES


class FeatureExtractor:
    """
    Combines TF-IDF word vectors with MinMax-scaled text length features and
    rescaled [0, 1] VADER sentiment scores so Multinomial Naive Bayes runs
    without negative-value errors or feature magnitude distortion.
    """

    def __init__(self, max_features: int = MAX_TFIDF_FEATURES):
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.length_scaler = MinMaxScaler()
        self.vader = SentimentIntensityAnalyzer()
        self.is_fitted = False

    def _extract_aux_features(self, raw_texts: list) -> np.ndarray:
        """Compute [char_count, word_count, rescaled_vader_compound] per article."""
        rows = []
        for text in raw_texts:
            char_len = len(text)
            word_len = len(text.split())
            # Rescale VADER compound from [-1, 1] to [0, 1] for Naive Bayes compatibility
            compound = self.vader.polarity_scores(text)["compound"]
            scaled_sentiment = (compound + 1.0) / 2.0
            rows.append([char_len, word_len, scaled_sentiment])
        return np.array(rows, dtype=float)

    def fit_transform(self, cleaned_texts: list, raw_texts: list):
        """Fit TF-IDF and MinMaxScaler on training data and return combined sparse matrix."""
        tfidf_matrix = self.tfidf.fit_transform(cleaned_texts)
        aux_raw = self._extract_aux_features(raw_texts)
        # Scale only length columns (0 and 1); column 2 is already in [0, 1]
        aux_raw[:, :2] = self.length_scaler.fit_transform(aux_raw[:, :2])
        self.is_fitted = True
        return hstack([tfidf_matrix, csr_matrix(aux_raw)])

    def transform(self, cleaned_texts: list, raw_texts: list):
        """Transform new/unseen articles using already-fitted vectorizer and scaler."""
        if not self.is_fitted:
            raise RuntimeError("FeatureExtractor must be fitted before calling transform().")
        tfidf_matrix = self.tfidf.transform(cleaned_texts)
        aux_raw = self._extract_aux_features(raw_texts)
        aux_raw[:, :2] = self.length_scaler.transform(aux_raw[:, :2])
        return hstack([tfidf_matrix, csr_matrix(aux_raw)])