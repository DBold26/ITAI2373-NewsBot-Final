import os
import joblib
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from src.data_processing.text_preprocessor import TextPreprocessor
from src.data_processing.feature_extractor import FeatureExtractor
from config.settings import (
    MODELS_DIR,
    CLASSIFIER_MODEL_PATH,
    TFIDF_VECTORIZER_PATH,
    LENGTH_SCALER_PATH,
)


class AdvancedNewsClassifier:
    """
    Upgraded multi-class news classifier with probability confidence scoring,
    top keyword explanation, and model persistence.
    """

    def __init__(self, alpha: float = 0.1):
        self.preprocessor = TextPreprocessor()
        self.feature_extractor = FeatureExtractor()
        self.model = MultinomialNB(alpha=alpha)
        self.baseline_lr = LogisticRegression(max_iter=1000, random_state=42)
        self.classes_ = []
        self.is_trained = False

    def train(self, raw_texts: list, labels: list) -> dict:
        """Preprocess articles, extract scaled features, and train classifiers."""
        cleaned_texts = [self.preprocessor.preprocess_for_ml(t) for t in raw_texts]
        X = self.feature_extractor.fit_transform(cleaned_texts, raw_texts)

        self.model.fit(X, labels)
        self.baseline_lr.fit(X, labels)
        self.classes_ = list(self.model.classes_)
        self.is_trained = True

        nb_preds = self.model.predict(X)
        lr_preds = self.baseline_lr.predict(X)

        return {
            "naive_bayes_train_accuracy": round(accuracy_score(labels, nb_preds), 4),
            "logistic_regression_train_accuracy": round(accuracy_score(labels, lr_preds), 4),
            "classes": self.classes_,
        }

    def evaluate(self, raw_texts: list, labels: list) -> dict:
        """Evaluate trained classifier on held-out validation/test articles."""
        cleaned_texts = [self.preprocessor.preprocess_for_ml(t) for t in raw_texts]
        X = self.feature_extractor.transform(cleaned_texts, raw_texts)
        preds = self.model.predict(X)
        return {
            "accuracy": round(accuracy_score(labels, preds), 4),
            "report": classification_report(labels, preds, output_dict=True),
            "report_text": classification_report(labels, preds),
        }

    def predict_with_confidence(self, article_text: str) -> dict:
        """Predict primary category, confidence score, all class probabilities, and key terms."""
        if not self.is_trained:
            raise RuntimeError("Classifier must be trained or loaded before prediction.")

        cleaned = self.preprocessor.preprocess_for_ml(article_text)
        X = self.feature_extractor.transform([cleaned], [article_text])

        probs = self.model.predict_proba(X)[0]
        ranked_indices = np.argsort(probs)[::-1]

        top_idx = ranked_indices[0]
        primary_category = str(self.classes_[top_idx])
        confidence = round(float(probs[top_idx]), 4)

        all_scores = {
            str(self.classes_[idx]): round(float(probs[idx]), 4)
            for idx in ranked_indices
        }

        # Extract top TF-IDF terms present in this article
        feature_names = self.feature_extractor.tfidf.get_feature_names_out()
        tfidf_vec = self.feature_extractor.tfidf.transform([cleaned]).toarray()[0]
        top_term_indices = np.argsort(tfidf_vec)[::-1][:5]
        key_terms = [
            feature_names[i] for i in top_term_indices if tfidf_vec[i] > 0
        ]

        return {
            "primary_category": primary_category,
            "confidence": confidence,
            "all_probabilities": all_scores,
            "key_terms": key_terms,
        }

    def save(self):
        """Save trained model, TF-IDF vectorizer, and MinMaxScaler to models/."""
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(self.model, CLASSIFIER_MODEL_PATH)
        joblib.dump(self.feature_extractor.tfidf, TFIDF_VECTORIZER_PATH)
        joblib.dump(self.feature_extractor.length_scaler, LENGTH_SCALER_PATH)

    def load(self) -> bool:
        """Load pre-trained artifacts from disk if they exist."""
        if (
            os.path.exists(CLASSIFIER_MODEL_PATH)
            and os.path.exists(TFIDF_VECTORIZER_PATH)
            and os.path.exists(LENGTH_SCALER_PATH)
        ):
            self.model = joblib.load(CLASSIFIER_MODEL_PATH)
            self.feature_extractor.tfidf = joblib.load(TFIDF_VECTORIZER_PATH)
            self.feature_extractor.length_scaler = joblib.load(LENGTH_SCALER_PATH)
            self.feature_extractor.is_fitted = True
            self.classes_ = list(self.model.classes_)
            self.is_trained = True
            return True
        return False