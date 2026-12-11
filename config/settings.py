import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "BBC News Train.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "newsbot_processed.csv")

# Saved model artifact paths
MODELS_DIR = os.path.join(BASE_DIR, "models")
CLASSIFIER_MODEL_PATH = os.path.join(MODELS_DIR, "nb_classifier.joblib")
TFIDF_VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
LENGTH_SCALER_PATH = os.path.join(MODELS_DIR, "length_scaler.joblib")
LDA_MODEL_PATH = os.path.join(MODELS_DIR, "lda_model.joblib")
LDA_VECTORIZER_PATH = os.path.join(MODELS_DIR, "lda_vectorizer.joblib")
EMBEDDINGS_PATH = os.path.join(MODELS_DIR, "article_embeddings.npy")

# Results & reports paths
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Model hyperparameters
MAX_TFIDF_FEATURES = 5000
N_TOPICS = 8
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
SUMMARIZER_MODEL_NAME = "t5-small"
SPACY_MODEL_NAME = "en_core_web_sm"
RANDOM_STATE = 42