import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def ensure_nltk_resources():
    """Download required NLTK datasets if not already present (prevents Colab errors)."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


class TextPreprocessor:
    """
    Cleans and normalizes raw news articles for classification, topic modeling,
    and linguistic analysis. Ported and enhanced from Midterm NewsBot 1.0.
    """

    def __init__(self):
        ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_raw_text(self, text: str) -> str:
        """Remove HTML tags, URLs, and extra whitespace while preserving sentence punctuation."""
        if not isinstance(text, str):
            return ""
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def preprocess_for_ml(self, text: str) -> str:
        """Lowercase, strip punctuation/digits, remove stopwords, and lemmatize."""
        cleaned = self.clean_raw_text(text).lower()
        cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
        tokens = word_tokenize(cleaned)
        lemmatized = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]
        return " ".join(lemmatized)

    def get_text_stats(self, text: str) -> dict:
        """Compute character and word statistics used for feature engineering and UI display."""
        cleaned = self.clean_raw_text(text)
        words = cleaned.split()
        return {
            "char_count": len(cleaned),
            "word_count": len(words),
            "avg_word_length": round(sum(len(w) for w in words) / max(len(words), 1), 2),
        }