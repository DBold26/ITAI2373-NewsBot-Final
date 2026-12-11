import nltk
from nltk.tokenize import sent_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.data_processing.text_preprocessor import ensure_nltk_resources


class AdvancedSentimentAnalyzer:
    """
    Multi-level sentiment and emotional tone analyzer providing article-level
    polarity, confidence intensity, emotional tone labels, and key driver sentences.
    """

    def __init__(self):
        ensure_nltk_resources()
        self.vader = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> dict:
        """Return detailed sentiment breakdown for a single news article."""
        if not text or not text.strip():
            return {
                "label": "Neutral",
                "compound": 0.0,
                "scores": {"pos": 0.0, "neu": 1.0, "neg": 0.0},
                "emotional_tone": "Objective / Neutral",
                "most_positive_sentence": "",
                "most_negative_sentence": "",
            }

        scores = self.vader.polarity_scores(text)
        compound = scores["compound"]

        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        # Determine nuanced emotional tone
        if compound >= 0.6:
            tone = "Highly Optimistic / Celebratory"
        elif compound >= 0.05:
            tone = "Constructive / Moderately Positive"
        elif compound <= -0.6:
            tone = "Alarming / Strongly Critical"
        elif compound <= -0.05:
            tone = "Cautious / Moderately Negative"
        else:
            tone = "Objective / Analytical"

        # Find strongest positive and negative sentences in the article
        sentences = [s.strip() for s in sent_tokenize(text) if len(s.strip()) > 10]
        most_pos, most_neg = "", ""
        if sentences:
            scored_sents = [(s, self.vader.polarity_scores(s)["compound"]) for s in sentences]
            best_pos = max(scored_sents, key=lambda x: x[1])
            best_neg = min(scored_sents, key=lambda x: x[1])
            if best_pos[1] > 0.05:
                most_pos = best_pos[0]
            if best_neg[1] < -0.05:
                most_neg = best_neg[0]

        return {
            "label": label,
            "compound": round(compound, 4),
            "confidence": round(abs(compound), 4),
            "scores": {
                "positive": round(scores["pos"], 4),
                "neutral": round(scores["neu"], 4),
                "negative": round(scores["neg"], 4),
            },
            "emotional_tone": tone,
            "most_positive_sentence": most_pos,
            "most_negative_sentence": most_neg,
        }