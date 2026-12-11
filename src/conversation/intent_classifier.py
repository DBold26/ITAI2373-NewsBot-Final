import re


class IntentClassifier:
    """
    Classifies natural-language user queries into structured NewsBot intents
    ('search', 'summarize', 'analyze', 'compare', 'topics') and extracts
    filter parameters (category, sentiment, entities).
    """

    CATEGORY_KEYWORDS = {
        "business": ["business", "economy", "economic", "market", "finance", "financial", "company", "profit"],
        "entertainment": ["entertainment", "film", "movie", "music", "celebrity", "tv", "show", "actor"],
        "politics": ["politics", "political", "government", "election", "minister", "parliament", "policy", "law"],
        "sport": ["sport", "sports", "football", "rugby", "tennis", "match", "player", "team", "olympic"],
        "tech": ["tech", "technology", "software", "computer", "ai", "internet", "digital", "phone", "cyber"],
    }

    def classify(self, query: str) -> dict:
        q_lower = query.lower().strip()

        # 1. Detect primary intent
        if any(w in q_lower for w in ["summarize", "summary", "brief", "tldr", "recap", "overview"]):
            intent = "summarize"
        elif any(w in q_lower for w in ["compare", "versus", "vs", "difference between"]):
            intent = "compare"
        elif any(w in q_lower for w in ["topic", "topics", "theme", "themes", "trending"]):
            intent = "topics"
        elif any(w in q_lower for w in ["sentiment", "tone", "mood", "positive", "negative", "feeling", "analyze"]):
            intent = "analyze"
        else:
            intent = "search"

        # 2. Extract category filter if mentioned
        detected_category = None
        for cat, keywords in self.CATEGORY_KEYWORDS.items():
            if any(re.search(rf"\b{kw}\b", q_lower) for kw in keywords):
                detected_category = cat
                break

        # 3. Extract sentiment filter if mentioned
        detected_sentiment = None
        if any(w in q_lower for w in ["positive", "good", "optimistic", "upbeat"]):
            detected_sentiment = "Positive"
        elif any(w in q_lower for w in ["negative", "bad", "critical", "crisis", "worst"]):
            detected_sentiment = "Negative"
        elif any(w in q_lower for w in ["neutral", "objective"]):
            detected_sentiment = "Neutral"

        return {
            "intent": intent,
            "category": detected_category,
            "sentiment": detected_sentiment,
            "raw_query": query,
        }