from langdetect import detect_langs, DetectorFactory

# Ensure deterministic language detection results
DetectorFactory.seed = 42

LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "sw": "Swahili",
    "ar": "Arabic",
    "zh-cn": "Chinese (Simplified)",
    "nl": "Dutch",
    "ru": "Russian",
}


class LanguageDetector:
    """Identifies the source language of incoming news articles with probability confidence."""

    def detect(self, text: str) -> dict:
        if not text or len(text.strip()) < 10:
            return {
                "language_code": "en",
                "language_name": "English",
                "confidence": 1.0,
                "is_english": True,
            }

        try:
            candidates = detect_langs(text)
            top = candidates[0]
            code = str(top.lang)
            return {
                "language_code": code,
                "language_name": LANGUAGE_NAMES.get(code, code.upper()),
                "confidence": round(float(top.prob), 4),
                "is_english": code == "en",
            }
        except Exception:
            return {
                "language_code": "unknown",
                "language_name": "Unknown",
                "confidence": 0.0,
                "is_english": True,
            }