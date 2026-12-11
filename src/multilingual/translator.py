from deep_translator import GoogleTranslator
from src.multilingual.language_detector import LanguageDetector


class MultilingualProcessor:
    """
    Detects article language, translates non-English content into English for
    unified downstream NLP analysis, and supports cross-lingual comparisons.
    """

    def __init__(self):
        self.detector = LanguageDetector()

    def process_text(self, text: str, target_lang: str = "en") -> dict:
        """Detect language and translate to target language if needed."""
        lang_info = self.detector.detect(text)

        if lang_info["is_english"] and target_lang == "en":
            return {
                **lang_info,
                "was_translated": False,
                "original_text": text,
                "english_text": text,
            }

        try:
            # Chunk text safely under GoogleTranslator's 4,500-char request limit
            chunks = [text[i : i + 4000] for i in range(0, len(text), 4000)]
            translated_chunks = [
                GoogleTranslator(source="auto", target=target_lang).translate(chunk)
                for chunk in chunks
            ]
            translated_text = " ".join(translated_chunks)
        except Exception as exc:
            translated_text = text
            lang_info["translation_error"] = str(exc)

        return {
            **lang_info,
            "was_translated": True,
            "original_text": text,
            "english_text": translated_text,
        }