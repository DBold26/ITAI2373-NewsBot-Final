import os
import pandas as pd
from sklearn.model_selection import train_test_split
from config.settings import RAW_DATA_PATH, PROCESSED_DATA_PATH, RANDOM_STATE
from src.data_processing.text_preprocessor import TextPreprocessor
from src.analysis.classifier import AdvancedNewsClassifier
from src.analysis.sentiment_analyzer import AdvancedSentimentAnalyzer
from src.analysis.ner_extractor import EntityRelationshipExtractor
from src.analysis.topic_modeler import TopicModeler
from src.language_models.summarizer import IntelligentSummarizer
from src.language_models.embeddings import SemanticSearchEngine
from src.multilingual.translator import MultilingualProcessor
from src.conversation.query_processor import ConversationalInterface


class NewsBot2System:
    """
    Unified orchestrator integrating all NewsBot 2.0 NLP modules:
    Preprocessing, Classification, Sentiment, NER + SVO Relations, LDA Topic Modeling,
    Summarization, Semantic Search, Multilingual Translation, and Conversational Q&A.
    """

    def __init__(self, use_transformer_summarizer: bool = False):
        self.preprocessor = TextPreprocessor()
        self.classifier = AdvancedNewsClassifier()
        self.sentiment_analyzer = AdvancedSentimentAnalyzer()
        self.ner_extractor = EntityRelationshipExtractor()
        self.topic_modeler = TopicModeler()
        self.summarizer = IntelligentSummarizer(use_transformer=use_transformer_summarizer)
        self.search_engine = SemanticSearchEngine()
        self.multilingual = MultilingualProcessor()
        self.conversation = ConversationalInterface(self)
        self.corpus_df = None
        self.metrics = {}

    def initialize(self, data_path: str = RAW_DATA_PATH, force_retrain: bool = False) -> dict:
        """Load dataset, train or restore saved models, and build the semantic search index."""
        df = pd.read_csv(data_path)
        df = df.dropna(subset=["Text", "Category"]).reset_index(drop=True)
        self.corpus_df = df

        texts = df["Text"].tolist()
        labels = df["Category"].tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
        )

        # 1. Classifier (load cached if available, otherwise train & save)
        if not force_retrain and self.classifier.load():
            eval_res = self.classifier.evaluate(X_test, y_test)
            self.metrics["classifier_test_accuracy"] = eval_res["accuracy"]
        else:
            self.classifier.train(X_train, y_train)
            self.classifier.save()
            eval_res = self.classifier.evaluate(X_test, y_test)
            self.metrics["classifier_test_accuracy"] = eval_res["accuracy"]

        # 2. Topic Modeler
        if not force_retrain and self.topic_modeler.load():
            pass
        else:
            self.topic_modeler.fit(texts)
            self.topic_modeler.save()

        # 3. Semantic Search Index + Metadata
        if not force_retrain and os.path.exists(PROCESSED_DATA_PATH):
            processed_df = pd.read_csv(PROCESSED_DATA_PATH)
        else:
            sentiments = [self.sentiment_analyzer.analyze(t) for t in texts]
            processed_df = df.copy()
            processed_df["sentiment"] = [s["label"] for s in sentiments]
            processed_df["compound"] = [s["compound"] for s in sentiments]
            os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
            processed_df.to_csv(PROCESSED_DATA_PATH, index=False)

        self.corpus_df = processed_df
        metadata = [
            {
                "article_id": int(row.get("ArticleId", idx)),
                "category": str(row["Category"]),
                "sentiment": str(row["sentiment"]),
                "compound": float(row["compound"]),
            }
            for idx, row in processed_df.iterrows()
        ]
        self.search_engine.build_index(texts, metadata=metadata, force_recompute=force_retrain)
        return self.metrics

    def analyze_article(self, raw_text: str, summary_type: str = "balanced") -> dict:
        """Run end-to-end NewsBot 2.0 intelligence pipeline on any single article."""
        if not raw_text or len(raw_text.strip()) < 15:
            return {"error": "Please provide at least 15 characters of article text."}

        # Step 1: Multilingual detection & translation to English
        lang_result = self.multilingual.process_text(raw_text, target_lang="en")
        english_text = lang_result["english_text"]

        # Step 2: Text cleaning & statistics
        cleaned_display = self.preprocessor.clean_raw_text(english_text)
        stats = self.preprocessor.get_text_stats(cleaned_display)

        # Step 3: Classification with confidence
        classification = self.classifier.predict_with_confidence(cleaned_display)

        # Step 4: Sentiment & emotional tone
        sentiment = self.sentiment_analyzer.analyze(cleaned_display)

        # Step 5: Named Entities & SVO relationships
        ner_data = self.ner_extractor.extract_entities(cleaned_display)
        relationships = self.ner_extractor.extract_relationships(cleaned_display)

        # Step 6: Latent Topics
        topics = self.topic_modeler.get_article_topics(cleaned_display, top_k=3)

        # Step 7: Summarization & Headline Generation
        summary = self.summarizer.summarize(cleaned_display, summary_type=summary_type)

        # Step 8: Similar Articles from Corpus
        similar_articles = self.search_engine.search(cleaned_display, top_k=3)

        return {
            "success": True,
            "language": lang_result,
            "statistics": stats,
            "classification": classification,
            "sentiment": sentiment,
            "entities": ner_data["entities"],
            "entity_distribution": ner_data["type_distribution"],
            "relationships": relationships,
            "topics": topics,
            "summary": summary,
            "similar_articles": similar_articles,
        }

    def query(self, user_query: str) -> dict:
        """Handle conversational natural-language queries."""
        return self.conversation.process_query(user_query)