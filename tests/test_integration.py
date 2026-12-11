import os
import sys

# Allow importing src from repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.newsbot_system import NewsBot2System


def run_integration_tests():
    print("Initializing NewsBot 2.0 system...")
    bot = NewsBot2System(use_transformer_summarizer=False)
    metrics = bot.initialize()
    assert metrics["classifier_test_accuracy"] > 0.90, "Classifier accuracy below expected threshold!"
    print(f"1. Initialization & Classification Accuracy Check Passed: {metrics['classifier_test_accuracy']:.2%}")

    # Test 2: English article end-to-end analysis
    sample_en = (
        "Apple Inc. reported record quarterly revenue of $123 billion on Thursday in Cupertino, "
        "driven by strong iPhone and cloud services growth. CEO Tim Cook praised the engineering team."
    )
    res_en = bot.analyze_article(sample_en, summary_type="brief")
    assert res_en.get("success") is True
    assert res_en["language"]["language_code"] == "en"
    assert len(res_en["entities"]) > 0
    assert len(res_en["topics"]) == 3
    print(f"2. English Pipeline Passed -> Category: {res_en['classification']['primary_category']}, Sentiment: {res_en['sentiment']['label']}")

    # Test 3: Multilingual auto-detection and translation
    sample_es = (
        "El gobierno anunció hoy una nueva inversión económica para impulsar las energías renovables "
        "y fortalecer los mercados financieros en Madrid."
    )
    res_es = bot.analyze_article(sample_es, summary_type="brief")
    assert res_es.get("success") is True
    assert res_es["language"]["language_code"] == "es"
    assert res_es["language"]["was_translated"] is True
    print(f"3. Multilingual Pipeline Passed -> Detected: {res_es['language']['language_name']}, Translated Category: {res_es['classification']['primary_category']}")

    # Test 4: Conversational interface & follow-up memory
    q1 = bot.query("Summarize negative tech articles")
    assert "answer" in q1 and len(q1["answer"]) > 0
    q2 = bot.query("What are the main topics?")
    assert q2["intent"] == "topics"
    print("4. Conversational Q&A Interface Passed!")
    print("\nALL INTEGRATION TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_integration_tests()