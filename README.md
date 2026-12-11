# NewsBot Intelligence System 2.0

**Author:** Dana Bolden (`DBold26`)  
**Course:** ITAI 2373 — Natural Language Processing Capstone  
**Repository:** https://github.com/DBold26/ITAI2373-NewsBot-Final

## Project Overview
**NewsBot Intelligence System 2.0** upgrades the Midterm classical NLP prototype into a modular, production-ready news intelligence platform and full-stack Flask web application. The system ingests unstructured English or non-English news articles and delivers automated multi-class categorization with confidence calibration, Latent Dirichlet Allocation (LDA) topic discovery, multi-dimensional sentiment profiling, named entity and Subject–Verb–Object relationship extraction, extractive/abstractive summarization, dense semantic similarity search, and conversational natural-language querying.

## System Architecture
- `app.py` — Full-stack Flask web dashboard & JSON REST API (`/analyze`, `/api/analyze`, `/query`)
- `requirements.txt` — Project dependencies
- `config/settings.py` — Centralized paths and model hyperparameters
- `src/newsbot_system.py` — Unified `NewsBot2System` orchestrator
- `src/data_processing/` — Regex/NLTK cleaning & MinMax-scaled TF-IDF features
- `src/analysis/` — Classifier, VADER Sentiment, spaCy NER/SVO, and LDA Topics
- `src/language_models/` — Hybrid Summarizer & Sentence-Transformer Semantic Search
- `src/multilingual/` — Language detection & automated English translation
- `src/conversation/` — Intent classification & context-aware Q&A engine
- `notebooks/NewsBot_2_0_Complete_Pipeline.ipynb` — End-to-end runnable Jupyter Notebook
- `tests/test_integration.py` — Automated integration test suite
- `templates/` & `static/` — Responsive HTML5, CSS3, and JavaScript web interface
- `data/` — Raw BBC News dataset & processed metadata
- `models/` — Cached joblib classifiers, LDA models, and embeddings
- `results/` — Interactive pyLDAvis exports and evaluation outputs
- `docs/individual_contributions.md` — Solo engineering and contribution log

## Core System Modules
1. **Advanced Content Analysis Engine (`src/analysis/`):** Combines a 5,000-feature sublinear TF-IDF vectorizer with `MinMaxScaler`-normalized text length features and `[0, 1]`-rescaled VADER sentiment scores (>97% test accuracy across Business, Entertainment, Politics, Sport, and Tech), alongside VADER emotional tone profiling, spaCy NER (`PERSON`, `ORG`, `GPE`, `MONEY`, `DATE`), SVO dependency triples, and 8-topic LDA modeling.
2. **Language Understanding & Generation (`src/language_models/`):** Provides configurable `brief`, `balanced`, and `detailed` article summarization, automated executive headline generation, and cosine-similarity semantic search powered by `all-MiniLM-L6-v2` embeddings across 1,490 indexed BBC News articles.
3. **Multilingual Intelligence (`src/multilingual/`):** Automatically identifies source languages via `langdetect` and translates non-English articles into English so downstream classification, entity extraction, and sentiment scoring work seamlessly across languages.
4. **Conversational Interface & Web Dashboard (`src/conversation/`, `app.py`):** Supports natural-language queries (`search`, `summarize`, `analyze`, `topics`, `compare`) with multi-turn follow-up context, exposed through both a responsive Flask web UI and `/api/analyze` + `/query` JSON endpoints.

## Quickstart & Local Execution
1. Clone the repository and install dependencies:
   `git clone https://github.com/DBold26/ITAI2373-NewsBot-Final.git && cd ITAI2373-NewsBot-Final && pip install -r requirements.txt && python -m spacy download en_core_web_sm`
2. Run the automated integration tests:
   `python tests/test_integration.py`
3. Launch the interactive Flask web application:
   `python app.py`
   Open `http://127.0.0.1:5000` in your browser to analyze articles in any language or query the news corpus conversationally.

## Individual Contributions
Completed independently by **Dana Bolden** (`DBold26`), covering end-to-end system architecture, NLP pipeline engineering, model persistence, integration testing, Flask web application development, and technical/business documentation. See `docs/individual_contributions.md` for full details.
