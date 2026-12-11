# Individual Contributions & Solo Engineering Log

**Developer:** Dana Bolden (`DBold26`)  
**Course:** ITAI 2373 — Natural Language Processing (Final Capstone Project)  
**Project:** NewsBot Intelligence System 2.0  

## Overview
As the sole developer on this capstone project, I designed, implemented, tested, and documented the complete end-to-end NewsBot 2.0 architecture, transforming the Midterm prototype into a modular, production-ready NLP system and full-stack Flask web application.

## Module-by-Module Breakdown
* **System Architecture & Configuration (`config/`, `src/newsbot_system.py`):** Designed modular package structure, centralized configuration management, model artifact persistence (`joblib` and `.npy` caching), and unified orchestration across all four core modules.
* **Data Processing & Feature Engineering (`src/data_processing/`):** Enhanced the Midterm preprocessing pipeline with automated NLTK resource checks, Regex normalization, lemmatization, and a custom `FeatureExtractor` combining 5,000-feature TF-IDF matrices with `MinMaxScaler`-normalized length features and `[0, 1]`-rescaled VADER sentiment scores.
* **Advanced Content Analysis Engine (`src/analysis/`):** Implemented probability-calibrated multi-class classification (`predict_with_confidence`), multi-level VADER sentiment and emotional tone profiling, spaCy Named Entity Recognition (`PERSON`, `ORG`, `GPE`, `MONEY`, `DATE`) with Subject–Verb–Object relationship extraction, and Latent Dirichlet Allocation (LDA) topic modeling with `pyLDAvis` interactive visualization.
* **Language Understanding & Generation (`src/language_models/`):** Built a hybrid TF-IDF/Transformer summarization engine (`brief`, `balanced`, `detailed` modes plus headline generation) and a dense semantic search engine powered by `sentence-transformers` (`all-MiniLM-L6-v2`) and cosine similarity.
* **Multilingual Intelligence (`src/multilingual/`):** Integrated deterministic language detection (`langdetect`) and automated translation (`deep-translator`) to support cross-lingual ingestion and analysis of non-English news articles.
* **Conversational Interface (`src/conversation/`):** Built an intent classifier (`search`, `summarize`, `analyze`, `topics`, `compare`), query parameter extractor, and context-aware conversation memory handler.
* **Full-Stack Flask Web Application (`app.py`, `templates/`, `static/`):** Developed a responsive web dashboard and REST API (`/analyze`, `/api/analyze`, `/query`) featuring real-time article intelligence reports, JSON export, and an interactive conversational news explorer.
* **Testing & Documentation (`tests/`, `notebooks/`, `reports/`):** Wrote end-to-end integration tests, a runnable master Jupyter notebook, technical documentation, executive summary, reflective journal, and presentation deliverables.