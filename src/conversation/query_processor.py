from src.conversation.intent_classifier import IntentClassifier


class ConversationalInterface:
    """
    Processes natural-language queries against the NewsBot corpus, maintains
    conversation history for follow-ups, and synthesizes clear answers.
    """

    def __init__(self, newsbot_system):
        self.newsbot = newsbot_system
        self.intent_classifier = IntentClassifier()
        self.history = []

    def process_query(self, user_query: str) -> dict:
        if not user_query or not user_query.strip():
            return {"answer": "Please enter a question or search query.", "results": []}

        parsed = self.intent_classifier.classify(user_query)

        # Follow-up context resolution: reuse previous category if user asks "what about negative ones?"
        if parsed["category"] is None and self.history:
            last_turn = self.history[-1]["parsed"]
            if any(w in user_query.lower() for w in ["them", "those", "that", "what about", "more"]):
                parsed["category"] = last_turn.get("category")

        intent = parsed["intent"]
        category = parsed["category"]
        sentiment_filter = parsed["sentiment"]

        # Retrieve top semantically matching articles from the corpus
        matches = self.newsbot.search_engine.search(
            query=user_query,
            top_k=8,
            category_filter=category,
        )

        # Apply optional sentiment filter using stored metadata
        if sentiment_filter:
            filtered = [
                m for m in matches
                if m["metadata"].get("sentiment", "").lower() == sentiment_filter.lower()
            ]
            if filtered:
                matches = filtered

        top_matches = matches[:3]

        # Generate intent-specific response
        if intent == "topics":
            topics = self.newsbot.topic_modeler.get_all_topics(n_words=5)
            topic_lines = [f"- **{t['label']}**" for t in topics]
            answer = "Here are the main latent topics discovered across the news corpus:\n" + "\n".join(topic_lines)

        elif intent == "summarize" and top_matches:
            combined_text = " ".join(
                self.newsbot.corpus_df.iloc[m["index"]]["Text"] for m in top_matches
            )
            summary_out = self.newsbot.summarizer.summarize(combined_text, summary_type="balanced")
            answer = (
                f"**Executive Summary ({len(top_matches)} matching articles):**\n"
                f"{summary_out['summary']}"
            )

        elif intent == "analyze" and top_matches:
            sentiments = [m["metadata"].get("sentiment", "Neutral") for m in top_matches]
            compounds = [m["metadata"].get("compound", 0.0) for m in top_matches]
            avg_score = round(sum(compounds) / max(len(compounds), 1), 3)
            cat_label = category.capitalize() if category else "matching"
            answer = (
                f"Across the top {len(top_matches)} {cat_label} articles for your query, "
                f"the average VADER sentiment compound score is **{avg_score}** "
                f"(labels: {', '.join(sentiments)})."
            )

        elif top_matches:
            cat_note = f" in **{category.capitalize()}**" if category else ""
            answer = f"Found {len(top_matches)} relevant articles{cat_note} matching your query:"

        else:
            answer = "No matching articles were found in the indexed corpus for that query."

        response_payload = {
            "query": user_query,
            "intent": intent,
            "filters_applied": {
                "category": category,
                "sentiment": sentiment_filter,
            },
            "answer": answer,
            "matches": top_matches,
        }

        self.history.append({"parsed": parsed, "response": response_payload})
        return response_payload