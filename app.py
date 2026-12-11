import os
from flask import Flask, render_template, request, jsonify, flash
from src.newsbot_system import NewsBot2System

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "newsbot2-itai2373-secret")

# Initialize and load/train NewsBot 2.0 on startup
newsbot = NewsBot2System(use_transformer_summarizer=False)
startup_metrics = newsbot.initialize()


@app.route("/")
def home():
    return render_template("index.html", metrics=startup_metrics)


@app.route("/analyze", methods=["POST"])
def analyze_article():
    raw_text = request.form.get("text", "").strip()
    summary_type = request.form.get("summary_type", "balanced")

    if not raw_text:
        flash("Please enter or paste a news article to analyze.", "error")
        return render_template("index.html", metrics=startup_metrics)

    result = newsbot.analyze_article(raw_text, summary_type=summary_type)
    if "error" in result:
        flash(result["error"], "error")
        return render_template("index.html", metrics=startup_metrics)

    return render_template("results.html", result=result, original_text=raw_text)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()
    summary_type = data.get("summary_type", "balanced")
    if not text:
        return jsonify({"error": "No text provided"}), 400
    return jsonify(newsbot.analyze_article(text, summary_type=summary_type))


@app.route("/query", methods=["POST"])
def conversational_query():
    data = request.get_json(silent=True) or {}
    user_query = data.get("query", "").strip()
    if not user_query:
        return jsonify({"error": "Please enter a question."}), 400
    response = newsbot.query(user_query)
    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)