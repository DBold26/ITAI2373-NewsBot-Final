document.addEventListener("DOMContentLoaded", function () {
    const textarea = document.getElementById("text");
    const charCount = document.getElementById("charCount");
    const form = document.getElementById("analysisForm");

    if (textarea && charCount) {
        textarea.addEventListener("input", () => {
            charCount.textContent = textarea.value.length;
        });
    }

    if (form) {
        form.addEventListener("submit", () => {
            const btn = document.getElementById("analyzeBtn");
            if (btn) {
                btn.querySelector(".btn-text").style.display = "none";
                btn.querySelector(".btn-loading").style.display = "inline";
                btn.disabled = true;
            }
        });
    }

    const queryInput = document.getElementById("queryInput");
    if (queryInput) {
        queryInput.addEventListener("keypress", (e) => {
            if (e.key === "Enter") sendQuery();
        });
    }
});

async function sendQuery() {
    const input = document.getElementById("queryInput");
    const history = document.getElementById("chatHistory");
    const query = input.value.trim();
    if (!query) return;

    const userDiv = document.createElement("div");
    userDiv.className = "user-msg";
    userDiv.textContent = query;
    history.appendChild(userDiv);
    input.value = "";

    const botDiv = document.createElement("div");
    botDiv.className = "bot-msg";
    botDiv.textContent = "Thinking...";
    history.appendChild(botDiv);
    history.scrollTop = history.scrollHeight;

    try {
        const res = await fetch("/query", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query })
        });
        const data = await res.json();
        let reply = data.answer || data.error || "No response.";
        if (data.matches && data.matches.length > 0) {
            reply += "\n\nTop Matching Articles:";
            data.matches.forEach((m, i) => {
                reply += `\n${i + 1}. [${m.metadata.category.toUpperCase()} | ${m.metadata.sentiment}] ${m.text_preview}`;
            });
        }
        botDiv.textContent = reply;
    } catch (err) {
        botDiv.textContent = "Error reaching NewsBot query API.";
    }
    history.scrollTop = history.scrollHeight;
}

function downloadResults() {
    if (typeof analysisResults === "undefined") return;
    const blob = new Blob(
        [JSON.stringify({ timestamp: new Date().toISOString(), original_text: originalText, analysis: analysisResults }, null, 2)],
        { type: "application/json" }
    );
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "newsbot2_analysis_report.json";
    link.click();
}