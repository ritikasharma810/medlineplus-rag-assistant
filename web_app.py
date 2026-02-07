from flask import Flask, request, jsonify, render_template
from vanilla_rag import vanilla_rag_answer
from agentic_rag import agentic_rag_answer

app = Flask(__name__)

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/api/vanilla")
def api_vanilla():
    data = request.get_json(force=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question is required"}), 400

    out = vanilla_rag_answer(question)
    return jsonify({
        "mode": "vanilla",
        "question": question,
        "answer": out["answer"],
        "sources": out["sources"],
    })

@app.post("/api/agentic")
def api_agentic():
    data = request.get_json(force=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question is required"}), 400

    out = agentic_rag_answer(question)
    return jsonify({
        "mode": "agentic",
        "question": question,
        "answer": out["answer"],
        "sources": out["sources"],
        "debug": out.get("debug", {}),
    })

if __name__ == "__main__":
    # Visit: http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=True)
