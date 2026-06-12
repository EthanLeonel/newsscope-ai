"""NewsScope AI — Flask entry point."""
import os
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

_predictor = None

def _get_predictor():
    global _predictor
    if _predictor is None:
        from app.predictor import predict
        _predictor = predict
    return _predictor


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/classify", methods=["POST"])
def classify():
    data        = request.get_json(force=True)
    title       = (data.get("title") or "").strip()
    description = (data.get("description") or "").strip()

    if not title and not description:
        return jsonify({"error": "Provide at least a headline or body text."}), 400

    try:
        result = _get_predictor()(title, description)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
