from flask import Flask, request, jsonify
from flask_cors import CORS
from app.rag_agent import generate_diagnosis
from app.utils import load_history

app = Flask(__name__)
CORS(app)

@app.route("/api/diagnostic", methods=["POST"])
def get_diagnostic():
    data = request.get_json()
    answers = data.get("answers", {})

    if not answers:
        return jsonify({"error": "Les réponses du patient sont manquantes"}), 400

    result = generate_diagnosis(answers)
    return jsonify({"diagnostic": result})

@app.route("/api/history", methods=["GET"])
def get_history():
    return jsonify(load_history())

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
