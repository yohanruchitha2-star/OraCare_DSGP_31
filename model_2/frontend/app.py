"""frontend/app.py - Flask presentation layer: serves the intake form and forwards calls to the FastAPI backend.
Run:  python app.py   (set API_URL if the backend is not on port 8000)"""
import os

import requests
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")            # FastAPI backend


@app.route("/")
def intake():
    return render_template("intake.html")                               # the form page


@app.route("/subsites")
def subsites():                                                         # browser -> Flask -> FastAPI, so no CORS setup is needed
    r = requests.get(f"{API_URL}/model2/subsites", timeout=10)
    return jsonify(r.json()), r.status_code


@app.route("/predict-stage", methods=["POST"])
def predict_stage():
    try:
        r = requests.post(f"{API_URL}/predict-stage", json=request.get_json(), timeout=60)
        return jsonify(r.json()), r.status_code                         # pass the backend answer straight through
    except requests.RequestException:
        return jsonify({"detail": "The estimation service is not reachable. Please try again later."}), 503


if __name__ == "__main__":
    app.run(port=5000, debug=True)