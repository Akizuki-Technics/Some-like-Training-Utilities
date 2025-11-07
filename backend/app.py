import csv
import os
from datetime import datetime
from typing import Dict

from flask import Flask, jsonify, request, send_from_directory

from model import LinearModel

# Configuration
EXPECTED_TEMP = float(os.environ.get("EXPECTED_TEMP", "50.0"))  # constant target temperature
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-3"))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model_store")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MODEL_PATH = os.path.join(MODEL_DIR, "model.json")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FRONTEND_DIR, exist_ok=True)

HISTORY_CSV = os.path.join(DATA_DIR, "history.csv")
LOSS_CSV = os.path.join(DATA_DIR, "loss.csv")
WEIGHTS_CSV = os.path.join(DATA_DIR, "weights.csv")

# Ensure CSV headers exist
if not os.path.exists(HISTORY_CSV):
    with open(HISTORY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp","step","expected_temp","current_temp","voltage","predicted_next_temp","suggested_voltage","loss"
        ])

if not os.path.exists(LOSS_CSV):
    with open(LOSS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step","loss"]) 

if not os.path.exists(WEIGHTS_CSV):
    with open(WEIGHTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step","w1","w2","b"]) 

# Load or init model
model = LinearModel.load(MODEL_PATH)

app = Flask(__name__, static_folder=None)


def suggest_voltage(current_temp: float) -> float:
    # If w2 is near zero, keep the same voltage (no information)
    if abs(model.w2) < 1e-8:
        return 0.0
    return (EXPECTED_TEMP - model.w1 * current_temp - model.b) / model.w2


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/tools")
def tools():
    return send_from_directory(FRONTEND_DIR, "tools.html")


@app.route("/frontend/<path:filename>")
def frontend_assets(filename: str):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/data/<path:filename>")
def data_files(filename: str):
    return send_from_directory(DATA_DIR, filename, as_attachment=False)


@app.route("/api/step", methods=["POST"])
def api_step():
    payload: Dict = request.get_json(force=True, silent=True) or {}
    try:
        current_temp = float(payload.get("current_temp"))
        voltage = float(payload.get("voltage"))
    except (TypeError, ValueError):
        return jsonify({"error": "current_temp and voltage must be provided as numbers"}), 400

    # Predict and train one step toward EXPECTED_TEMP
    result = model.train_step(current_temp=current_temp, voltage=voltage, target_temp=EXPECTED_TEMP, lr=LEARNING_RATE)
    pred_next_temp = result["pred"]
    loss = result["loss"]
    weights = result["weights"]

    # Suggested voltage using current weights
    v_suggest = suggest_voltage(current_temp)

    # Append CSV rows
    ts = datetime.utcnow().isoformat()
    with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([ts, model.step, EXPECTED_TEMP, current_temp, voltage, pred_next_temp, v_suggest, loss])

    with open(LOSS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([model.step, loss])

    with open(WEIGHTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([model.step, weights["w1"], weights["w2"], weights["b"]])

    # Persist model
    model.save(MODEL_PATH)

    return jsonify({
        "step": model.step,
        "expected_temp": EXPECTED_TEMP,
        "predicted_next_temp": pred_next_temp,
        "suggested_voltage": v_suggest,
        "loss": loss,
        "weights": weights,
    })


@app.route("/api/suggest", methods=["GET"])
def api_suggest():
    t = request.args.get("current_temp", request.args.get("temp"))
    if t is None:
        return jsonify({"error": "current_temp query parameter is required"}), 400
    try:
        current_temp = float(t)
    except ValueError:
        return jsonify({"error": "current_temp must be a number"}), 400
    v_suggest = suggest_voltage(current_temp)
    return jsonify({
        "current_temp": current_temp,
        "suggested_voltage": v_suggest,
        "weights": {"w1": model.w1, "w2": model.w2, "b": model.b},
        "expected_temp": EXPECTED_TEMP,
    })


@app.route("/api/log", methods=["POST"])
def api_log():
    payload: Dict = request.get_json(force=True, silent=True) or {}
    try:
        current_temp = float(payload.get("current_temp"))
        voltage = float(payload.get("voltage"))
    except (TypeError, ValueError):
        return jsonify({"error": "current_temp and voltage must be provided as numbers"}), 400

    # no training: compute prediction and loss with current weights only
    pred_next_temp = model.predict(current_temp, voltage)
    loss = float((pred_next_temp - EXPECTED_TEMP) ** 2)
    v_suggest = suggest_voltage(current_temp)

    ts = datetime.utcnow().isoformat()
    with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([ts, model.step, EXPECTED_TEMP, current_temp, voltage, pred_next_temp, v_suggest, loss])

    with open(LOSS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([model.step, loss])

    with open(WEIGHTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([model.step, model.w1, model.w2, model.b])

    return jsonify({
        "step": model.step,
        "expected_temp": EXPECTED_TEMP,
        "predicted_next_temp": pred_next_temp,
        "suggested_voltage": v_suggest,
        "loss": loss,
        "weights": {"w1": model.w1, "w2": model.w2, "b": model.b},
        "trained": False,
    })


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify({
        "step": model.step,
        "expected_temp": EXPECTED_TEMP,
        "weights": {"w1": model.w1, "w2": model.w2, "b": model.b}
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
