import json
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
FEATURES = ["songuoi", "maylanh", "quat", "tulanh", "sogiobatmaylanh", "dientichphong", "tang", "loainha"]

app = Flask(__name__)
CORS(app)

model = joblib.load(MODEL_DIR / "electric_bill_model.joblib")  # fallback model: dự đoán trực tiếp tiền điện
kwh_model_path = MODEL_DIR / "kwh_model.joblib"
kwh_model = joblib.load(kwh_model_path) if kwh_model_path.exists() else None
metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
test_results = json.loads((MODEL_DIR / "test_results.json").read_text(encoding="utf-8"))
preview = json.loads((MODEL_DIR / "dataset_preview.json").read_text(encoding="utf-8"))
outliers_path = MODEL_DIR / "outliers_removed.json"
outliers_removed = json.loads(outliers_path.read_text(encoding="utf-8")) if outliers_path.exists() else []


def parse_payload(payload: dict) -> dict:
    data = {}
    limits = {
        "songuoi": (1, 20), "maylanh": (0, 8), "quat": (0, 20), "tulanh": (0, 1),
        "sogiobatmaylanh": (0, 24), "dientichphong": (5, 100), "tang": (0, 30), "loainha": (0, 3)
    }
    for key in FEATURES:
        value = payload.get(key)
        if value is None or value == "":
            raise ValueError(f"Thiếu trường {key}")
        value = float(value)
        lo, hi = limits[key]
        value = min(max(value, lo), hi)
        data[key] = value
    if data["maylanh"] == 0:
        data["sogiobatmaylanh"] = 0
    return data


def parse_price_per_kwh(payload: dict) -> float:
    """Đơn giá điện do người dùng chọn, ví dụ 3200/3500/3800/4000đ/kWh."""
    value = payload.get("price_per_kwh", payload.get("tien_kwh", payload.get("tienPerKwh", 3500)))
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 3500
    # Giới hạn miền hợp lý để tránh nhập nhầm quá thấp/quá cao.
    return min(max(value, 1000), 10000)


def level_label(amount: float) -> str:
    if amount < 250_000:
        return "Thấp"
    if amount < 700_000:
        return "Trung bình"
    if amount < 1_200_000:
        return "Cao"
    return "Rất cao"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metrics")
def api_metrics():
    return jsonify(metrics)


@app.route("/api/test-results")
def api_test_results():
    return jsonify(test_results)


@app.route("/api/dataset-preview")
def api_dataset_preview():
    return jsonify(preview)


@app.route("/api/outliers")
def api_outliers():
    return jsonify(outliers_removed)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        payload = request.get_json(force=True) or {}
        data = parse_payload(payload)
        price_per_kwh = parse_price_per_kwh(payload)
        x = np.array([[data[f] for f in FEATURES]])

        # Logic mới: mô hình dự đoán kWh trước, sau đó tiền điện = kWh × đơn giá người dùng chọn.
        # Cách này phù hợp phòng trọ vì mỗi nơi có giá 3.200/3.500/3.800/4.000đ/kWh khác nhau.
        if kwh_model:
            kwh = max(0, float(kwh_model.predict(x)[0]))
        else:
            fallback_amount = max(0, float(model.predict(x)[0]))
            kwh = fallback_amount / float(metrics.get("average_price_per_kwh", 3500))

        amount = max(0, kwh * price_per_kwh)
        return jsonify({
            "ok": True,
            "input": data,
            "price_per_kwh": round(price_per_kwh),
            "prediction": round(amount),
            "kwh": round(kwh, 1),
            "formula": f"{round(kwh, 1)} kWh × {round(price_per_kwh):,} đ/kWh",
            "per_person": round(amount / max(data["songuoi"], 1)),
            "per_day": round(amount / 30),
            "level": level_label(amount),
            "created_at": datetime.now().isoformat(timespec="seconds")
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
