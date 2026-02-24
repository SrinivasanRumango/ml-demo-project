from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# ---- Load model + encoder (use correct filenames) ----
# Change these names to the files you actually saved:
MODEL_PATH = "model.pk1"
ENCODER_PATH = "label_encoder.pk1"   # e.g., "smoking_encoder.pkl"

model = joblib.load(MODEL_PATH)
smoking_encoder = joblib.load(ENCODER_PATH)

print("Model and encoder loaded successfully!!")


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Diabetes API is running"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not data:
            return jsonify({"error": "Missing JSON body"}), 400

        # IMPORTANT: match your model feature names exactly
        required = [
            "age",
            "hypertension",
            "heart_disease",
            "smoking_history",
            "bmi",
            "hba1c_level",
            "blood_glousce_level"
        ]

        # Check missing fields
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": "Missing fields", "missing": missing}), 400

        # Encode smoking history safely
        try:
            smoking_val = smoking_encoder.transform([str(data["smoking_history"])])[0]
        except Exception:
            return jsonify({
                "error": "Invalid smoking_history value",
                "allowed": list(smoking_encoder.classes_)
            }), 400

        # Build model input (order must match training columns)
        input_array = np.array([[
            float(data["age"]),
            float(data["hypertension"]),
            float(data["heart_disease"]),
            float(smoking_val),
            float(data["bmi"]),
            float(data["hba1c_level"]),
            float(data["blood_glousce_level"])
        ]], dtype=float)

        pred = int(model.predict(input_array)[0])
        result = "Diabetic" if pred == 1 else "Not Diabetic"

        # Optional probability (if model supports it)
        proba = None
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(input_array)[0][1])

        response = {"prediction": pred, "result": result}
        if proba is not None:
            response["probability_diabetic"] = round(proba, 4)

        return jsonify(response), 200

    except Exception as e:
        return jsonify({"error": "Server error", "details": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)