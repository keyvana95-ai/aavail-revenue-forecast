import os
from flask import Flask, jsonify, request, send_from_directory
from model import model_train, model_load, model_predict, MODEL_VERSION
from logger import LOG_DIR

app = Flask(__name__)
_cache = {}


def _get_models(test):
    prefix = "test" if test else "sl"
    if prefix not in _cache:
        _cache[prefix] = model_load(prefix=prefix)
    return _cache[prefix]


@app.route("/")
def home():
    return jsonify({"service": "AAVAIL revenue forecast", "model_version": MODEL_VERSION})


@app.route("/train", methods=["POST"])
def train():
    body = request.get_json(silent=True) or {}
    test = body.get("mode") == "test"
    try:
        model_train(test=test)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    _cache.pop("test" if test else "sl", None)
    return jsonify({"status": "trained", "mode": "test" if test else "production"})


@app.route("/predict", methods=["GET", "POST"])
def predict():
    params = request.get_json(silent=True) or request.args
    missing = [k for k in ("country", "year", "month", "day") if k not in params]
    if missing:
        return jsonify({"error": f"missing parameters: {', '.join(missing)}"}), 400
    test = params.get("mode") == "test"
    try:
        all_data, all_models = _get_models(test)
        result = model_predict(params["country"], params["year"], params["month"], params["day"],
                               all_data, all_models, test=test)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(result)


@app.route("/logs/<filename>", methods=["GET"])
def logs(filename):
    if not filename.endswith(".log"):
        return jsonify({"error": "only .log files can be requested"}), 400
    if not os.path.exists(os.path.join(LOG_DIR, filename)):
        return jsonify({"error": f"log file {filename} not found"}), 404
    return send_from_directory(LOG_DIR, filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
