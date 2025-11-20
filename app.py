from flask import Flask, request, jsonify
import joblib
model = joblib.load("priority_model.pkl")

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data.get("text","")
    # preprocess
    text = preprocess(text)
    pred = model.predict([text])[0]
    proba = model.predict_proba([text]).tolist()[0] if hasattr(model,'predict_proba') else None
    return jsonify({"priority": int(pred), "proba": proba})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)  
