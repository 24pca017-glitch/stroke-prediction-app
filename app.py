from flask import Flask, render_template, request
import numpy as np
import pickle
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("ann_model_new.keras", compile=False)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict_page")
def predict_page():
    return render_template("predict.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = [float(x) for x in request.form.values()]
        input_array = np.array(input_data).reshape(1, -1)

        input_array = scaler.transform(input_array)
        prediction = model.predict(input_array)[0][0]

        if prediction > 0.5:
            result = "⚠️ High Stroke Risk"
        else:
            result = "✅ Low Stroke Risk"

        return render_template("result.html", prediction=result)

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)