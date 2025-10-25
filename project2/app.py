from flask import Flask, request, render_template
import numpy as np
import joblib
from sklearn.datasets import load_iris

# Initialize Flask app
app = Flask(__name__)

# --------------------------
# Load trained model
# --------------------------
try:
    model = joblib.load("model.pkl")
    print("✅ Iris model loaded successfully.")
except FileNotFoundError:
    print("❌ Model file not found.")
    model = None

# Load class names for display
iris = load_iris()
class_names = iris.target_names


# --------------------------
# Home page route
# --------------------------
@app.route("/")
def index():
    return render_template("index.html")


# --------------------------
# Prediction route
# --------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template("index.html", prediction_text="Model not loaded")

    try:
        # Extract input features from HTML form
        sepal_length = float(request.form["sepal_length"])
        sepal_width = float(request.form["sepal_width"])
        petal_length = float(request.form["petal_length"])
        petal_width = float(request.form["petal_width"])

        # Prepare feature array for prediction
        final_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

        # Predict using loaded model
        prediction = model.predict(final_features)
        predicted_class = class_names[prediction[0]]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Iris species: {predicted_class.capitalize()}",
        )

    except Exception as e:
        print("❌ Error during prediction:", e)
        return render_template("index.html", prediction_text="An error occurred.")


