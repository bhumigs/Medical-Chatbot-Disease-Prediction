
from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "Training_Cleaned.csv"
)

# Load trained model
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

# Get exact symptom columns used during training
training_data = pd.read_csv(DATA_PATH)

symptoms = [
    column for column in training_data.columns
    if column != "prognosis"
]


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    selected_symptoms = []

    if request.method == "POST":

        selected_symptoms = request.form.getlist("symptoms")

        if not selected_symptoms:
            prediction = "Please select at least one symptom."

        else:
            # Create input with all symptoms set to zero
            input_data = pd.DataFrame(
                [[0] * len(symptoms)],
                columns=symptoms
            )

            # Mark selected symptoms as present
            for symptom in selected_symptoms:
                if symptom in symptoms:
                    input_data.loc[0, symptom] = 1

            # Predict disease label
            prediction = model.predict(input_data)[0]

    return render_template(
        "index.html",
        symptoms=symptoms,
        prediction=prediction,
        selected_symptoms=selected_symptoms
    )


if __name__ == "__main__":
    app.run(debug=True)
