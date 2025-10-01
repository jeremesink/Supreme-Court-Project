from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# --- Load pickled models and vectorizer ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")
clf_paths = {
    "Alito_LR": os.path.join(BASE_DIR, "lr_alito.pkl"),
    "Alito_MNB": os.path.join(BASE_DIR, "mnb_alito.pkl"),
    "Kagan_LR": os.path.join(BASE_DIR, "lr_kagan.pkl"),
    "Kagan_MNB": os.path.join(BASE_DIR, "mnb_kagan.pkl")
}

# Load vectorizer
with open(vectorizer_path, "rb") as f:
    vectorizer = pickle.load(f)

# Load classifiers
classifiers = {}
for key, path in clf_paths.items():
    with open(path, "rb") as f:
        classifiers[key] = pickle.load(f)

# --- Flask routes ---
@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None  # default message
    if request.method == "POST":
        # Read inputs from form
        justice = request.form.get("justice")
        model_type = request.form.get("model")
        text = request.form.get("text")

        if justice and model_type and text:
            # Map to correct model
            model_key = f"{justice}_{model_type}"
            clf = classifiers.get(model_key)

            if clf:
                # Transform input and predict
                pred = clf.predict([text])[0]

                # Map prediction to human-readable text
                if pred == 1:
                    prediction_text = "Yes, the justice will vote with the majority."
                else:
                    prediction_text = "No, the justice will dissent."
            else:
                prediction_text = "Error: selected model not found."

    return render_template("index.html", prediction=prediction_text)




if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
