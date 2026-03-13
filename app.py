from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# Load trained model
model = load_model("model/plant_model.h5")

# Class names (10 classes)
class_names = [
    "Apple Scab",
    "Apple Black Rot",
    "Apple Cedar Rust",
    "Apple Healthy",
    "Tomato Early Blight",
    "Tomato Late Blight",
    "Tomato Leaf Mold",
    "Tomato Septoria Leaf Spot",
    "Tomato Spider Mites",
    "Tomato Healthy"
]

# Treatment suggestions
treatments = {
    "Apple Scab": "Use fungicide spray and remove infected leaves.",
    "Apple Black Rot": "Prune infected areas and apply copper fungicide.",
    "Apple Cedar Rust": "Apply fungicide and remove nearby cedar trees.",
    "Apple Healthy": "No disease detected. Plant is healthy.",

    "Tomato Early Blight": "Use fungicide and remove infected leaves.",
    "Tomato Late Blight": "Apply copper fungicide immediately.",
    "Tomato Leaf Mold": "Improve air circulation and reduce humidity.",
    "Tomato Septoria Leaf Spot": "Remove infected leaves and apply fungicide.",
    "Tomato Spider Mites": "Spray neem oil or insecticidal soap.",
    "Tomato Healthy": "Plant is healthy."
}

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = ""
    confidence_score = ""
    treatment = ""
    img_path = ""

    if request.method == "POST":

        file = request.files["file"]

        if file:

            # Save uploaded image
            img_path = os.path.join("static", file.filename)
            file.save(img_path)

            # Image preprocessing
            img = image.load_img(img_path, target_size=(128,128))
            img = image.img_to_array(img)
            img = np.expand_dims(img, axis=0)
            img = img / 255.0

            # Model prediction
            result = model.predict(img)

            pred_index = np.argmax(result)
            confidence = np.max(result)

            # Safe class mapping
            if pred_index < len(class_names):
                disease = class_names[pred_index]
            else:
                disease = "Unknown Disease"

            prediction = disease
            confidence_score = round(confidence * 100, 2)

            # Get treatment
            treatment = treatments.get(disease, "No treatment information available.")

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence_score,
        treatment=treatment,
        img_path=img_path
    )

if __name__ == "__main__":
    app.run(debug=True)