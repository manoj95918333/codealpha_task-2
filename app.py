# Import Flask tools for the web application
from flask import Flask, render_template, request, jsonify

# Import libraries needed to process the drawing
import numpy as np
import base64
import io

# Import PIL to convert and resize the image
from PIL import Image

# Import the trained CNN model
from tensorflow.keras.models import load_model


# Create the Flask application
app = Flask(__name__)


# Load our trained handwritten digit model
model = load_model("handwritten_digit_model.keras")


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Receive the handwritten drawing and predict the digit
@app.route("/predict", methods=["POST"])
def predict():

    # Get the image sent by the frontend
    data = request.get_json()
    image_data = data["image"].split(",")[1]

    # Convert the image data into an image
    image = Image.open(
        io.BytesIO(base64.b64decode(image_data))
    ).convert("L")

    # Convert image into numerical data
    image_array = np.array(image)

    # Find the actual white drawing
    coords = np.argwhere(image_array > 30)

    if coords.size > 0:

        # Find the boundaries of the drawing
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        # Crop only the digit
        image = image.crop((x_min, y_min, x_max + 1, y_max + 1))

        # Resize while keeping the digit shape
        width, height = image.size

        scale = 20 / max(width, height)

        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        image = image.resize((new_width, new_height))

        # Create a black 28x28 canvas
        canvas = Image.new("L", (28, 28), 0)

        # Put the digit in the center
        x_position = (28 - new_width) // 2
        y_position = (28 - new_height) // 2

        canvas.paste(image, (x_position, y_position))

        image = canvas

    # Convert to numerical data
    image = np.array(image).astype("float32") / 255.0

    # Give the image the shape expected by the CNN
    image = image.reshape(1, 28, 28, 1)

    # Ask the CNN to predict the digit
    prediction = model.predict(image)

    # Select the digit with the highest probability
    digit = int(np.argmax(prediction))

    # Send the prediction back to the frontend
    return jsonify({"prediction": digit})


# Run the Flask application
if __name__ == "__main__":
    app.run(debug=True)