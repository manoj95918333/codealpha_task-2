# Handwritten Character Recognition

## Project Overview

This project is a Handwritten Character Recognition web application developed using Python, Flask, TensorFlow, and a Convolutional Neural Network (CNN).

The application allows the user to draw a handwritten digit on a canvas. The trained CNN model processes the drawing and predicts which digit it represents.

Currently, the project recognizes handwritten digits from **0 to 9**.

## Objective

The objective of this project is to identify handwritten characters using image processing and deep learning techniques.

The project follows the Handwritten Character Recognition task provided by CodeAlpha.

## Technologies Used

- Python
- Flask
- HTML
- CSS
- JavaScript
- NumPy
- Pillow (PIL)
- TensorFlow / Keras
- Convolutional Neural Network (CNN)

## Dataset

The project uses the **MNIST handwritten digit dataset** for training the CNN model.

The model is trained to recognize digits from:

`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`

## How It Works

1. The user draws a digit on the web canvas.
2. The drawing is sent from the frontend to the Flask backend.
3. The image is converted into numerical data.
4. The actual handwritten drawing is detected and cropped.
5. The image is resized to **28 × 28 pixels**.
6. The image is normalized between 0 and 1.
7. The processed image is given to the trained CNN model.
8. The CNN predicts the digit.
9. The predicted digit is displayed on the webpage.
