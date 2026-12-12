
import gradio as gr
import pickle
import cv2
import numpy as np

# Load Decision Tree model
with open("vehicle_model.pkl", "rb") as file:
    model = pickle.load(file)


# Prediction function
def predict_vehicle(image):

    # Convert RGB to BGR (same as training)
    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Resize image
    img = cv2.resize(img, (64, 64))

    # Flatten image
    img = img.flatten()

    # Reshape image
    img = img.reshape(1, -1)

    # Predict vehicle
    prediction = model.predict(img)

    return str(prediction[0]).capitalize()


# Gradio application
demo = gr.Interface(
    fn=predict_vehicle,
    inputs=gr.Image(type="numpy", label="Upload Vehicle Image"),
    outputs=gr.Textbox(label="Predicted Vehicle"),
    title="Vehicle Classification",
    description="Upload a vehicle image to identify its category."
)

demo.launch()
