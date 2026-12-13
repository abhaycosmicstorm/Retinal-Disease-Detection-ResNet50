import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import cv2

from PIL import Image
from torchvision import models


# ==========================================
# CONFIGURATION
# ==========================================
import os

BASE = os.path.dirname(os.path.abspath(__file__))

APTOS_CHECKPOINT = os.path.join(
    BASE, "models", "best_resnet50_finetuned.pth"
)

ACRIMA_CHECKPOINT = os.path.join(
    BASE, "models", "best_acrima_resnet50.pth"
)


# ==========================================
# APTOS PREPROCESSING
# ==========================================

def preprocess_dr(image):

    img = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    mask = gray > 10

    coords = np.argwhere(mask)

    if len(coords) > 0:

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        img = img[y_min:y_max+1, x_min:x_max+1]

    h, w = img.shape[:2]

    scale = IMAGE_SIZE / max(h, w)

    new_w = int(w * scale)
    new_h = int(h * scale)

    img = cv2.resize(img, (new_w, new_h))

    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8
    )

    x = (IMAGE_SIZE - new_w) // 2
    y = (IMAGE_SIZE - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = img

    img = canvas.astype(np.float32) / 255.0

    img = (img - MEAN) / STD

    img = np.transpose(img, (2, 0, 1))

    tensor = torch.tensor(img, dtype=torch.float32)

    return tensor.unsqueeze(0)


# ==========================================
# ACRIMA PREPROCESSING
# ==========================================

def preprocess_glaucoma(image):

    img = np.array(image.convert("RGB"))

    img = cv2.resize(img, (384, 384))

    img = img.astype(np.float32) / 255.0

    img = (img - MEAN) / STD

    img = np.transpose(img, (2, 0, 1))

    tensor = torch.tensor(img, dtype=torch.float32)

    return tensor.unsqueeze(0)


# ==========================================
# LOAD DR MODEL
# ==========================================

@st.cache_resource
def load_dr_model():

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        5
    )

    checkpoint = torch.load(
        APTOS_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    return model


# ==========================================
# LOAD GLAUCOMA MODEL
# ==========================================

@st.cache_resource
def load_glaucoma_model():

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        1
    )

    checkpoint = torch.load(
        ACRIMA_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    return model


# ==========================================
# PREDICTION FUNCTIONS
# ==========================================

def predict_dr(image):

    model = load_dr_model()

    tensor = preprocess_dr(image)

    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[0][predicted_class].item()

    return predicted_class, confidence, probabilities[0].tolist()


def predict_glaucoma(image):

    model = load_glaucoma_model()

    tensor = preprocess_glaucoma(image)

    with torch.no_grad():

        output = model(tensor)

        probability = torch.sigmoid(output).item()

    prediction = "Glaucoma" if probability >= 0.5 else "Normal"

    return prediction, probability


# ==========================================
# STREAMLIT INTERFACE
# ==========================================

st.set_page_config(
    page_title="Retinal Disease Screening",
    page_icon="👁️",
    layout="centered"
)

st.title("👁️ Retinal Disease Screening System")

st.write(
    "Deep Learning Based Retinal Image Analysis"
)

st.warning(
    "Research prototype only. This application is not "
    "a medical diagnostic tool. Predictions require "
    "clinical confirmation by a qualified eye specialist."
)

st.divider()

option = st.selectbox(
    "Select Disease Detection Module",
    [
        "Diabetic Retinopathy",
        "Glaucoma"
    ]
)

uploaded_file = st.file_uploader(
    "Upload a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Retinal Image",
        use_container_width=True
    )

    if st.button("Analyze Image"):

        with st.spinner("Analyzing image..."):

            try:

                if option == "Diabetic Retinopathy":

                    predicted_class, confidence, probabilities = predict_dr(image)

                    st.subheader("DR Prediction")

                    st.success(
                        DR_CLASSES[predicted_class]
                    )

                    st.write(
                        f"Predicted-class probability: {confidence * 100:.2f}%"
                    )

                    st.subheader("Class Probabilities")

                    for i, prob in enumerate(probabilities):

                        st.write(
                            f"{DR_CLASSES[i]}: {prob * 100:.2f}%"
                        )

                        st.progress(float(prob))


                else:

                    prediction, probability = predict_glaucoma(image)

                    st.subheader("Glaucoma Prediction")

                    st.write(
                        f"Model glaucoma probability: {probability * 100:.2f}%"
                    )

                    if prediction == "Glaucoma":

                        st.error("Model prediction: Glaucoma")

                    else:

                        st.success("Model prediction: Normal")


            except Exception as e:

                st.error(f"Prediction error: {e}")


st.divider()

st.caption(
    "Models: ResNet50 | Datasets: APTOS 2019 and ACRIMA"
)