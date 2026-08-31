import streamlit as st
import torch
import numpy as np
import cv2
import pandas as pd
from PIL import Image

from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from lime import lime_image
from skimage.segmentation import mark_boundaries

from model import HybridCNNTransformer


# ---------- PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND) ----------

st.set_page_config(
    page_title="Chest X-ray AI Diagnosis",
    layout="wide"
)


# ---------- DEVICE ----------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- PAGE TITLE ----------

st.title("🩺 Chest X-ray AI Diagnosis System")


# ---------- LABELS ----------

LABELS = [
"Atelectasis",
"Cardiomegaly",
"Effusion",
"Infiltration",
"Mass",
"Nodule",
"Pneumonia"
]


# ---------- MEDICAL EXPLANATIONS ----------

DISEASE_INFO = {

"Atelectasis":"Collapse of lung tissue reducing oxygen exchange.",

"Cardiomegaly":"Enlargement of the heart due to cardiac conditions.",

"Effusion":"Fluid accumulation between lung membranes.",

"Infiltration":"Substances filling lung airspaces.",

"Mass":"Large abnormal lung growth.",

"Nodule":"Small round lung lesion.",

"Pneumonia":"Infection causing lung inflammation."
}


# ---------- LOAD MODEL ----------

@st.cache_resource
def load_model():

    model = HybridCNNTransformer(7).to(DEVICE)

    model.load_state_dict(
        torch.load("hybrid_best.pth", map_location=DEVICE)
    )

    model.eval()

    return model


model = load_model()


# ---------- IMAGE TRANSFORM ----------

transform = transforms.Compose([
transforms.Resize((224,224)),
transforms.ToTensor(),
transforms.Normalize(
[0.485,0.456,0.406],
[0.229,0.224,0.225]
)
])


# ---------- SIDEBAR SETTINGS ----------

st.sidebar.header("Settings")

threshold = st.sidebar.slider(
"Disease detection threshold",
0.1,0.9,0.3
)

show_gradcam = st.sidebar.checkbox("Show GradCAM",True)

show_lime = st.sidebar.checkbox("Show LIME explanation",False)


# ---------- FILE UPLOAD ----------

uploaded = st.file_uploader(
"Upload Chest X-ray Image",
type=["png","jpg","jpeg"]
)


if uploaded:

    image = Image.open(uploaded).convert("RGB")

    col1,col2 = st.columns(2)


    # ---------- LEFT COLUMN (IMAGE) ----------

    with col1:

        st.subheader("Input X-ray")

        st.image(image,width=400)


    img_tensor = transform(image).unsqueeze(0).to(DEVICE)


    # ---------- MODEL PREDICTION ----------

    with torch.no_grad():

        logits = model(img_tensor)

        probs = torch.sigmoid(logits)[0].cpu().numpy()


    chart_data = pd.DataFrame({
        "Disease": LABELS,
        "Probability": probs
    })


    # ---------- RIGHT COLUMN (PREDICTIONS) ----------

    with col2:

        st.subheader("Prediction Probabilities")

        st.bar_chart(chart_data.set_index("Disease"))


        st.subheader("Detected Diseases")

        detected=[]

        for i,p in enumerate(probs):

            if p > threshold:

                detected.append(LABELS[i])

                st.success(f"{LABELS[i]} : {p:.2f}")


    # ---------- GRADCAM ----------

    if show_gradcam:

        st.subheader("GradCAM Explanation")

        target_layer = model.cnn.conv_head

        cam = GradCAM(model=model,target_layers=[target_layer])

        grayscale_cam = cam(input_tensor=img_tensor)[0]

        img_np = np.array(image.resize((224,224))) / 255.0

        grayscale_cam = cv2.resize(grayscale_cam,(224,224))

        cam_image = show_cam_on_image(img_np,grayscale_cam)

        st.image(cam_image)


    # ---------- LIME ----------

    if show_lime:

        st.subheader("LIME Explanation")

        explainer = lime_image.LimeImageExplainer()


        def predict_fn(images):

            batch=[]

            for img in images:

                img=cv2.resize(img,(224,224))

                img=img/255

                img=(img-[0.485,0.456,0.406])/[0.229,0.224,0.225]

                img=np.transpose(img,(2,0,1))

                batch.append(img)

            batch=torch.tensor(batch).float().to(DEVICE)

            with torch.no_grad():

                preds=torch.sigmoid(model(batch))

            return preds.cpu().numpy()


        explanation = explainer.explain_instance(
            np.array(image),
            predict_fn,
            top_labels=1,
            num_samples=100
        )


        temp, mask = explanation.get_image_and_mask(
            explanation.top_labels[0],
            positive_only=True,
            num_features=5
        )

        st.image(mark_boundaries(temp/255.0,mask))


    # ---------- AI REPORT ----------

    st.subheader("AI Diagnostic Report")

    report=""

    if len(detected)==0:

        report="No significant abnormality detected."

        st.info(report)

    else:

        for disease in detected:

            text=f"{disease}: {DISEASE_INFO[disease]}"

            report+=text+"\n"

            st.write(text)


    st.download_button(
        "Download AI Report",
        report,
        file_name="ai_diagnosis_report.txt"
    )