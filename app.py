import os

import streamlit as st
import torch
from image_input import decode_image
from transformers import AutoImageProcessor, AutoModelForImageClassification
from labels import interpret_label

DEFAULT_MODEL_ID = "umm-maybe/AI-image-detector"
DEFAULT_MODEL_REVISION = "c7e223baf11bc40528af364ba7bdea030ef42f9e"
MODEL_ID = os.getenv("AI_IMAGE_MODEL", DEFAULT_MODEL_ID)
MODEL_REVISION = os.getenv("AI_IMAGE_MODEL_REVISION") or (DEFAULT_MODEL_REVISION if MODEL_ID == DEFAULT_MODEL_ID else None)
MAX_FILE_MB = 10

st.set_page_config(page_title="AI Image Detector", page_icon="🔎", layout="centered")


@st.cache_resource(show_spinner="Downloading/loading the image classifier (first run may take a few minutes)…")
def load_model():
    if not MODEL_REVISION or len(MODEL_REVISION) != 40 or any(c not in '0123456789abcdef' for c in MODEL_REVISION.lower()):
        raise ValueError('A pinned model commit revision is required')
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
    model.eval()
    return processor, model


st.title("AI-Generated Image Detector")
st.caption("Research prototype · image classification · hosted web demo")
if MODEL_ID == DEFAULT_MODEL_ID and MODEL_REVISION == DEFAULT_MODEL_REVISION:
    st.error("Research only: the legacy model detected just 5 of 58 AI-generated images in a 140-image benchmark. Do not rely on it to authenticate images.")
else:
    st.warning("This configured model has not been independently approved for authenticity decisions.")
st.info(
    "Upload an image to get a model prediction. This is a screening aid, not proof of origin: "
    "edited photos, unseen generators, compression, and model bias can cause mistakes."
)

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "webp", "bmp"])
if uploaded:
    if uploaded.size > MAX_FILE_MB * 1024 * 1024:
        st.error(f"Please upload an image smaller than {MAX_FILE_MB} MB.")
        st.stop()
    try:
        image = decode_image(uploaded)
    except ValueError:
        st.error("Invalid, animated, or excessively large image.")
        st.stop()

    st.image(image, caption=f"Uploaded image · {image.width} × {image.height}", use_container_width=True)
    if st.button("Analyze image", type="primary", use_container_width=True):
        try:
            processor, model = load_model()
            inputs = processor(images=image, return_tensors="pt")
            with torch.inference_mode():
                logits = model(**inputs).logits
                probabilities = torch.softmax(logits, dim=-1)[0]
            index = int(torch.argmax(probabilities).item())
            labels = model.config.id2label
            raw_label = str(labels.get(index, labels.get(str(index), index)))
            confidence = float(probabilities[index].item())

            st.subheader(interpret_label(raw_label))
            st.metric("Model confidence for predicted class", f"{confidence:.1%}")
            st.caption(f"Model: {MODEL_ID} · raw class: {raw_label}")
            st.write("Class scores")
            score_rows = []
            for i, score in enumerate(probabilities.tolist()):
                label = str(labels.get(i, labels.get(str(i), i)))
                score_rows.append({"Class": label, "Score": f"{score:.1%}"})
            st.table(score_rows)
            st.warning(
                "Confidence is the model's score, not a calibrated probability that the image is AI-generated. "
                "Do not use this result as forensic proof."
            )
        except Exception as exc:
            st.error("The model could not be loaded or inference failed.")
            # Avoid exposing internal paths or provider errors to visitors.
            st.caption("Check internet access for the first model download and try again.")
else:
    st.markdown("**Demo flow:** upload image → Analyze image → inspect predicted class and class scores.")

with st.expander("Project scope and limitations"):
    st.markdown(
        "- This demo detects likely AI-generated versus real-looking images; it is not a face-swap/deepfake-video detector.\n"
        "- The pretrained model is downloaded from Hugging Face on first launch and then cached.\n"
        "- Results depend on the model's training data and may not generalize to new generators.\n"
        "- For a defensible evaluation, test on a held-out dataset containing generators absent from training."
    )
