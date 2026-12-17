
import hashlib
import logging
import json
import base64
import html
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from inference import FarmProtect, load_photo

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Farm-Protect | Leaf health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


def show_image(container, img, caption):

    if not isinstance(img, Image.Image):

        img = np.asarray(img)

        if np.issubdtype(img.dtype, np.floating):
            img = np.nan_to_num(img)

            if img.min() >= 0 and img.max() <= 1:
                img = img * 255

        img = np.clip(img, 0, 255).astype(np.uint8)

        if img.ndim == 3 and img.shape[-1] == 1:
            img = img.squeeze(-1)

        img = Image.fromarray(img)

    buffer = BytesIO()

    img.convert("RGB").save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    safe_caption = html.escape(caption)

    container.markdown(
        f"""
        <div style="text-align:center; margin:12px 0;">
            <img
                src="data:image/png;base64,{encoded}"
                alt="{safe_caption}"
                style="
                    width:100%;
                    max-height:600px;
                    object-fit:contain;
                    border-radius:12px;
                    display:block;
                "
            >
            <p style="
                color:#637568;
                font-size:14px;
                margin-top:10px;
            ">
                {safe_caption}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background:#f4f7f1;
}

[data-testid="stHeader"] {
    background:rgba(244,247,241,.90);
}

[data-testid="stSidebar"] {
    background:#e8efe5;
}

.block-container {
    padding-top:4.5rem;
    padding-bottom:3rem;
    max-width:1120px;
}

h1,h2,h3 {
    letter-spacing:-.025em;
}

div[data-testid="stMetric"] {
    background:#fff;
    padding:1rem;
    border:1px solid #d9e4d9;
    border-radius:12px;
}

div[data-testid="stFileUploader"] {
    border-radius:12px;
}

.farm-intro {
    margin-bottom:1.3rem;
    color:#4b6554;
    font-size:1.03rem;
}

.farm-banner {
    color:#205d3b;
    text-transform:uppercase;
    letter-spacing:.10em;
    font-size:.78rem;
    font-weight:700;
    margin-bottom:.4rem;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_model():
    return FarmProtect()


metadata = json.loads(
    (ROOT / "farm_protect_classes.json").read_text(
        encoding="utf-8"
    )
)


SAMPLE_DIR = ROOT

if not (ROOT / "manifest.json").exists():
    SAMPLE_DIR = ROOT / "samples"


samples = json.loads(
    (SAMPLE_DIR / "manifest.json").read_text(
        encoding="utf-8"
    )
)


with st.sidebar:

    st.header("🌿 Farm-Protect")

    st.caption("Smart Farmer Guidance System")

    st.divider()

    st.subheader("Supported crops")

    supported = {}

    for label in metadata["class_names"]:

        crop, disease = label.split(" - ", 1)

        supported.setdefault(crop, []).append(disease)

    for crop, diseases in supported.items():

        with st.expander(crop, expanded=True):

            for disease in diseases:

                st.write(f"• {disease}")

    st.divider()

    st.caption(
        "MobileNetV2 + Transformer Attention · "
        "Transfer Learning · Grad-CAM"
    )

    st.caption(
        "Academic demonstration. This image classifier "
        "is not a substitute for professional crop diagnosis."
    )


st.markdown(
    '<div class="farm-banner">PLANT HEALTH ANALYSIS</div>',
    unsafe_allow_html=True
)


st.title("Identify plant leaf diseases")


st.markdown(
    '<div class="farm-intro">'
    'Upload a clear corn, potato or tomato leaf image '
    'to see the predicted class and which image regions '
    'influenced the model.</div>',
    unsafe_allow_html=True
)


left, right = st.columns([1, 1.2], gap="large")

photo = None
photo_key = None
reference_label = None


with left:

    st.subheader("1. Select leaf image")

    source = st.radio(
        "Image source",
        ["Upload image", "Try a sample"],
        horizontal=True
    )

    data = None

    if source == "Upload image":

        upload = st.file_uploader(
            "Choose a JPG, PNG or WebP leaf photograph",
            type=["jpg", "jpeg", "png", "webp"],
            help="Maximum 10 MB and 20 megapixels."
        )

        if upload is not None:

            data = upload.getvalue()

    else:

        sample_labels = {
            record["reference_label"]: record
            for record in samples
        }

        selected = st.selectbox(
            "Choose a PlantVillage example",
            list(sample_labels)
        )

        sample = sample_labels[selected]

        data = (
            SAMPLE_DIR / sample["filename"]
        ).read_bytes()

        reference_label = sample["reference_label"]

        st.caption(
            "Real PlantVillage example; source label shown."
        )

    if data is not None:

        try:

            photo = load_photo(data)

            photo_key = hashlib.sha256(data).hexdigest()

            preview = photo.copy()

            preview.thumbnail((750, 750))

            show_image(
                st,
                preview,
                "Selected leaf image"
            )

        except (
            ValueError,
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError
        ) as error:

            st.error(f"Could not open image: {error}")

            photo = None

            photo_key = None

    analyze = st.button(
        "Analyze leaf",
        type="primary",
        width="stretch",
        disabled=photo is None
    )

    if analyze and photo is not None:

        try:

            with st.spinner(
                "Analyzing leaf and generating Grad-CAM..."
            ):

                result = get_model().predict_with_gradcam(
                    photo
                )

                st.session_state["farm_result"] = (
                    photo_key,
                    result
                )

        except Exception:

            st.session_state.pop("farm_result", None)

            st.error(
                "Prediction could not complete. "
                "Check the app logs or retry."
            )

            logging.exception(
                "Farm-Protect prediction failed"
            )


with right:

    st.subheader("2. Disease prediction")

    saved = st.session_state.get("farm_result")

    if (
        photo_key is not None
        and saved is not None
        and saved[0] == photo_key
    ):

        result = saved[1]

        crop, disease = result["label"].split(" - ", 1)

        st.caption(crop)

        st.markdown(f"## {disease}")

        st.metric(
            "Model confidence",
            f'{result["confidence"] * 100:.2f}%'
        )

        st.progress(
            float(result["confidence"])
        )

        if reference_label is not None:

            st.caption(
                f"Dataset reference label: {reference_label}"
            )

        if result["confidence"] < 0.60:

            st.warning(
                "Low model confidence. Try a clearer "
                "image or ask an agricultural expert."
            )

        else:

            st.caption(
                "Confidence is an uncalibrated model score, "
                "not a guarantee of disease."
            )

        st.markdown("**Top three model predictions**")

        for name, value in result["top3"]:

            st.write(
                f"{name} — {value * 100:.1f}%"
            )

            st.progress(
                float(value)
            )

    else:

        st.info(
            "Choose an image and click Analyze leaf "
            "to view the prediction."
        )


if (
    photo_key is not None
    and st.session_state.get(
        "farm_result", (None,)
    )[0] == photo_key
):

    result = st.session_state["farm_result"][1]

    st.divider()

    st.subheader("3. Explainable AI — Grad-CAM")

    a, b, c = st.columns(3, gap="medium")

    show_image(
        a,
        result["rgb"],
        "Model input"
    )

    show_image(
        b,
        result["heatmap"],
        "Grad-CAM heatmap"
    )

    show_image(
        c,
        result["overlay"],
        "Heatmap overlaid on the leaf"
    )

    if not result["heat_has_positive_activation"]:

        st.warning(
            "This image did not produce positive "
            "Grad-CAM activations."
        )

    st.caption(
        "Warmer colors indicate stronger positive influence "
        "on the selected class. The heatmap does not identify "
        "verified disease boundaries."
    )

    st.download_button(
        "Download prediction summary",
        data=json.dumps(
            {
                "prediction": result["label"],
                "model_confidence": float(
                    result["confidence"]
                ),
                "top_predictions": [
                    [name, float(value)]
                    for name, value in result["top3"]
                ],
                "reference_label": reference_label
            },
            indent=2
        ),
        file_name="farm_protect_prediction.json",
        mime="application/json"
    )


st.divider()

st.caption(
    "Trained model supplied by the project team. "
    "The app performs inference only. "
    "Example photos: PlantVillage tiny, derived from "
    "PlantVillage (Mohanty, Hughes & Salathé, 2016)."
)
