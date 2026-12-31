from pathlib import Path
import streamlit as st
from PIL import Image, UnidentifiedImageError

st.set_page_config(page_title="CMJRT | Image & Text Analysis", page_icon="🧠", layout="wide")
ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "cmjrt_model.pth"

st.title("CMJRT")
st.caption("Multimodal sentiment and sarcasm detection")
st.markdown("Upload a picture or meme and enter its accompanying caption.")

with st.sidebar:
    st.header("Model")
    st.write("BERT + Vision Transformer")
    st.write("Bidirectional cross-modal attention")
    st.caption("The exported checkpoint determines whether V1 or V2 is used.")
    st.divider()
    st.caption("Research prototype trained on Memotion memes. Predictions may be wrong, especially on unrelated photos, ambiguous captions, or non-English text.")

if not CHECKPOINT.is_file():
    st.warning("The trained checkpoint is missing. Export your selected checkpoint from Colab, name it cmjrt_model.pth, and place it in the models folder. Then refresh this page.")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_predictor(checkpoint, modified_time):
    from inference import Predictor
    return Predictor(checkpoint)


left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Image")
    uploaded = st.file_uploader(
        "Choose an image", type=["jpg", "jpeg", "png", "webp"]
    )
    image = None
    if uploaded is not None:
        try:
            uploaded.seek(0)
            with Image.open(uploaded) as source:
                image = source.convert("RGB")
            st.image(image, use_container_width=True)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            st.error("This image could not be read. Please upload another file.")

with right:
    st.subheader("Caption")
    caption = st.text_area(
        "Text accompanying the image",
        placeholder="What a wonderful day!",
        height=160
    )
    st.caption("The model uses up to 64 BERT token positions.")
    analyze = st.button(
        "Analyze image and text",
        type="primary",
        disabled=image is None or not caption.strip(),
        use_container_width=True
    )

if analyze:
    try:
        with st.spinner("Loading models / analyzing image and text…"):
            predictor = get_predictor(str(CHECKPOINT), CHECKPOINT.stat().st_mtime)
            scores = predictor.predict(caption.strip(), image)
    except Exception as error:
        st.error("Analysis failed. Check the checkpoint, installed dependencies, available memory and internet connection.")
        st.exception(error)
    else:
        st.divider()
        st.subheader("Analysis results")
        st.caption(f"{predictor.version} · {str(predictor.device).upper()}")
        sentiment_col, sarcasm_col = st.columns(2, gap="large")
        for col, task in ((sentiment_col, "sentiment"), (sarcasm_col, "sarcasm")):
            with col:
                values = scores[task]
                prediction = max(values, key=values.get)
                st.metric(task.title(), prediction)
                for label, value in values.items():
                    st.progress(float(value), text=f"{label}: {value:.1%}")
        st.caption("These are softmax scores, not calibrated confidence estimates or guaranteed interpretations.")
