
import streamlit as st
import torch
import html
import hashlib

from PIL import Image

from src.image_preprocessing import get_image_transform
from src.predict_flickr30k import load_image_encoder
from src.generate_flickr30k import (
    load_caption_model,
    generate_caption
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Image Caption ",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.html("""
<style>

    .stApp {
        background:
            radial-gradient(
                circle at 50% 0%,
                #1e293b 0%,
                #0b1120 55%,
                #080d18 100%
            );
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .hero {
        text-align: center;
        padding: 35px 10px 45px 10px;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.13);
        color: #A5B4FC;
        border: 1px solid rgba(129, 140, 248, 0.3);
        border-radius: 30px;
        padding: 8px 18px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 22px;
    }

    .hero-title {
        font-size: clamp(38px, 6vw, 58px);
        font-weight: 850;
        letter-spacing: -2px;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }

    .hero-title span {
        background: linear-gradient(90deg, #818CF8, #38BDF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        color: #94A3B8;
        font-size: 17px;
        line-height: 1.8;
        margin-top: 18px;
    }

    .section-heading {
        color: #F1F5F9;
        font-size: 21px;
        font-weight: 750;
        margin: 12px 0 17px 0;
    }

    /* Upload area */
    [data-testid="stFileUploader"] {
        background: rgba(30, 41, 59, 0.55);
        border: 2px dashed #475569;
        border-radius: 18px;
        padding: 22px;
        transition: all 0.25s ease;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: #818CF8;
        background: rgba(49, 46, 129, 0.16);
    }

    [data-testid="stFileUploaderDropzone"] {
        background: transparent;
        border: none;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] {
        color: #CBD5E1;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #94A3B8;
    }

    /* Image preview */
    [data-testid="stImage"] img {
        border-radius: 16px;
        border: 1px solid #334155;
    }

    /* Generate button */
    .stButton > button {
        width: 100%;
        min-height: 52px;
        border: none;
        border-radius: 12px;
        background: linear-gradient(100deg, #6366F1, #0EA5E9);
        color: #FFFFFF;
        font-size: 16px;
        font-weight: 750;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        border: none;
        color: #FFFFFF;
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.3);
    }

    /* Caption card */
    .caption-card {
        background: linear-gradient(
            135deg,
            rgba(30, 41, 59, 0.95),
            rgba(30, 58, 80, 0.85)
        );
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 25px;
        margin-top: 20px;
    }

    .caption-label {
        color: #818CF8;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1.5px;
        margin-bottom: 15px;
    }

    .caption-text {
        color: #F8FAFC;
        font-size: 21px;
        line-height: 1.7;
        font-weight: 550;
        overflow-wrap: anywhere;
    }

    /* Empty state */
    .empty-state {
        text-align: center;
        padding: 35px 15px;
        background: rgba(30, 41, 59, 0.35);
        border: 1px solid #263449;
        border-radius: 16px;
        margin-top: 15px;
    }

    .empty-icon {
        font-size: 42px;
        margin-bottom: 12px;
    }

    .empty-title {
        color: #E2E8F0;
        font-size: 17px;
        font-weight: 700;
    }

    .empty-description {
        color: #94A3B8;
        font-size: 14px;
        margin-top: 8px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #64748B;
        font-size: 13px;
        line-height: 1.8;
        padding-top: 45px;
    }

    [data-testid="stFileUploaderFileName"] {
        color: #E2E8F0;
    }

    hr {
        border-color: #263449;
        margin: 35px 0;
    }

</style>
""")


# ==================================================
# LOAD MODELS
# ==================================================

@st.cache_resource
def load_models():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, word_to_idx, idx_to_word, max_length = (
        load_caption_model(device)
    )

    encoder = load_image_encoder(device)

    transform = get_image_transform(
        config_name="config_flickr30k.yaml"
    )

    return (
        model,
        encoder,
        transform,
        word_to_idx,
        idx_to_word,
        max_length,
        device
    )


# ==================================================
# HEADER
# ==================================================

st.html("""
<div class="hero">
    <div class="hero-badge">
        ✦ DEEP LEARNING PROJECT
    </div>
    <h1 class="hero-title">
        Image <span>Caption </span>
    </h1>
    <p class="hero-subtitle">
        Turn your images into meaningful words.
        <br>
        Upload an image and let AI describe what it sees.
    </p>
</div>
""")


# ==================================================
# UPLOAD SECTION
# ==================================================

st.markdown(
    '<div class="section-heading">📤 Upload Your Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG",
    label_visibility="collapsed"
)


# ==================================================
# IMAGE PREVIEW AND CAPTION GENERATION
# ==================================================

if uploaded_file is not None:

    try:

        image_bytes = uploaded_file.getvalue()

        image_signature = hashlib.sha256(
            image_bytes
        ).hexdigest()

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("---")

        image_col, result_col = st.columns(
            [1, 1],
            gap="large"
        )

        # Image preview
        with image_col:

            st.markdown(
                '<div class="section-heading">🖼️ Your Image</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"📄 {uploaded_file.name}"
            )

        # Caption generation
        with result_col:

            st.markdown(
                '<div class="section-heading">✨ AI Description</div>',
                unsafe_allow_html=True
            )

            generate_button = st.button(
                "✦ Generate Caption",
                type="primary",
                use_container_width=True
            )

            if generate_button:

                try:

                    with st.spinner(
                        "AI is analyzing your image..."
                    ):

                        (
                            model,
                            encoder,
                            transform,
                            word_to_idx,
                            idx_to_word,
                            max_length,
                            device
                        ) = load_models()

                        # Preprocess image
                        image_tensor = transform(
                            image
                        ).unsqueeze(0).to(device)

                        # Extract image features
                        with torch.no_grad():

                            image_feature = encoder(
                                image_tensor
                            ).squeeze(0).cpu()

                        # Generate caption
                        caption = generate_caption(
                            model=model,
                            image_feature=image_feature,
                            word_to_idx=word_to_idx,
                            idx_to_word=idx_to_word,
                            max_length=max_length,
                            device=device
                        )

                        # Save prediction
                        st.session_state["generated_caption"] = caption
                        st.session_state["caption_signature"] = image_signature

                except Exception as error:

                    st.error(
                        f"Caption generation failed: {error}"
                    )

            # Display caption
            if (
                st.session_state.get("caption_signature")
                == image_signature
                and st.session_state.get("generated_caption")
            ):

                safe_caption = html.escape(
                    st.session_state["generated_caption"]
                )

                st.html(f"""
                <div class="caption-card">
                    <div class="caption-label">
                        ✨ GENERATED CAPTION
                    </div>
                    <div class="caption-text">
                        {safe_caption}
                    </div>
                </div>
                """)

                st.success(
                    "Caption generated successfully!"
                )

            else:

                st.html("""
                <div class="empty-state">
                    <div class="empty-icon">✨</div>
                    <div class="empty-title">
                        Ready to describe your image
                    </div>
                    <div class="empty-description">
                        Click Generate Caption to see the AI result.
                    </div>
                </div>
                """)

    except Exception as error:

        st.error(
            f"Unable to process this image: {error}"
        )


# ==================================================
# EMPTY STATE
# ==================================================

else:

    st.html("""
    <div class="empty-state">
        <div class="empty-icon">🖼️</div>
        <div class="empty-title">
            Your image is waiting
        </div>
        <div class="empty-description">
            Upload an image to start generating captions.
        </div>
    </div>
    """)


# ==================================================
# FOOTER
# ==================================================

st.html("""
<div class="footer">
    Powered by Team Project
    <br>
    Vision Caption AI · Image Captioning Project
</div>
""")
