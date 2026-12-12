import streamlit as st

import config
from groq_vision import (
    TutorError,
    check_safety,
    explain_image,
    get_available_models,
    get_client,
)

st.set_page_config(page_title="Snap & Explain AI", page_icon="📸", layout="centered")


@st.cache_data(ttl=300, show_spinner=False)
def load_models(api_key):
    return get_available_models(get_client(api_key))


if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=config.GROQ_API_KEY,
        help="Or set GROQ_API_KEY in your .env file.",
    )

    models = []
    if api_key:
        try:
            models = load_models(api_key)
        except TutorError as e:
            st.error(str(e))

    selected_model = None
    if models:
        default_index = (
            models.index(config.VISION_MODEL) if config.VISION_MODEL in models else 0
        )
        selected_model = st.selectbox("Vision model", models, index=default_index)
    elif api_key:
        st.warning("No supported vision model found for this API key.")

    if st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ---------- Header ----------
st.title("📸 Snap & Explain AI")
st.caption("Take or upload a photo, ask a question, and get a friendly explanation.")

# ---------- Image input ----------
tab_upload, tab_camera = st.tabs(["📁 Upload", "📷 Camera"])

with tab_upload:
    uploaded = st.file_uploader("Choose a PNG or JPG", type=["png", "jpg", "jpeg"])

with tab_camera:
    snapshot = st.camera_input("Take a photo")

image_file = snapshot or uploaded
image_bytes = image_file.getvalue() if image_file else None

if image_bytes:
    st.image(image_bytes, caption="Your image", use_container_width=True)

question = st.text_area(
    "What would you like to know?",
    placeholder="e.g. Can you help me solve this maths problem step by step?",
    max_chars=2000,
)

# ---------- Run ----------
if st.button("✨ Explain it!", type="primary", use_container_width=True):
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not image_bytes:
        st.warning("Please upload or take a photo first.")
    elif not question.strip():
        st.warning("Please type a question.")
    else:
        try:
            client = get_client(api_key)

            with st.spinner("Checking your question..."):
                is_safe, reason = check_safety(question, client)

            if not is_safe:
                st.error(f"🚫 I can't help with that one. {reason}")
            else:
                with st.spinner("Looking at your image..."):
                    result = explain_image(
                        image_bytes, question, client, selected_model
                    )

                st.session_state.history.insert(
                    0,
                    {
                        "question": question,
                        "answer": result["answer"],
                        "model": result["model"],
                        "image": image_bytes,
                    },
                )
        except TutorError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {type(e).__name__}")

# ---------- Answers ----------
for i, item in enumerate(st.session_state.history):
    st.divider()
    st.markdown(f"**🧑‍🎓 You asked:** {item['question']}")
    with st.chat_message("assistant"):
        st.markdown(item["answer"])
        st.caption(f"Model: {item['model']}")
    if i > 0:
        with st.expander("Show image"):
            st.image(item["image"])
