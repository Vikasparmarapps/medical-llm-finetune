# ============================================================
# app.py — Streamlit demo UI for Medical LLM
# ============================================================
# Run AFTER training on Colab and pushing model to HF Hub.
#
# Steps:
#   1. Set HF_USERNAME in config.py
#   2. pip install -r requirements.txt
#   3. streamlit run app.py

import os
import streamlit as st

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

from config        import EXAMPLE_QUESTIONS, MODEL_NAME
from model         import load_model, generate_answer
from ui.styles     import load_css
from ui.components import (
    hero, model_badge, answer_box,
    disclaimer, card_open, card_close, empty_state,
)

# ════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════
st.set_page_config(
    page_title="Medical LLM",
    page_icon="🏥",
    layout="centered",
)

load_css()

# ════════════════════════════════════════════
# SESSION STATE
# ════════════════════════════════════════════
for key, default in [
    ("answer",   None),
    ("question", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ════════════════════════════════════════════
# LOAD MODEL (cached — runs only once)
# ════════════════════════════════════════════
with st.spinner(f"⏳ Loading {MODEL_NAME}..."):
    model, tokenizer = load_model()

if model is None:
    st.error(
        f"❌ Could not load model `{MODEL_NAME}`. "
        "Make sure you have trained and pushed the model to Hugging Face Hub. "
        "Check config.py → HF_USERNAME."
    )
    st.stop()

# ════════════════════════════════════════════
# LAYOUT
# ════════════════════════════════════════════
hero()
model_badge()

# ── Question Input
card_open("💬 Ask a Medical Question")

question = st.text_area(
    "question",
    value=st.session_state.question,
    placeholder="e.g. What are the symptoms of Type 2 diabetes?",
    height=100,
    label_visibility="collapsed",
    key="question_input",
)

ask_btn = st.button("🏥 Get Answer", use_container_width=True)
card_close()

# ── Example Questions
card_open("💡 Example Questions")
st.markdown(
    "<div style='color:#475569;font-size:.8rem;margin-bottom:10px'>"
    "Click any question to load it</div>",
    unsafe_allow_html=True,
)

# 2-column grid of example buttons
cols = st.columns(2)
for i, example in enumerate(EXAMPLE_QUESTIONS):
    with cols[i % 2]:
        if st.button(example, key=f"ex_{i}", use_container_width=True):
            st.session_state.question = example
            st.rerun()

card_close()

# ── Generate answer when button clicked
if ask_btn:
    q = question.strip()
    if not q:
        st.warning("Please enter a question.")
    else:
        with st.spinner("🤔 Thinking..."):
            answer = generate_answer(q, model, tokenizer)
            st.session_state.answer = answer

# ── Display answer
if st.session_state.answer:
    answer_box(st.session_state.answer)
    disclaimer()
else:
    empty_state()
    disclaimer()
