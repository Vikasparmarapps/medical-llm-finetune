# ============================================================
# ui/components.py — Reusable HTML components
# ============================================================

import streamlit as st
from config import MODEL_NAME


def hero():
    st.markdown("""
    <div class="hero">
      <h1>🏥 Medical Q&A Assistant</h1>
      <p>Fine-tuned TinyLlama · Trained on Medical Meadow MedQA · QLoRA</p>
    </div>
    """, unsafe_allow_html=True)


def model_badge():
    st.markdown(f"""
    <div class="model-badge">
      <span class="dot"></span>
      Model: <strong>{MODEL_NAME}</strong>
    </div>
    """, unsafe_allow_html=True)


def answer_box(text: str):
    safe = text.replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
    st.markdown(f"""
    <div class="answer-label">🤖 Answer</div>
    <div class="answer-box">{safe}</div>
    """, unsafe_allow_html=True)


def disclaimer():
    st.markdown("""
    <div class="disclaimer">
      ⚠️ <strong>Medical Disclaimer:</strong> This AI assistant is for educational
      purposes only. Always consult a qualified healthcare professional for
      personal medical advice, diagnosis, or treatment.
    </div>
    """, unsafe_allow_html=True)


def card_open(title: str = ""):
    title_html = f"<div class='card-title'>{title}</div>" if title else ""
    st.markdown(f"<div class='card'>{title_html}", unsafe_allow_html=True)


def card_close():
    st.markdown("</div>", unsafe_allow_html=True)


def empty_state():
    st.markdown("""
    <div style='text-align:center;padding:60px 20px;color:#1a4731'>
      <div style='font-size:3rem;margin-bottom:12px'>🏥</div>
      <div style='font-size:1rem;color:#34d399;font-weight:600'>
        Ask a medical question to get started
      </div>
      <div style='font-size:.82rem;color:#1a4731;margin-top:6px'>
        Try one of the example questions below
      </div>
    </div>
    """, unsafe_allow_html=True)
