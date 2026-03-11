# ============================================================
# model.py — Model loading and inference
# ============================================================
# This file has ONE job: load the fine-tuned model and
# provide a function to generate answers.
#
# Separated from app.py so the model loads only once
# and is cached — not reloaded on every Streamlit rerun.

import torch
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import (
    MODEL_NAME, HF_TOKEN, SYSTEM_PROMPT,
    MAX_NEW_TOKENS, TEMPERATURE, TOP_P, DO_SAMPLE,
)


@st.cache_resource(show_spinner=False)
def load_model():
    """
    Load the fine-tuned model and tokenizer from Hugging Face Hub.

    @st.cache_resource means this runs ONCE and is reused on every
    page interaction — prevents reloading the model every time the
    user clicks a button.

    Returns:
        (model, tokenizer) tuple or (None, None) if loading fails
    """
    try:
        print(f"Loading model: {MODEL_NAME}")

        load_kwargs = {"trust_remote_code": True}
        if HF_TOKEN:
            load_kwargs["token"] = HF_TOKEN

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **load_kwargs)
        tokenizer.pad_token = tokenizer.eos_token

        # Load model — use GPU if available, else CPU
        device_map = "auto" if torch.cuda.is_available() else "cpu"

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=device_map,
            **load_kwargs,
        )
        print("Model loaded successfully.")
        model.eval()   # set to inference mode

        print(f"✅ Model loaded on {'GPU' if torch.cuda.is_available() else 'CPU'}")
        return model, tokenizer

    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return None, None


def generate_answer(question: str, model, tokenizer) -> str:
    """
    Generate a medical answer for the given question.

    Uses the same chat format as training (must match train.ipynb):
        <|system|> ... </s>
        <|user|> question </s>
        <|assistant|>

    Args:
        question  : the user's medical question
        model     : loaded model from load_model()
        tokenizer : loaded tokenizer from load_model()

    Returns:
        answer string
    """
    if model is None or tokenizer is None:
        return "❌ Model not loaded. Please check your config.py settings."

    if not question or not question.strip():
        return "Please enter a question."

    # Build the prompt in TinyLlama's chat format
    prompt = (
        f"<|system|>\n{SYSTEM_PROMPT}</s>\n"
        f"<|user|>\n{question.strip()}</s>\n"
        f"<|assistant|>\n"
    )

    try:
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(next(model.parameters()).device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                do_sample=DO_SAMPLE,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,   # reduce repetitive text
            )

        # Decode only new tokens (skip the prompt)
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return answer.strip()

    except Exception as e:
        return f"❌ Generation failed: {str(e)}"
