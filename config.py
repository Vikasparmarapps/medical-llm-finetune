# ============================================================
# config.py — All settings for Medical LLM project
# ============================================================
#
# TWO modes:
#   LOCAL  → loads model from Hugging Face Hub (after you've trained it)
#   CLOUD  → same, but reads HF_TOKEN from environment
#
# After training on Colab, set your model name below and run:
#   streamlit run app.py

import os

# ── Your fine-tuned model on Hugging Face Hub
# Change this to your actual HF username after training
HF_USERNAME  = "vikasparmar444"
MODEL_NAME   = f"{HF_USERNAME}/tinyllama-medical"

# ── HuggingFace token (needed to load private models)
# For public models, this is optional
HF_TOKEN = os.environ.get("HF_TOKEN", "")

print(MODEL_NAME)
# ── Generation settings
MAX_NEW_TOKENS = 300     # max length of model response
TEMPERATURE    = 0.3     # low = focused medical answers
TOP_P          = 0.9     # nucleus sampling
DO_SAMPLE      = True

# ── System prompt used during training (must match train.ipynb)
SYSTEM_PROMPT = (
    "You are a knowledgeable medical assistant. "
    "Answer medical questions clearly and accurately. "
    "Always remind users to consult a healthcare professional for personal medical advice."
)

# ── Example questions shown in the UI
EXAMPLE_QUESTIONS = [
    "What are the symptoms of Type 2 diabetes?",
    "What is the difference between systolic and diastolic blood pressure?",
    "What causes a myocardial infarction?",
    "What are common side effects of ibuprofen?",
    "How does the immune system fight bacterial infections?",
    "What is the difference between a virus and bacteria?",
]
