<div align="center">

# 🏥 Medical LLM Fine-Tuning

### Fine-tuning TinyLlama-1.1B on Medical Q&A using QLoRA

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/🤗_Model-tinyllama--medical-FFD21E?style=for-the-badge)](https://huggingface.co/vikasparmar444/tinyllama-medical)
[![Colab](https://img.shields.io/badge/Colab-Training_Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](train.ipynb)
[![Streamlit](https://img.shields.io/badge/Streamlit-Demo_UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](app.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-22c55e?style=for-the-badge)](LICENSE)

**Fine-tune a 1.1B LLM on medical data in ~1 hour on free Google Colab.**  
*Uses QLoRA — trains only 0.7% of parameters, needs only 4GB VRAM.*

[🤗 Live Model on HF Hub](https://huggingface.co/vikasparmar444/tinyllama-medical) · [📓 Training Notebook](train.ipynb) · [🚀 Deploy Guide](DEPLOY.md)

</div>

---

## 📦 What This Project Does

1. **Fine-tunes TinyLlama-1.1B** on 2,000 medical Q&A pairs from Medical Meadow MedQA
2. **Uses QLoRA** — 4-bit quantization + LoRA adapters (trains only 8M of 1.1B parameters)
3. **Publishes** the fine-tuned model to Hugging Face Hub
4. **Streamlit demo app** to test the model interactively

---

## 🧠 What is QLoRA?

```
Normal fine-tuning : update 1,100,000,000 params → needs 40GB VRAM, days of training
QLoRA fine-tuning  : update       8,000,000 params → needs 4GB VRAM,  ~1 hour ✅
```

QLoRA combines two techniques:
- **4-bit Quantization** — compresses model weights from 32-bit to 4-bit (8× less memory)
- **LoRA** — adds tiny trainable adapter matrices on top of frozen layers

The original model weights are never changed — only the small adapters are trained.

---

## 🏗️ Project Structure

```
medical-llm-finetune/
│
├── train.ipynb         ← Google Colab training notebook (run this first)
├── app.py              ← Streamlit demo UI (run after training)
├── model.py            ← model loading + inference logic
├── config.py           ← all settings
├── style.css           ← UI styles
├── requirements.txt
├── README.md
├── DEPLOY.md
├── .gitignore
│
└── ui/
    ├── styles.py       ← CSS loader
    └── components.py   ← reusable UI components
```

---

## ⚡ Quick Start

### Step 1 — Train on Google Colab (~1 hour, free)

```
1. Open train.ipynb in Google Colab
2. Runtime → Change runtime type → T4 GPU
3. Get HF token: huggingface.co/settings/tokens  (write permission)
4. Paste token in Step 2 of notebook
5. Run all cells
6. Model uploads to: huggingface.co/YOUR_USERNAME/tinyllama-medical
```

### Step 2 — Run the Demo App

```bash
# Clone repo
git clone https://github.com/vikasparmar444/medical-llm-finetune.git
cd medical-llm-finetune

# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux

# Install
pip install -r requirements.txt

# Update your HF username in config.py
# HF_USERNAME = "vikasparmar444"

# Run
streamlit run app.py
```

---

## 🤖 Model Details

| Property | Value |
|---|---|
| Base model | TinyLlama/TinyLlama-1.1B-Chat-v1.0 |
| Dataset | medalpaca/medical_meadow_medqa |
| Training samples | 2,000 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Quantization | 4-bit NF4 |
| Epochs | 2 |
| Training time | ~1 hour (T4 GPU) |
| Published model | [vikasparmar444/tinyllama-medical](https://huggingface.co/vikasparmar444/tinyllama-medical) |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| 🤗 Transformers | model loading, tokenizer, generation |
| PEFT | LoRA adapter implementation |
| TRL | SFTTrainer for supervised fine-tuning |
| BitsAndBytes | 4-bit NF4 quantization |
| Datasets | loading Medical Meadow MedQA |
| Streamlit | demo UI |
| Google Colab | free T4 GPU training |

---

## ⚠️ Disclaimer

This model is for **educational and research purposes only**.  
Always consult a qualified healthcare professional for medical advice.

---

## 👤 Author

**Vikas Parmar** — AI/ML Developer  
📧 vikasparmar444@gmail.com  
🤗 [huggingface.co/vikasparmar444](https://huggingface.co/vikasparmar444)
