# 🚀 Medical LLM — Deployment Guide

---

## Option 1 — Local Machine (after training)

```bash
pip install -r requirements.txt

# Set your HF username in config.py
# HF_USERNAME = "vikasparmar444"

streamlit run app.py
```

Open: `http://localhost:8501`

The app downloads your model from HuggingFace Hub on first run (~2GB).
Subsequent runs load from cache — no re-download needed.

---

## Option 2 — Streamlit Cloud (free public URL)

**Step 1 — Push to GitHub**
```bash
git init
git add .
git commit -m "Medical LLM Fine-Tuning project"
git remote add origin https://github.com/vikasparmar444/medical-llm-finetune.git
git push -u origin main
```

**Step 2 — Deploy**
```
1. Go to share.streamlit.io
2. New app → connect your GitHub repo
3. Main file: app.py
4. Settings → Secrets → add (if your model is private):
   HF_TOKEN = "your-hf-token-here"
5. Click Deploy
```

The app loads the model from HF Hub automatically.

---

## Option 3 — Hugging Face Spaces

```
1. huggingface.co/spaces → New Space
2. Name: medical-llm-demo
3. SDK: Streamlit
4. Push code to the Space repo
5. Settings → Secrets → add HF_TOKEN if needed
```

---

## Option 4 — Google Colab (for demo only)

Add this at the top of a new Colab cell:
```python
!pip install streamlit transformers torch accelerate huggingface_hub pyngrok

# Run the app with ngrok tunnel
from pyngrok import ngrok
import subprocess

proc = subprocess.Popen(['streamlit', 'run', 'app.py', '--server.port', '8501'])
tunnel = ngrok.connect(8501)
print(f"Public URL: {tunnel.public_url}")
```

---

## Common Issues

**Model takes too long to load**
- First load downloads ~2GB — takes 2-5 minutes
- Subsequent loads are instant (cached locally)

**Out of memory error**
- The app uses CPU by default — needs ~4GB RAM
- On Streamlit Cloud free tier (1GB RAM) it may crash
- Solution: use a smaller model or upgrade to paid tier

**HF model not found**
- Make sure `HF_USERNAME` in `config.py` matches your actual HF username
- Check the model is public at `huggingface.co/YOUR_USERNAME/tinyllama-medical`
