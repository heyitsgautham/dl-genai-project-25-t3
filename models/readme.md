# Models Folder

This folder documents the models used in the project.  
**The actual model weights are NOT stored in this repository** due to size limits (GitHub max is ~2GB).  
Instead, pointers and metadata are provided.

---

# 🔥 1. Main Model (15GB) — Large Transformer Ensemble

- **Description:**  
  A 10-model ensemble consisting of  
  • 5× DeBERTa-v3-large (folds 0–4)  
  • 5× RoBERTa-large (folds 0–4)

- **Performance:**  
  • Validation Macro F1: **0.8699**  
  • Kaggle LB: **0.89**  
  • *Best-performing model in the project*

- **Storage Location:** Kaggle Datasets  
- **Download Link:**  
  👉 [*(https://www.kaggle.com/datasets/sgauthamkrishna/large-ensemble-model/data)*]

- **Size:** ~15 GB  
- **Usage:**  
  This ensemble served as the **teacher** for knowledge distillation.

---

# 🚀 2. Distilled Student Model (HuggingFace)

- **Base Model:** `microsoft/deberta-v3-base`  
- **Distillation Source:** 10-model large transformer ensemble  
- **Performance:**  
  • Validation F1: **0.8139**  
  • Threshold-tuned F1: **0.827**  
- **Size:** ~780 MB (standard HF format)
- **Hugging Face Model Repo:**  
  https://huggingface.co/heyitsgautham/emotion-ensemble-distilled

- **Deployment (Gradio Space):**  
  https://huggingface.co/spaces/heyitsgautham/DL-GenAI-Proj-gradio

-  **Deployed model** : https://heyitsgautham-dl-genai-proj-gradio.hf.space/

The student model is optimized for **real-time inference** with very minimal performance drop compared to the ensemble.

---


