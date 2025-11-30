# 📊 Model Performance Results

This document summarizes the performance of all models developed for the Multi-Label Emotion Classification project (DL & GenAI — T3 2025).

A comparison plot is included to give a clear visual understanding of the progression from classical ML → deep learning → transformers → ensembles → distillation.

---

# 🔥 Model Score Comparison Plot

![Model Score Comparison](results/plots/model_results.png)



---

# 📘 Summary Table

| Model                          | Validation F1 | Kaggle LB | Notes |
|-------------------------------|--------------|-----------|-------|
| **Baseline**                  | 0.079        | 0.079     | Majority-class baseline |
| **Logistic Regression**       | 0.3775       | —         | Classical ML |
| **Naive Bayes**               | 0.2598       | —         | Classical ML |
| **Linear SVM**                | 0.7443       | 0.728     | Best classical model |
| **FFNN (Custom Neural Net)**  | 0.6258       | 0.623     | Simple dense model |
| **GRU**                       | 0.7072       | —         | RNN baseline |
| **CNN + BiGRU + Attention**   | 0.7177       | 0.710     | Hybrid seq model |
| **DeBERTa-v3-small**          | —            | 0.759     | Strong single transformer |
| **2-Fold Ensemble**           | 0.8375       | 0.777     | Transformer ensemble |
| **5-Fold Ensemble**           | 0.8121       | 0.823     | Small ensemble |
| **10-Model Large Ensemble**   | **0.8699**   | **0.89**  | Best overall model |
| **Distilled Student (HF)**    | 0.8139 → 0.827 tuned | — | Best deployable model |

---
## 📈 Experiment Tracking (Weights & Biases)

All experiment logs, metrics, loss curves, and model comparisons are available in the W&B dashboard:

🔗 https://wandb.ai/23f2000466-dl-genai-project/23f2000466-t32025

This includes:
- Classical ML runs  
- Neural network training  
- RNN & CNN-BiGRU-Attention runs  
- Transformer fold-wise training  
- Ensemble logits tracking  
- Distillation runs  
- Threshold search logs  

# 📈 Observations

- Classical ML methods plateau around **0.74 F1**.
- RNN-based models improve performance but still lag behind transformers.
- Transformers provide a large jump: **0.75–0.78 F1**.
- Ensembles deliver the biggest gains:
  - Small ensemble → **0.8375**
  - Large 10-model ensemble → **0.8699** (0.89 LB)
- Distillation provides a compact, fast model with **0.827 F1**, suitable for deployment.

---

# 🗂 Supporting Files

- **model_scores.json** — raw numeric data for plots  
- **plots/model_results.png** — visualization image  
- **scripts/plot_model_scores.py** — reproducible plotting script  

---

# 📌 References

See full analysis in:
- `/models/model_info.json`
- Main project report
- Training notebooks in `/notebooks/`
