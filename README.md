# DL & GenAI Project - Multi-Label Emotion Classification

**IITM Course Project**

## Overview

This project tackles multi-label emotion classification on short English text entries. The goal is to predict the presence of five emotions: **Anger**, **Fear**, **Joy**, **Sadness**, and **Surprise**.

Each label is binary (1 = present, 0 = absent), and texts may express multiple emotions simultaneously. Submissions are evaluated using **Macro F1-score**.

## Results

The best model is a 10-model ensemble of DeBERTa-v3-large and RoBERTa-large, 5 folds each.
It scored 0.898 Macro F1 on the Kaggle private leaderboard, ranking 7th of about 200, and 0.89 on the public leaderboard, ranking 6th.
Distillation shrank the 15 GB ensemble into a 780 MB DeBERTa-v3-base student that scores 0.827 Macro F1 after threshold tuning, about 4% below the ensemble.
You can try the student in the [live demo](https://heyitsgautham-dl-genai-proj-gradio.hf.space/) or load it from [Hugging Face](https://huggingface.co/heyitsgautham/emotion-ensemble-distilled).

| Model | Validation Macro F1 | Kaggle score |
|---|---|---|
| Keyword baseline | 0.079 | 0.079 |
| Linear SVM on TF-IDF | 0.7443 | 0.728 |
| CNN + BiGRU + attention | 0.7177 | 0.710 |
| DeBERTa-v3-small | not recorded | 0.759 |
| 2-fold ensemble | 0.8375 | 0.777 |
| 5-fold small ensemble | 0.8121 | 0.823 |
| 10-model large ensemble | 0.8699 | 0.89 public, 0.898 private |
| Distilled student | 0.8139, or 0.827 after threshold tuning | no Kaggle score |

Every model is scored on Macro F1 across the five labels, which is the competition metric.
Checkpoints and per-label thresholds were chosen on validation Macro F1, with 5-fold cross-validation for the large ensemble.
The full comparison is in [`results/readme.md`](results/readme.md) and the report, [`23f2000466_DG_T32025.pdf`](23f2000466_DG_T32025.pdf).

### What I'd improve

- Validation didn't always track the leaderboard.
  The 5-fold ensemble scored 0.8121 on validation against the 2-fold one's 0.8375, yet 0.823 on Kaggle against 0.777.
  I'd build a validation split that predicts the leaderboard better.
- Joy and Surprise are the rarest labels, so I'd report per-label F1 and try a class-weighted loss for them.
- The student gives up about 4% for a 20x smaller model.
  I'd try to close that gap by distilling on more unlabeled text that the ensemble labels, or with a larger student.

## Progress

### ✅ EDA & Baseline Complete

Exploratory Data Analysis and a rule-based baseline model have been implemented in [`dl-23f2000466-notebook-t3-eda-baseline.ipynb`](dl-23f2000466-notebook-t3-eda-baseline.ipynb).

#### Key Findings:
- **Label Distribution**: Analyzed frequency of each emotion in the training set
- **Multi-label Nature**: Most samples contain 1-2 emotions
- **Text Length**: Examined word count distribution to inform tokenization strategies

#### Baseline Model:
- Simple keyword-matching approach for each emotion
- Generates predictions based on presence of emotion-related keywords
- Serves as a reference point for future model improvements

#### Logging:
- All visualizations and artifacts tracked via **Weights & Biases**

### ✅ Classical ML Models Complete

Classical machine learning baselines have been implemented in [`dl-23f2000466-notebook-t3-classicalml.ipynb`](dl-23f2000466-notebook-t3-classicalml.ipynb).

#### Models Trained:
- **Logistic Regression**: Strong baseline with L2 regularization
- **Naive Bayes**: Multinomial NB on TF-IDF features
- **Linear SVM**: LinearSVC wrapped in One-vs-Rest classifier

#### Features:
- TF-IDF vectorization with bigrams (max 50,000 features)
- One-vs-Rest strategy for multi-label classification
- 80/20 train/validation split for offline evaluation
- Macro F1-score computed for each model

#### Results:
- All three models evaluated on validation set
- Best performing model selected for test set predictions
- Metrics and submission logged to **Weights & Biases**

### ✅ Neural Network Model Complete

A simple neural network built from scratch has been implemented in [`dl-23f2000466-notebook-t3-neuralnetwork.ipynb`](notebooks/dl-23f2000466-notebook-t3-neuralnetwork.ipynb).

#### Architecture:
- **Embedding Layer**: Word-level embeddings (128 dimensions)
- **Global Average Pooling**: Over sequence length
- **Fully Connected Layer**: 256 hidden units with ReLU activation
- **Dropout**: 0.3 for regularization
- **Output Layer**: 5 logits (one per emotion)

#### Features:
- Word-level vocabulary (30,000 tokens, min frequency 2)
- Custom PyTorch Dataset and DataLoader
- BCEWithLogitsLoss for multi-label classification
- AdamW optimizer with learning rate 1e-3
- Per-label threshold tuning for optimal F1

#### Training:
- 12 epochs with early stopping based on validation macro F1
- Best model checkpoint saved
- All metrics logged to **Weights & Biases**

### ✅ Sequential Models (LSTM/GRU) Complete

Sequential models have been implemented in [`dl-23f2000466-notebook-t3-seq-model.ipynb`](notebooks/dl-23f2000466-notebook-t3-seq-model.ipynb).

#### Models Trained:
- **Baseline BiGRU**: Bidirectional GRU with average pooling
- **CNN + BiGRU + Attention**: Advanced hybrid architecture combining:
  - CNN branch for local n-gram patterns (kernel sizes 2, 3, 4)
  - BiGRU branch for long-range sequence context
  - Self-attention mechanism to focus on emotionally salient tokens

#### Architecture Details:
- **Embedding**: 200 dimensions
- **Hidden Size**: 384 units (bidirectional)
- **Max Sequence Length**: 120 tokens
- **Dropout**: 0.3 for regularization

#### Training:
- 20 epochs with CosineAnnealingLR scheduler
- Gradient clipping (max norm 1.0) for stability
- AdamW optimizer with learning rate 1e-3
- Per-label threshold tuning for optimal F1
- Best model selected based on validation macro F1

#### Logging:
- All metrics and checkpoints logged to **Weights & Biases**

### ✅ Transformer Ensemble Models Complete

Transformer-based ensemble models have been implemented across multiple notebooks:

**2-Fold Ensemble (Base Models):**
- Training: [`ensemble-model-create.ipynb`](notebooks/ensemble-model-create.ipynb)
- Inference: [`ensemble-model-sub.ipynb`](notebooks/ensemble-model-sub.ipynb)

**5-Fold Ensemble (Base Models):**
- Training: [`small-ensemble-train-2mod-5folds.ipynb`](notebooks/small-ensemble-train-2mod-5folds.ipynb)
- Inference: [`small-ensemble-sub-2mod-5folds.ipynb`](notebooks/small-ensemble-sub-2mod-5folds.ipynb)

**5-Fold Ensemble (Large Models - Best Performance):**
- Training: [`dl-23f2000466-notebook-t3-large-ensemble-train-ber.ipynb`](notebooks/dl-23f2000466-notebook-t3-large-ensemble-train-ber.ipynb)
- Inference: [`dl-23f2000466-notebook-t3-bert-ensemble-large-sub.ipynb`](notebooks/dl-23f2000466-notebook-t3-bert-ensemble-large-sub.ipynb)

#### Models Fine-tuned:

**Base Models:**
- **DeBERTa-v3-small**: `microsoft/deberta-v3-small`
- **RoBERTa-base**: `roberta-base`

**Large Models:**
- **DeBERTa-v3-large**: `microsoft/deberta-v3-large`
- **RoBERTa-large**: `roberta-large`

#### Training Strategy (5-Fold Large):
- 5-fold Stratified K-Fold cross-validation
- 4 epochs per fold with linear warmup scheduler
- Max sequence length: 160 tokens
- Batch size: 4 with gradient accumulation (4 steps)
- Mixed precision (AMP) training for efficiency
- AdamW optimizer with learning rate 2e-5

#### Ensemble Approach (Large Models):
- 10 models total (2 large architectures × 5 folds)
- Weighted ensemble with optimized alpha (DeBERTa vs RoBERTa)
- Per-label threshold tuning on validation predictions
- Ensemble configuration saved to `ensemble_config.json`

#### Inference:
- All 10 model checkpoints loaded for ensemble prediction
- Weighted logits averaging based on optimized alpha
- Thresholds calibrated on combined validation set

#### Logging:
- All training metrics logged to **Weights & Biases**
- Model checkpoints saved for each fold

### ✅ Knowledge Distillation & Deployment Complete

A distilled student model has been trained and deployed to Hugging Face Hub in [`hf-deploy.ipynb`](notebooks/hf-deploy.ipynb).

#### Knowledge Distillation:
- **Teacher Models**: 10 large ensemble models (DeBERTa-v3-large + RoBERTa-large × 5 folds)
- **Student Model**: `microsoft/deberta-v3-base`
- Soft label distillation from averaged teacher predictions
- Combined loss: 70% soft (MSE) + 30% hard (BCE)

#### Training Configuration:
- 3 epochs with linear warmup scheduler
- Max sequence length: 200 tokens
- Batch size: 16
- AdamW optimizer with learning rate 2e-5
- 10% validation split

#### Deployment:
- Model uploaded to Hugging Face Hub: [`heyitsgautham/emotion-ensemble-distilled`](https://huggingface.co/heyitsgautham/emotion-ensemble-distilled)
- Per-label threshold tuning saved to `student_thresholds.json`
- Ready for inference via Hugging Face Transformers

#### Logging:
- All training metrics logged to **Weights & Biases**
- Best model checkpoint saved based on validation macro F1

## Dataset

| File | Description |
|------|-------------|
| `train.csv` | Training data with text and emotion labels |
| `test.csv` | Test data (text only) |
| `sample_submission.csv` | Required submission format |

## All Tasks
- [x] Exploratory Data Analysis (EDA) 
- [x] Baseline Model Implementation
- [x] Implement classical machine learning models (Logistic Regression, Naive Bayes, SVM)
- [x] Develop a neural network model from scratch
- [x] Develop LSTM and GRU based models 
- [x] Finetuning transformer-based models (BERT, RoBERTa)
- [x] Final Submission and Report