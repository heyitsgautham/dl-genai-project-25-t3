# DL & GenAI Project - Multi-Label Emotion Classification

**IITM Course Project**

## Overview

This project tackles multi-label emotion classification on short English text entries. The goal is to predict the presence of five emotions: **Anger**, **Fear**, **Joy**, **Sadness**, and **Surprise**.

Each label is binary (1 = present, 0 = absent), and texts may express multiple emotions simultaneously. Submissions are evaluated using **Macro F1-score**.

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