#!/usr/bin/env python3
"""
PIPELINE 4: LARGE ENSEMBLE
Source: dl-23f2000466-notebook-t3-large-ensemble-train-ber.ipynb + dl-23f2000466-notebook-t3-bert-ensemble-large-sub.ipynb

INDEPENDENT PIPELINE - Trains from scratch
2 Models (DeBERTa-v3-large + RoBERTa-large) × 5 Folds

NOTE: This is INDEPENDENT from ensemble-model and small ensemble
"""

import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

TRAIN_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/train.csv"
TEST_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/test.csv"
LABEL_COLS = ["anger", "fear", "joy", "sadness", "surprise"]
MAX_LENGTH = 200
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
SEED = 42
FOLDS = 5
OUT_DIR = Path("/kaggle/working/large_ensemble_outputs")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class EmotionDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length, labels=None):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        item = {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item

def train_large_ensemble():
    """Train 5 folds of 2 large models"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    df["fold"] = np.random.randint(0, FOLDS, len(df))

    print("\n" + "="*60)
    print("PIPELINE 4: LARGE ENSEMBLE (TRAINING)")
    print("="*60)

    models = ["microsoft/deberta-v3-large", "roberta-large"]

    for model_name in models:
        print(f"\nTraining {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        for fold in range(FOLDS):
            print(f"  Fold {fold + 1}/{FOLDS}")

            train_df = df[df.fold != fold]
            val_df = df[df.fold == fold]

            train_ds = EmotionDataset(train_df["text"].astype(str).values, tokenizer, MAX_LENGTH, train_df[LABEL_COLS].values)
            val_ds = EmotionDataset(val_df["text"].astype(str).values, tokenizer, MAX_LENGTH, val_df[LABEL_COLS].values)

            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, 
                num_labels=len(LABEL_COLS),
                problem_type="multi_label_classification"
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
            total_steps = len(train_loader) * EPOCHS
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(0.1 * total_steps),
                num_training_steps=total_steps
            )

            for epoch in range(EPOCHS):
                model.train()
                for batch in train_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(**batch)
                    loss = outputs.loss
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                model.eval()
                val_logits = []
                with torch.no_grad():
                    for batch in val_loader:
                        batch = {k: v.to(device) for k, v in batch.items()}
                        outputs = model(**batch)
                        val_logits.append(outputs.logits.cpu().numpy())

                val_logits = np.vstack(val_logits)
                val_preds = (torch.sigmoid(torch.tensor(val_logits)).numpy() >= 0.5).astype(int)
                f1 = f1_score(val_df[LABEL_COLS].values, val_preds, average="macro", zero_division=0)
                print(f"    Epoch {epoch+1}/{EPOCHS} - F1: {f1:.4f}")

            fold_dir = OUT_DIR / f"{model_name.split('/')[-1]}_fold{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(fold_dir))
            tokenizer.save_pretrained(str(fold_dir))

def inference_large_ensemble():
    """Create ensemble, optimize weights, and generate test predictions"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    df["fold"] = np.random.randint(0, FOLDS, len(df))
    test_df = pd.read_csv(TEST_PATH)
    test_texts = test_df["text"].astype(str).tolist()

    print("\n" + "="*60)
    print("PIPELINE 4: LARGE ENSEMBLE (INFERENCE)")
    print("="*60)

    # Load validation predictions
    deb_probs = []
    rob_probs = []
    all_targets = []

    for fold in range(FOLDS):
        print(f"Processing fold {fold}...")

        val_df = df[df.fold == fold]
        targets = val_df[LABEL_COLS].values
        all_targets.append(targets)

        # DeBERTa-large
        deb_dir = OUT_DIR / f"deberta_v3_large_fold{fold}"
        tokenizer = AutoTokenizer.from_pretrained(str(deb_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(deb_dir)).to(device)
        model.eval()

        ds = EmotionDataset(val_df["text"].astype(str).values, tokenizer, MAX_LENGTH)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

        logits = []
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                logits.append(outputs.logits.cpu().numpy())

        probs = 1 / (1 + np.exp(-np.vstack(logits)))
        deb_probs.append(probs)

        # RoBERTa-large
        rob_dir = OUT_DIR / f"roberta_large_fold{fold}"
        tokenizer = AutoTokenizer.from_pretrained(str(rob_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(rob_dir)).to(device)
        model.eval()

        ds = EmotionDataset(val_df["text"].astype(str).values, tokenizer, MAX_LENGTH)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

        logits = []
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                logits.append(outputs.logits.cpu().numpy())

        probs = 1 / (1 + np.exp(-np.vstack(logits)))
        rob_probs.append(probs)

    deb_mean = np.mean(deb_probs, axis=0)
    rob_mean = np.mean(rob_probs, axis=0)
    all_targets = np.vstack(all_targets)

    # Find best weights
    best_macro = 0.0
    best_alpha = None
    best_thresholds = None

    print("\nFinding optimal weights...")
    for alpha in np.linspace(0.3, 0.8, 11):
        blended = alpha * deb_mean + (1.0 - alpha) * rob_mean

        thresholds = {}
        for i, col in enumerate(LABEL_COLS):
            best_t = 0.5
            best_f1_t = 0.0
            for t in np.linspace(0.1, 0.9, 81):
                preds_bin = (blended[:, i] >= t).astype(int)
                f1 = f1_score(all_targets[:, i], preds_bin, zero_division=0)
                if f1 > best_f1_t:
                    best_f1_t = f1
                    best_t = float(t)
            thresholds[col] = best_t

        macro_f1 = np.mean([f1_score(all_targets[:, i], (blended[:, i] >= thresholds[LABEL_COLS[i]]).astype(int), zero_division=0) for i in range(len(LABEL_COLS))])

        if macro_f1 > best_macro:
            best_macro = macro_f1
            best_alpha = alpha
            best_thresholds = thresholds
            print(f"  [NEW BEST] alpha={alpha:.2f} F1={macro_f1:.5f}")

    config = {
        "weights": {
            "deberta_v3_large": float(best_alpha),
            "roberta_large": float(1.0 - best_alpha),
        },
        "thresholds": best_thresholds,
    }

    with open(OUT_DIR / "ensemble_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nOptimal Weights: {config['weights']}")
    print(f"Thresholds: {config['thresholds']}")
    print(f"Ensemble Macro F1 (validation): {best_macro:.4f}")

    # Test predictions
    print("\nGenerating test predictions...")
    all_test_logits_deb = []
    all_test_logits_rob = []

    for fold in range(FOLDS):
        # DeBERTa-large
        deb_dir = OUT_DIR / f"deberta_v3_large_fold{fold}"
        tokenizer = AutoTokenizer.from_pretrained(str(deb_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(deb_dir)).to(device)
        model.eval()

        ds = EmotionDataset(test_texts, tokenizer, MAX_LENGTH)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

        logits = []
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                logits.append(outputs.logits.cpu().numpy())

        all_test_logits_deb.append(np.vstack(logits))

        # RoBERTa-large
        rob_dir = OUT_DIR / f"roberta_large_fold{fold}"
        tokenizer = AutoTokenizer.from_pretrained(str(rob_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(rob_dir)).to(device)
        model.eval()

        ds = EmotionDataset(test_texts, tokenizer, MAX_LENGTH)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

        logits = []
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                logits.append(outputs.logits.cpu().numpy())

        all_test_logits_rob.append(np.vstack(logits))

    deb_test_mean = np.mean(all_test_logits_deb, axis=0)
    rob_test_mean = np.mean(all_test_logits_rob, axis=0)

    final_logits = best_alpha * deb_test_mean + (1.0 - best_alpha) * rob_test_mean
    probs = 1 / (1 + np.exp(-final_logits))

    preds = np.zeros_like(probs, dtype=int)
    for i, col in enumerate(LABEL_COLS):
        preds[:, i] = (probs[:, i] >= best_thresholds[col]).astype(int)

    sub = pd.DataFrame(preds, columns=LABEL_COLS)
    sub.insert(0, "id", test_df["id"])
    sub.to_csv("submission_large_ensemble.csv", index=False)

    print(f"\nSubmission saved: submission_large_ensemble.csv ({sub.shape})")
    print(sub.head())

if __name__ == "__main__":
    train_large_ensemble()
    inference_large_ensemble()
    print("\n✅ PIPELINE 4 COMPLETE!")
