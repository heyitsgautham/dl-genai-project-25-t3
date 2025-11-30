
"""
PIPELINE 3: SMALL ENSEMBLE
Source: small-ensemble-train-2mod-5folds.ipynb + small-ensemble-sub-2mod-5folds.ipynb

INDEPENDENT PIPELINE - Trains from scratch
2 Models (DeBERTa-v3-small + RoBERTa-base) × 5 Folds

NOTE: This is INDEPENDENT from ensemble-model and large ensemble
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
EPOCHS = 4
LR = 2e-5
SEED = 42
FOLDS = 5
OUT_DIR = Path("/kaggle/working/small_ensemble_outputs")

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

def train_small_ensemble():
    """Train 5 folds of 2 models"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    df["fold"] = np.random.randint(0, FOLDS, len(df))

    print("\n" + "="*60)
    print("PIPELINE 3: SMALL ENSEMBLE (TRAINING)")
    print("="*60)

    models = ["microsoft/deberta-v3-small", "roberta-base"]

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

def inference_small_ensemble():
    """Create ensemble and generate test predictions"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    df["fold"] = np.random.randint(0, FOLDS, len(df))
    test_df = pd.read_csv(TEST_PATH)
    test_texts = test_df["text"].astype(str).tolist()

    print("\n" + "="*60)
    print("PIPELINE 3: SMALL ENSEMBLE (INFERENCE)")
    print("="*60)

    # Load validation predictions and optimize thresholds
    deb_probs = []
    rob_probs = []
    all_targets = []

    for fold in range(FOLDS):
        print(f"Processing fold {fold}...")

        val_df = df[df.fold == fold]
        targets = val_df[LABEL_COLS].values
        all_targets.append(targets)

        # DeBERTa-small
        deb_dir = OUT_DIR / f"deberta_v3_small_fold{fold}"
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

        # RoBERTa-base
        rob_dir = OUT_DIR / f"roberta_base_fold{fold}"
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

    # Average two models
    blended = 0.5 * deb_mean + 0.5 * rob_mean

    # Optimize thresholds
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

    with open(OUT_DIR / "ensemble_thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)

    print(f"\nThresholds: {thresholds}")
    macro_f1 = np.mean([f1_score(all_targets[:, i], (blended[:, i] >= thresholds[LABEL_COLS[i]]).astype(int), zero_division=0) for i in range(len(LABEL_COLS))])
    print(f"Ensemble Macro F1 (validation): {macro_f1:.4f}")

    # Test predictions
    print("\nGenerating test predictions...")
    all_test_logits = []

    for fold in range(FOLDS):
        # DeBERTa-small
        deb_dir = OUT_DIR / f"deberta_v3_small_fold{fold}"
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

        all_test_logits.append(np.vstack(logits))

        # RoBERTa-base
        rob_dir = OUT_DIR / f"roberta_base_fold{fold}"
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

        all_test_logits.append(np.vstack(logits))

    final_logits = np.mean(all_test_logits, axis=0)
    probs = 1 / (1 + np.exp(-final_logits))

    preds = np.zeros_like(probs, dtype=int)
    for i, col in enumerate(LABEL_COLS):
        preds[:, i] = (probs[:, i] >= thresholds[col]).astype(int)

    sub = pd.DataFrame(preds, columns=LABEL_COLS)
    sub.insert(0, "id", test_df["id"])
    sub.to_csv("submission_small_ensemble.csv", index=False)

    print(f"\nSubmission saved: submission_small_ensemble.csv ({sub.shape})")
    print(sub.head())

if __name__ == "__main__":
    train_small_ensemble()
    inference_small_ensemble()
    print("\n✅ PIPELINE 3 COMPLETE!")
