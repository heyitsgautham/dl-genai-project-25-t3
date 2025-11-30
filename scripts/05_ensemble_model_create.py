
import json
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score

TRAIN_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/train.csv"
TEST_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/test.csv"
LABEL_COLS = ["anger", "fear", "joy", "sadness", "surprise"]
MAX_LENGTH = 200
BATCH_SIZE = 32

# Pre-trained model directory (from ensemble-model dataset)
MODEL_BASE = "/kaggle/input/ensemble-model/kaggle/working/ensemble_outputs"
OUT_DIR = Path("/kaggle/working/ensemble_model_outputs")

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

def train_ensemble():
    """Load pre-trained models, create ensemble, optimize thresholds"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    df["fold"] = np.random.randint(0, 5, len(df))

    print("\n" + "="*60)
    print("PIPELINE 2: ENSEMBLE MODEL (TRAINING)")
    print("="*60)
    print(f"Loading pre-trained models from: {MODEL_BASE}")

    all_probs = []
    all_targets = []

    # Load all pre-trained models from dataset
    model_base_path = Path(MODEL_BASE)
    model_folders = sorted([d for d in model_base_path.iterdir() if d.is_dir() and "seed" in d.name])

    for model_folder in model_folders:
        print(f"\nLoading: {model_folder.name}")

        try:
            # Extract fold number
            fold = int(model_folder.name.split("fold")[1].split("_")[0])
            val_df = df[df.fold == fold]

            tokenizer = AutoTokenizer.from_pretrained(str(model_folder))
            model = AutoModelForSequenceClassification.from_pretrained(str(model_folder)).to(device)
            model.eval()

            ds = EmotionDataset(val_df["text"].astype(str).values, tokenizer, MAX_LENGTH, val_df[LABEL_COLS].values)
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

            logits = []
            with torch.no_grad():
                for batch in loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(**batch)
                    logits.append(outputs.logits.cpu().numpy())

            probs = 1 / (1 + np.exp(-np.vstack(logits)))
            all_probs.append(probs)
            all_targets.append(val_df[LABEL_COLS].values)

        except Exception as e:
            print(f"  Skipped: {e}")

    if not all_probs:
        print("ERROR: No models loaded!")
        return

    # Average probabilities across all models
    ensemble_probs = np.mean(all_probs, axis=0)
    all_targets = np.vstack(all_targets)

    # Optimize thresholds per label
    thresholds = {}
    for i, col in enumerate(LABEL_COLS):
        best_t = 0.5
        best_f1_t = 0.0
        for t in np.linspace(0.1, 0.9, 81):
            preds_bin = (ensemble_probs[:, i] >= t).astype(int)
            f1 = f1_score(all_targets[:, i], preds_bin, zero_division=0)
            if f1 > best_f1_t:
                best_f1_t = f1
                best_t = float(t)
        thresholds[col] = best_t

    # Save thresholds
    with open(OUT_DIR / "ensemble_thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)

    print(f"\nOptimized Thresholds: {thresholds}")
    macro_f1 = np.mean([f1_score(all_targets[:, i], (ensemble_probs[:, i] >= thresholds[LABEL_COLS[i]]).astype(int), zero_division=0) for i in range(len(LABEL_COLS))])
    print(f"Ensemble Macro F1 (validation): {macro_f1:.4f}")

def inference_ensemble():
    """Generate test predictions using ensemble"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(TEST_PATH)
    test_texts = test_df["text"].astype(str).tolist()

    print("\n" + "="*60)
    print("PIPELINE 2: ENSEMBLE MODEL (INFERENCE)")
    print("="*60)

    # Load thresholds
    threshold_path = OUT_DIR / "ensemble_thresholds.json"
    if not threshold_path.exists():
        print("ERROR: Run train_ensemble() first!")
        return

    with open(threshold_path, "r") as f:
        thresholds = json.load(f)

    print(f"Loaded thresholds: {thresholds}")

    all_logits = []

    # Load all pre-trained models
    model_base_path = Path(MODEL_BASE)
    model_folders = sorted([d for d in model_base_path.iterdir() if d.is_dir() and "seed" in d.name])

    for model_folder in model_folders:
        print(f"Predicting with: {model_folder.name}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(str(model_folder))
            model = AutoModelForSequenceClassification.from_pretrained(str(model_folder)).to(device)
            model.eval()

            ds = EmotionDataset(test_texts, tokenizer, MAX_LENGTH)
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

            logits = []
            with torch.no_grad():
                for batch in loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(**batch)
                    logits.append(outputs.logits.cpu().numpy())

            all_logits.append(np.vstack(logits))
        except Exception as e:
            print(f"  Skipped: {e}")

    # Average logits
    final_logits = np.mean(all_logits, axis=0)
    probs = 1 / (1 + np.exp(-final_logits))

    # Apply thresholds
    preds = np.zeros_like(probs, dtype=int)
    for i, col in enumerate(LABEL_COLS):
        preds[:, i] = (probs[:, i] >= thresholds[col]).astype(int)

    # Create submission
    sub = pd.DataFrame(preds, columns=LABEL_COLS)
    sub.insert(0, "id", test_df["id"])
    sub.to_csv("submission_ensemble_model.csv", index=False)

    print(f"\nSubmission saved: submission_ensemble_model.csv ({sub.shape})")
    print(sub.head())

if __name__ == "__main__":
    train_ensemble()
    inference_ensemble()
    print("\n✅ PIPELINE 2 COMPLETE!")
