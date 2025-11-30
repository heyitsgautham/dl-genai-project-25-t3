
"""Hugging Face Hub Deployment"""

import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

TRAIN_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/train.csv"
LABEL_COLS = ["anger", "fear", "joy", "sadness", "surprise"]
MAX_LENGTH = 200
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
SEED = 42
FOLDS = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class EmotionDataset(Dataset):
    def __init__(self, df, tokenizer, max_length):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df[LABEL_COLS].values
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
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32)
        }

def train_and_deploy():
    seed_everything(SEED)

    df = pd.read_csv(TRAIN_PATH)
    df["fold"] = np.random.randint(0, FOLDS, len(df))

    student_model = "microsoft/deberta-v3-base"
    tokenizer = AutoTokenizer.from_pretrained(student_model)

    out_dir = Path("/kaggle/working/distilled_student")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Training distilled student model...")

    train_ds = EmotionDataset(df, tokenizer, MAX_LENGTH)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        student_model,
        num_labels=len(LABEL_COLS)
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
        print(f"Epoch {epoch + 1}/{EPOCHS} completed")

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    print(f"\nModel saved to {out_dir}")

if __name__ == "__main__":
    train_and_deploy()
    print("\nTraining complete!")
