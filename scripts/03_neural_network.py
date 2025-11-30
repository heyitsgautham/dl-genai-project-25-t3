"""Simple Neural Network (Embedding + Linear layers)"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from collections import Counter
from pathlib import Path

TRAIN_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/train.csv"
LABEL_COLS = ["anger", "fear", "joy", "sadness", "surprise"]
MAX_LEN = 60
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
DROPOUT = 0.3
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 12
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SimpleNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_labels, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.fc1 = nn.Linear(embedding_dim * MAX_LEN, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_labels)

    def forward(self, x):
        x = self.embedding(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class TextDataset(Dataset):
    def __init__(self, texts, labels, word2idx, max_len):
        self.texts = texts
        self.labels = labels
        self.word2idx = word2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        words = text.lower().split()
        indices = [self.word2idx.get(w, 1) for w in words[:self.max_len]]
        indices += [0] * (self.max_len - len(indices))
        return torch.tensor(indices, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.float32)

def build_vocab(texts, min_freq=2, max_vocab_size=30000):
    counter = Counter()
    for text in texts:
        words = text.lower().split()
        counter.update(words)

    vocab = ["<PAD>", "<UNK>"]
    for word, freq in counter.most_common(max_vocab_size - 2):
        if freq >= min_freq:
            vocab.append(word)

    word2idx = {w: i for i, w in enumerate(vocab)}
    return word2idx

def train_simple_nn():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv(TRAIN_PATH)
    X_texts = df["text"].astype(str).tolist()
    y = df[LABEL_COLS].values

    word2idx = build_vocab(X_texts, 2, 30000)
    vocab_size = len(word2idx)

    X_train, X_val, y_train, y_val = train_test_split(
        X_texts, y, test_size=0.2, random_state=SEED
    )

    train_ds = TextDataset(X_train, y_train, word2idx, MAX_LEN)
    val_ds = TextDataset(X_val, y_val, word2idx, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = SimpleNN(vocab_size, EMBEDDING_DIM, HIDDEN_DIM, len(LABEL_COLS), DROPOUT).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    best_f1 = 0
    for epoch in range(EPOCHS):
        model.train()
        for x, y_batch in train_loader:
            x, y_batch = x.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for x, y_batch in val_loader:
                x = x.to(device)
                logits = model(x)
                probs = torch.sigmoid(logits).cpu().numpy()
                preds = (probs >= 0.5).astype(int)
                all_preds.append(preds)
                all_targets.append(y_batch.numpy())

        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)
        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            print(f"Epoch {epoch+1}/{EPOCHS} - Val F1: {macro_f1:.4f} (improved)")
        else:
            print(f"Epoch {epoch+1}/{EPOCHS} - Val F1: {macro_f1:.4f}")

    print(f"\nBest validation F1: {best_f1:.4f}")

if __name__ == "__main__":
    train_simple_nn()
    print("Neural network training complete!")
