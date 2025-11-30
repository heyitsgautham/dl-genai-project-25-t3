
"""Sequential Models (BiGRU, CNN+BiGRU+Attention)"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from collections import Counter

TRAIN_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/train.csv"
LABEL_COLS = ["anger", "fear", "joy", "sadness", "surprise"]
MAX_LEN = 120
EMBEDDING_DIM = 200
HIDDEN_DIM = 384
DROPOUT = 0.3
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 20
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output):
        scores = torch.tanh(self.attention(lstm_output))
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * lstm_output, dim=1)
        return context

class CNN_BiGRU_Attention(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_labels, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1d = nn.Conv1d(embedding_dim, 64, kernel_size=3, padding=1)
        self.bigru = nn.GRU(64, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = AttentionLayer(hidden_dim * 2)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.embedding(x)
        x = x.transpose(1, 2)
        x = torch.relu(self.conv1d(x))
        x = x.transpose(1, 2)
        lstm_out, _ = self.bigru(x)
        context = self.attention(lstm_out)
        context = self.dropout(context)
        out = self.fc(context)
        return out

def train_sequential_models():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv(TRAIN_PATH)
    texts = df["text"].astype(str).tolist()
    y = df[LABEL_COLS].values

    counter = Counter()
    for text in texts:
        counter.update(text.lower().split())
    vocab = ["<PAD>", "<UNK>"]
    for word, _ in counter.most_common(30000 - 2):
        vocab.append(word)
    word2idx = {w: i for i, w in enumerate(vocab)}

    X_train, X_val, y_train, y_val = train_test_split(texts, y, test_size=0.2, random_state=SEED)

    def tokenize(texts):
        return torch.tensor([
            [word2idx.get(w, 1) for w in text.lower().split()[:MAX_LEN]] + 
            [0] * (MAX_LEN - len(text.lower().split()[:MAX_LEN]))
            for text in texts
        ])

    X_train_t = tokenize(X_train)
    X_val_t = tokenize(X_val)

    train_loader = DataLoader(list(zip(X_train_t, y_train)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(list(zip(X_val_t, y_val)), batch_size=BATCH_SIZE, shuffle=False)

    model = CNN_BiGRU_Attention(len(vocab), EMBEDDING_DIM, HIDDEN_DIM, len(LABEL_COLS), DROPOUT).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    best_f1 = 0
    for epoch in range(EPOCHS):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), torch.tensor(y_batch, dtype=torch.float32).to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                logits = model(x_batch)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(probs)

        all_preds = np.vstack(all_preds)
        preds_bin = (all_preds >= 0.5).astype(int)
        macro_f1 = f1_score(y_val, preds_bin, average="macro", zero_division=0)

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            print(f"Epoch {epoch+1}/{EPOCHS} - Val F1: {macro_f1:.4f} ✓")
        else:
            print(f"Epoch {epoch+1}/{EPOCHS} - Val F1: {macro_f1:.4f}")

    print(f"\nBest F1: {best_f1:.4f}")

if __name__ == "__main__":
    train_sequential_models()
    print("Sequential model training complete!")
