
import json
import re
import torch
import torch.nn as nn

import pandas as pd

from pathlib import Path
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

from app.dl.model import IntentLSTM


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "intent_dataset.csv"

ARTIFACT_DIR = BASE_DIR / "app" / "dl" / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACT_DIR / "lstm_model.pth"
VOCAB_PATH = ARTIFACT_DIR / "vocabulary.json"

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 64
HIDDEN_DIM = 32
MAX_LEN = 30

EPOCHS = 40
BATCH_SIZE = 4
LEARNING_RATE = 0.001


def tokenize(sentence):

    return re.findall(
        r"\b\w+\b",
        sentence.lower()
    )


df = pd.read_csv(DATA_PATH)

X = df["text"].astype(str).tolist()
y = df["intent"].tolist()

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.25,
    random_state=42,
    stratify=y_encoded
)

counter = Counter()

for sentence in X_train:
    counter.update(tokenize(sentence))

vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, frequency in counter.items():

    if word not in vocab:
        vocab[word] = len(vocab)


def encode_sentence(sentence):

    tokens = tokenize(sentence)

    ids = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]

    ids = ids[:MAX_LEN]

    length = max(len(ids), 1)

    if not ids:
        ids = [vocab["<UNK>"]]

    ids = ids + [vocab["<PAD>"]] * (
        MAX_LEN - len(ids)
    )

    return ids, length


def prepare_data(texts, labels):

    sequences = []
    lengths = []

    for sentence in texts:

        ids, length = encode_sentence(sentence)

        sequences.append(ids)
        lengths.append(length)

    X_tensor = torch.tensor(
        sequences,
        dtype=torch.long
    )

    lengths_tensor = torch.tensor(
        lengths,
        dtype=torch.long
    )

    y_tensor = torch.tensor(
        labels,
        dtype=torch.long
    )

    return TensorDataset(
        X_tensor,
        lengths_tensor,
        y_tensor
    )


train_dataset = prepare_data(
    X_train,
    y_train
)

test_dataset = prepare_data(
    X_test,
    y_test
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)


model = IntentLSTM(
    vocab_size=len(vocab),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_classes=len(encoder.classes_)
).to(DEVICE)


criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)



for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for inputs, lengths, labels in train_loader:

        inputs = inputs.to(DEVICE)
        lengths = lengths.to(DEVICE)
        labels = labels.to(DEVICE)

        # Reset gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(inputs, lengths)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {average_loss:.4f}"
    )



model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for inputs, lengths, labels in test_loader:

        outputs = model(
            inputs.to(DEVICE),
            lengths.to(DEVICE)
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\nTest Accuracy:", accuracy)

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        zero_division=0
    )
)



torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab_size": len(vocab),
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_classes": len(encoder.classes_),
        "classes": encoder.classes_.tolist(),
        "max_len": MAX_LEN
    },
    MODEL_PATH
)

with open(VOCAB_PATH, "w", encoding="utf-8") as file:

    json.dump(vocab, file, indent=4)


print("\nPyTorch model saved successfully!")
