
import json
import re
import torch

from pathlib import Path
from app.dl.model import IntentLSTM


BASE_DIR = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = BASE_DIR / "app" / "dl" / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "lstm_model.pth"
VOCAB_PATH = ARTIFACT_DIR / "vocabulary.json"

DEVICE = torch.device("cpu")


# Load vocabulary
with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    vocab = json.load(file)


# Load checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)


# Initialize architecture
model = IntentLSTM(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"],
    hidden_dim=checkpoint["hidden_dim"],
    num_classes=checkpoint["num_classes"]
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


def predict_intent(question):

    tokens = tokenize(question)

    ids = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]

    ids = ids[:checkpoint["max_len"]]

    length = max(len(ids), 1)

    if not ids:
        ids = [vocab["<UNK>"]]

    ids += [vocab["<PAD>"]] * (
        checkpoint["max_len"] - len(ids)
    )

    inputs = torch.tensor(
        [ids],
        dtype=torch.long
    )

    lengths = torch.tensor(
        [length],
        dtype=torch.long
    )

    with torch.no_grad():

        logits = model(inputs, lengths)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        confidence, predicted = probabilities.max(dim=1)
    score = confidence.item()
    intent = checkpoint["classes"][predicted.item()]

    intent = checkpoint["classes"][predicted.item()]

    if score < 0.60:
        return "unknown", score

    return intent, score


if __name__ == "__main__":

    while True:

        question = input("\nAsk something: ")

        if question.lower() == "exit":
            break

        intent, confidence = predict_intent(question)

        print("Predicted intent:", intent)

        print("Confidence:", round(confidence, 4))
