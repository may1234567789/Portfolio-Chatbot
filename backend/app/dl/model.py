
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class IntentLSTM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_classes,
        padding_idx=0
    ):
        super().__init__()

        # Word embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=padding_idx
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        # Fully connected layer
        self.fc1 = nn.Linear(
            hidden_dim * 2,
            32
        )

        self.relu = nn.ReLU()

        # Output layer
        self.fc2 = nn.Linear(
            32,
            num_classes
        )

    def forward(self, x, lengths):

        # Convert token IDs into embeddings
        x = self.embedding(x)

        # Ignore padding positions in LSTM
        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # LSTM hidden states
        _, (hidden, cell) = self.lstm(packed)

        # Get final forward and backward states
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        # Combine both directions
        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        x = self.fc1(combined)
        x = self.relu(x)

        # Return raw logits
        return self.fc2(x)
