"""The two neural detectors. Both return one logit per input; sigmoid(logit) is the score."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class CharCNN(nn.Module):
    """Embedding -> Conv1d -> ReLU -> global max pooling -> dropout -> Linear."""

    def __init__(self, vocab_size, emb_dim=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        # each character becomes a vector; the padding vector stays zero
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        # each filter looks at `kernel` neighbouring characters
        self.conv = nn.Conv1d(emb_dim, filters, kernel_size=kernel)
        # switches off 30 % of the features during training against overfitting
        self.dropout = nn.Dropout(dropout)
        # combines the 128 filter values into one logit
        self.linear = nn.Linear(filters, 1)

    def forward(self, x):                      # x: (batch, L)
        e = self.embedding(x).transpose(1, 2)  # (batch, emb_dim, L): Conv1d wants channels first
        h = torch.relu(self.conv(e))           # (batch, filters, L - kernel + 1)
        h = h.max(dim=2).values                # (batch, filters): strongest match of each filter
        return self.linear(self.dropout(h)).squeeze(1)


class LogRNN(nn.Module):
    """Embedding -> one LSTM or GRU layer -> last hidden state -> Linear."""

    def __init__(self, vocab_size, cell="LSTM", emb_dim=16, hidden=64):
        super().__init__()
        # each event becomes a vector; the padding vector stays zero
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        # cell is "LSTM" or "GRU"; both classes take the same arguments
        self.rnn = getattr(nn, cell)(emb_dim, hidden, batch_first=True)
        # turns the last hidden state into one logit
        self.linear = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: (batch, L), padded with 0 on the right
        lengths = (x != 0).sum(dim=1).cpu()    # real lengths, so the RNN never reads padding
        # packing tells the RNN where each sequence really ends
        packed = pack_padded_sequence(self.embedding(x), lengths,
                                      batch_first=True, enforce_sorted=False)
        # we need only the final state, not the output of every step
        _, state = self.rnn(packed)
        h = state[0] if isinstance(state, tuple) else state  # LSTM returns (h, c), GRU returns h
        return self.linear(h[-1]).squeeze(1)


def count_parameters(model) -> int:
    # count only the weights that training can change
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
