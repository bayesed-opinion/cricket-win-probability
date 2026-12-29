"""An LSTM over the last 12 deliveries of a chase."""

import copy

import numpy as np
import torch
from sklearn.metrics import log_loss
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.features import FEATURES

WINDOW = 12
INPUTS = ["runs", "wicket", *FEATURES]


class ChaseLSTM(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(len(INPUTS), hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.out(hidden[-1]).squeeze(1)


def make_windows(chases, mean, std):
    """One window per unfinished delivery, starting at ball 1. Short windows are padded at the end."""
    windows, lengths, labels = [], [], []
    for _, chase in chases.groupby("match_id", sort=False):
        values = ((chase[INPUTS].to_numpy(float) - mean) / std).astype("float32")
        for i in np.flatnonzero(chase["finished"].to_numpy() == 0):
            recent = values[max(0, i - WINDOW + 1) : i + 1]
            window = np.zeros((WINDOW, len(INPUTS)), dtype="float32")
            window[: len(recent)] = recent
            windows.append(window)
            lengths.append(len(recent))
            labels.append(chase["won"].iloc[0])
    return (
        torch.from_numpy(np.stack(windows)),
        torch.tensor(lengths),
        torch.tensor(labels, dtype=torch.float32),
    )


def predict(model, x, lengths):
    model.eval()
    with torch.no_grad():
        batches = zip(x.split(4096), lengths.split(4096), strict=True)
        return torch.cat([torch.sigmoid(model(a, b)) for a, b in batches]).numpy().astype(float)


def train(train_set, valid_set, seed=0, max_epochs=30, patience=4):
    """Stop when the validation loss has not improved for a few epochs, and keep the best version."""
    torch.manual_seed(seed)
    model = ChaseLSTM()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    x, lengths, y = train_set
    best_loss, best_state, best_epoch = np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in torch.randperm(len(y)).split(512):
            optimiser.zero_grad()
            loss_fn(model(x[batch], lengths[batch]), y[batch]).backward()
            optimiser.step()
        loss = log_loss(valid_set[2], predict(model, *valid_set[:2]))
        print(f"  epoch {epoch}: validation log loss {loss:.4f}", flush=True)
        if loss < best_loss:
            best_loss, best_state, best_epoch = loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model
