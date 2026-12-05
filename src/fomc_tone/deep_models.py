"""Neural sentence classifiers in PyTorch, on pre-trained GloVe embeddings.

* TextCNN - the convolutional network for sentence classification of Kim
  (2014): 1-D convolutions of width 3, 4 and 5 slide over the word vectors
  (they act as learned n-gram detectors, the text analogue of the image
  filters in a CNN), followed by max-over-time pooling and a softmax layer.
* BiLSTM - a bidirectional LSTM (Hochreiter & Schmidhuber, 1997) that reads
  the sentence left-to-right and right-to-left; its hidden states are pooled
  (max and mean) into one sentence vector.

Both start from 300-d GloVe vectors (Pennington, Socher & Manning, 2014).
Training uses Adam, cross-entropy loss, dropout and early stopping on the
validation weighted F1.
"""
from __future__ import annotations

import copy
import gzip
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from . import config

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|%")
PAD, UNK = 0, 1


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


# --------------------------------------------------------------------------
# Vocabulary and embeddings
# --------------------------------------------------------------------------
def build_embeddings(texts, min_count: int = 1, cache: str = "glove_subset.npz"):
    """Vocabulary of all words in `texts` and their GloVe vectors.

    Reading the 400k-word GloVe file is slow, so the subset we need is cached
    in models/. Words not in GloVe get small random vectors that are learned.
    Returns (word -> index dict, embedding matrix [vocab_size x 300]).
    """
    counts: dict[str, int] = {}
    for t in texts:
        for w in tokenize(t):
            counts[w] = counts.get(w, 0) + 1
    words = sorted(w for w, c in counts.items() if c >= min_count)
    vocab = {"<pad>": PAD, "<unk>": UNK, **{w: i + 2 for i, w in enumerate(words)}}

    cache_path = config.MODELS / cache
    found: dict[str, np.ndarray] = {}
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        found = dict(zip(z["words"], z["vecs"]))
    missing = [w for w in words if w not in found]
    if missing and config.GLOVE_FILE.exists():
        need = set(missing)
        with gzip.open(config.GLOVE_FILE, "rt", encoding="utf8") as f:
            next(f)                                     # header line: "400000 300"
            for line in f:
                w, rest = line.split(" ", 1)
                if w in need:
                    found[w] = np.asarray(rest.split(), dtype=np.float32)
        np.savez(cache_path, words=np.array(list(found)), vecs=np.stack(list(found.values())))

    rng = np.random.default_rng(0)
    emb = rng.normal(0, 0.1, size=(len(vocab), 300)).astype(np.float32)
    emb[PAD] = 0.0
    hit = 0
    for w, i in vocab.items():
        if w in found:
            emb[i] = found[w]
            hit += 1
    print(f"vocabulary: {len(vocab):,} words, {hit / max(len(words), 1):.1%} found in GloVe")
    return vocab, emb


def encode(texts, vocab: dict, max_len: int = 80) -> torch.Tensor:
    """Texts -> padded matrix of word indices [n_texts x max_len]."""
    X = np.full((len(texts), max_len), PAD, dtype=np.int64)
    for r, t in enumerate(texts):
        ids = [vocab.get(w, UNK) for w in tokenize(t)][:max_len]
        X[r, :len(ids)] = ids
    return torch.from_numpy(X)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class TextCNN(nn.Module):
    """Kim (2014) CNN.  Shapes: [batch, len] -> [batch, len, 300] ->
    conv per width k: [batch, n_filters, len-k+1] -> max-pool: [batch, n_filters]
    -> concat: [batch, 3 * n_filters] -> dropout -> linear: [batch, 3].

    Padding-aware pooling: a filter of width k at position t sees tokens
    t..t+k-1. Positions whose window lies (partly) in the padding are masked
    with -inf before the max, so the network cannot learn "end of sentence +
    padding" patterns. For sentences shorter than k, position 0 is kept.
    """

    def __init__(self, emb: np.ndarray, n_filters: int = 100, widths=(3, 4, 5),
                 dropout: float = 0.5, freeze: bool = False, n_classes: int = 3):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=freeze, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(emb.shape[1], n_filters, k) for k in widths)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_filters * len(widths), n_classes)

    def forward(self, x):
        lengths = (x != PAD).sum(dim=1)                    # real tokens per sentence
        e = self.emb(x).transpose(1, 2)                  # [batch, 300, len] for Conv1d
        pooled = []
        for conv in self.convs:
            k = conv.kernel_size[0]
            c = torch.relu(conv(e))                       # [batch, n_filters, len-k+1]
            pos = torch.arange(c.shape[2], device=x.device)
            last_valid = (lengths - k).clamp(min=0)       # last window fully inside the sentence
            valid = pos.unsqueeze(0) <= last_valid.unsqueeze(1)          # [batch, len-k+1]
            c = c.masked_fill(~valid.unsqueeze(1), float("-inf"))
            pooled.append(c.max(dim=2).values)
        return self.out(self.drop(torch.cat(pooled, dim=1)))


class BiLSTM(nn.Module):
    """Bidirectional LSTM. [batch, len] -> embeddings -> BiLSTM states
    [batch, len, 2*hidden] -> masked max- and mean-pooling [batch, 4*hidden]
    -> dropout -> linear [batch, 3]."""

    def __init__(self, emb: np.ndarray, hidden: int = 128, dropout: float = 0.5,
                 freeze: bool = False, n_classes: int = 3):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=freeze, padding_idx=PAD)
        self.lstm = nn.LSTM(emb.shape[1], hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, n_classes)

    def forward(self, x):
        lengths = (x != PAD).sum(dim=1).clamp(min=1)
        # Pack the sequences so the LSTM only reads real tokens. Without this the
        # backward direction would first run through all the padding.
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.emb(x)), lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        mask = (x != PAD).unsqueeze(-1).float()
        h_max = (h - 1e4 * (1 - mask)).max(dim=1).values
        h_mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.out(self.drop(torch.cat([h_max, h_mean], dim=1)))


ARCHS = {"TextCNN": TextCNN, "BiLSTM": BiLSTM}


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Seed every random number generator used in training (CPU runs are then
    deterministic: re-running gives identical predictions)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def fit(arch: str, params: dict, emb, Xtr, ytr, Xva=None, yva=None, seed: int = 0,
        epochs: int = 30, patience: int = 5, lr: float = 1e-3, batch: int = 32,
        fixed_epochs: int | None = None):
    """Train one network.

    With a validation set: early stopping - keep the weights of the epoch with
    the best validation weighted F1 and stop after `patience` epochs without
    improvement. Without one (final refit on all data): train `fixed_epochs`.
    Returns (model, history DataFrame, best epoch).
    """
    set_seed(seed)
    model = ARCHS[arch](emb, **params)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Class weights counter the label imbalance (about half the sentences are neutral).
    w = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    ytr_t = torch.tensor(ytr)
    g = torch.Generator().manual_seed(seed)
    hist, best, best_state, best_ep, wait = [], -1.0, None, 0, 0
    n_ep = fixed_epochs or epochs
    for ep in range(1, n_ep + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)   # stabilises LSTM training
            opt.step()
            tot += loss.item() * len(idx)
        row = {"epoch": ep, "train_loss": tot / len(Xtr)}
        if Xva is not None:
            p = predict_proba(model, Xva)
            row["val_loss"] = float(nn.functional.nll_loss(torch.log(torch.tensor(p) + 1e-9),
                                                           torch.tensor(yva)))
            row["val_f1"] = f1_score(yva, p.argmax(1), average="weighted")
            if row["val_f1"] > best:
                best, best_state, best_ep, wait = row["val_f1"], copy.deepcopy(model.state_dict()), ep, 0
            else:
                wait += 1
        hist.append(row)
        if Xva is not None and wait >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best_ep or n_ep


@torch.no_grad()
def predict_proba(model: nn.Module, X: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    out = [torch.softmax(model(X[i:i + batch]), dim=1) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


# Small grids keep CPU training time reasonable (about 45 s per fit).
# "freeze" = keep the GloVe vectors fixed (static) or fine-tune them.
GRIDS = {
    "TextCNN": [{"n_filters": f, "dropout": 0.5, "freeze": fr}
                for f in (100, 200) for fr in (True, False)],
    "BiLSTM": [{"hidden": h, "dropout": 0.5, "freeze": fr}
               for h in (64, 128) for fr in (True, False)],
}


def tune_and_test(arch: str, train: pd.DataFrame, test: pd.DataFrame, seed: int, vocab, emb):
    """Hold out 20% of TRAIN (stratified) as validation, pick the grid point
    with the best validation F1, report its TEST score."""
    tr, va = train_test_split(train, test_size=0.2, stratify=train["label"], random_state=seed)
    Xtr, Xva, Xte = (encode(d["sentence"].tolist(), vocab) for d in (tr, va, test))
    ytr, yva = tr["label"].to_numpy(), va["label"].to_numpy()
    t0, trials = time.time(), []
    for params in GRIDS[arch]:
        model, hist, ep = fit(arch, params, emb, Xtr, ytr, Xva, yva, seed=seed)
        trials.append((hist["val_f1"].max(), params, model, hist, ep))
    val_f1, params, model, hist, ep = max(trials, key=lambda t: t[0])
    proba = predict_proba(model, Xte)
    grid = pd.DataFrame([{**p, "val_f1": v, "best_epoch": e} for v, p, _, _, e in trials])
    return {"best_params": str(params), "val_f1": val_f1, "best_epoch": ep,
            "fit_seconds": time.time() - t0}, proba, hist, grid
