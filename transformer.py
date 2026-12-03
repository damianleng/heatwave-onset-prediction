"""Encoder-only transformer for heat-wave onset prediction (used in 03_models and 04_results).

Architecture (after Vaswani et al., 2017 and Zerveas et al., 2021):
    daily features (W × F) → linear projection to d_model → sinusoidal positional encoding
    → n_layers × TransformerEncoderLayer (multi-head self-attention + feed-forward,
      residuals, layer norm) → mean pool over the W days → LayerNorm → dropout → linear → logit
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ── model ────────────────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """Fixed sinusoidal encoding (Vaswani et al., 2017), added to the day embeddings."""

    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class OnsetTransformer(nn.Module):
    def __init__(self, n_features: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 d_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):                      # x: (batch, W, F)
        h = self.encoder(self.pos(self.proj(x)))
        return self.head(h.mean(dim=1)).squeeze(-1)   # logits: (batch,)


# ── scaling (fit on training data only) ──────────────────────────────────────────
class SeqScaler:
    """Standardize each feature using mean/std over all training days and time steps."""

    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mean, self.std = flat.mean(0), flat.std(0) + 1e-6
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)


# ── losses ("weighted" and "focal" are used for RQ3) ─────────────────────────────
def make_loss(kind="bce", pos_weight=None, gamma=2.0, alpha=0.25):
    if kind == "bce":
        return lambda logits, y: F.binary_cross_entropy_with_logits(logits, y)
    if kind == "weighted":
        w = torch.tensor(float(pos_weight), device=DEVICE)
        return lambda logits, y: F.binary_cross_entropy_with_logits(logits, y, pos_weight=w)
    if kind == "focal":   # Lin et al. (2017)
        def focal(logits, y):
            bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            p_t = torch.exp(-bce)
            a_t = alpha * y + (1 - alpha) * (1 - y)
            return (a_t * (1 - p_t) ** gamma * bce).mean()
        return focal
    raise ValueError(kind)


# ── training ─────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, X, batch_size=1024):
    """Probabilities for already-scaled X (numpy, (n, W, F))."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def train_transformer(train, val, seed=0, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1,
                      lr=1e-3, weight_decay=1e-4, batch_size=128, max_epochs=80, patience=12,
                      loss="bce", pos_weight=None, gamma=2.0, alpha=0.25, smooth=3, verbose=False):
    """Train with AdamW; keep the epoch with the best validation PR-AUC (early stopping).

    Validation PR-AUC is noisy from epoch to epoch (few onsets), so the stopping rule uses its
    moving average over `smooth` epochs; smooth=1 means plain early stopping.

    train / val: dicts with "X" (n, W, F) and "y", as returned by get_splits(..., kind="seq").
    Returns (model, scaler, history DataFrame-ready dict).
    """
    set_seed(seed)
    scaler = SeqScaler().fit(train["X"])
    Xtr = torch.from_numpy(scaler.transform(train["X"])).to(DEVICE)
    ytr = torch.from_numpy(train["y"].astype(np.float32)).to(DEVICE)
    Xva, yva = scaler.transform(val["X"]), val["y"]

    model = OnsetTransformer(train["X"].shape[-1], d_model, n_heads, n_layers, d_ff, dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if loss == "weighted" and pos_weight is None:
        pos_weight = (len(train["y"]) - train["y"].sum()) / train["y"].sum()
    loss_fn = make_loss(loss, pos_weight, gamma, alpha)
    gen = torch.Generator().manual_seed(seed)

    best_ap, best_state, best_epoch, wait = -1.0, None, 0, 0
    hist = {"epoch": [], "train_loss": [], "val_pr_auc": []}
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(ytr), generator=gen).to(DEVICE)
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad()
            l = loss_fn(model(Xtr[idx]), ytr[idx])
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += l.item() * len(idx)
        ap = average_precision_score(yva, predict(model, Xva))
        hist["epoch"].append(epoch)
        hist["train_loss"].append(total / len(ytr))
        hist["val_pr_auc"].append(ap)
        score = float(np.mean(hist["val_pr_auc"][-smooth:]))
        if score > best_ap:
            best_ap, best_state, best_epoch, wait = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    if verbose:
        print(f"seed {seed}: best smoothed val PR-AUC {best_ap:.4f} at epoch {best_epoch} "
              f"({epoch} epochs, {time.time() - t0:.0f}s on {DEVICE})")
    hist["best_epoch"] = best_epoch
    return model, scaler, hist


def transformer_fit_predict(**params):
    """Adapter for common.run_experiment(..., kind="seq")."""
    def fp(tr, va, te, seed):
        model, scaler, _ = train_transformer(tr, va, seed=seed, **params)
        return predict(model, scaler.transform(va["X"])), predict(model, scaler.transform(te["X"]))
    return fp
