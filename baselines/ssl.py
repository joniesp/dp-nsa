"""Self-supervised baselines for the extreme label-scarcity regime (revision, comment 10).

DenoisingAEWrapper   unsupervised: a denoising autoencoder trained on the
                     unlabelled training rows; the score is the reconstruction
                     error of the clean row (the classical denoising detector).
SSLFineTuneWrapper   semi-supervised: the encoder is pre-trained without labels
                     ('dae' or 'scarf', dpnsa/pretrain.py) on every training row,
                     then fine-tuned with a class-balanced binary cross-entropy
                     on the labelled rows. This is the "pre-train on unlabelled
                     data, fine-tune on the few labels" recipe that competes with
                     DP-NSA in the scarce regime.

Both use the residual encoder of DP-NSA (same width, depth and latent size), so
any difference comes from the objective, not the architecture.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dpnsa.core import set_seeds, DEVICE
from dpnsa.encoders import ResNetTabularEncoder
from dpnsa.pretrain import pretrain_encoder


def _encoder(d_in):
    return ResNetTabularEncoder(d_in=d_in, d_lat=32, n_blocks=4, d_hidden=128, dropout=0.2)


class DenoisingAEWrapper:
    def __init__(self, input_dim, epochs=50, bs=1024, lr=1e-3, corrupt=0.2, seed=1337,
                 device=None):
        self.d, self.epochs, self.bs, self.lr = input_dim, epochs, bs, lr
        self.corrupt, self.seed = corrupt, seed
        self.dev = torch.device(device or DEVICE)

    def fit(self, X, y=None):
        set_seeds(self.seed)
        self.enc = _encoder(self.d).to(self.dev)
        _, self.dec = pretrain_encoder(self.enc, X, mode='dae', epochs=self.epochs,
                                       bs=self.bs, lr=self.lr, seed=self.seed,
                                       device=self.dev, corrupt=self.corrupt)
        return self

    @torch.no_grad()
    def score(self, X):
        self.enc.eval(); self.dec.eval()
        out = []
        for i in range(0, len(X), 8192):
            xb = torch.from_numpy(X[i:i + 8192]).float().to(self.dev)
            out.append(((self.dec(self.enc(xb)) - xb) ** 2).mean(1).cpu().numpy())
        return np.concatenate(out)


class SSLFineTuneWrapper:
    def __init__(self, input_dim, mode='dae', pretrain_epochs=50, epochs=30, bs=256,
                 lr=1e-3, seed=1337, device=None, X_unlabelled=None):
        self.d, self.mode = input_dim, mode
        self.pretrain_epochs, self.epochs, self.bs, self.lr = pretrain_epochs, epochs, bs, lr
        self.seed = seed
        self.dev = torch.device(device or DEVICE)
        self.X_unl = X_unlabelled

    def fit(self, X, y):
        set_seeds(self.seed)
        self.enc = _encoder(self.d).to(self.dev)
        X_pre = self.X_unl if self.X_unl is not None else X
        pretrain_encoder(self.enc, X_pre, mode=self.mode, epochs=self.pretrain_epochs,
                         bs=1024, lr=self.lr, seed=self.seed, device=self.dev)
        self.head = nn.Linear(self.enc.d_lat, 1).to(self.dev)
        opt = torch.optim.Adam(list(self.enc.parameters()) + list(self.head.parameters()),
                               lr=self.lr, weight_decay=1e-4)
        pos = max(int(y.sum()), 1)
        pw = torch.tensor([(len(y) - pos) / pos], device=self.dev)
        ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
        dl = DataLoader(ds, batch_size=self.bs, shuffle=True,
                        generator=torch.Generator().manual_seed(self.seed))
        self.enc.train(); self.head.train()
        for _ in range(self.epochs):
            for xb, yb in dl:
                xb, yb = xb.to(self.dev), yb.to(self.dev)
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(
                    self.head(self.enc(xb)).squeeze(1), yb, pos_weight=pw)
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def score(self, X):
        self.enc.eval(); self.head.eval()
        out = [self.head(self.enc(torch.from_numpy(X[i:i + 8192]).float().to(self.dev)))
               .squeeze(1).cpu().numpy() for i in range(0, len(X), 8192)]
        return np.concatenate(out)
