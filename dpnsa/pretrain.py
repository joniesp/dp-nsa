"""Unsupervised pre-training of the encoder (revision, comment 8) and the
corruption used by the self-supervised baselines (comment 10).

'dae'   : denoising autoencoder. The input is corrupted by feature swapping
          (each feature replaced, with probability `corrupt`, by the same
          feature of another random row, which keeps the marginals) and the
          encoder plus a small decoder reconstruct the clean row (MSE).
'scarf' : contrastive pre-training as in SCARF (Bahri et al., ICLR 2022): the
          same corruption builds a second view and an InfoNCE loss aligns each
          row with its own view through a projection head.

Neither uses labels. The decoder and the projection head are discarded.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def swap_corrupt(xb, X_pool, p, gen):
    """Replace each entry with probability p by the same column of a random row of X_pool."""
    n, d = xb.shape
    mask = torch.rand(n, d, generator=gen, device=xb.device) < p
    rows = torch.randint(0, X_pool.size(0), (n, d), generator=gen, device=xb.device)
    donor = X_pool[rows, torch.arange(d, device=xb.device).expand(n, d)]
    return torch.where(mask, donor, xb)


def _heads(enc, d_in, mode, device):
    d_lat = enc.d_lat
    if mode == 'dae':
        return nn.Sequential(nn.Linear(d_lat, 128), nn.ReLU(), nn.Linear(128, d_in)).to(device)
    if mode == 'scarf':
        return nn.Sequential(nn.Linear(d_lat, 128), nn.ReLU(), nn.Linear(128, 128)).to(device)
    raise ValueError(f"unknown pretrain mode: {mode}")


def pretrain_encoder(enc, X, mode='dae', epochs=20, bs=1024, lr=1e-3, seed=0,
                     device='cpu', corrupt=None, tau=1.0):
    """Pre-train `enc` in place on the rows of X (no labels).

    Returns (loss per epoch, head): the head is the decoder ('dae') or the
    projection head ('scarf'), for callers that need it."""
    device = torch.device(device)
    corrupt = corrupt if corrupt is not None else (0.2 if mode == 'dae' else 0.6)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 104729)
    enc = enc.to(device)
    head = _heads(enc, X.shape[1], mode, device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=lr,
                           weight_decay=1e-5)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    n = len(Xt)
    bs_eff = int(min(bs, max(32, n // 4)))
    dl = DataLoader(TensorDataset(torch.arange(n)), batch_size=bs_eff, shuffle=True,
                    drop_last=n >= 2 * bs_eff,
                    generator=torch.Generator().manual_seed(int(seed) + 1))
    hist = []
    enc.train()
    for _ in range(epochs):
        tot, nb = 0.0, 0
        for (idx,) in dl:
            xb = Xt[idx.to(device)]
            opt.zero_grad()
            if mode == 'dae':
                loss = F.mse_loss(head(enc(swap_corrupt(xb, Xt, corrupt, gen))), xb)
            else:
                z1 = F.normalize(head(enc(xb)), dim=1)
                z2 = F.normalize(head(enc(swap_corrupt(xb, Xt, corrupt, gen))), dim=1)
                logits = z1 @ z2.T / tau
                tgt = torch.arange(len(xb), device=device)
                loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        hist.append(tot / max(nb, 1))
    return hist, head
