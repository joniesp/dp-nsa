"""Single DP-NSA clone: a ResNet encoder trained so that the self class falls
inside a set of Mahalanobis ellipsoids and the non-self class falls outside.

score_mode
    'self_only'      s = d(z, P0)              (Eq. 9)
    'discriminative' s = d(z, P0) - d(z, P1)   (headline DP-NSA rows of exp1)
loss_mode
    'paper'          L = L_comp + lambda * L_rep   (Eq. 5)
    'extended'       also compacts the anomaly class around its own ellipsoids
With loss_mode='paper' and lambda_rep=0 the model is strictly one-class.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

# Smallest number of samples for a Self component to be estimated (and the cap
# of K at N // MIN_COMP). Default 3, as in the paper; anomaly components keep 3,
# since the labelled anomalies can be as few as 5. DPNSA_MIN_COMP changes it
# for the sensitivity analysis requested by reviewer 2 (comment 9).
MIN_COMP = int(os.environ.get("DPNSA_MIN_COMP", 3))

import torch.multiprocessing
try:
    torch.multiprocessing.set_sharing_strategy('file_system')
except Exception:
    pass

SEED = 1337

# Can be forced with the environment variable DPNSA_DEVICE.
DEVICE = os.environ.get(
    "DPNSA_DEVICE",
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seeds(s=SEED):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# Geometry
# =============================================================================
@torch.no_grad()
def kcenter_indices_torch(X: torch.Tensor, k: int, seed=SEED) -> torch.Tensor:
    n = X.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=X.device)
    gen = torch.Generator(device=X.device)
    gen.manual_seed(seed)
    centers = [torch.randint(0, n, (1,), generator=gen, device=X.device).item()]
    dists = torch.cdist(X, X[centers[0]].unsqueeze(0)).squeeze(1)
    for _ in range(1, min(k, n)):
        new_c = torch.argmax(dists).item()
        centers.append(new_c)
        d_new = torch.cdist(X, X[new_c].unsqueeze(0)).squeeze(1)
        dists = torch.minimum(dists, d_new)
    return torch.tensor(centers, dtype=torch.long, device=X.device)


def _safe_quantile(t: torch.Tensor, q: float) -> torch.Tensor:
    """torch.quantile fails above ~16M elements: subsample in that case."""
    if t.numel() == 0:
        return torch.tensor(0.0, device=t.device)
    if t.numel() > 15_000_000:
        idx = torch.randperm(t.numel(), device=t.device)[:1_000_000]
        t = t[idx]
    return torch.quantile(t, q)


@torch.no_grad()
def shrinkage_intensity(Zc, method):
    """Data-driven shrinkage intensity towards (tr(S)/d) I, the target of Eq. (6).

    'lw'  : Ledoit and Wolf (2004); 'oas': Chen et al. (2010) Oracle
    Approximating Shrinkage. Same formulas as sklearn.covariance
    (ledoit_wolf_shrinkage, oas), in torch so that they run on the GPU at every
    re-estimation. Returns a float in [0, 1].
    """
    n, p = Zc.shape
    X = (Zc - Zc.mean(dim=0)).double()
    if n < 2:
        return 1.0
    emp = X.T @ X / n
    mu = torch.trace(emp) / p
    if method == 'lw':
        X2 = X ** 2
        beta_ = (X2.T @ X2).sum()
        delta_ = (emp ** 2).sum()
        beta = (beta_ / n - delta_) / (p * n)
        delta = (delta_ - 2.0 * mu * torch.trace(emp) + p * mu ** 2) / p
        beta = torch.minimum(beta, delta)
        return 0.0 if float(beta) == 0.0 else float(beta / delta)
    if method == 'oas':
        a = (emp ** 2).mean()
        num = a + mu ** 2
        den = (n + 1) * (a - mu ** 2 / p)
        return 1.0 if float(den) == 0.0 else float(torch.clamp(num / den, max=1.0))
    raise ValueError(f"unknown shrinkage method: {method}")


def fit_multi_ellipsoids_optimized(Z, Y, k=1, q=0.95, alpha=0.1, seed=SEED,
                                   fit_anomaly=True, eps=1e-6, return_labels=False):
    """Fit up to k shrunk-covariance ellipsoids per class (P0: self, P1: non-self).

    Each ellipsoid has radius R = q-quantile of the Mahalanobis distances of its
    members. fit_anomaly=False skips P1, which neither loss_mode='paper' nor
    score_mode='self_only' needs.

    alpha : float, or 'lw' / 'oas' for a data-driven intensity estimated for
            every component at every re-estimation (revision, comment 2).
    eps   : ridge term of Eq. (6).
    Every component also records its number of members 'n' and the shrinkage
    actually applied 'alpha'. return_labels=True adds 'lab0', the component of
    every self sample (in the order of Z[Y == 0]).
    """
    Z0_all, Z1_all = Z[Y == 0], Z[Y == 1]
    labels_out = {}

    def fit_class_gmm_torch(Z_class, k_curr, key=None, min_n=3):
        components = []
        n_samples = Z_class.size(0)
        if n_samples < min_n:
            return components
        k_real = max(1, min(k_curr, n_samples // min_n))

        if k_real <= 1:
            labels = torch.zeros(n_samples, device=Z.device, dtype=torch.long)
        else:
            try:
                C = Z_class[kcenter_indices_torch(Z_class, k_real, seed=seed)]
                labels = torch.cdist(Z_class, C).argmin(dim=1)
            except Exception:
                labels = torch.zeros(n_samples, device=Z.device, dtype=torch.long)

        if key is not None:
            labels_out[key] = labels
        d_dim = Z_class.size(1)
        eye = torch.eye(d_dim, device=Z.device)
        for l in torch.unique(labels):
            Zc = Z_class[labels == l]
            if Zc.size(0) < min_n:
                continue
            S = torch.cov(Zc.T)
            if S.ndim == 0:
                S = S.reshape(1, 1)
            tr = torch.trace(S) / d_dim
            a = shrinkage_intensity(Zc, alpha) if isinstance(alpha, str) else alpha
            S_reg = (1 - a) * S + a * tr * eye + eps * eye
            try:
                Sinv = torch.linalg.inv(S_reg)
            except Exception:
                continue
            mu = Zc.mean(dim=0)
            diff = Zc - mu
            d_maha = torch.sqrt(torch.clamp((diff @ Sinv * diff).sum(1), min=0))
            components.append({'mu': mu, 'Sinv': Sinv, 'R': _safe_quantile(d_maha, q),
                               'n': int(Zc.size(0)), 'alpha': float(a), 'label': l})
        return components

    P0 = fit_class_gmm_torch(Z0_all, k, key='lab0' if return_labels else None,
                             min_n=MIN_COMP)
    P1 = fit_class_gmm_torch(Z1_all, k) if fit_anomaly else []
    out = {'P0': P0, 'P1': P1}
    out.update(labels_out)
    return out


def dist_to_set_optimized(Z, components):
    """Signed distance to a set of ellipsoids: min over components of d_Mahalanobis - R."""
    if len(components) == 0:
        return torch.zeros(Z.size(0), device=Z.device)
    dists = []
    for comp in components:
        diff = Z - comp['mu']
        d = torch.sqrt(torch.clamp((diff @ comp['Sinv'] * diff).sum(1), min=0))
        dists.append(d - comp['R'])
    return torch.stack(dists, dim=1).min(dim=1)[0]


class FeatureBankEMA:
    """Bank of the most recent latent vectors of one class (memory, Section 3)."""

    def __init__(self, d_lat, max_size=4096, momentum=0.9, device=DEVICE):
        self.Z = torch.empty(0, d_lat, device=device)
        self.m = momentum
        self.max_size = max_size

    @torch.no_grad()
    def update(self, Z_new):
        if Z_new.numel() == 0:
            return
        Z_new = Z_new.detach()
        self.Z = Z_new[-self.max_size:] if self.Z.numel() == 0 \
            else torch.cat([self.Z, Z_new], dim=0)[-self.max_size:]

    def sample(self):
        return self.Z


def variance_covariance_penalty(z, gamma=1.0):
    """VICReg-style penalty (Bardes et al., 2022): hinge on the per-dimension
    standard deviation plus the squared off-diagonal covariances / d."""
    n, d = z.shape
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    v = F.relu(gamma - std).mean()
    zc = z - z.mean(dim=0)
    cov = zc.T @ zc / (n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return v + (off ** 2).sum() / d


def _assign(Z, comps):
    """Index of the ellipsoid that claims each latent vector (argmin of d - R)."""
    dists = []
    for comp in comps:
        diff = Z - comp['mu']
        dists.append(torch.sqrt(torch.clamp((diff @ comp['Sinv'] * diff).sum(1), min=0))
                     - comp['R'])
    return torch.stack(dists, dim=1).argmin(dim=1)


class _Tracer:
    """Diagnostics of the alternating scheme (revision, comment 1).

    At every re-estimation it records, on a fixed probe set drawn from the
    training data (eval mode, so that dropout and the RNG of the training run
    are untouched):
      - loss of the current batch under the old and the new geometry (the jump
        caused by the re-estimation itself),
      - surrogate loss of the probe set under the new geometry,
      - fraction of probe self samples whose ellipsoid changes; old and new
        components are matched by centroid (Hungarian), so a relabelling of the
        K-Centers output does not count as a change,
      - relative change of the radii and of the centroids.
    Between re-estimations it accumulates the mean training loss.
    """

    def __init__(self, model, X, y, dev, n_self=2048, n_anom=512):
        rng = np.random.RandomState(model.seed + 7919)
        i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
        i0 = rng.choice(i0, size=min(n_self, len(i0)), replace=False)
        i1 = rng.choice(i1, size=min(n_anom, len(i1)), replace=False) if len(i1) else i1
        idx = np.concatenate([i0, i1])
        self.Xp = torch.from_numpy(X[idx]).float().to(dev)
        self.yp = torch.from_numpy(y[idx]).long().to(dev)
        self.model, self.rows = model, []
        self._sum, self._n = 0.0, 0

    def on_step(self, loss):
        self._sum += float(loss.detach())
        self._n += 1

    @torch.no_grad()
    def on_refit(self, it, ep, Zb, yb, P_old, P_new):
        from scipy.optimize import linear_sum_assignment
        m = self.model
        row = dict(it=it, epoch=ep, loss_train=(self._sum / self._n) if self._n else np.nan,
                   n_comp=len(P_new['P0']), loss_batch_old=np.nan, loss_batch_new=np.nan,
                   loss_probe=np.nan, frac_reassign=np.nan, dR_rel=np.nan, dmu_rel=np.nan,
                   alpha_used=float(np.mean([c['alpha'] for c in P_new['P0']]))
                   if P_new['P0'] else np.nan)
        self._sum, self._n = 0.0, 0
        if len(P_new['P0']) == 0:
            self.rows.append(row)
            return
        was_training = m.enc.training
        m.enc.eval()
        Zp = m.enc(self.Xp)
        if was_training:
            m.enc.train()
        row['loss_probe'] = float(m._compute_loss(Zp, self.yp, P_new))
        row['loss_batch_new'] = float(m._compute_loss(Zb, yb, P_new))
        if P_old is not None and len(P_old['P0']) > 0:
            row['loss_batch_old'] = float(m._compute_loss(Zb, yb, P_old))
            mo = torch.stack([c['mu'] for c in P_old['P0']])
            mn = torch.stack([c['mu'] for c in P_new['P0']])
            r, c = linear_sum_assignment(torch.cdist(mo, mn).cpu().numpy())
            new_to_old = {int(j): int(i) for i, j in zip(r, c)}
            z0 = Zp[self.yp == 0]
            a_old = _assign(z0, P_old['P0']).cpu().numpy()
            a_new = _assign(z0, P_new['P0']).cpu().numpy()
            a_new = np.array([new_to_old.get(int(j), -1) for j in a_new])
            row['frac_reassign'] = float(np.mean(a_old != a_new))
            dR, dmu = [], []
            for i, j in zip(r, c):
                Ro, Rn = float(P_old['P0'][i]['R']), float(P_new['P0'][j]['R'])
                dR.append(abs(Rn - Ro) / max(abs(Ro), 1e-12))
                dmu.append(float(torch.norm(mn[j] - mo[i]) /
                                 torch.clamp(torch.norm(mo[i]), min=1e-12)))
            row['dR_rel'], row['dmu_rel'] = float(np.mean(dR)), float(np.mean(dmu))
        self.rows.append(row)


# =============================================================================
# Model
# =============================================================================
class NSARepV2Ellipsoid:
    """One clone of the repertoire. See the module docstring for the modes."""

    def __init__(self, encoder, k=1, lambda_rep=5.0, use_memory=True,
                 q=0.95, alpha=0.1, epochs=30, bs=1024, lr=1e-3, seed=SEED,
                 device=DEVICE, score_mode='self_only', loss_mode='paper',
                 margin=0.1, eps=1e-6, refit_every=20, var_reg=0.0, var_gamma=1.0,
                 pretrain=None, pretrain_epochs=20, trace=False):
        """Revision options (the defaults reproduce the submitted results exactly):

        eps            ridge term of Eq. (6)                         (comment 2)
        alpha          float, or 'lw' / 'oas' (data-driven shrinkage) (comment 2)
        refit_every    T_re, iterations between re-estimations       (comment 1)
        var_reg        weight of a variance/covariance (VICReg-style) penalty on
                       the self latents, against dimensional collapse (comment 4)
        pretrain       None, 'dae' or 'scarf': unsupervised pre-training of the
                       encoder before the geometric phase            (comment 8)
        trace          record loss trajectory and re-estimation diagnostics
                       in self.trace_                                (comment 1)
        """
        self.enc = encoder
        self.k = k
        self.lambda_rep = lambda_rep
        self.use_memory = use_memory
        self.q, self.alpha = q, alpha
        self.epochs, self.bs, self.lr = epochs, bs, lr
        self.seed, self.dev = seed, device
        self.score_mode = score_mode
        self.loss_mode = loss_mode
        self.margin = margin
        self.eps = eps
        self.refit_every = int(refit_every)
        self.var_reg, self.var_gamma = var_reg, var_gamma
        self.pretrain, self.pretrain_epochs = pretrain, pretrain_epochs
        self.trace = trace
        self.trace_ = []
        self.params = None
        self.c = None
        # P1 is only needed if one of the two modes uses it
        self._need_P1 = (score_mode == 'discriminative') or (loss_mode == 'extended')

    # ---------------------------------------------------------------- loss
    def _compute_loss(self, Z, yb, P):
        dev = Z.device
        z0, z1 = Z[yb == 0], Z[yb == 1]
        m = self.margin
        loss = torch.zeros((), device=dev)

        # L_comp: pull self inside P0
        if z0.numel() > 0:
            loss = loss + F.relu(dist_to_set_optimized(z0, P['P0']) + m).mean()

        # L_rep: push non-self outside P0
        if z1.numel() > 0 and self.lambda_rep > 0:
            s1_out = dist_to_set_optimized(z1, P['P0'])
            loss = loss + self.lambda_rep * F.relu(-s1_out + m).mean()

        # 'extended' only: also compact the anomaly class (two-class discriminant)
        if self.loss_mode == 'extended':
            if z0.numel() > 0 and len(P['P1']) > 0:
                loss = loss + F.relu(-dist_to_set_optimized(z0, P['P1']) + m).mean()
            if z1.numel() > 0 and len(P['P1']) > 0:
                loss = loss + F.relu(dist_to_set_optimized(z1, P['P1']) + m).mean()

        # Optional variance/covariance penalty on the self latents (comment 4)
        if self.var_reg > 0 and z0.size(0) > 2:
            loss = loss + self.var_reg * variance_covariance_penalty(z0, self.var_gamma)

        return loss

    # ----------------------------------------------------------------- fit
    def fit(self, X, y):
        set_seeds(self.seed)
        dev = torch.device(self.dev)
        self.enc = self.enc.to(dev)
        opt = optim.Adam(self.enc.parameters(), lr=self.lr, weight_decay=1e-4)

        if self.pretrain:
            from dpnsa.pretrain import pretrain_encoder
            pretrain_encoder(self.enc, X, mode=self.pretrain, epochs=self.pretrain_epochs,
                             bs=self.bs, lr=self.lr, seed=self.seed, device=dev)

        X_t = torch.from_numpy(X).float()
        Y_t = torch.from_numpy(y).long()
        ds = TensorDataset(X_t, Y_t)
        n_samples = len(X)

        # Adaptive batch size, so that small datasets still get several batches
        bs_eff = int(min(self.bs, max(32, n_samples // 4)))
        drop_last = n_samples >= 2 * bs_eff
        num_workers = 2 if n_samples >= 50000 else 0

        # Class-balanced sampling
        classes, counts = np.unique(y, return_counts=True)
        freq = {int(c): counts[i] for i, c in enumerate(classes)}
        w = np.array([1.0 / max(freq.get(int(t), 1), 1) for t in y], dtype=np.float32)
        sampler = WeightedRandomSampler(torch.from_numpy(w), num_samples=len(w),
                                        replacement=True)

        dl = DataLoader(ds, batch_size=bs_eff, sampler=sampler, drop_last=drop_last,
                        num_workers=num_workers, pin_memory=(dev.type == 'cuda'),
                        persistent_workers=False)
        assert len(dl) > 0, f"Empty DataLoader: n={n_samples}, bs={bs_eff}"

        bank0 = FeatureBankEMA(self.enc.d_lat, device=dev) if self.use_memory else None
        bank1 = FeatureBankEMA(self.enc.d_lat, device=dev) if self.use_memory else None

        # The ellipsoids are refitted every 20 iterations, on the memory banks
        # (use_memory) or on the current batch.
        P, it = None, 0
        T = self.refit_every
        tracer = _Tracer(self, X, y, dev) if self.trace else None
        self.enc.train()
        for ep in range(self.epochs):
            for xb, yb in dl:
                xb = xb.to(dev, non_blocking=True)
                yb = yb.to(dev, non_blocking=True)
                opt.zero_grad()
                Z = self.enc(xb)

                if self.use_memory:
                    with torch.no_grad():
                        bank0.update(Z[yb == 0])
                        bank1.update(Z[yb == 1])
                        if (P is None) or (it % T == 0):
                            Z0b, Z1b = bank0.sample(), bank1.sample()
                            Zb = torch.cat([Z0b, Z1b], dim=0)
                            Yb = torch.cat([
                                torch.zeros(Z0b.size(0), dtype=torch.long, device=dev),
                                torch.ones(Z1b.size(0), dtype=torch.long, device=dev)
                            ])
                            if Zb.size(0) > 10:
                                P_new = fit_multi_ellipsoids_optimized(
                                    Zb, Yb, k=self.k, q=self.q, alpha=self.alpha,
                                    seed=self.seed, fit_anomaly=self._need_P1,
                                    eps=self.eps)
                                if tracer is not None:
                                    tracer.on_refit(it, ep, Z.detach(), yb, P, P_new)
                                P = P_new
                else:
                    if ((P is None) or (it % T == 0)) and Z.size(0) > 10:
                        with torch.no_grad():
                            P_new = fit_multi_ellipsoids_optimized(
                                Z.detach(), yb, k=self.k, q=self.q, alpha=self.alpha,
                                seed=self.seed, fit_anomaly=self._need_P1, eps=self.eps)
                            if tracer is not None:
                                tracer.on_refit(it, ep, Z.detach(), yb, P, P_new)
                            P = P_new

                if P is None or len(P['P0']) == 0:
                    loss = ((Z - Z.mean(0)) ** 2).sum(1).mean()   # warm-up
                else:
                    loss = self._compute_loss(Z, yb, P)

                loss.backward()
                opt.step()
                if tracer is not None:
                    tracer.on_step(loss)
                it += 1

        # Final geometry on the whole training set
        with torch.no_grad():
            self.enc.eval()
            Xt = torch.from_numpy(X).float().to(dev)
            yt = torch.from_numpy(y).long().to(dev)
            Z = self.enc(Xt)
            self.params = fit_multi_ellipsoids_optimized(
                Z, yt, k=self.k, q=self.q, alpha=self.alpha, seed=self.seed,
                fit_anomaly=True,   # always fitted, so that both score modes are available
                eps=self.eps, return_labels=True)
            self.c = self.params['P0'][0]['mu'] if self.params['P0'] else Z.mean(dim=0)

        if tracer is not None:
            self.trace_ = tracer.rows
        return self

    @torch.no_grad()
    def embed(self, X):
        """Latent vectors of X (eval mode)."""
        dev = torch.device(self.dev)
        self.enc.eval()
        out = [self.enc(torch.from_numpy(X[i:i + 8192]).float().to(dev)).cpu()
               for i in range(0, len(X), 8192)]
        return torch.cat(out).numpy()

    # --------------------------------------------------------------- score
    @torch.no_grad()
    def score(self, X, mode=None):
        """Anomaly score (higher = more anomalous)."""
        mode = mode or self.score_mode
        dev = torch.device(self.dev)
        self.enc.eval()
        Xt = torch.from_numpy(X).float()
        dl = DataLoader(TensorDataset(Xt), batch_size=self.bs * 4, shuffle=False,
                        num_workers=(2 if len(X) > 50000 else 0),
                        pin_memory=(dev.type == 'cuda'))
        P = self.params
        scores = []
        for (xb,) in dl:
            Z = self.enc(xb.to(dev, non_blocking=True))
            s0 = dist_to_set_optimized(Z, P['P0'])
            if mode == 'self_only' or len(P['P1']) == 0:
                s = s0
            else:
                s = s0 - dist_to_set_optimized(Z, P['P1'])
            scores.append(s.cpu().numpy())
        return np.concatenate(scores)
