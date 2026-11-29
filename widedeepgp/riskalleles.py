"""Risk-allele inputs of the SNP mode (methods.md 4.13): a quick GWAS per fold, run at the start of a training run.
Every SNP gets, for every disease, the sign of its effect among the training participants outside a fold; a
participant's dosages are multiplied by the signs of their own fold, which never saw them."""
import hashlib
import time
from statistics import NormalDist

import numpy as np
import torch
from lightning_fabric.utilities.apply_func import move_data_to_device
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

Z_EDGES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)     # |z| bins of the strength lookup (--risk_z)
GWAS_ROWS = 256


def zscores(T, S, y, cov, keep):
    """Linear score test of every SNP and label over the rows in ``keep``, labels and dosages adjusted for
    [1, covariates]: z float64 [M, labels]. T = X'[Y, 1, C] and S = the sums of squares of X over exactly those rows."""
    A = np.column_stack([np.ones(len(y)), cov])[keep].astype(np.float64)
    yy = np.asarray(y, dtype=np.float64)[keep]
    B = np.linalg.lstsq(A, yy, rcond=None)[0]
    r = yy - A @ B
    s2 = (r * r).sum(0) / (len(A) - A.shape[1])
    k = yy.shape[1]
    U = T[:, :k] - T[:, k:] @ B                                             # X'r
    xres = S - np.einsum("ij,jk,ik->i", T[:, k:], np.linalg.inv(A.T @ A), T[:, k:])   # x'(I - H)x
    ok = (xres > 1e-8 * len(A))[:, None] & (s2 > 0)[None, :]
    return np.where(ok, U / np.sqrt(np.where(ok, xres[:, None] * s2[None, :], 1.0)), 0.0)


@torch.no_grad()
def fold_sums(dm, device):
    """One pass over the training split, read as the model reads it: per fold, X'[Y, 1, C] (float64 [K, M, labels + 1
    + n_cov]) and the sums of squares of X ([K, M]). X: the standardised dosages of every input sequence."""
    ds = dm._dataset(dm.splits["train"])
    loader = DataLoader(ds, sampler=BatchSampler(SequentialSampler(ds), GWAS_ROWS, drop_last=False), batch_size=None,
                        num_workers=dm._workers(ds))
    n_seq, T, S = len(dm.seq_len), None, None
    for batch in loader:
        x_all, y = dm.decode_batch(move_data_to_device(batch, device))[:2]
        fold = x_all[-1].long()
        x = torch.cat([s[..., 0] for s in x_all[:n_seq]], dim=1).float()
        t = torch.cat([y.float(), torch.ones_like(y[:, :1]).float()] + ([x_all[n_seq].float()] if dm.data_mode == "snps_covs" else []), dim=1)
        if T is None:
            T = torch.zeros(dm.n_folds, x.shape[1], t.shape[1], dtype=torch.float64, device=device)
            S = torch.zeros(dm.n_folds, x.shape[1], dtype=torch.float64, device=device)
        for f in fold.unique().tolist():
            xf = x[fold == f]
            T[f] += (xf.T @ t[fold == f]).double()
            S[f] += (xf * xf).sum(0).double()
    return T.cpu().numpy(), S.cpu().numpy()


def fold_tables(dm, device, with_bins=False, p=None):
    """The risk-allele tables of a run: {"sign": int8 [K, M, labels] (the sign of each SNP's effect on each label in
    the GWAS without fold k; 0 for a SNP without variation), "bins": int8 [K, M, labels] or None (the |z| bin of the
    same test, for --risk_z), "keep": None, "digest", "seconds"}. With ``p`` (--risk_p) a sign stays only where that
    test's p value is below it, "keep" (bool, one per SNP read) marks the SNPs with a sign left in some fold, and the
    tables hold those SNPs alone. No GWAS statistic is written anywhere."""
    if not dm.folds:
        raise ValueError("risk-allele inputs need --folds: each participant's signs come from a GWAS without their fold")
    if p is not None and not 0 < p <= 1:
        raise ValueError("--risk_p is a p value: above 0, at most 1")
    cut = NormalDist().inv_cdf(1 - p / 2) if p else 0.0          # |z| above it: p below the cut-off
    t0 = time.time()
    sp = dm.splits["train"]
    y = np.asarray(sp["y"], dtype=np.float64)
    y = y[:, None] if y.ndim < 2 else y
    cov = np.asarray(sp["cov"], dtype=np.float64) if dm.data_mode == "snps_covs" else np.zeros((len(y), 0))
    folds = np.asarray(sp["fold"])
    T, S = fold_sums(dm, device)
    Tall, Sall = T.sum(0), S.sum(0)
    sign = np.zeros((dm.n_folds, T.shape[1], y.shape[1]), dtype=np.int8)
    bins = np.zeros_like(sign) if with_bins else None
    for f in range(dm.n_folds):
        z = zscores(Tall - T[f], Sall - S[f], y, cov, folds != f)
        sign[f] = (np.sign(z) * (np.abs(z) > cut)).astype(np.int8)
        if with_bins:
            bins[f] = np.digitize(np.abs(z), Z_EDGES).astype(np.int8)
    keep = None
    if p:
        keep = (sign != 0).any(axis=(0, 2))
        sign, bins = sign[:, keep], bins[:, keep] if with_bins else None
    h = hashlib.sha256(sign.tobytes())
    if with_bins:
        h.update(bins.tobytes())
    if p:
        h.update(keep.tobytes())
    return {"sign": sign, "bins": bins, "keep": keep, "digest": h.hexdigest()[:16], "seconds": round(time.time() - t0, 1)}
