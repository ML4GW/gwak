#!/usr/bin/env python3
"""Mahalanobis background model: the metric_model slot of combine_models.CombinedModel, in place of the flow.

A Gaussian is fitted to the embeddings of background kernels; the score of a kernel is minus its Mahalanobis distance
from that Gaussian:

  g(x)  = clip((x - mean) / std, -clip, clip)         per-column standardisation on the reference set
  score = - sqrt((g(x) - mu)^T C^-1 (g(x) - mu))      mu, C: mean and covariance of g(reference),
                                                      C + ridge * tr(C) / D * I

The sign makes lower = more anomalous, the convention of the flow's log-probability that the deploy and analysis code
assume. The model has no trainable weights, so it is fitted in closed form rather than through ``cli_fm.py``:

  python mahalanobis.py --reference-dir <precompute_embeddings.py output dir> \\
                        --config configs/Mahalanobis.yaml --outfile model_JIT.pt

``--reference-dir`` holds embeddings.npy and labels.npy. The options are read from ``model.init_args`` of the config
(``feats_mode`` / ``apply_context`` there are for combine_models.py). Everything is stored as buffers, so the saved
TorchScript file is self-contained.
"""
import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn


class MahalanobisBackground(nn.Module):
    def __init__(
        self,
        mean: torch.Tensor,        # (D,)   column standardisation
        std: torch.Tensor,         # (D,)
        mu: torch.Tensor,          # (D,)   mean of the standardised reference
        whitener: torch.Tensor,    # (D, D) inverse Cholesky factor of its covariance
        clip: float = 30.0,
    ):
        super().__init__()
        # float64: the whitener can be badly conditioned (128 correlated columns)
        self.register_buffer("mean", mean.double())
        self.register_buffer("std", std.double())
        self.register_buffer("mu", mu.double())
        self.register_buffer("whitener", whitener.double())
        self.clip = clip

    @torch.jit.export
    def distance(self, embedding: torch.Tensor) -> torch.Tensor:
        g = torch.clamp((embedding.double() - self.mean) / self.std, -self.clip, self.clip)
        return ((g - self.mu) @ self.whitener.t()).pow(2).sum(1).sqrt().float()

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return -self.distance(embedding)


def fit_mahalanobis(reference, ridge: float = 1e-6, clip: float = 30.0, chunk: int = 262144) -> MahalanobisBackground:
    """reference: (N, D) array (may be a memmap) of background embeddings"""
    n, d = reference.shape
    if n <= d:
        raise ValueError(f"{n} reference events cannot constrain a {d}-d covariance")
    chunks = [slice(i, min(i + chunk, n)) for i in range(0, n, chunk)]
    load = lambda sl: torch.as_tensor(np.asarray(reference[sl], dtype=np.float64))                   # noqa: E731
    mean = sum(load(sl).sum(0) for sl in chunks) / n
    std = (sum((load(sl) - mean).pow(2).sum(0) for sl in chunks) / n).sqrt() + 1e-9
    g = lambda sl: torch.clamp((load(sl) - mean) / std, -clip, clip)                                 # noqa: E731
    mu = sum(g(sl).sum(0) for sl in chunks) / n
    cov = sum((g(sl) - mu).T @ (g(sl) - mu) for sl in chunks) / (n - 1)
    cov = cov + ridge * torch.trace(cov) / d * torch.eye(d, dtype=cov.dtype)
    whitener = torch.linalg.inv(torch.linalg.cholesky(cov))
    return MahalanobisBackground(mean, std, mu, whitener, clip=clip).eval()


def select_reference(reference_dir, reference_labels: Optional[List[int]] = None, max_reference: Optional[int] = None,
                     seed: int = 0):
    """embeddings of ``reference_dir``, optionally only the events with a label in ``reference_labels`` and at most
    ``max_reference`` of them (drawn at random)"""
    reference_dir = Path(reference_dir)
    emb = np.load(reference_dir / "embeddings.npy", mmap_mode="r")
    keep = np.arange(len(emb))
    if reference_labels:
        keep = keep[np.isin(np.load(reference_dir / "labels.npy"), reference_labels)]
    if max_reference and len(keep) > max_reference:
        keep = np.sort(np.random.default_rng(seed).choice(keep, max_reference, replace=False))
    if len(keep) == len(emb):
        return emb
    return emb[keep]


def main():
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--outfile", required=True)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)["model"]["init_args"]
    opts = {k: cfg.get(k, v) for k, v in dict(reference_labels=None, max_reference=None, seed=0).items()}
    reference = select_reference(a.reference_dir, **opts)
    ridge, clip = float(cfg.get("ridge", 1e-6)), float(cfg.get("clip", 30.0))
    model = fit_mahalanobis(reference, ridge=ridge, clip=clip)
    out = Path(a.outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(model), str(out))
    d = model.distance(torch.as_tensor(np.asarray(reference[:100000], dtype=np.float32)))
    info = {"n_reference": int(reference.shape[0]), "dim": int(reference.shape[1]), "ridge": ridge, "clip": clip, **opts,
            "reference_dir": str(a.reference_dir),
            "reference_distance_quantiles": {q: float(torch.quantile(d, q)) for q in (0.5, 0.99, 0.999)}}
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(info, f, indent=1)
    print("saved", out, info)


if __name__ == "__main__":
    main()
