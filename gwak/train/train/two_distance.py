#!/usr/bin/env python3
"""Two-distance anomaly score on one embedding: the metric_model slot of combine_models.CombinedModel.

Two Gaussians are fitted in the embedding space, one to background kernels and one to glitch kernels. A kernel gets
two anomaly scores ("arms"):

  A  Mahalanobis distance from the BACKGROUND Gaussian. Kernels that a glitch classifier flags as glitches get no
     credit from this arm. The classifier is either a small MLP on the same embedding (``veto: head``) or the
     strain-level classifier of glitch_classifier.py (``veto: strain``): then the embedder returns
     [embedding ; glitch logit] and the logit is read from the last column.
  G  Mahalanobis distance from the GLITCH Gaussian. Nothing is rejected.

Each distance d is turned into the background tail probability p(d) = fraction of background kernels at least that
far, and the two arms are combined into one score:

  score = - max( -log p_A , -log p_G )        (-log p_A = 0 for a kernel the glitch classifier rejects)

The sign makes lower = more anomalous, the convention of the flow's log-probability and of mahalanobis.py that the
deploy and analysis code assume. The false-alarm rate is set downstream on this one score, so an arm is only worth
having if it finds events the other misses.

The tail probabilities are measured on the background reference set, so they are empirical down to about
1 / n_reference. Beyond the loudest reference kernels -log p is extrapolated linearly in the distance, with the slope
fitted to the top ``tail_n`` reference kernels. This only affects how the two arms are balanced against each other.

Fitted in closed form (plus a short classifier training) rather than through ``cli_fm.py``:

  python two_distance.py --reference-dir <precompute_embeddings.py --signal-type noise output dir> \\
                         --signal-dir    <precompute_embeddings.py --signal-type all   output dir> \\
                         --config configs/TwoDistance.yaml --outfile model_JIT.pt

``--reference-dir`` holds embeddings.npy and labels.npy with Background and Glitch kernels. ``--signal-dir`` holds
injections; they are only used as "not a glitch" examples for the classifier, never for the Gaussians or the tail
probabilities. Without it the classifier is trained glitch-versus-background only (``veto: none`` switches it off).
Everything is stored as buffers and scripted modules, so the saved TorchScript file is self-contained.

The glitch kernels should be embedded with their amplitude shrunk (``shrink_glitches``, precompute_embeddings.py
``--glitch-shrink``): glitches as loud as recorded give a wide glitch Gaussian and a classifier that only knows loud
glitches, and the search loses efficiency (README_two_distance.md).

The tail probabilities can be measured again on other background embeddings, e.g. from time slides, without
refitting anything else (a ``model_parts.pt`` is written next to the model for this):

  python two_distance.py --recalibrate <dir of model_JIT.pt> --calibration-embeddings <embeddings.npy> \
                         --outfile model_JIT.pt
"""
import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

try:                                    # run as a script / top-level module, as cli.py sees the directory
    from mahalanobis import MahalanobisBackground, fit_mahalanobis, select_reference
except ImportError:                     # imported as train.two_distance
    from .mahalanobis import MahalanobisBackground, fit_mahalanobis, select_reference


class TailCalibration(nn.Module):
    """-log p(d): piecewise linear in d through (grid_d, grid_nlp), 0 below the grid, linear with ``slope`` above"""

    def __init__(self, grid_d: torch.Tensor, grid_nlp: torch.Tensor, slope: float):
        super().__init__()
        self.register_buffer("grid_d", grid_d.double())
        self.register_buffer("grid_nlp", grid_nlp.double())
        self.slope = float(slope)

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        d = d.double()
        k = self.grid_d.numel()
        hi = torch.bucketize(d, self.grid_d).clamp(1, k - 1)
        d0, d1 = self.grid_d[hi - 1], self.grid_d[hi]
        n0, n1 = self.grid_nlp[hi - 1], self.grid_nlp[hi]
        t = ((d - d0) / (d1 - d0)).clamp(0.0, 1.0)
        return (n0 + t * (n1 - n0) + self.slope * torch.relu(d - self.grid_d[k - 1])).float()


def fit_tail(d, n_grid: int = 2048, tail_n: int = 1000) -> TailCalibration:
    """d: (n,) distances of the background reference (0 for rejected kernels). p of the r-th largest = (r - 0.5) / n."""
    d = np.sort(np.asarray(d, dtype=np.float64))[::-1]
    n = len(d)
    ranks = np.unique(np.round(np.logspace(0, math.log10(n), n_grid)).astype(np.int64))      # 1 ... n
    gd, gn = d[ranks - 1][::-1], -np.log((ranks - 0.5) / n)[::-1]                            # increasing distance
    keep = np.concatenate([[True], np.diff(gd) > 0])                                         # strictly increasing grid
    gd, gn = gd[keep], gn[keep]
    if len(gd) < 2:
        raise ValueError("the reference distances are all equal: nothing to calibrate")
    top = min(tail_n, n // 10)
    r = np.arange(1, top + 1)
    x, y = d[:top], -np.log((r - 0.5) / n)
    slope = 0.0
    if top >= 10 and np.ptp(x) > 0:
        slope = max(0.0, float(np.polyfit(x, y, 1)[0]))                                      # d(-log p) / d(distance)
    if slope == 0.0:
        slope = float((gn[-1] - gn[0]) / (gd[-1] - gd[0]))
    return TailCalibration(torch.as_tensor(gd.copy()), torch.as_tensor(gn.copy()), slope)


class GlitchHead(nn.Module):
    """logit of "this kernel is a glitch" from the standardised embedding"""

    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        return self.net(g).squeeze(1)


class TwoDistance(nn.Module):
    def __init__(
        self,
        background: MahalanobisBackground,
        glitch: MahalanobisBackground,
        tail_background: TailCalibration,
        tail_glitch: TailCalibration,
        head: GlitchHead,
        veto_cut: float,
        use_veto: bool,
        logit_column: bool = False,
    ):
        super().__init__()
        # logit_column: the input is [embedding ; glitch logit] (glitch_classifier.EmbedderWithGlitchLogit); the
        # Gaussians see the embedding, the last column is the logit of the strain-level glitch classifier
        self.logit_column = bool(logit_column)
        self.background = background
        self.glitch = glitch
        self.tail_background = tail_background
        self.tail_glitch = tail_glitch
        self.head = head
        self.veto_cut = float(veto_cut)
        self.use_veto = bool(use_veto)

    @torch.jit.export
    def glitch_logit(self, embedding: torch.Tensor) -> torch.Tensor:
        if self.logit_column:
            return embedding[:, -1].float()
        b = self.background
        g = torch.clamp((embedding.double() - b.mean) / b.std, -b.clip, b.clip)
        return self.head(g.float())

    @torch.jit.export
    def arms(self, embedding: torch.Tensor) -> torch.Tensor:
        """(N, 5): distance from background, distance from glitches, -log p_A (0 if rejected), -log p_G, glitch logit"""
        logit = self.glitch_logit(embedding)
        if self.logit_column:
            embedding = embedding[:, :-1]
        da, dg = self.background.distance(embedding), self.glitch.distance(embedding)
        a, g = self.tail_background(da), self.tail_glitch(dg)
        if self.use_veto:
            a = torch.where(logit > self.veto_cut, torch.zeros_like(a), a)
        return torch.stack([da, dg, a, g, logit], 1)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        s = self.arms(embedding)
        return -torch.maximum(s[:, 2], s[:, 3])


def fit_glitch_head(glitch, background, signals, standardise, hidden: int = 256, steps: int = 3000,
                    batch_size: int = 1024, lr: float = 1e-3, seed: int = 0, device: str = "cpu") -> GlitchHead:
    """glitch (positives) against background and, if given, signals (negatives); arrays (N, D), may be memmaps.

    A batch is half glitches; the other half is background, or background and signals in equal parts. The signals
    keep the classifier from calling everything that is not background a glitch."""
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    head = GlitchHead(glitch.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    neg = [background] if signals is None or len(signals) == 0 else [background, signals]
    n_pos = batch_size // 2
    n_neg = [(batch_size - n_pos) // len(neg)] * len(neg)

    def draw(arr, k):
        idx = np.sort(torch.randint(len(arr), (k,), generator=gen).numpy())
        return standardise(torch.as_tensor(np.asarray(arr[idx], dtype=np.float32))).float()

    head.train()
    for _ in range(steps):
        x = torch.cat([draw(glitch, n_pos)] + [draw(a, k) for a, k in zip(neg, n_neg)]).to(device)
        y = torch.cat([torch.ones(n_pos), torch.zeros(sum(n_neg))]).to(device)
        loss = nn.functional.binary_cross_entropy_with_logits(head(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return head.cpu().eval()


def _batched(fn, arr, chunk: int = 262144) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([fn(torch.as_tensor(np.asarray(arr[i:i + chunk], dtype=np.float32)))
                          for i in range(0, len(arr), chunk)])


def fit_two_distance(background, glitch, signals=None, ridge: float = 1e-6, clip: float = 30.0, veto: str = "head",
                     veto_fraction: float = 0.01, n_grid: int = 2048, tail_n: int = 1000, hidden: int = 256,
                     steps: int = 3000, batch_size: int = 1024, lr: float = 1e-3, seed: int = 0,
                     device: str = "cpu"):
    """background, glitch, signals: (N, D) embedding arrays. Returns (TwoDistance, info dict)."""
    if veto not in ("head", "strain", "none"):
        raise ValueError(f"veto must be 'head', 'strain' or 'none', got {veto!r}")
    logit_b = logit_g = None
    if veto == "strain":                        # last column = logit of the strain-level classifier
        if background.shape[1] < 2:
            raise ValueError("veto 'strain' needs [embedding ; glitch logit] rows")
        logit_b = torch.as_tensor(np.asarray(background[:, -1], dtype=np.float32))
        logit_g = torch.as_tensor(np.asarray(glitch[:, -1], dtype=np.float32))
        background, glitch = np.asarray(background[:, :-1]), np.asarray(glitch[:, :-1])
    bkg_model = fit_mahalanobis(background, ridge=ridge, clip=clip)
    gl_model = fit_mahalanobis(glitch, ridge=ridge, clip=clip)
    standardise = lambda e: torch.clamp((e.double() - bkg_model.mean) / bkg_model.std, -clip, clip)   # noqa: E731
    if veto == "head":
        head = fit_glitch_head(glitch, background, signals, standardise, hidden=hidden, steps=steps,
                               batch_size=batch_size, lr=lr, seed=seed, device=device)
        logit_b = _batched(lambda e: head(standardise(e).float()), background)
        veto_cut = float(np.quantile(logit_b.numpy(), 1.0 - veto_fraction))
        kept = (logit_b <= veto_cut).numpy()
    elif veto == "strain":
        head = GlitchHead(background.shape[1], hidden).eval()          # unused placeholder
        veto_cut = float(np.quantile(logit_b.numpy(), 1.0 - veto_fraction))
        kept = (logit_b <= veto_cut).numpy()
    else:
        head, veto_cut, kept = GlitchHead(background.shape[1], hidden).eval(), float("inf"), None
    da = _batched(bkg_model.distance, background).numpy()
    dg = _batched(gl_model.distance, background).numpy()
    if kept is not None:
        da = np.where(kept, da, 0.0)            # a rejected kernel never counts in the tail of arm A
    model = TwoDistance(bkg_model, gl_model, fit_tail(da, n_grid, tail_n), fit_tail(dg, n_grid, tail_n), head,
                        veto_cut, veto != "none", veto == "strain").eval()
    info: Dict = {"n_background": int(len(background)), "n_glitch": int(len(glitch)),
                  "n_signal": 0 if signals is None else int(len(signals)), "dim": int(background.shape[1]),
                  "ridge": ridge, "clip": clip, "veto": veto, "veto_fraction": veto_fraction,
                  "veto_cut": veto_cut if veto != "none" else None,
                  "tail_slope_background": model.tail_background.slope, "tail_slope_glitch": model.tail_glitch.slope}
    if veto == "strain":
        info["background_rejected"] = float(1.0 - kept.mean())
        info["glitch_rejected"] = float((logit_g > veto_cut).float().mean())
    elif kept is not None:
        info["background_rejected"] = float(1.0 - kept.mean())
        info["glitch_rejected"] = float((_batched(lambda e: head(standardise(e).float()), glitch) > veto_cut)
                                        .float().mean())
        if signals is not None and len(signals):
            info["signal_rejected"] = float((_batched(lambda e: head(standardise(e).float()), signals) > veto_cut)
                                            .float().mean())
    return model, info


def calibrate(model: TwoDistance, background, n_grid: int = 2048, tail_n: int = 1000) -> TwoDistance:
    """the same Gaussians and classifier with the tail probabilities of both arms measured on ``background`` (N, D)"""
    m = TwoDistance(model.background, model.glitch, model.tail_background, model.tail_glitch, model.head,
                    model.veto_cut, model.use_veto, model.logit_column).eval()
    arms = _batched(m.arms, background)
    da = arms[:, 0].numpy()
    if m.use_veto:
        da = np.where((arms[:, 4] <= m.veto_cut).numpy(), da, 0.0)
    m.tail_background, m.tail_glitch = fit_tail(da, n_grid, tail_n), fit_tail(arms[:, 1].numpy(), n_grid, tail_n)
    return m


def save_parts(model: TwoDistance, path) -> None:
    """everything needed to rebuild the (unscripted) model: used by --recalibrate"""
    maha = lambda g: {k: getattr(g, k) for k in ("mean", "std", "mu", "whitener")} | {"clip": g.clip}   # noqa: E731
    tail = lambda t: {"grid_d": t.grid_d, "grid_nlp": t.grid_nlp, "slope": t.slope}                      # noqa: E731
    torch.save({"background": maha(model.background), "glitch": maha(model.glitch),
                "tail_background": tail(model.tail_background), "tail_glitch": tail(model.tail_glitch),
                "head": model.head.state_dict(), "hidden": model.head.net[0].out_features,
                "veto_cut": model.veto_cut, "use_veto": model.use_veto, "logit_column": model.logit_column},
               str(path))


def load_parts(path) -> TwoDistance:
    p = torch.load(str(path), map_location="cpu")
    head = GlitchHead(p["background"]["mean"].numel(), p["hidden"])
    head.load_state_dict(p["head"])
    return TwoDistance(MahalanobisBackground(**p["background"]), MahalanobisBackground(**p["glitch"]),
                       TailCalibration(**p["tail_background"]), TailCalibration(**p["tail_glitch"]), head.eval(),
                       p["veto_cut"], p["use_veto"], p.get("logit_column", False)).eval()


def shrink_glitches(x: torch.Tensor, is_glitch: torch.Tensor, quiet: torch.Tensor, t_min: float = 4.5,
                    generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Amplitude shrink of loud glitch kernels, per detector.

    x (B, C, T) whitened kernels; is_glitch (B,) bool; quiet (Q, C, T) kernels without a glitch (Background).
    For a glitch channel whose peak p (in units of its standard deviation) is above ``t_min``, a target peak t is
    drawn log-uniformly in [t_min, p] and the standardised channel becomes

        a * x + sqrt(1 - a^2) * q,     a = t / p,

    with q the same detector of a random quiet kernel, standardised: the glitch is scaled down and the noise power is
    restored with independent noise. The original mean and standard deviation of the channel are put back. Other
    channels and rows are returned unchanged."""
    out = x.clone()
    rows = torch.nonzero(is_glitch.reshape(-1).bool())[:, 0]
    if len(rows) == 0:
        return out
    if len(quiet) == 0:
        raise ValueError("shrink_glitches needs at least one quiet kernel")
    std = lambda v: (v - v.mean(-1, keepdim=True)) / (v.std(-1, keepdim=True) + 1e-9)                     # noqa: E731
    g = x[rows].double()
    m, s_ = g.mean(-1, keepdim=True), g.std(-1, keepdim=True) + 1e-9
    gs = (g - m) / s_
    pick = torch.randint(len(quiet), (len(rows),), generator=generator).to(quiet.device)
    q = std(quiet[pick].double())
    p = gs.abs().amax(-1)                                                                                  # (R, C)
    u = torch.rand(p.shape, generator=generator).to(p)
    t = torch.exp(math.log(t_min) + u * (p.clamp(min=t_min).log() - math.log(t_min)))
    a = (t / p).clamp(max=1.0)[..., None]
    a = torch.where(p[..., None] > t_min, a, torch.ones_like(a))
    out[rows] = ((a * gs + (1 - a * a).sqrt() * q) * s_ + m).to(x.dtype)
    return out


def _select(directory, labels: Optional[List[int]], exclude: Optional[List[int]], max_events: Optional[int],
            seed: int):
    """embeddings of ``directory`` with a label in ``labels`` (None: all) and not in ``exclude``"""
    if exclude:
        all_labels = np.unique(np.load(Path(directory) / "labels.npy"))
        labels = [int(v) for v in all_labels if (labels is None or v in labels) and v not in exclude]
        if not labels:
            raise ValueError(f"no label left in {directory} after excluding {exclude}")
    return select_reference(directory, labels, max_events, seed)


def main():
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-dir")
    ap.add_argument("--signal-dir", default=None)
    ap.add_argument("--config")
    ap.add_argument("--outfile", required=True)
    ap.add_argument("--recalibrate", default=None, help="directory holding model_parts.pt of a fitted model")
    ap.add_argument("--calibration-embeddings", default=None, help=".npy of background embeddings (N, D)")
    a = ap.parse_args()
    out = Path(a.outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.recalibrate:
        if not a.calibration_embeddings:
            ap.error("--recalibrate needs --calibration-embeddings")
        emb = np.load(a.calibration_embeddings, mmap_mode="r")
        model = calibrate(load_parts(Path(a.recalibrate) / "model_parts.pt"), emb)
        torch.jit.save(torch.jit.script(model), str(out))
        save_parts(model, out.with_name("model_parts.pt"))
        info = {"recalibrated_from": str(a.recalibrate), "calibration_embeddings": str(a.calibration_embeddings),
                "n_calibration": int(len(emb)), "tail_slope_background": model.tail_background.slope,
                "tail_slope_glitch": model.tail_glitch.slope}
        with open(out.with_suffix(".json"), "w") as f:
            json.dump(info, f, indent=1)
        print("saved", out, info)
        return
    if not (a.reference_dir and a.config):
        ap.error("--reference-dir and --config are required to fit a model")
    with open(a.config) as f:
        cfg = yaml.safe_load(f)["model"]["init_args"]
    get = lambda k, default: cfg.get(k, default)                                                   # noqa: E731
    seed, max_ref = int(get("seed", 0)), get("max_reference", None)
    background = _select(a.reference_dir, get("background_labels", [2]), None, max_ref, seed)
    glitch = _select(a.reference_dir, get("glitch_labels", [1]), None, max_ref, seed)
    signals = None
    if get("veto", "head") == "strain" and a.signal_dir:
        print("veto: strain -- the classifier is already trained, --signal-dir is not used")
    if a.signal_dir and get("veto", "head") == "head":
        signals = _select(a.signal_dir, get("signal_labels", None), get("signal_dir_noise_labels", [9, 10]),
                          get("max_signal", None), seed)
    opts = {k: get(k, v) for k, v in dict(ridge=1e-6, clip=30.0, veto="head", veto_fraction=0.01, n_grid=2048,
                                          tail_n=1000, hidden=256, steps=3000, batch_size=1024, lr=1e-3).items()}
    for k in ("ridge", "clip", "veto_fraction", "lr"):
        opts[k] = float(opts[k])
    model, info = fit_two_distance(background, glitch, signals, seed=seed,
                                   device="cuda" if torch.cuda.is_available() else "cpu", **opts)
    torch.jit.save(torch.jit.script(model), str(out))
    save_parts(model, out.with_name("model_parts.pt"))
    with torch.no_grad():
        s = -model(torch.as_tensor(np.asarray(background[:100000], dtype=np.float32)))
    info.update(reference_dir=str(a.reference_dir), signal_dir=a.signal_dir,
                reference_score_quantiles={q: float(torch.quantile(s, q)) for q in (0.5, 0.99, 0.999)})
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(info, f, indent=1)
    print("saved", out, info)


if __name__ == "__main__":
    main()
