#!/usr/bin/env python3
"""Strain-level glitch classifier for arm A of the two-distance score (two_distance.py, ``veto: strain``).

An encoder that reads the whitened kernel, with one linear output: the logit of "there is a glitch in H1 or in L1".
It is the classifier of the reference study (its ``classshrink`` variant): a copy of a trained encoder, fine-tuned
with binary cross-entropy on

  positives  a Glitch-class channel in one detector (if it peaks above ``t_min`` sigma, shrunk to a peak drawn
             log-uniformly between ``t_min`` and its own and topped up with independent Background noise), with a
             channel of any noise kernel in the other detector; the same number with the detectors exchanged
  negatives  Background-class channels of two different kernels (H1 of one, L1 of another), and injections of every
             signal class

A step of batch size b sees 2 b positives, 2 b re-paired Background kernels and 4 b injections (b / 2 per class with
eight classes). The injections are what keeps the classifier from calling everything loud a glitch.

Unlike the MLP on the frozen embedding (``veto: head``) it sees the strain, and it keeps arm A alive on a background
with many loud glitches (README_two_distance.md). The cost is a second network at inference. It is carried through
the embedder slot: ``join`` writes an embedder whose output is [embedding ; glitch logit], and two_distance.py with
``veto: strain`` reads the logit from the last column. combine_models.py and the deploy code are unchanged.

  # the reference study's trained classifier (checkpoint {"net": TFEncoder state dict, "lin": Linear state dict})
  python glitch_classifier.py import-study gveto_resstA_classshrink.pt <.../glitch_classifier/model_JIT.pt>

  # train one: --kernel-dir holds kernels.npy (N, 2, T) and labels.npy, written by
  # precompute_embeddings.py --signal-type all --kernels kernels.npy
  python glitch_classifier.py train --kernel-dir <dir> --init-embedder <embedder model_JIT.pt> \\
                                    --outfile <.../glitch_classifier/model_JIT.pt>

  # embedder with the logit as last output column
  python glitch_classifier.py join <embedder model_JIT.pt> <classifier model_JIT.pt> <outfile>
"""
import argparse
import copy
import io
import json
import math
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

try:                                    # run as a script / top-level module, as cli.py sees the directory
    from tf_encoder import TFEncoder, augment
except ImportError:                     # imported as train.glitch_classifier
    from .tf_encoder import TFEncoder, augment


class StrainGlitchClassifier(nn.Module):
    """kernel (B, 2, T) -> glitch logit (B,). ``encoder`` maps the kernel to (B, dim)."""

    def __init__(self, encoder: nn.Module, dim: int):
        super().__init__()
        self.encoder = encoder
        self.lin = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(self.encoder(x).float()).squeeze(1)


class EmbedderWithGlitchLogit(nn.Module):
    """[embedding ; glitch logit], (B, D + 1): the embedder slot of the pipeline when ``veto: strain`` is used"""

    def __init__(self, embedder: nn.Module, classifier: nn.Module):
        super().__init__()
        self.embedder = embedder
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.embedder(x).float(), self.classifier(x).float().reshape(-1, 1)], 1)


def _clone(encoder: nn.Module) -> nn.Module:
    """an independent, trainable copy; a TorchScript module goes through a buffer (deepcopy gives non-leaf weights)"""
    if isinstance(encoder, torch.jit.ScriptModule):
        buf = io.BytesIO()
        torch.jit.save(encoder, buf)
        buf.seek(0)
        enc = torch.jit.load(buf, map_location="cpu")
        for q in enc.parameters():
            q.requires_grad_(True)
        return enc
    return copy.deepcopy(encoder)


def standardise(x: torch.Tensor) -> torch.Tensor:
    """per kernel and detector: zero mean, unit standard deviation"""
    x = x.float()
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-9)


def draw_batch(noise: torch.Tensor, peak: torch.Tensor, is_glitch: torch.Tensor, signals: torch.Tensor,
               signal_rows: Sequence[torch.Tensor], batch_size: int, t_min: float = 4.5,
               generator: Optional[torch.Generator] = None):
    """One training batch of the study's recipe.

    noise (N, 2, T) standardised noise kernels; peak (N, 2) their per-detector peak |x|; is_glitch (N,) bool;
    signals (M, 2, T) standardised injections; signal_rows: one index tensor into ``signals`` per signal class.
    Returns x (2 b + 2 b + n_class * (b // 2), 2, T) float32 and the targets (1 = glitch)."""
    b = batch_size
    glitch_rows = torch.nonzero(is_glitch)[:, 0]
    quiet_rows = torch.nonzero(~is_glitch)[:, 0]
    if len(glitch_rows) == 0 or len(quiet_rows) == 0:
        raise ValueError("draw_batch needs Glitch and Background kernels")
    pick = lambda pool, n: pool[torch.randint(len(pool), (n,), generator=generator)]              # noqa: E731
    chan = lambda rows, d: noise[rows, d].float()                                                 # noqa: E731

    def glitch(d):
        i = pick(glitch_rows, b)
        p = peak[i, d].double()
        u = torch.rand(b, generator=generator, dtype=torch.float64)
        t = torch.exp(math.log(t_min) + u * (p.log() - math.log(t_min)))
        a = (t / p).clamp(max=1.0)[:, None].float()          # a peak below t_min gives a = 1: left as recorded
        return a * chan(i, d) + (1 - a * a).sqrt() * chan(pick(quiet_rows, b), d)

    any_rows = torch.arange(len(noise))
    sg = torch.cat([pick(rows, b // 2) for rows in signal_rows])
    x = torch.cat([torch.stack([glitch(0), chan(pick(any_rows, b), 1)], 1),
                   torch.stack([chan(pick(any_rows, b), 0), glitch(1)], 1),
                   torch.stack([chan(pick(quiet_rows, 2 * b), 0), chan(pick(quiet_rows, 2 * b), 1)], 1),
                   signals[sg].float()])
    y = torch.cat([torch.ones(2 * b), torch.zeros(len(x) - 2 * b)])
    return x, y


def train_glitch_classifier(encoder: nn.Module, dim: int, noise, is_glitch, signals, signal_class,
                            steps: int = 3000, batch_size: int = 128, lr: float = 3e-4, weight_decay: float = 1e-4,
                            t_min: float = 4.5, max_shift: int = 2048, max_ifo_shift: int = 41, seed: int = 0,
                            device: str = "cpu", log_every: int = 250) -> StrainGlitchClassifier:
    """Fine-tune ``encoder`` (kernel -> (B, dim)) as a glitch classifier.

    noise (N, 2, T) kernels of the Background and Glitch classes with ``is_glitch`` (N,); signals (M, 2, T) injections
    with their class ids ``signal_class`` (M,). Arrays or tensors, any float type; they are standardised here and kept
    on the CPU as float16. The study's settings are the defaults: AdamW, one-cycle schedule with 10 % warm-up, the
    contrastive augmentation without added noise."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    def host(a, chunk=4096):
        out = torch.empty(a.shape, dtype=torch.float16)
        pk = torch.empty((len(a), a.shape[1]))
        for i in range(0, len(a), chunk):
            s = standardise(torch.as_tensor(np.asarray(a[i:i + chunk], dtype=np.float32)))
            out[i:i + chunk], pk[i:i + chunk] = s.half(), s.abs().amax(-1)
        return out, pk

    xn, peak = host(noise)
    xs, _ = host(signals)
    is_glitch = torch.as_tensor(np.asarray(is_glitch)).bool()
    signal_class = torch.as_tensor(np.asarray(signal_class))
    rows = [torch.nonzero(signal_class == c)[:, 0] for c in torch.unique(signal_class)]
    model = StrainGlitchClassifier(_clone(encoder), dim).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    run = 0.0
    for st in range(steps):
        x, y = draw_batch(xn, peak, is_glitch, xs, rows, batch_size, t_min, gen)
        x, y = x.to(device), y.to(device)
        logit = model(augment(x, max_shift=max_shift, max_ifo_shift=max_ifo_shift, noise=0.0))
        loss = nn.functional.binary_cross_entropy_with_logits(logit.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if log_every and (st + 1) % log_every == 0:
            print(f"glitch classifier: step {st + 1}/{steps} loss {run / log_every:.4f}", flush=True)
            run = 0.0
    return model.cpu().eval()


def import_study(path, emb_dim: int = 64) -> StrainGlitchClassifier:
    """the reference study's checkpoint {"net": TFEncoder state dict, "lin": Linear(emb_dim, 1) state dict}"""
    ck = torch.load(str(path), map_location="cpu")
    model = StrainGlitchClassifier(TFEncoder(emb_dim=emb_dim).load_study_state_dict(ck["net"]), emb_dim)
    model.lin.load_state_dict(ck["lin"])
    return model.eval()


def _save(model: nn.Module, outfile, info: dict) -> None:
    out = Path(outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(model), str(out))
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(info, f, indent=1)
    print("saved", out, info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import-study", help="convert the reference study's classifier checkpoint")
    p.add_argument("checkpoint")
    p.add_argument("outfile")
    p.add_argument("--emb-dim", type=int, default=64)
    p = sub.add_parser("join", help="embedder + classifier -> embedder with the glitch logit as last column")
    p.add_argument("embedder")
    p.add_argument("classifier")
    p.add_argument("outfile")
    p = sub.add_parser("train", help="fine-tune an encoder as glitch classifier on saved kernels")
    p.add_argument("--kernel-dir", required=True, help="kernels.npy (N, 2, T) and labels.npy")
    p.add_argument("--outfile", required=True)
    p.add_argument("--init-embedder", default=None, help="TorchScript embedder to fine-tune a copy of (any output size)")
    p.add_argument("--init-study", default=None, help="TFEncoder state dict of the reference study to start from")
    p.add_argument("--emb-dim", type=int, default=64, help="encoder output size when no --init-embedder is given")
    p.add_argument("--background-label", type=int, default=9)
    p.add_argument("--glitch-label", type=int, default=10)
    p.add_argument("--max-per-class", type=int, default=20000, help="injections kept per signal class")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--t-min", type=float, default=4.5)
    p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.cmd == "import-study":
        _save(import_study(a.checkpoint, a.emb_dim), a.outfile, {"imported_from": str(a.checkpoint)})
        return
    if a.cmd == "join":
        emb = torch.jit.load(a.embedder, map_location="cpu").eval()
        cls = torch.jit.load(a.classifier, map_location="cpu").eval()
        _save(EmbedderWithGlitchLogit(emb, cls).eval(), a.outfile,
              {"embedder": str(a.embedder), "classifier": str(a.classifier)})
        return

    d = Path(a.kernel_dir)
    kernels = np.load(d / "kernels.npy", mmap_mode="r")
    labels = np.load(d / "labels.npy").reshape(-1)
    if len(labels) != len(kernels):
        raise ValueError(f"{len(kernels)} kernels but {len(labels)} labels in {d}")
    is_noise = np.isin(labels, [a.background_label, a.glitch_label])
    if not (labels == a.background_label).any() or not (labels == a.glitch_label).any():
        raise ValueError(f"labels {a.background_label} (Background) and {a.glitch_label} (Glitch) are both needed; "
                         f"found {np.unique(labels).tolist()}")
    rng = np.random.default_rng(a.seed)
    sig: List[np.ndarray] = []
    for c in np.unique(labels[~is_noise]):
        r = np.flatnonzero(labels == c)
        sig.append(np.sort(rng.choice(r, min(len(r), a.max_per_class), replace=False)))
    if not sig:
        raise ValueError("no injections in --kernel-dir: the classifier needs them as negatives")
    sig_rows, noise_rows = np.sort(np.concatenate(sig)), np.flatnonzero(is_noise)
    if a.init_embedder:
        encoder = torch.jit.load(a.init_embedder, map_location="cpu")
        with torch.no_grad():
            dim = int(encoder.eval()(torch.as_tensor(np.asarray(kernels[:2], dtype=np.float32))).shape[1])
    else:
        encoder, dim = TFEncoder(emb_dim=a.emb_dim), a.emb_dim
        if a.init_study:
            encoder.load_study_state_dict(torch.load(a.init_study, map_location="cpu"))
    model = train_glitch_classifier(
        encoder, dim, kernels[noise_rows], labels[noise_rows] == a.glitch_label, kernels[sig_rows], labels[sig_rows],
        steps=a.steps, batch_size=a.batch_size, lr=a.lr, t_min=a.t_min, seed=a.seed,
        device="cuda" if torch.cuda.is_available() else "cpu")
    _save(model, a.outfile, {"kernel_dir": str(d), "n_noise": int(len(noise_rows)), "n_signal": int(len(sig_rows)),
                             "n_glitch": int((labels == a.glitch_label).sum()), "init_embedder": a.init_embedder,
                             "init_study": a.init_study, "steps": a.steps, "batch_size": a.batch_size, "lr": a.lr,
                             "t_min": a.t_min, "seed": a.seed})


if __name__ == "__main__":
    main()
