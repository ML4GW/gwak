"""Time-frequency encoder and view augmentations for the residual SupCon embedding (train/residual.py).

Input (B, 2, T) whitened H1/L1 kernel, T = 4096 in the configs. Each kernel is standardised per detector. For each STFT
length (64, 256, 1024 samples) the two spectra are pooled onto a shared log-frequency grid (n_freq triangular filters,
fmin..fmax), giving three channels per resolution: log1p of the H and L power and the H-L coherence
Re(H L*) / sqrt(P_H P_L). The (9, n_freq, n_time) image goes through a small 2-D ResNet; [mean ; max] pooling and an
MLP give the embedding (B, emb_dim).

The standardisation is part of ``forward``, so the embedding does not depend on the input scale: training
(``SignalDataloader``) and deployment (``BatchWhitener``, which divides each kernel by its std) see the same kernel.
Everything is written for ``torch.jit.script`` (``train.callback.ModelCheckpoint`` scripts ``module.model``).

``JoinedTFEncoder`` is the search space of the residual child: [parent ; child] from one shared spectrogram.
"""
import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Block2d(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        if cin == cout and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))
        return F.gelu(self.b2(self.c2(h)) + self.skip(x))


class _Resolution(nn.Module):
    """One STFT length: Hann window and the (n_freq, n_fft // 2 + 1) triangular log-frequency filterbank."""

    def __init__(self, n_fft: int, n_freq: int, fmin: float, fmax: float, sample_rate: int):
        super().__init__()
        self.n_fft = n_fft
        edges = torch.logspace(math.log10(fmin), math.log10(fmax), n_freq + 2)
        f = torch.fft.rfftfreq(n_fft, 1 / sample_rate)
        lo, ce, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
        w = torch.clamp(torch.minimum((f - lo) / (ce - lo), (hi - f) / (hi - ce)), min=0)
        # a filter narrower than this resolution's bin spacing gets the nearest bin
        empty = w.sum(1) == 0
        w[empty, (f[None] - ce[empty]).abs().argmin(1)] = 1.0
        self.register_buffer("fb", w / w.sum(1, keepdim=True))
        self.register_buffer("win", torch.hann_window(n_fft))

    def forward(self, x, n_time: int) -> List[torch.Tensor]:
        B, C, T = x.shape
        hop = T // n_time
        S = torch.stft(x.reshape(B * C, T), self.n_fft, hop, window=self.win, center=True,
                       return_complex=True)[..., :n_time]
        S = S.reshape(B, C, S.shape[-2], S.shape[-1]) / self.win.pow(2).sum().sqrt()
        P = self.fb @ (S.real ** 2 + S.imag ** 2)                          # (B, 2, F, T)
        X = self.fb @ (S[:, 0] * S[:, 1].conj()).real                      # (B, F, T)
        coh = X / (P[:, 0] * P[:, 1]).sqrt().clamp_min(1e-6)
        return [torch.log1p(P[:, 0]), torch.log1p(P[:, 1]), coh]


class TFEncoder(nn.Module):
    def __init__(
        self,
        num_ifos: int = 2,
        emb_dim: int = 64,
        nffts: List[int] = [64, 256, 1024],
        n_freq: int = 64,
        n_time: int = 128,
        fmin: float = 20.0,
        fmax: float = 2000.0,
        sample_rate: int = 4096,
        width: List[int] = [32, 48, 64, 96, 128],
        standardize: bool = True,
    ):
        super().__init__()
        if num_ifos != 2:
            raise ValueError("the coherence channel needs exactly two detectors")
        self.n_time = n_time
        self.standardize = standardize
        self.emb_dim = emb_dim
        self.res = nn.ModuleList(
            [_Resolution(n, n_freq, fmin, fmax, sample_rate) for n in nffts]
        )
        c = 3 * len(nffts)
        self.stem = nn.Sequential(
            nn.Conv2d(c, width[0], 3, 2, 1, bias=False),
            nn.BatchNorm2d(width[0]),
            nn.GELU()
        )
        blocks = []
        c = width[0]
        for w in width[1:]:
            blocks.append(_Block2d(c, w, 2))
            c = w
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(2 * c, 256),
            nn.GELU(),
            nn.Linear(256, emb_dim)
        )

    @torch.jit.export
    def front(self, batch):
        """kernel (B, 2, T) -> spectrogram image (B, 3 * len(nffts), n_freq, n_time); no trainable weights"""
        batch = batch.float()
        if self.standardize:
            batch = (batch - batch.mean(-1, keepdim=True)) / (batch.std(-1, unbiased=False, keepdim=True) + 1e-9)
        out: List[torch.Tensor] = []
        for res in self.res:
            out += res(batch, self.n_time)
        return torch.stack(out, 1)

    @torch.jit.export
    def trunk(self, batch):
        """spectrogram image -> embedding (B, emb_dim)"""
        batch = self.blocks(self.stem(batch))
        batch = torch.cat([batch.mean((-2, -1)), batch.amax((-2, -1))], 1)
        return self.head(batch)

    def forward(self, batch):
        return self.trunk(self.front(batch))

    def load_study_state_dict(self, sd):
        """Load a state dict of the reference implementation, whose filterbank
        and window buffers are named fb<n>, win<n>. They are deterministic and rebuilt here, so they are checked rather
        than loaded."""
        sd = dict(sd)
        for r in self.res:
            for k in ("fb", "win"):
                v = sd.pop(f"{k}{r.n_fft}")
                assert torch.allclose(v.to(getattr(r, k)), getattr(r, k)), f"{k}{r.n_fft} differs"
        self.load_state_dict({**sd, **{k: v for k, v in self.state_dict().items() if k.startswith("res.")}})
        return self


class JoinedTFEncoder(nn.Module):
    """[parent ; child] embedding, (B, parent.emb_dim + child.emb_dim).

    The parent is frozen: no gradients, and it stays in eval mode when the rest of the model trains (batch-norm
    statistics). Both encoders must have the same front end; the spectrogram is computed once and shared.
    """

    def __init__(self, parent: TFEncoder, child: TFEncoder):
        super().__init__()
        same = parent.n_time == child.n_time and parent.standardize == child.standardize \
            and len(parent.res) == len(child.res) \
            and all(a.fb.shape == b.fb.shape and torch.equal(a.fb, b.fb) and a.n_fft == b.n_fft
                    for a, b in zip(parent.res, child.res))
        if not same:
            raise ValueError("parent and child need the same spectrogram front end")
        self.parent = parent
        self.child = child
        self.emb_dim = parent.emb_dim + child.emb_dim
        for p in self.parent.parameters():
            p.requires_grad_(False)
        self.parent.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.parent.eval()
        return self

    def forward(self, x):
        s = self.child.front(x)
        return torch.cat([self.parent.trunk(s), self.child.trunk(s)], 1)


@torch.no_grad()
def augment(x, max_shift: int = 2048, max_ifo_shift: int = 41, noise: float = 0.3):
    """Contrastive views (per sample, on the device of x): joint circular time shift up to +-max_shift samples (2048 =
    the whole 1 s window, so the embedding does not depend on where the signal sits in the kernel); relative L1 shift up
    to +-max_ifo_shift samples (~10 ms light travel time); independent per-detector sign flip; H1 <-> L1 swap; additive
    white noise with sigma ~ U(0, noise). Expects per-kernel standardised input."""
    B, C, T = x.shape
    x = x.float()
    ar = torch.arange(T, device=x.device)
    s = torch.randint(-max_shift, max_shift + 1, (B, 1, 1), device=x.device)
    ds = torch.randint(-max_ifo_shift, max_ifo_shift + 1, (B, 1), device=x.device)
    sh = s.expand(B, C, 1).clone()
    sh[:, 1] += ds
    idx = (ar.view(1, 1, T) - sh) % T
    x = torch.gather(x, 2, idx)
    sign = torch.where(torch.rand(B, C, 1, device=x.device) < 0.5, -1.0, 1.0)
    x = x * sign
    swap = torch.rand(B, device=x.device) < 0.5
    x[swap] = x[swap].flip(1)
    if noise > 0:
        x = x + torch.rand(B, 1, 1, device=x.device) * noise * torch.randn_like(x)
    return x
