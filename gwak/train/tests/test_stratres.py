"""Tests for the SNR-stratified residual embedding and the Mahalanobis background model (CPU; no strain data needed).

  cd gwak/train && uv run pytest tests/test_stratres.py
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))             # package "train"
sys.path.insert(0, str(HERE.parent / "train"))   # top-level modules, as cli.py sees them

from train.tf_encoder import JoinedTFEncoder, TFEncoder, augment                 # noqa: E402
from train.mahalanobis import fit_mahalanobis, select_reference                  # noqa: E402
from trainer import sigreg_loss                                                  # noqa: E402
from trainer.prior import StratifiedPowerLaw                                     # noqa: E402

SMALL = dict(width=[8, 8, 8, 8, 8], n_freq=16, n_time=32)
EDGES = [6, 8, 10, 12, 15, 20, 30]


# ------------------------------------------------------------------------------------------------ encoder
def test_encoder_scripts_and_is_scale_free():
    torch.manual_seed(0)
    enc = TFEncoder(emb_dim=16, **SMALL).eval()
    x = torch.randn(4, 2, 4096)
    with torch.no_grad():
        a = enc(x)
        b = torch.jit.script(enc)(x)
        c = enc(3.0 * x + 0.5)                      # per-kernel per-detector standardisation inside forward
    assert a.shape == (4, 16)
    assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(a, c, atol=1e-4)


def test_joined_encoder_is_parent_then_child():
    torch.manual_seed(0)
    parent, child = TFEncoder(emb_dim=16, **SMALL).eval(), TFEncoder(emb_dim=8, **SMALL).eval()
    joined = JoinedTFEncoder(parent, child).eval()
    x = torch.randn(4, 2, 4096)
    with torch.no_grad():
        ref = torch.cat([parent(x), child(x)], 1)
        assert joined.emb_dim == 24
        assert torch.allclose(joined(x), ref, atol=1e-6)
        assert torch.allclose(torch.jit.script(joined)(x), ref, atol=1e-6)
    # the parent is frozen: no gradients, and eval mode (batch-norm statistics) while the child trains
    joined.train()
    assert child.training and not parent.training
    assert not any(p.requires_grad for p in parent.parameters()) and all(p.requires_grad for p in child.parameters())
    before = {k: v.clone() for k, v in parent.state_dict().items()}
    joined(x).sum().backward()
    assert all(torch.equal(v, before[k]) for k, v in parent.state_dict().items())
    with pytest.raises(ValueError):
        JoinedTFEncoder(parent, TFEncoder(emb_dim=8, width=[8, 8, 8, 8, 8], n_freq=16, n_time=64))


def test_augment_keeps_shape_and_power():
    torch.manual_seed(0)
    x = torch.randn(64, 2, 4096)
    v = augment(x, noise=0.0)
    assert v.shape == x.shape
    assert torch.allclose(v.pow(2).sum((1, 2)), x.pow(2).sum((1, 2)), rtol=1e-5)   # shifts, flips, swap only


def test_sigreg_prefers_the_standard_normal():
    torch.manual_seed(0)
    z = torch.randn(4096, 16)
    assert sigreg_loss(z) < 0.01
    assert sigreg_loss(z + 1.0) > 0.03 and sigreg_loss(3.0 * z) > 1.0


# ------------------------------------------------------------------------------------------------ SNR prior
def _power_law_cdf(x, lo, hi, index):
    k = index + 1
    return (x ** k - lo ** k) / (hi ** k - lo ** k)


def test_stratified_snr_prior():
    torch.manual_seed(0)
    prior = StratifiedPowerLaw(4, 50, -3, EDGES)
    n = 400_000
    s = prior.rsample((n,))
    assert s.shape == (n,) and s.dtype == torch.float32
    assert float(s.min()) >= 4 and float(s.max()) <= 50
    bounds = np.array([4, *EDGES, 50], dtype=float)
    counts = np.histogram(s.numpy(), bounds)[0]
    assert prior.n_bins == 8 and np.abs(counts / n - 1 / 8).max() < 4 * math.sqrt(1 / 8 * 7 / 8 / n)   # equal bins
    # inside a bin: the power law, truncated to the bin
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        x = np.sort(s.numpy()[(s.numpy() >= lo) & (s.numpy() < hi)].astype(float))
        ks = np.abs(_power_law_cdf(x, lo, hi, -3) - (np.arange(len(x)) + 0.5) / len(x)).max()
        assert ks < 1.63 / math.sqrt(len(x)), (lo, hi, ks)                                              # KS, p = 0.01
    # the density integrates to one
    grid = torch.linspace(4, 50, 200_001, dtype=torch.float64)
    assert abs(float(torch.trapezoid(prior.log_prob(grid).double().exp(), grid)) - 1) < 1e-3
    assert prior.log_prob(torch.tensor([3.0, 51.0])).eq(-math.inf).all()


def test_stratified_snr_prior_switched_off_is_the_power_law():
    from ml4gw.distributions import PowerLaw

    torch.manual_seed(0)
    prior = StratifiedPowerLaw(4, 50, -3, EDGES)
    prior.stratified = False
    x = np.sort(prior.sample((200_000,)).numpy().astype(float))
    ks = np.abs(_power_law_cdf(x, 4, 50, -3) - (np.arange(len(x)) + 0.5) / len(x)).max()
    assert ks < 1.63 / math.sqrt(len(x))
    assert (x < 6).mean() > 0.5                                    # the plain prior is dominated by the quietest bin
    v = torch.tensor([4.5, 7.0, 25.0])
    assert torch.allclose(prior.log_prob(v), PowerLaw(4, 50, -3).log_prob(v), atol=1e-4)
    # no edges = one bin = the plain power law; index -1 and a bad range
    one = StratifiedPowerLaw(4, 50, -3, [])
    assert torch.allclose(one.log_prob(v), prior.log_prob(v))
    flat = StratifiedPowerLaw(4, 50, -1, [10]).sample((50_000,))
    assert abs(float((flat < 10).float().mean()) - 0.5) < 0.01 and float(flat.min()) >= 4 and float(flat.max()) <= 50
    with pytest.raises(ValueError):
        StratifiedPowerLaw(4, 50, -3, [3, 8])


# ------------------------------------------------------------------------------------------------ Mahalanobis
def _reference_mahalanobis(R, Q, clip=30.0):
    """the reference formula, float64"""
    m, s_ = R.mean(0), R.std(0) + 1e-9
    g = lambda X: torch.as_tensor(np.clip((X - m) / s_, -clip, clip), dtype=torch.float64)      # noqa: E731
    Rg = g(R)
    mu = Rg.mean(0)
    C = torch.cov((Rg - mu).T)
    C = C + 1e-6 * torch.trace(C) / len(C) * torch.eye(len(C), dtype=C.dtype)
    Li = torch.linalg.inv(torch.linalg.cholesky(C))
    return ((g(Q) - mu) @ Li.T).pow(2).sum(1).sqrt().numpy()


def _correlated(rng, n, d=128, rank=40):
    """embeddings with a steep spectrum, as a contrastive encoder gives: a few strong directions, many weak ones"""
    mix = rng.normal(size=(d, d)) * np.geomspace(1, 1e-3, d)
    return (rng.normal(size=(n, d)) @ mix + rng.normal(size=d) * 5).astype(np.float32)


def test_mahalanobis_matches_reference_and_scripts():
    rng = np.random.default_rng(0)
    R, Q = _correlated(rng, 20_000), _correlated(rng, 500) * 1.5
    ref = _reference_mahalanobis(R.astype(np.float64), Q.astype(np.float64))
    model = fit_mahalanobis(R, chunk=3000)                           # several chunks
    with torch.no_grad():
        score = model(torch.as_tensor(Q))
        scripted = torch.jit.script(model)(torch.as_tensor(Q))
    assert score.shape == (500,) and score.dtype == torch.float32
    assert np.allclose(-score.numpy(), ref, rtol=1e-4), np.abs(-score.numpy() / ref - 1).max()
    assert torch.equal(score, scripted)
    # lower = more anomalous; the reference itself sits at ~sqrt(d)
    d_ref = model.distance(torch.as_tensor(R[:2000]))
    assert abs(float(d_ref.pow(2).mean()) - 128) < 5
    far = model(torch.as_tensor(R[:100] + 50 * R.std(0)))
    assert float(far.max()) < float(model(torch.as_tensor(R[:2000])).min())
    with pytest.raises(ValueError):
        fit_mahalanobis(R[:100])


def test_mahalanobis_cli(tmp_path):
    rng = np.random.default_rng(1)
    emb = _correlated(rng, 6000, d=32)
    labels = np.repeat([1, 2], 3000)                                 # precompute --signal-type noise: Glitch, Background
    emb[labels == 1] += 20                                           # "glitches" far from the background
    ref_dir = tmp_path / "noise"
    ref_dir.mkdir()
    np.save(ref_dir / "embeddings.npy", emb)
    np.save(ref_dir / "labels.npy", labels.astype(np.float32))
    assert select_reference(ref_dir).shape == (6000, 32)
    assert select_reference(ref_dir, [2], max_reference=1000).shape == (1000, 32)
    out = tmp_path / "model" / "model_JIT.pt"
    config = HERE.parent / "configs" / "Mahalanobis.yaml"
    subprocess.run([sys.executable, str(HERE.parent / "train" / "mahalanobis.py"), "--reference-dir", str(ref_dir),
                    "--config", str(config), "--outfile", str(out)], check=True)
    info = json.loads(out.with_suffix(".json").read_text())
    assert info["n_reference"] == 3000 and info["dim"] == 32 and info["reference_labels"] == [2]
    model = torch.jit.load(str(out))
    with torch.no_grad():
        got = model(torch.as_tensor(emb))
    want = -_reference_mahalanobis(emb[labels == 2].astype(np.float64), emb.astype(np.float64))
    assert np.allclose(got.numpy(), want, rtol=1e-4)
    assert float(got[labels == 1].max()) < float(got[labels == 2].min())          # every glitch is beyond the background


# ------------------------------------------------------------------------------------------------ training
def test_parent_then_child(tmp_path):
    """both stages on random tensors through a Lightning Trainer, including the model_JIT.pt export"""
    import lightning.pytorch as pl
    from lightning.pytorch.loggers import CSVLogger
    from train.residual import ResidualSupCon

    class Recorder(pl.Callback):
        """the state of the SNR stratification when each training batch was made"""
        def __init__(self):
            self.seen = []

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            self.seen.append(trainer.datamodule.snr_prior.stratified)

    class DM(pl.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.snr_prior = StratifiedPowerLaw(4, 50, -3, EDGES)

        def _batches(self, n):
            g = torch.Generator().manual_seed(n)
            return [(torch.randn(32, 2, 4096, generator=g), torch.randint(1, 4, (32,), generator=g).float())
                    for _ in range(n)]

        def train_dataloader(self):
            return torch.utils.data.DataLoader(self._batches(6), batch_size=None)

        def val_dataloader(self):
            return torch.utils.data.DataLoader(self._batches(2), batch_size=None)

    def fit(model, name):
        rec = Recorder()
        tr = pl.Trainer(max_epochs=1, accelerator="cpu", logger=CSVLogger(tmp_path, name=name),
                        enable_progress_bar=False, log_every_n_steps=1, callbacks=[rec])
        tr.fit(model, DM())
        return Path(tr.logger.log_dir) / "model_JIT.pt", rec.seen

    parent, seen = fit(ResidualSupCon(d_output=16, stage="parent", encoder_kwargs=SMALL), "parent")
    assert parent.exists() and all(seen)
    with pytest.raises(ValueError):
        ResidualSupCon(stage="res")                                                         # needs the parent
    # Built as LightningCLI builds it in Lightning versions that hand class_path / init_args to save_hyperparameters:
    # the export reloads the best checkpoint from the saved hyperparameters and must get this module back.
    from lightning.pytorch.core.mixins.hparams_mixin import _given_hyperparameters_context
    args = dict(d_output=16, stage="res", init_from=str(parent), n_centroid_batches=2, encoder_kwargs=SMALL)
    with _given_hyperparameters_context({"class_path": "train.residual.ResidualSupCon", "init_args": args},
                                        "lightning.pytorch.cli.instantiate_module"):
        child = ResidualSupCon(**args)
    assert child.hparams.stage == "res" and child.hparams.lr == 1e-3
    p0 = torch.jit.load(str(parent)).state_dict()
    assert all(torch.equal(v, child.encoder.state_dict()[k]) for k, v in p0.items())        # initialised from the parent
    assert child.embedding_dim == 32
    out, seen = fit(child, "child")
    assert seen == [False, False, True, True, True, True]             # plain SNR prior while the centroids are measured
    assert bool(child.mu_ready) and child.mu_n[1:4].min() > 0 and child.mu_n.sum() == 64
    x = torch.randn(3, 2, 4096)
    with torch.no_grad():
        z, zp = torch.jit.load(str(out))(x), torch.jit.load(str(parent))(x)
    assert z.shape == (3, 32) and torch.isfinite(z).all()
    assert torch.allclose(z[:, :16], zp, atol=1e-6)                   # [parent ; child], the parent untouched
    assert not torch.allclose(z[:, 16:], zp, atol=1e-3)               # the child has moved

    alone = ResidualSupCon(d_output=16, stage="res", init_from=str(parent), join_parent=False, encoder_kwargs=SMALL)
    assert alone.embedding_dim == 16 and alone.encoder is alone.model
