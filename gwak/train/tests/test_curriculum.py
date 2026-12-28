"""Tests for the SNR curriculum of the residual child (CPU; no strain data needed).

  cd gwak/train && uv run pytest tests/test_curriculum.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))             # package "train"
sys.path.insert(0, str(HERE.parent / "train"))   # top-level modules, as cli.py sees them

from trainer.prior import CurriculumPowerLaw                                     # noqa: E402

SMALL = dict(width=[8, 8, 8, 8, 8], n_freq=16, n_time=32)


def _power_law_cdf(x, lo, hi, index):
    k = index + 1
    return (x ** k - lo ** k) / (hi ** k - lo ** k)


# ------------------------------------------------------------------------------------------------ the prior
def test_curriculum_floor_schedule():
    prior = CurriculumPowerLaw(4, 50, -3, start=20, ramp=0.6)
    assert prior.floor == pytest.approx(20)                          # first step: only loud injections
    prior.progress = 0.3                                             # half-way down the ramp: the geometric mean
    assert prior.floor == pytest.approx(math.sqrt(20 * 4))
    for p in (0.6, 0.8, 1.0):                                        # after the ramp: the whole range
        prior.progress = p
        assert prior.floor == pytest.approx(4)
    prior.progress = 0.0
    prior.curriculum = False                                         # switched off: the whole range at any progress
    assert prior.floor == pytest.approx(4)


def test_curriculum_samples_the_power_law_above_the_floor():
    torch.manual_seed(0)
    prior = CurriculumPowerLaw(4, 50, -3, start=20, ramp=0.6)
    for progress in (0.0, 0.3, 1.0):
        prior.progress = progress
        lo = prior.floor
        s = prior.rsample((200_000,))
        assert s.dtype == torch.float32 and float(s.min()) >= lo - 1e-4 and float(s.max()) <= 50
        x = np.sort(s.numpy().astype(float))
        ks = np.abs(_power_law_cdf(x, lo, 50, -3) - (np.arange(len(x)) + 0.5) / len(x)).max()
        assert ks < 1.63 / math.sqrt(len(x)), (progress, ks)                                    # KS, p = 0.01
        grid = torch.linspace(lo, 50, 200_001, dtype=torch.float64)
        assert abs(float(torch.trapezoid(prior.log_prob(grid).double().exp(), grid)) - 1) < 1e-3
        assert prior.log_prob(torch.tensor([lo - 0.5, 51.0])).eq(-math.inf).all()


def test_curriculum_switched_off_is_the_power_law():
    from ml4gw.distributions import PowerLaw

    prior = CurriculumPowerLaw(4, 50, -3)
    prior.curriculum = False
    v = torch.tensor([4.5, 7.0, 25.0])
    assert torch.allclose(prior.log_prob(v), PowerLaw(4, 50, -3).log_prob(v), atol=1e-4)
    with pytest.raises(ValueError):
        CurriculumPowerLaw(4, 50, -3, start=3)                       # start below the minimum
    with pytest.raises(ValueError):
        CurriculumPowerLaw(4, 50, -3, ramp=0)


# ------------------------------------------------------------------------------------------------ training
def test_child_with_curriculum(tmp_path):
    """the child drives the prior: off while the centroids are measured and during validation, the floor falling in
    between, and the LAST checkpoint exported"""
    import lightning.pytorch as pl
    from lightning.pytorch.loggers import CSVLogger
    from train.residual import ResidualSupCon

    class Recorder(pl.Callback):
        def __init__(self):
            self.train, self.val = [], []

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            p = trainer.datamodule.snr_prior
            self.train.append((p.curriculum, p.floor))

        def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            self.val.append(trainer.datamodule.snr_prior.curriculum)

    class DM(pl.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.snr_prior = CurriculumPowerLaw(4, 50, -3, start=20, ramp=0.6)

        def _batches(self, n):
            g = torch.Generator().manual_seed(n)
            return [(torch.randn(32, 2, 4096, generator=g), torch.randint(1, 4, (32,), generator=g).float())
                    for _ in range(n)]

        def train_dataloader(self):
            return torch.utils.data.DataLoader(self._batches(12), batch_size=None)

        def val_dataloader(self):
            return torch.utils.data.DataLoader(self._batches(2), batch_size=None)

    def fit(model, name, epochs=1):
        rec = Recorder()
        tr = pl.Trainer(max_epochs=epochs, accelerator="cpu", logger=CSVLogger(tmp_path, name=name),
                        enable_progress_bar=False, log_every_n_steps=1, callbacks=[rec], num_sanity_val_steps=0)
        tr.fit(model, DM())
        return tr, rec

    tr, _ = fit(ResidualSupCon(d_output=16, stage="parent", encoder_kwargs=SMALL), "parent")
    parent = Path(tr.logger.log_dir) / "model_JIT.pt"
    assert sum(p.numel() for p in torch.jit.load(str(parent)).parameters()) < 50_000        # encoder_kwargs are used

    with pytest.raises(ValueError):
        ResidualSupCon(stage="parent", export="first")
    child = ResidualSupCon(d_output=16, stage="res", init_from=str(parent), n_centroid_batches=2, export="last",
                           encoder_kwargs=SMALL)
    tr, rec = fit(child, "child", epochs=2)
    on, floor = [c for c, _ in rec.train], [f for _, f in rec.train]
    assert on[:2] == [False, False] and all(on[2:])                   # plain prior while the centroids are measured
    assert floor[0] == pytest.approx(4)                               # ... over the whole SNR range
    assert 15 < floor[2] <= 20                                        # then loud injections only (24 steps in all)
    assert all(a >= b - 1e-9 for a, b in zip(floor[2:], floor[3:]))   # the floor only falls
    assert floor[-1] == pytest.approx(4)                              # and reaches the minimum
    assert rec.val and not any(rec.val)                               # validation on the plain power law
    assert tr.datamodule.snr_prior.curriculum                         # switched back on after validation

    ckpt = tr.checkpoint_callback
    assert ckpt.export_last and ckpt.last_model_path
    last = torch.load(ckpt.last_model_path, map_location="cpu", weights_only=False)["state_dict"]
    exported = torch.jit.load(str(Path(tr.logger.log_dir) / "model_JIT.pt")).state_dict()
    assert all(torch.equal(v, last["model." + k]) for k, v in exported.items())            # the last checkpoint
