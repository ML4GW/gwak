"""Tests for the two-distance score (train/two_distance.py; CPU, no strain data needed).

  cd gwak/train && uv run pytest tests/test_two_distance.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))             # package "train"
sys.path.insert(0, str(HERE.parent / "train"))   # top-level modules, as cli.py sees them

from train.mahalanobis import fit_mahalanobis                                     # noqa: E402
from train.two_distance import (calibrate, fit_tail, fit_two_distance, load_parts,   # noqa: E402
                                save_parts, shrink_glitches)

D = 16
FAST = dict(steps=400, batch_size=256, hidden=32, n_grid=256, tail_n=200)


def _toy(seed=0, n=20_000):
    """background at the origin, glitches along the first axis, two kinds of signal:
    'far' along the second axis (far from both clouds) and 'glitchy' beyond the glitch cloud on the first axis"""
    rng = np.random.default_rng(seed)
    bkg = rng.normal(size=(n, D)).astype(np.float32)
    gl = rng.normal(size=(n, D)).astype(np.float32)
    gl[:, 0] = gl[:, 0] * 3 + 12
    far = rng.normal(size=(n // 10, D)).astype(np.float32)
    far[:, 1] += 15
    glitchy = rng.normal(size=(n // 10, D)).astype(np.float32)
    glitchy[:, 0] += 30
    return bkg, gl, far, glitchy


# ------------------------------------------------------------------------------------------------ tail probability
def test_tail_is_the_empirical_survival_function_and_extrapolates():
    rng = np.random.default_rng(0)
    d = rng.exponential(2.0, 200_000)                       # -log p = d / 2 exactly
    cal = torch.jit.script(fit_tail(d, n_grid=512, tail_n=1000))
    x = torch.tensor([0.0, 1.0, 4.0, 10.0, 20.0, 40.0, 80.0])
    nlp = cal(x).numpy()
    assert nlp.dtype == np.float32 and np.all(np.diff(nlp) > 0)
    assert np.allclose(nlp[1:5], x[1:5].numpy() / 2, rtol=0.05, atol=0.05)          # measured range
    assert np.allclose(nlp[5:], x[5:].numpy() / 2, rtol=0.2)                          # beyond the reference: slope fit
    assert abs(cal.slope - 0.5) < 0.1
    assert float(cal(torch.tensor([-5.0]))) == pytest.approx(float(cal(torch.tensor([float(d.min())]))))
    with pytest.raises(ValueError):
        fit_tail(np.ones(100))


def test_tail_ignores_rejected_kernels():
    """rejected kernels enter as distance 0: p counts them in the denominator only"""
    rng = np.random.default_rng(1)
    d = rng.exponential(1.0, 100_000)
    half = np.where(np.arange(len(d)) % 2 == 0, d, 0.0)
    x = torch.tensor([3.0, 6.0])
    assert np.allclose((fit_tail(half)(x) - fit_tail(d)(x)).numpy(), np.log(2), atol=0.15)


# ------------------------------------------------------------------------------------------------ the score
def test_two_distance_arms_and_score():
    bkg, gl, far, glitchy = _toy()
    model, info = fit_two_distance(bkg, gl, np.concatenate([far, glitchy]), **FAST)
    scripted = torch.jit.script(model)
    t = lambda a: torch.as_tensor(a[:2000])                                           # noqa: E731
    with torch.no_grad():
        arms = {k: model.arms(t(v)) for k, v in dict(bkg=bkg, gl=gl, far=far, glitchy=glitchy).items()}
        score = {k: model(t(v)) for k, v in dict(bkg=bkg, gl=gl, far=far, glitchy=glitchy).items()}
        assert torch.equal(scripted(t(far)), score["far"]) and torch.equal(scripted.arms(t(gl)), arms["gl"])
    # the two distances are the two Mahalanobis models
    assert torch.allclose(arms["far"][:, 0], fit_mahalanobis(bkg).distance(t(far)))
    assert torch.allclose(arms["far"][:, 1], fit_mahalanobis(gl).distance(t(far)))
    # the classifier removes the requested fraction of the background and nearly every glitch, and keeps the signals
    assert info["background_rejected"] == pytest.approx(0.01, abs=0.002)
    assert info["glitch_rejected"] > 0.95 and info["signal_rejected"] < 0.05
    # score = - max of the two arms; arm A is zero where the classifier fires
    for k in arms:
        assert torch.equal(score[k], -torch.maximum(arms[k][:, 2], arms[k][:, 3]))
        fired = arms[k][:, 4] > model.veto_cut
        assert bool((arms[k][fired, 2] == 0).all())
    # lower = more anomalous: both kinds of signal are beyond the background; glitches are not, although they are
    # far from it, because arm A is switched off for them and they sit on the glitch Gaussian
    cut = float(torch.quantile(score["bkg"], 0.001))
    assert float((score["far"] < cut).float().mean()) > 0.99
    assert float((score["glitchy"] < cut).float().mean()) > 0.99
    assert float((score["gl"] < cut).float().mean()) < 0.05
    assert float((arms["gl"][:, 0] > arms["bkg"][:, 0].max()).float().mean()) > 0.9
    # background: -log p is calibrated, so about exp(-t) of it exceeds t in each arm
    full = model.arms(torch.as_tensor(bkg))
    for arm in (2, 3):
        assert float((full[:, arm] >= 3.0).float().mean()) == pytest.approx(np.exp(-3.0), rel=0.2)


def test_without_veto_glitches_dominate():
    bkg, gl, far, _ = _toy(1)
    model, info = fit_two_distance(bkg, gl, None, veto="none", **FAST)
    assert info["veto"] == "none" and "background_rejected" not in info
    torch.jit.script(model)
    with torch.no_grad():
        cut = float(torch.quantile(model(torch.as_tensor(bkg)), 0.001))
        assert float((model(torch.as_tensor(gl[:2000])) < cut).float().mean()) > 0.9
    with pytest.raises(ValueError):
        fit_two_distance(bkg, gl, None, veto="qda", **FAST)


# ------------------------------------------------------------------------------------------------ command line
def test_two_distance_cli(tmp_path):
    bkg, gl, far, glitchy = _toy(2, n=6000)
    noise, sig = tmp_path / "noise", tmp_path / "all"
    noise.mkdir(), sig.mkdir()
    np.save(noise / "embeddings.npy", np.concatenate([gl, bkg]))
    np.save(noise / "labels.npy", np.repeat([1, 2], len(bkg)).astype(np.float32))        # Glitch, Background
    np.save(sig / "embeddings.npy", np.concatenate([far, glitchy, bkg[:300], gl[:300]]))
    np.save(sig / "labels.npy", np.concatenate([np.full(len(far), 1), np.full(len(glitchy), 5), np.full(300, 9),
                                                 np.full(300, 10)]).astype(np.float32))
    config = tmp_path / "TwoDistance.yaml"
    text = (HERE.parent / "configs" / "TwoDistance.yaml").read_text()
    for k, v in FAST.items():
        text = "\n".join(f"    {k}: {v}" if line.strip().startswith(f"{k}:") else line for line in text.split("\n"))
    config.write_text(text)
    out = tmp_path / "model" / "model_JIT.pt"
    subprocess.run([sys.executable, str(HERE.parent / "train" / "two_distance.py"), "--reference-dir", str(noise),
                    "--signal-dir", str(sig), "--config", str(config), "--outfile", str(out)], check=True)
    info = json.loads(out.with_suffix(".json").read_text())
    assert info["n_background"] == 6000 and info["n_glitch"] == 6000 and info["dim"] == D
    assert info["n_signal"] == len(far) + len(glitchy)                                  # labels 9 and 10 left out
    model = torch.jit.load(str(out))
    with torch.no_grad():
        s_bkg, s_far, s_gl = (model(torch.as_tensor(a[:1000])) for a in (bkg, far, gl))
    assert s_bkg.shape == (1000,) and s_bkg.dtype == torch.float32
    assert float(s_far.max()) < float(torch.quantile(s_bkg, 0.01))
    assert float((s_gl < torch.quantile(s_bkg, 0.001)).float().mean()) < 0.1


def test_combined_model_traces_through_the_metric_slot(tmp_path):
    """combine_models.py traces embedder + metric model; the scripted two-distance model must survive that"""
    bkg, gl, far, _ = _toy(3, n=4000)
    model, _ = fit_two_distance(bkg, gl, far, **FAST)
    metric = torch.jit.script(model)

    class Both(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedder, self.metric = torch.nn.Linear(D, D), metric

        def forward(self, x):
            e = self.embedder(x)
            return torch.cat([e, self.metric(e).reshape(-1, 1)], 1)

    both = Both().eval()
    traced = torch.jit.trace(both, torch.randn(8, D))
    x = torch.as_tensor(np.concatenate([bkg[:50], far[:50] * 3]))
    with torch.no_grad():
        assert torch.allclose(traced(x), both(x))


# ------------------------------------------------------------------------------------------------ recalibration
def test_recalibration_on_a_glitchy_background(tmp_path):
    """If the search background holds glitches the classifier misses, arm A's tail must be measured on it: then the
    glitch-like kernels stop dominating the score and the far signals are found again."""
    bkg, gl, far, _ = _toy(4)
    model, _ = fit_two_distance(bkg, gl, far, veto="none", **FAST)           # no classifier: every glitch survives
    search = np.concatenate([bkg, gl[:len(bkg) // 20]])                       # background with 5 % glitches
    recal = calibrate(model, search, n_grid=256, tail_n=200)
    torch.jit.script(recal)
    t = torch.as_tensor
    with torch.no_grad():
        eff = lambda m: float((m(t(far)) < torch.quantile(m(t(search)), 1e-3)).float().mean())    # noqa: E731
        assert torch.equal(recal.arms(t(far))[:, :2], model.arms(t(far))[:, :2])               # distances unchanged
        assert float((recal.arms(t(search))[:, 2] >= 3.0).float().mean()) == pytest.approx(np.exp(-3.0), rel=0.2)
        assert float((model.arms(t(search))[:, 2] >= 3.0).float().mean()) > 1.5 * np.exp(-3.0) # before: miscalibrated
        assert eff(recal) > 0.99 and eff(recal) >= eff(model)
    # parts round trip and the command line
    fitted = tmp_path / "fit"
    fitted.mkdir()
    save_parts(model, fitted / "model_parts.pt")
    again = load_parts(fitted / "model_parts.pt")
    with torch.no_grad():
        assert torch.equal(again.arms(t(far[:500])), model.arms(t(far[:500])))
    np.save(tmp_path / "search.npy", search)
    out = tmp_path / "recal" / "model_JIT.pt"
    subprocess.run([sys.executable, str(HERE.parent / "train" / "two_distance.py"), "--recalibrate", str(fitted),
                    "--calibration-embeddings", str(tmp_path / "search.npy"), "--outfile", str(out)], check=True)
    info = json.loads(out.with_suffix(".json").read_text())
    assert info["n_calibration"] == len(search) and (out.parent / "model_parts.pt").exists()
    with torch.no_grad():
        want = calibrate(model, search)(t(far[:500]))
        assert torch.allclose(torch.jit.load(str(out))(t(far[:500])), want, atol=1e-5)


# ------------------------------------------------------------------------------------------------ glitch shrink
def test_shrink_glitches_matches_the_reference_formula():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(64, 2, 4096, generator=gen) * 1.7 + 0.3
    x[:32, 0, 2000] += 60.0                                   # loud glitch in the first detector of rows 0-31
    x[8:16, 1, 100] += 25.0                                   # ... and a second one in the other detector of some
    is_glitch = torch.arange(64) < 32
    quiet = x[32:]
    out = shrink_glitches(x, is_glitch, quiet, t_min=4.5, generator=torch.Generator().manual_seed(1))
    std = lambda v: (v - v.mean(-1, keepdim=True)) / (v.std(-1, keepdim=True) + 1e-9)      # noqa: E731
    peak = lambda v: std(v).abs().amax(-1)                                                 # noqa: E731
    assert out.shape == x.shape and out.dtype == x.dtype
    assert torch.equal(out[32:], x[32:])                                                   # other rows untouched
    quiet_ch = ~(peak(x[:32]) > 4.5)
    assert torch.allclose(out[:32][quiet_ch], x[:32][quiet_ch], atol=1e-5)                 # quiet channels untouched
    loud = peak(x[:32]) > 10                                  # the injected glitches (noise alone can reach 4.5)
    assert int(loud.sum()) == 32 + 8
    p_in, p_out = peak(x[:32])[loud], peak(out[:32])[loud]
    assert bool((p_out < p_in).all()) and float(p_out.min()) > 3.5                         # shrunk, still a glitch
    # mean and standard deviation of every channel are kept
    assert torch.allclose(out.mean(-1), x.mean(-1), atol=2e-2) and torch.allclose(out.std(-1), x.std(-1), rtol=2e-2)
    # the reference formula a * x + sqrt(1 - a^2) * q with the same random numbers
    g = torch.Generator().manual_seed(1)
    pick = torch.randint(len(quiet), (32,), generator=g)
    u = torch.rand((32, 2), generator=g).double()
    gs, q = std(x[:32].double()), std(quiet[pick].double())
    p = gs.abs().amax(-1)
    t = torch.exp(np.log(4.5) + u * (p.clamp(min=4.5).log() - np.log(4.5)))
    a = torch.where(p > 4.5, (t / p).clamp(max=1.0), torch.ones_like(p))[..., None]
    m, s_ = x[:32].double().mean(-1, keepdim=True), x[:32].double().std(-1, keepdim=True) + 1e-9
    want = ((a * gs + (1 - a * a).sqrt() * q) * s_ + m).float()
    assert torch.allclose(out[:32], want, atol=1e-5)
    assert torch.equal(shrink_glitches(x, torch.zeros(64, dtype=torch.bool), quiet), x)
    with pytest.raises(ValueError):
        shrink_glitches(x, is_glitch, quiet[:0])
