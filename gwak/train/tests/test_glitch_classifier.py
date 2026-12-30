"""Tests for the strain-level glitch classifier (train/glitch_classifier.py) and ``veto: strain`` of two_distance.py.
CPU, synthetic kernels, no strain data needed.

  cd gwak/train && uv run pytest tests/test_glitch_classifier.py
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

from train.glitch_classifier import (EmbedderWithGlitchLogit, StrainGlitchClassifier, draw_batch,   # noqa: E402
                                     import_study, standardise, train_glitch_classifier)
from train.tf_encoder import TFEncoder                                                              # noqa: E402
from train.two_distance import calibrate, fit_two_distance, load_parts, save_parts                  # noqa: E402

T = 1024
SMALL = dict(emb_dim=8, nffts=[64, 256], n_freq=16, n_time=32, width=[8, 8, 16])


def _kernels(seed=0, n=600):
    """Background: white noise. Glitch: white noise with a short loud burst in ONE detector.
    Two signal classes: a coherent sine burst in both detectors, at two frequencies."""
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(2 * n, 2, T, generator=g)
    is_glitch = torch.arange(2 * n) >= n
    t = torch.arange(T)
    for i in range(n, 2 * n):
        d, c = int(torch.randint(2, (1,), generator=g)), int(torch.randint(100, T - 100, (1,), generator=g))
        amp = 6 + 14 * float(torch.rand(1, generator=g))
        noise[i, d] += amp * torch.exp(-0.5 * ((t - c) / 4.0) ** 2) * torch.sign(torch.randn(1, generator=g))
    sig = torch.randn(n, 2, T, generator=g)
    cls = torch.arange(n) % 2 + 1
    for i in range(n):
        c, f = int(torch.randint(200, T - 200, (1,), generator=g)), (0.05, 0.11)[int(cls[i]) - 1]
        w = 3 * torch.exp(-0.5 * ((t - c) / 40.0) ** 2) * torch.sin(2 * np.pi * f * (t - c))
        sig[i] += w
    return noise, is_glitch, sig, cls


# --------------------------------------------------------------------------------------------------- the batch
def test_batch_composition_and_origin_of_the_channels():
    """constant kernels carry their row number, so the origin of every channel of the batch can be read back"""
    n, b = 40, 8
    noise = torch.arange(n, dtype=torch.float32)[:, None, None].expand(n, 2, 16).clone()
    is_glitch = torch.arange(n) >= 30                     # rows 30..39 are glitches
    peak = torch.full((n, 2), 1.0)                        # below t_min: nothing is shrunk
    signals = -torch.arange(1, 13, dtype=torch.float32)[:, None, None].expand(12, 2, 16).clone()
    rows = [torch.arange(0, 6), torch.arange(6, 12)]
    x, y = draw_batch(noise, peak, is_glitch, signals, rows, b, generator=torch.Generator().manual_seed(0))
    assert x.shape == (2 * b + 2 * b + 2 * (b // 2), 2, 16) and y.shape == (len(x),)
    assert y[:2 * b].eq(1).all() and y[2 * b:].eq(0).all()
    v = x[:, :, 0]
    assert (v[:b, 0] >= 30).all() and (v[b:2 * b, 1] >= 30).all()                # the glitch channel of the positives
    assert (v[:b, 1] >= 0).all() and (v[b:2 * b, 0] >= 0).all()                  # the other detector: any noise kernel
    neg = v[2 * b:4 * b]
    assert (neg < 30).all() and (neg >= 0).all() and (neg[:, 0] != neg[:, 1]).any()   # re-paired Background only
    s = v[4 * b:]
    assert (s < 0).all() and (s[:b // 2] >= -6).all() and (s[b // 2:] <= -7).all()    # b // 2 per signal class


def test_loud_glitches_are_shrunk_between_t_min_and_their_peak():
    g = torch.Generator().manual_seed(1)
    n, t_min = 400, 4.5
    noise = torch.zeros(n, 2, 64)
    noise[n // 2:, :, 10] = torch.linspace(5, 50, n // 2)[:, None]       # glitch rows: one sample, peak 5..50
    peak = noise.abs().amax(-1).clamp(min=1e-3)
    is_glitch = torch.arange(n) >= n // 2
    signals, rows = torch.zeros(4, 2, 64), [torch.arange(4)]
    x, _ = draw_batch(noise, peak, is_glitch, signals, rows, 256, t_min, g)
    p = x[:256, 0, 10]                                                    # H1 glitch channel; the quiet top-up is 0
    assert (p >= t_min - 1e-4).all() and (p <= 50 + 1e-4).all()
    assert p.min() < 6 and p.max() > 10 and p.median() < 25               # log-uniform: mostly well below the peak
    quiet = noise.clone()
    quiet[n // 2:, :, 10] = 3.0                                           # peak below t_min: left as recorded
    x, _ = draw_batch(quiet, quiet.abs().amax(-1).clamp(min=1e-3), is_glitch, signals, rows, 64, t_min, g)
    assert torch.allclose(x[:64, 0, 10], torch.full((64,), 3.0))
    with pytest.raises(ValueError):
        draw_batch(noise, peak, torch.zeros(n, dtype=torch.bool), signals, rows, 8)


# ------------------------------------------------------------------------------------------------- the classifier
@pytest.fixture(scope="module")
def trained():
    noise, is_glitch, sig, cls = _kernels(0)
    torch.manual_seed(0)
    model = train_glitch_classifier(TFEncoder(**SMALL), SMALL["emb_dim"], noise.numpy(), is_glitch.numpy(),
                                    sig.numpy(), cls.numpy(), steps=250, batch_size=16, lr=3e-3, max_shift=T // 2,
                                    max_ifo_shift=4, log_every=0)
    return model


def test_training_separates_glitches_from_noise_and_signals(trained):
    noise, is_glitch, sig, _ = _kernels(5, n=300)                         # fresh kernels
    with torch.no_grad():
        lg, lb, ls = trained(noise[is_glitch]), trained(noise[~is_glitch]), trained(sig)
    cut = torch.quantile(lb, 0.99)
    assert (lg > cut).float().mean() > 0.8                                # glitches flagged at 1 % of the background
    assert (ls > cut).float().mean() < 0.1                                # injections are not
    assert not trained.training and lg.shape == (300,)


def test_script_and_scale_invariance(trained):
    x = torch.randn(4, 2, T)
    s = torch.jit.script(trained)
    with torch.no_grad():
        assert torch.allclose(s(x), trained(x), atol=1e-5)
        assert torch.allclose(trained(7.0 * x + 3.0), trained(x), atol=1e-3)      # the encoder standardises
    assert torch.allclose(standardise(x).std(-1), torch.ones(4, 2), atol=1e-4)


def test_fine_tuning_a_scripted_embedder(tmp_path):
    """--init-embedder: the trained embedder is a TorchScript file; a copy of it is fine-tuned, the file is untouched"""
    noise, is_glitch, sig, cls = _kernels(2, n=64)
    emb = torch.jit.script(TFEncoder(**SMALL).eval())
    before = [p.clone() for p in emb.parameters()]
    model = train_glitch_classifier(emb, SMALL["emb_dim"], noise, is_glitch, sig, cls, steps=3, batch_size=4,
                                    max_shift=8, max_ifo_shift=2, log_every=0)
    assert all(torch.equal(a, b) for a, b in zip(before, emb.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(before, model.encoder.parameters()))
    torch.jit.save(torch.jit.script(model), str(tmp_path / "c.pt"))
    with torch.no_grad():
        assert torch.allclose(torch.jit.load(str(tmp_path / "c.pt"))(noise[:3]), model(noise[:3]), atol=1e-5)


def test_import_of_a_study_checkpoint(tmp_path):
    """the study names the front-end buffers fb<n> / win<n>; weights and the linear layer must come through unchanged"""
    torch.manual_seed(3)
    ref = StrainGlitchClassifier(TFEncoder(), 64).eval()
    sd = {k: v for k, v in ref.encoder.state_dict().items() if not k.startswith("res.")}
    for r in ref.encoder.res:
        sd[f"fb{r.n_fft}"], sd[f"win{r.n_fft}"] = r.fb.clone(), r.win.clone()
    torch.save({"net": sd, "lin": ref.lin.state_dict()}, tmp_path / "gveto.pt")
    got = import_study(tmp_path / "gveto.pt")
    x = torch.randn(3, 2, 4096)
    with torch.no_grad():
        assert torch.allclose(got(x), ref(x), atol=1e-6)


# --------------------------------------------------------------------------- joined embedder and veto: strain
def test_joined_embedder_appends_the_logit(trained):
    emb = TFEncoder(**SMALL).eval()
    joined = torch.jit.script(EmbedderWithGlitchLogit(torch.jit.script(emb), torch.jit.script(trained)).eval())
    x = torch.randn(5, 2, T)
    with torch.no_grad():
        out = joined(x)
        assert out.shape == (5, SMALL["emb_dim"] + 1)
        assert torch.allclose(out[:, :-1], emb(x), atol=1e-5) and torch.allclose(out[:, -1], trained(x), atol=1e-5)


def _toy_with_logit(seed=0, n=20_000, d=16):
    """two_distance toy: background at the origin, glitches along axis 0, signals far along axis 1. Last column: a
    'strain classifier' logit that separates glitches (about +4) from everything else (about -4)."""
    rng = np.random.default_rng(seed)
    col = lambda m, size: rng.normal(m, 1.0, (size, 1)).astype(np.float32)                         # noqa: E731
    bkg = rng.normal(size=(n, d)).astype(np.float32)
    gl = rng.normal(size=(n, d)).astype(np.float32)
    gl[:, 0] = gl[:, 0] * 3 + 12
    far = rng.normal(size=(n // 10, d)).astype(np.float32)
    far[:, 1] += 15
    return (np.hstack([bkg, col(-4, n)]), np.hstack([gl, col(4, n)]), np.hstack([far, col(-4, n // 10)]))


def test_two_distance_reads_the_logit_column(tmp_path):
    bkg, gl, far = _toy_with_logit()
    model, info = fit_two_distance(bkg, gl, None, veto="strain", n_grid=256, tail_n=200)
    assert model.logit_column and info["veto"] == "strain" and info["dim"] == 16
    assert info["background_rejected"] == pytest.approx(0.01, abs=0.002) and info["glitch_rejected"] > 0.99
    s = torch.jit.script(model)
    with torch.no_grad():
        a = model.arms(torch.as_tensor(gl[:2000]))
        assert torch.allclose(a[:, 4], torch.as_tensor(gl[:2000, -1]))                 # the logit is the last column
        assert (a[:, 2] == 0).float().mean() > 0.99                                    # rejected: no credit from arm A
        # the Gaussians do not see the logit: changing it below the cut changes nothing
        x = torch.as_tensor(far[:500]).clone()
        y = x.clone(); y[:, -1] -= 5.0
        assert torch.allclose(model(x), model(y)) and torch.allclose(s(x), model(x))
        thr = torch.quantile(-model(torch.as_tensor(bkg)), 1 - 1e-3)
        assert (-model(torch.as_tensor(far)) > thr).float().mean() > 0.95              # signals are found
        assert (-model(torch.as_tensor(gl)) > thr).float().mean() < 0.02               # glitches are not
    save_parts(model, tmp_path / "model_parts.pt")
    again = load_parts(tmp_path / "model_parts.pt")
    assert again.logit_column and torch.allclose(again(torch.as_tensor(far[:100])), model(torch.as_tensor(far[:100])))
    recal = calibrate(model, np.vstack([bkg[:5000], gl[:5000]]))                        # a glitchy background
    assert recal.logit_column and recal(torch.as_tensor(far[:10])).shape == (10,)
    with pytest.raises(ValueError):
        fit_two_distance(bkg[:, :1], gl[:, :1], None, veto="strain")
    with pytest.raises(ValueError):
        fit_two_distance(bkg, gl, None, veto="other")


# ------------------------------------------------------------------------------------------------ command line
def test_command_line_train_join_and_two_distance(tmp_path):
    noise, is_glitch, sig, cls = _kernels(4, n=48)
    kd = tmp_path / "all_kernels"; kd.mkdir()
    np.save(kd / "kernels.npy", torch.cat([sig, noise]).numpy().astype(np.float16))
    np.save(kd / "labels.npy", np.concatenate([cls.numpy(), np.where(is_glitch.numpy(), 10, 9)]))
    emb = tmp_path / "embedder" / "model_JIT.pt"; emb.parent.mkdir()
    torch.jit.save(torch.jit.script(TFEncoder(**SMALL).eval()), str(emb))
    script = str(HERE.parent / "train" / "glitch_classifier.py")
    run = lambda *a: subprocess.run([sys.executable, script, *map(str, a)], check=True, capture_output=True, text=True)   # noqa: E731
    c = tmp_path / "glitch_classifier" / "model_JIT.pt"
    run("train", "--kernel-dir", kd, "--init-embedder", emb, "--outfile", c, "--steps", 3, "--batch-size", 4)
    info = json.loads(c.with_suffix(".json").read_text())
    assert info["n_noise"] == 96 and info["n_signal"] == 48 and info["n_glitch"] == 48
    j = tmp_path / "with_glitch_logit" / "model_JIT.pt"
    run("join", emb, c, j)
    joined = torch.jit.load(str(j))
    with torch.no_grad():
        out = joined(noise[:6])
    assert out.shape == (6, SMALL["emb_dim"] + 1)
    # no Glitch label in the directory: refused
    np.save(kd / "labels.npy", np.concatenate([cls.numpy(), np.full(96, 9)]))
    with pytest.raises(subprocess.CalledProcessError):
        run("train", "--kernel-dir", kd, "--outfile", tmp_path / "x.pt", "--steps", 1)
