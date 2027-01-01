# Two-distance score on the residual embedding (`TwoDistance`)

This adds a second choice for the `metric_model` slot of `combine_models.py`, next to the flow and `Mahalanobis`. It is meant for the SNR-curriculum embedding of `README_curriculum.md` (`CurRes_TF_study`), which was the leading search space of the reference study, but it works on any embedding.

The Mahalanobis distance from the background alone does not work as a search statistic: glitches are far from the background too, and they fill the tail. In the reference study that distance alone found 8.7 % of the injections at 100 false alarms per year. This score adds glitch rejection and a second distance, and stays one number per kernel, so nothing changes downstream.

## The score

Two Gaussians are fitted in the embedding space, one to Background kernels and one to Glitch kernels. Every kernel gets two anomaly scores ("arms"):

- **A, distance from the background.** The Mahalanobis distance from the background Gaussian. A glitch classifier flags glitches, and a flagged kernel gets no credit from this arm. There are two classifiers to choose from: a small MLP on the same embedding (`TwoDistance`, glitch against background and injections), or the reference study's classifier, a second network that reads the strain (`TwoDistanceStrain`, section below).
- **G, distance from the glitches.** The Mahalanobis distance from the glitch Gaussian. Nothing is rejected.

Each distance is turned into a background tail probability p (the fraction of background kernels at least that far), and the model returns

```
score = - max(-log p_A, -log p_G)        (-log p_A = 0 for a kernel the classifier flags)
```

Lower = more anomalous, as for the flow and `Mahalanobis`. The false-alarm rate is set downstream on this one score, so the two arms share the false-alarm budget.

What each arm finds, from the reference study (full background, 100 per year, efficiency in %):

| Arm | BBH | CCSN | Cusp | Kink | KinkKink | SineGaussian | WNB |
|---|---|---|---|---|---|---|---|
| A alone | 69.4 | 21.4 | 58.5 | 55.6 | 61.1 | 54.6 | 27.3 |
| G alone | 54.7 | 30.4 | 0.0 | 0.0 | 0.0 | 68.9 | 38.7 |
| A and G | 68.0 | 29.3 | 55.4 | 52.3 | 58.5 | 66.8 | 37.2 |

A carries the cosmic strings, which look like glitches and are invisible to G. G adds SineGaussian, WNB and CCSN.

## Running it

```bash
snakemake -c1 $GWAK_OUTPUT_DIR/models/HL/<data_ver>/CurRes_TF_study_<coh_mode>_TwoDistance/combination/model_JIT.pt
```

Snakemake runs, in order:

1. `train_cl` on `SupCon_TF_study` and `train_cl_child` on `CurRes_TF_study` (`README_curriculum.md`).
2. `precompute_embeddings_shrunk`: Background and Glitch kernels, as `precompute_embeddings`, with loud glitches amplitude-shrunk before they are embedded (next section). Output in `.../<cl_config>/noise_shrunk`.
3. `make_signal_embeddings` (unchanged): injections of every class, used only as "not a glitch" examples for the classifier.
4. `train_two_distance`, which writes to the output path of `train_fm`, then `combine_models` (unchanged).

`train_two_distance` writes three files: `model_JIT.pt` (the scripted model), `model_JIT.json` (what was fitted, and the fractions of background, glitches and injections the classifier flags) and `model_parts.pt` (for recalibration, below).

The combined model returns the 128 embedding columns and the score, exactly as with `Mahalanobis`. The scripted metric model also has `arms(embedding)`, which returns both distances, both −log p and the classifier logit, for diagnostics.

## The glitch shrink

`two_distance.shrink_glitches`, switched on by `precompute_embeddings.py --glitch-shrink 4.5`.

For a Glitch kernel, each detector channel whose peak p is above 4.5 standard deviations is replaced by `a·x + sqrt(1 − a²)·q`, with `a = t / p`, a target peak t drawn log-uniformly between 4.5 and p, and q the same detector of a Background kernel from the same batch. The glitch is scaled down and the noise is topped up with independent noise, so the channel keeps its power.

Why it is needed: glitches as loud as recorded make the glitch Gaussian very wide, and a classifier trained on them only knows loud glitches. The glitch-like kernels that set the threshold on real background are quiet ones. Measured on the reference study's embeddings (next section), without the shrink the score loses 8 to 9 points of class-mean efficiency.

## How it was checked against the reference study

`two_distance.py` was fitted on the study's cached embeddings of its leading space and evaluated against the study's full background (3.17 yr of Background-class kernel pairs). Class-mean efficiency over eight signal classes, in %:

| False alarms per year | Reference study (two arms) | This module, shrunk glitches | This module, glitches as recorded |
|---|---|---|---|
| 100 | 46.3 | 45.2 | 37.4 |
| 10 | 39.6 | 38.8 | 29.6 |
| 1 | 32.9 | 33.3 | 24.9 |

The study used a different glitch classifier for arm A (a fine-tuned copy of the encoder that reads the strain); in this check it is the MLP on the frozen embedding, which fits the `metric_model` slot without a second network at inference (the study's classifier is the `TwoDistanceStrain` option, below). On this background the two give the same efficiency.

Two more things the check showed:

- **The injections are needed to train the classifier.** Without them (glitch against background only) arm A finds nothing and the score falls back to G alone, 24.1 % at 100 per year. The container rule `production_train_two_distance` has no signal embeddings yet and is in that state.
- **Without the classifier** (`veto: none`) the score finds 5.2 %.

## Limit: backgrounds with many loud glitches, and recalibration

This section is about `TwoDistance` (the MLP); `TwoDistanceStrain` keeps arm A on such a background. The classifier on the embedding is not strong enough for a background in which a large share of the kernels are loud glitches. The study has such a background as a stress test (half of the kernels are Glitch-class). There, arm A is lost with this classifier (0.6 % at 100 per year, against 25.6 % with the study's strain classifier), and the fitted model as a whole drops to 3 %: its tail probabilities were measured on Background kernels, so the glitches the classifier misses look extremely significant in arm A and take the whole false-alarm budget.

The fix is to measure the tail probabilities on the background the search really sees:

```bash
python train/two_distance.py --recalibrate <dir with model_parts.pt> \
       --calibration-embeddings <embeddings.npy of search background> --outfile <new dir>/model_JIT.pt
```

This keeps the Gaussians and the classifier and only replaces the two −log p curves. The embeddings can come from time slides: the combined model returns them next to the score.

Checked on the study's embeddings, calibrating on 4 M background kernels of one half and evaluating on the other half (class-mean efficiency in %, at 100 / 10 / 1 per year):

| Background | As fitted | Recalibrated on that background | Reference study |
|---|---|---|---|
| Background-class kernels | 45.2 / 38.8 / 33.3 | 44.8 / 35.2 / 29.2 | 46.3 / 39.6 / 32.9 |
| Half of the kernels glitches | 3.2 / 3.2 / 3.2 | 25.1 / 22.0 / 19.3 | 26.6 / 23.6 / 21.8 |

On the glitch-heavy background the recalibrated score is arm G alone, which is also most of what the study's two-arm score has there. On the Background-class one, 4 M kernels are fewer than the threshold at 10 and 1 per year needs, and the recalibrated score loses a few points to the extrapolation; use as many kernels as are available.

Real background is between the two cases. Recalibrate on time-slide embeddings before trusting the balance between the arms.

## The strain-level glitch classifier (`TwoDistanceStrain`)

`train/glitch_classifier.py`, config `configs/TwoDistanceStrain.yaml` (`veto: strain`). This is the classifier the reference study used for arm A.

It is a copy of the trained encoder with one linear output, fine-tuned with binary cross-entropy as "is there a glitch in H1 or in L1":

- **Positives:** a Glitch-class channel in one detector, with a channel of any noise kernel in the other; the same number with the detectors exchanged. A glitch channel that peaks above 4.5 sigma is shrunk to a peak drawn log-uniformly between 4.5 and its own, and topped up with independent Background noise.
- **Negatives:** Background-class channels of two different kernels, and injections of every signal class.
- **A step** of batch size 128 sees 256 positives, 256 re-paired Background kernels and 64 injections per signal class. 3000 steps, AdamW at 3e-4 with a one-cycle schedule, the contrastive augmentation without added noise.

It needs a second network at inference. That network is carried through the embedder slot, so `combine_models.py` and the deploy code are unchanged: `glitch_classifier.py join` writes an embedder that returns `[embedding ; glitch logit]`, the precomputed embeddings get one more column, and `two_distance.py` reads the logit from the last column and fits the Gaussians on the rest. The combined model's output is one column wider.

Rule chain for `<cl_config>_<coh_mode>_TwoDistanceStrain/combination/model_JIT.pt`:

1. `train_cl`, `train_cl_child`: the embedder, unchanged.
2. `make_classifier_kernels`: `precompute_embeddings.py --signal-type all --kernels kernels.npy`, 300 000 whitened kernels of all classes saved as float16 (about 5 GB) with their labels.
3. `train_glitch_classifier`: fine-tunes a copy of the embedder on those kernels.
4. `join_glitch_classifier`: embedder and classifier into `.../<cl_config>/with_glitch_logit/model_JIT.pt`.
5. `precompute_embeddings_shrunk_logit`: the shrunk noise reference through the joined embedder.
6. `train_two_distance_strain`, `combine_models_strain`.

No signal embeddings are needed at step 6: the classifier is already trained. There are no container (`production_`) versions of these rules.

The study's trained classifier can be converted directly, without training:

```bash
python train/glitch_classifier.py import-study gveto_resstA_classshrink.pt <.../glitch_classifier/model_JIT.pt>
```

### How it was checked

The embedder (`import_study_encoder.py`), the classifier (`import-study`) and the joined model were built with this code from the study's checkpoints, and `two_distance.py` was fitted with `veto: strain`. The converted classifier gives the study's logits on the test injections (median difference 0.02, the study scored in half precision). Class-mean efficiency (%) on the study's backgrounds, at 100 / 10 / 1 false alarms per year:

| | Arm A alone, study | Arm A alone, this code | Two arms, study | Two arms, this code |
|---|---|---|---|---|
| Background-class (3.17 yr) | 44.0 / 36.1 / 30.8 | 43.9 / 36.2 / 30.8 | 46.3 / 39.6 / 32.9 | 45.2 / 36.6 / 30.9 |
| Half of the kernels glitches (0.63 yr) | 25.6 / 20.4 / 15.6 | 25.4 / 20.2 / 15.4 | 26.6 / 23.6 / 21.8 | 25.9 / 22.7 / 19.9 |

- **Arm A is reproduced**, and it survives on the glitch-heavy background, where the MLP on the embedding leaves it at 0.6 %.
- **The two-arm score is 1 to 3 points below the study at 10 and 1 per year.** That is the tail extrapolation of this module (2.5 M reference kernels reach p = 4e-7), not the classifier; see the recalibration section.
- **The background reference must come from the data that is searched.** The numbers above use a reference drawn like the searched background (the study's validation and test kernels, the other fold). With a reference from the study's training split the same model gives 41.5 / 33.8 / 26.3 on the Background-class background: arm A loses 10 points at 10 per year.
- **On the glitch-heavy background** the working point here is 1 % of that background's reference; the study took it on the Background-class one. Arm A alone agrees to 0.2 points all the same.

Not checked: training the classifier through the rules. `train_glitch_classifier` was only run on synthetic kernels (tests); the classifier checked above is the study's, converted. The labels of Background and Glitch in `--signal-type all` (9 and 10, `--background-label`, `--glitch-label`) are the same assumption as in `TwoDistance.yaml`. With `--init-embedder` all weights of the copy are trained, including a frozen parent of a joined encoder.

## Options (`configs/TwoDistance.yaml`)

| Option | Meaning |
|---|---|
| `background_labels`, `glitch_labels` | labels of the two kernel kinds in the noise embeddings (`--signal-type noise`: 2 and 1) |
| `veto` | `head` (MLP on the embedding), `strain` (last column is the logit of the strain-level classifier) or `none` |
| `veto_fraction` | fraction of the background reference the classifier removes (0.01) |
| `signal_labels`, `signal_dir_noise_labels` | which rows of `--signal-dir` are injections: all labels except the noise labels listed |
| `hidden`, `steps`, `batch_size`, `lr` | the classifier and its training |
| `n_grid`, `tail_n` | points kept of each −log p curve; loudest reference kernels the extrapolation slope is fitted to |
| `ridge`, `clip`, `max_reference`, `seed` | as `Mahalanobis` |

The tail probabilities are empirical down to about 1 / (number of background reference kernels), 1e-6 with the 1.2 M kernels of the rule. Beyond that −log p continues linearly in the distance. The search threshold at a few per year is beyond that point, so there the balance of the arms rests on the extrapolation until the model is recalibrated on a larger background.

## Tests

```bash
cd gwak/train && uv run pytest tests/test_two_distance.py tests/test_glitch_classifier.py
```

CPU only, no strain data. They cover the tail probability (empirical part, extrapolation, rejected kernels), the two distances against `mahalanobis.py`, the classifier's working point, the combined score on a toy problem with glitches and two kinds of signal, the command line, tracing through a combined model, recalibration on a glitchy background, and the glitch shrink against its formula. `test_glitch_classifier.py` covers the composition of the classifier's training batch, the shrink of loud glitches, training on synthetic kernels, fine-tuning a scripted embedder, the conversion of a study checkpoint, the joined embedder, `veto: strain` and the command line.

## Not in this change

- **The four-distance score.** The study's best score adds the same two distances in a second embedding trained on three signal classes. It needs a second pair of encoders at inference.
- **Container rules for the strain-level classifier.** `TwoDistanceStrain` has no `production_` rules.
- **Signal embeddings in the container path.** `production_train_two_distance` trains the classifier without injections; it needs a `production_make_signal_embeddings` rule to be usable.
