# SNR-stratified residual embedding with a Mahalanobis background model

This adds a second embedder and background model to the train → combine → deploy chain. It uses the existing pieces: `cli.py` (LightningCLI), on-the-fly injections from `SignalDataloader`, the Snakemake rules, and the `metric_model` slot of `combine_models.py`.

## The model

- **Encoder** (`train/tf_encoder.py`): a multi-resolution spectrogram (H1 power, L1 power and H1–L1 coherence at three STFT lengths) followed by a small 2-D ResNet. It standardises each kernel per detector inside `forward`, so training and deployment see the same input.
- **Parent** (`configs/SupCon_TF_gwak.yaml`, `stage: parent` of `cl_models.ResidualSupCon`): SupCon on the class labels, over two augmented views of every event.
- **Child** (`configs/StratRes_TF_gwak.yaml`, `stage: res`): starts from the parent. The class centroids μ of the parent embedding are measured on the first `n_centroid_batches` batches and frozen. The loss acts on the residual r = z − μ<sub>class</sub>: NT-Xent between the two views of an event, plus `lam_sigreg` × SIGReg(r).
- **SNR-stratified batches**: the child's `snr_prior` is `trainer.prior.StratifiedPowerLaw`. It draws every SNR bin (`edges`) with the same probability and keeps the power law inside a bin. With the plain power law (index −3, SNR 4–50) more than half of the injections are below SNR 6.
- **Search space**: the child's `model_JIT.pt` is the concatenation [parent ; child], 2 × `d_output` = 128 wide (`join_parent: true`). The parent half is frozen and both halves share one spectrogram.
- **Background model** (`train/mahalanobis.py`, `configs/Mahalanobis.yaml`): a Gaussian fitted to the embeddings of background kernels. The score is minus the Mahalanobis distance, so lower = more anomalous, as with the flow's log-probability. It has no trainable weights and is fitted in closed form.

## Running it

```bash
snakemake -c1 $GWAK_OUTPUT_DIR/models/HL/<data_ver>/StratRes_TF_gwak_<coh_mode>_Mahalanobis/combination/model_JIT.pt
```

Snakemake runs these rules in order:

1. `train_cl` on `SupCon_TF_gwak`.
2. `train_cl_child` on `StratRes_TF_gwak`. This is `train_cl` plus `--model.init_args.init_from <parent model_JIT.pt>`; `cl_parents` in `train.smk` maps a child config to its parent.
3. `precompute_embeddings` (unchanged), which embeds Glitch and Background kernels.
4. `train_mahalanobis`, which writes to the output path of `train_fm`, then `combine_models` (unchanged).

The new rules have `production_*` twins for the container path. `<coh_mode>` is part of the path but the Mahalanobis model does not use the correlation features (`feats_mode: embedding`, `apply_context: false`). To make this the default, set `cl_config_list` / `fm_config_list` in the `Snakefile` to `StratRes_TF_gwak` / `Mahalanobis`.

## Options

Everything is in the YAML configs, so it can be overridden on the command line or tuned with lightray.

| Option | Where | Meaning |
|---|---|---|
| `data.init_args.snr_prior.init_args.edges` | `StratRes_TF_gwak` | SNR bin edges; `[]` is the plain power law |
| `model.init_args.lam_sigreg`, `temperature` | `StratRes_TF_gwak` | weight of SIGReg, NT-Xent temperature |
| `model.init_args.n_centroid_batches` | `StratRes_TF_gwak` | batches used to measure the class centroids; no optimisation in these steps |
| `model.init_args.join_parent` | `StratRes_TF_gwak` | `false` exports the child alone (`d_output` wide) |
| `model.init_args.d_output`, `encoder_kwargs` | both stages | embedding width and encoder size; must agree between parent and child |
| `model.init_args.reference_labels` | `Mahalanobis` | which precomputed kernels are the reference: `[2]` = Background, `null` = Background and Glitch |
| `model.init_args.ridge`, `clip` | `Mahalanobis` | covariance regularisation, clipping of the standardised embedding |

While the centroids are measured the stratification is switched off, so they describe the SNR distribution the parent was trained on.

## Tests

```bash
cd gwak/train && uv run pytest tests/test_stratres.py
```

The tests run on CPU and need no strain data. They cover:

- the encoder: TorchScript export, invariance to the input scale, and [parent ; child] with a frozen parent;
- the SNR prior: equal bin occupancy, the power law inside each bin, and the plain power law when switched off;
- the Mahalanobis model against the reference formula, and its command line;
- both training stages through a Lightning `Trainer`, including the `model_JIT.pt` export.

`train/import_study_encoder.py` converts encoder weights of the reference implementation into a `model_JIT.pt`. With identical weights the encoder here reproduces the reference embedding exactly.

## Differences from the reference training

The recipe was developed on a fixed, pre-generated dataset. Training here differs in these ways:

- **Data.** Injections are generated on the fly, so no event is seen twice. `batches_per_epoch` × `max_epochs` reproduces the number of steps.
- **Class balance.** `SignalDataloader` gives every class the same share of a batch.
- **Centroids.** They are measured on `n_centroid_batches` batches rather than on the whole training set.
- **Checkpoint.** The exported model is the checkpoint with the best validation loss (the `ModelCheckpoint` used by the other embedders), not the last one.
- **Background reference.** The Mahalanobis reference is `Background` kernels from the training loader. Timeslide background would be closer to what the search sees.

## Not in this change

- **Glitch rejection.** The Mahalanobis distance alone is dominated by glitches in the background tail. `README_two_distance.md` adds a score with glitch rejection that fits the same `metric_model` slot (`fm_config` `TwoDistance`).
- **Deploy.** `deploy/condor_handler.py` and `deploy/slurm_handeler.py` set the embedding width to 6 in `dim_split`. The combined model here returns 128 embedding columns and the score, so those need the width from the training config before this model can be exported and served.
