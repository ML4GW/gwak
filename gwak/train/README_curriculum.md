# SNR-curriculum residual child (`CurRes_TF_study`)

This is the residual embedding of `README_stratres.md` with one change to how the child is trained: an SNR curriculum in place of SNR-stratified batches. In the reference study this variant (`rescurAC`) was the leading Mahalanobis search space; the stratified one is `resstAC`.

## What is different from `StratRes_TF_gwak`

- **SNR prior.** `trainer.prior.CurriculumPowerLaw`: a power law above a floor. The floor starts at `start` (SNR 20) and falls log-linearly to `minimum` (SNR 6) over the first `ramp` (60 %) of the training; the rest of the training sees the whole range. The child sets the prior's `progress` every step.
- **SNR range.** Both stages draw SNR from 6 to 50 (index -3), the range of the reference training set. The other configs of this repository start at 4; with that floor more than half of the injections are quieter than anything the reference training saw.
- **Validation.** The curriculum is switched off during validation, so `val/loss` is measured on the plain power law in every epoch.
- **Exported checkpoint.** `export: last`. With a curriculum the training loss rises while the floor falls, so the best-loss checkpoint is an early one that has only seen loud injections.
- **Signal classes.** All seven available families (`SupCon_TF_gwak` / `StratRes_TF_gwak` use SineGaussian and BBH only).
- **Length.** Parent 13 x 3080 steps, child 4 x 3080 steps, as the reference training.
- **Centroids.** Measured on 200 batches instead of 40.

The model, the loss, the augmentations and the Mahalanobis background model are unchanged.

## Running it

```bash
snakemake -c1 $GWAK_OUTPUT_DIR/models/HL/<data_ver>/CurRes_TF_study_<coh_mode>_Mahalanobis/combination/model_JIT.pt
```

`cl_parents` in `train.smk` maps `CurRes_TF_study` to its parent `SupCon_TF_study`.

The Mahalanobis distance alone is dominated by glitches in the background tail. The recommended score on this embedding is the two-distance score of `README_two_distance.md`: replace `Mahalanobis` by `TwoDistance` in the path above.

## Options

| Option | Where | Meaning |
|---|---|---|
| `data.init_args.snr_prior.init_args.start`, `ramp` | `CurRes_TF_study` | first SNR floor; fraction of the training over which it falls to `minimum` |
| `model.init_args.export` | both stages | `best` (lowest `val/loss`) or `last` checkpoint scripted to `model_JIT.pt` |
| `model.init_args.encoder_kwargs` | both stages | passed to `TFEncoder` (`width`, `n_freq`, `n_time`, ...); must agree between parent and child |

## Tests

```bash
cd gwak/train && uv run pytest tests/test_curriculum.py tests/test_stratres.py
```
