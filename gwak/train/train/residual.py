"""SupCon parent + residual child on a time-frequency encoder (train/tf_encoder.py).

Two stages, each a normal ``cli.py fit`` run:

  stage: parent  SupCon on the class labels over two augmented views of every event.
  stage: res     Residual child, initialised from the parent (``init_from`` = the parent's model_JIT.pt). The class
                 centroids mu_y of the parent embedding are measured on the first ``n_centroid_batches`` training
                 batches (no optimisation in those steps) and frozen. The loss acts on the residual r = z - mu_y:
                 NT-Xent between the two views of an event + lam_sigreg * SIGReg(r). With the class means removed, the
                 child has to organise what is left: the variation inside a class.

The child is meant to be trained with an SNR-aware prior, ``data.init_args.snr_prior``:

  trainer.prior.StratifiedPowerLaw   every SNR bin with the same probability            (configs/StratRes_TF_gwak.yaml)
  trainer.prior.CurriculumPowerLaw   loud injections first: the lowest SNR drawn falls from ``start`` to ``minimum``
                                     over the first ``ramp`` of training                 (configs/CurRes_TF_study.yaml)

The centroids are measured with the prior's shaping switched off, i.e. on the SNR distribution the parent was trained
on. The curriculum is also switched off during validation, so val/loss is measured on the same SNR distribution in every
epoch. With a curriculum the training loss rises while the floor falls, so the model to export is the last checkpoint,
not the best one: ``export: last``.

``self.model`` is what ``train.callback.ModelCheckpoint`` scripts and saves as model_JIT.pt, and what
``precompute_embeddings.py`` / ``combine_models.py`` load: the encoder for the parent, and for the child with
``join_parent`` the concatenation [parent ; child] (2 * d_output wide, parent frozen). The centroids need the label, so
they are used in training only.

Views: joint circular shift over the whole kernel, relative L1 shift, sign flips, H1/L1 swap and additive noise
(``tf_encoder.augment``).
"""
import copy
from typing import Optional, Sequence

import lightning.pytorch as pl
import torch
import torch.nn.functional as F

from trainer import SupervisedSimCLRLoss, sigreg_loss
from train.tf_encoder import JoinedTFEncoder, TFEncoder, augment

STAGES = ("parent", "res")
DEFAULT_TEMPERATURE = {"parent": 0.1, "res": 0.5}


def load_encoder_weights(encoder: TFEncoder, path: str):
    """weights from the model_JIT.pt of a parent stage, or from a state dict of the reference implementation (.pt)"""
    try:
        sd = torch.jit.load(path, map_location="cpu").state_dict()
    except RuntimeError:
        return encoder.load_study_state_dict(torch.load(path, map_location="cpu"))
    encoder.load_state_dict(sd)
    return encoder


class ResidualSupCon(pl.LightningModule):
    def __init__(
        self,
        num_ifos: int = 2,
        d_output: int = 64,                     # width of one encoder; the child with join_parent exports 2 * d_output
        stage: str = "parent",
        # Should named as parent model
        init_from: Optional[str] = None,        # parent model_JIT.pt (required for stage res)
        join_parent: bool = True,               # stage res: export [parent ; child] instead of the child alone
        max_label: int = 16,                    # size of the centroid table (SignalDataloader labels are 1..10)
        temperature: Optional[float] = None,    # null: 0.1 for the parent, 0.5 for the child
        lam_sigreg: float = 5.0,
        n_slices: int = 256,
        n_centroid_batches: int = 40,
        max_shift: int = 2048,
        max_ifo_shift: int = 41,
        aug_noise: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        pct_start: float = 0.05,
        encoder_kwargs: Optional[dict] = None,  # passed to TFEncoder (width, n_freq, n_time, ...)
        export: str = "best",                   # checkpoint scripted to model_JIT.pt: "best" val/loss or "last"
    ):
        init_args = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage}")
        if export not in ("best", "last"):
            raise ValueError(f"export must be 'best' or 'last', got {export}")
        # The arguments themselves: under LightningCLI some Lightning versions make a bare save_hyperparameters() store
        # class_path / init_args, and load_from_checkpoint(**hparams) in train.callback.ModelCheckpoint then rebuilds
        # the module with default arguments.
        self.save_hyperparameters(init_args)
        self.stage = stage
        self.d_output = d_output
        self.lam_sigreg = lam_sigreg
        self.n_slices = n_slices
        self.n_centroid_batches = n_centroid_batches
        self.max_shift = max_shift
        self.max_ifo_shift = max_ifo_shift
        self.aug_noise = aug_noise
        self.lr = lr
        self.weight_decay = weight_decay
        self.pct_start = pct_start
        self.export = export
        temperature = DEFAULT_TEMPERATURE[stage] if temperature is None else temperature

        self.loss_function = SupervisedSimCLRLoss(
            temperature=temperature,
            contrast_mode="all",
            base_temperature=temperature
        )

        encoder = TFEncoder(
            num_ifos=num_ifos,
            emb_dim=d_output,
            **(encoder_kwargs or {}),
        )

        self.model = encoder
        if stage == "res":
            if init_from is None:
                raise ValueError("stage res needs init_from (the parent model_JIT.pt)")
            load_encoder_weights(encoder, init_from)
            if join_parent:
                self.model = JoinedTFEncoder(
                    copy.deepcopy(encoder),
                    encoder
                )
            self.register_buffer("mu", torch.zeros(max_label, d_output))
            self.register_buffer("mu_n", torch.zeros(max_label))
            self.register_buffer("mu_ready", torch.zeros((), dtype=torch.bool))
        self._n_centroid = 0

    @property
    def encoder(self) -> TFEncoder:
        """the encoder being trained"""
        return self.model.child if isinstance(self.model, JoinedTFEncoder) else self.model

    @property
    def embedding_dim(self) -> int:
        """width of the exported embedding"""
        return self.model.emb_dim

    # ---------------------------------------------------------------- batches
    def _views(self, x):
        x = x.float()
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, unbiased=False, keepdim=True) + 1e-9)
        a = augment(x, self.max_shift, self.max_ifo_shift, self.aug_noise)
        b = augment(x, self.max_shift, self.max_ifo_shift, self.aug_noise)
        return torch.cat([a, b])

    @torch.no_grad()
    def _accumulate_centroids(self, x, labels):
        was = self.encoder.training
        self.encoder.eval()
        z = self.encoder(x).float()
        self.encoder.train(was)
        self.mu.index_add_(0, labels, z)
        self.mu_n.index_add_(0, labels, torch.ones_like(labels, dtype=self.mu_n.dtype))

    # ---------------------------------------------------------------- SNR prior of the dataloader
    @property
    def _snr_prior(self):
        return getattr(getattr(self.trainer, "datamodule", None), "snr_prior", None)

    def _stratify_snr(self, on: bool):
        """switch the SNR shaping of the dataloader's prior, if it has one: the stratification of
        trainer.prior.StratifiedPowerLaw, the curriculum of trainer.prior.CurriculumPowerLaw"""
        prior = self._snr_prior
        for flag in ("stratified", "curriculum"):
            if hasattr(prior, flag):
                setattr(prior, flag, on)

    def _advance_curriculum(self):
        """tell a curriculum prior how far the training is: 0 at the first optimiser step, 1 at the last"""
        prior = self._snr_prior
        if hasattr(prior, "progress"):
            total = max(1, int(self.trainer.estimated_stepping_batches))
            prior.progress = min(1.0, self.trainer.global_step / total)

    def _loss(self, x, labels, log_prefix):
        n = len(x)
        z = self.encoder(self._views(x)).float()
        if self.stage == "parent":
            u = F.normalize(z, dim=1)
            loss = self.loss_function(torch.stack([u[:n], u[n:]], 1), labels=labels)
            parts = {"supcon": loss}
        else:
            r = z - self.mu[torch.cat([labels, labels])]
            u = F.normalize(r, dim=1)
            l_con = self.loss_function(torch.stack([u[:n], u[n:]], 1))        # positives: the two views of an event
            l_sig = sigreg_loss(r, n_slices=self.n_slices)
            loss = l_con + self.lam_sigreg * l_sig
            parts = {"ntxent": l_con, "sigreg": l_sig}
        self.log(f"{log_prefix}/loss", loss, sync_dist=True, prog_bar=True)
        for k, v in parts.items():
            self.log(f"{log_prefix}/{k}", v, sync_dist=True)
        return loss

    # ---------------------------------------------------------------- lightning hooks
    def on_train_start(self):
        if self.stage == "res" and not bool(self.mu_ready):
            self._stratify_snr(False)

    def training_step(self, batch, batch_idx):
        x, labels = batch[0], batch[1].long()
        if self.stage == "res" and not bool(self.mu_ready):
            self._accumulate_centroids(x, labels)
            self._n_centroid += 1
            if self._n_centroid >= self.n_centroid_batches:
                seen = self.mu_n > 0
                self.mu[seen] /= self.mu_n[seen].unsqueeze(1)
                self.mu_ready.fill_(True)
                self._stratify_snr(True)
            return None                          # no optimisation while the centroids are measured
        return self._loss(x, labels, "train")

    def on_train_batch_start(self, batch, batch_idx):
        # Lightning has already moved this batch to the device, and the dataloader injects there
        # (on_after_batch_transfer), so the floor set here applies from the next batch on: one step late, out of
        # thousands.
        self._advance_curriculum()

    def on_validation_start(self):
        # validate on the plain power law: a curriculum would make val/loss depend on the epoch
        prior = self._snr_prior
        self._curriculum_was = getattr(prior, "curriculum", None)
        if self._curriculum_was is not None:
            prior.curriculum = False

    def on_validation_end(self):
        if getattr(self, "_curriculum_was", None) is not None:
            self._snr_prior.curriculum = self._curriculum_was

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        return self._loss(batch[0], batch[1].long(), "val")

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, self.lr,
            total_steps=int(self.trainer.estimated_stepping_batches),
            pct_start=self.pct_start
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": sched,
                "interval": "step",
                "frequency": 1
            }
        }

    def configure_callbacks(self) -> Sequence[pl.Callback]:
        from train.callback import ModelCheckpoint
        return [ModelCheckpoint(
            monitor="val/loss",
            save_last=True,
            auto_insert_metric_name=False,
            export_last=self.export == "last",
        )]
