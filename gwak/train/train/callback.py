import lightning.pytorch as pl
import torch
import os

class ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    """Saves checkpoints and, at the end of training, scripts one of them to model_JIT.pt.

    export_last = False (default): the checkpoint with the best monitored value, as before.
    export_last = True:            the last checkpoint (needs save_last=True). Use it when the monitored loss is
                                   not comparable between epochs, or when the training schedule is meant to be
                                   run to the end (the SNR curriculum of train/residual.py).
    """

    def __init__(self, *args, export_last: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.export_last = export_last

    def on_train_end(self, trainer, pl_module):
        torch.cuda.empty_cache()

        path = self.best_model_path
        if self.export_last:
            if not self.last_model_path:
                raise RuntimeError("export_last needs save_last=True")
            path = self.last_model_path

        module = pl_module.__class__.load_from_checkpoint(
            path,
            **pl_module.hparams
        )

        module.model.eval()

        trace = torch.jit.script(module.model.to("cpu"))
        save_dir = trainer.logger.log_dir or trainer.logger.save_dir

        with open(os.path.join(save_dir, "model_JIT.pt"), "wb") as f:
            torch.jit.save(trace, f)

class ValidationCallback(pl.Callback):
    def __init__(self):
        self.global_validation_step = 0

    def on_validation_batch_end(
        self, 
        trainer, 
        pl_module, 
        outputs, 
        batch, 
        batch_idx, 
    ):

        # Store it in the trainer (or another accessible place)
        trainer.global_validation_step = self.global_validation_step

        # Increment global validation step
        self.global_validation_step += 1
        
