import logging
import wandb
from lightning.pytorch.cli import LightningCLI


class GwakMetricCLI(LightningCLI):
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        finally:
            if wandb.run is not None:
                wandb.finish()

def cli_main(args=None):

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    logger.info('Started')

    cli = GwakMetricCLI(
        save_config_kwargs={'overwrite': True},
        args=args
    )


if __name__ == '__main__':
    cli_main()