import h5py
import logging
import argparse
import numpy as np
from math import ceil, floor
from pathlib import Path
from typing import Callable, List, Optional, Union

import wandb
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, IterableDataset, DataLoader
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import random_split

import ml4gw
from ml4gw.dataloading import Hdf5TimeSeriesDataset
from ml4gw.transforms import SpectralDensity, Whiten, SnrRescaler, SnrRescaler_Online
from ml4gw.gw import compute_observed_strain, get_ifo_geometry, compute_network_snr

from torch.distributions.uniform import Uniform
from torch.distributions import TransformedDistribution, Distribution
from ml4gw.distributions import Cosine, PowerLaw, LogNormal, LogUniform
from ml4gw.waveforms import GenerateString
from trainer.prior import FakeGlitchPrior
from abc import ABC
import copy
import sys

import threading
from queue import Queue
import time

from typing import Union

from scipy import signal
from transforms import TorchBandpassFIR, hrrs_value, CCSN_Injector, load_h5_as_dict
from transforms import get_column_indices
from machinery.loggers import gwak_logger, Pathfinder
from machinery import gwak_data_dir, gwak_dir, gwak_output_dir
 
def get_filt_coeffs(freq_low, freq_high, sample_rate, output="ba", order=3):
    coeffs = []
    for Wn in zip(freq_low, freq_high):
        coeff = signal.butter(
            order, Wn, btype="bandpass", fs=sample_rate, output=output
        )
        coeffs.append(coeff)
    return coeffs


class EmbeddingLoader(pl.LightningDataModule):
    def __init__(
        self,
        ifo,
        data_ver,
        model_version,
        val_split=0.2,
        batch_size=32,
        num_workers=0
    ):
        super().__init__()

        # self.embedding_path = Path(embedding_path)

        self.ifo = ifo
        self.data_ver = data_ver
        self.model_version = model_version
        self.val_split = val_split
        self.batch_size = batch_size
        self.num_workers = num_workers


    def setup(self, stage=None):


        trainer_module = self.trainer.lightning_module
        feature_mode = trainer_module.feature_mode
        data_cols = get_column_indices(feature_mode)
        feature_dir = gwak_output_dir(
            f"data/{self.ifo}/{self.data_ver}/{self.model_version}_corr21/noise"
        )

        self.embedding_path = feature_dir("embeddings.npy")
        self.features_path = feature_dir("correlations.npy")
        self.labels_path = feature_dir("correlations.npy")

        if trainer_module.feats_mode == "embedding":

            inputs = torch.as_tensor(
                np.load(self.embedding_path, mmap_mode="r"),
                dtype=torch.float32
            )
            contexts = torch.as_tensor(
                np.load(self.features_path, mmap_mode="r")[:, data_cols],
                dtype=torch.float32
            )
        else:
            inputs = torch.as_tensor(
                np.load(self.features_path, mmap_mode="r")[:, data_cols],
                dtype=torch.float32
            )
            contexts = torch.as_tensor(
                np.load(self.embedding_path, mmap_mode="r"),
                dtype=torch.float32
            )


        assert len(inputs) == len(contexts), "x and c must have the same number of samples"
        dataset = TensorDataset(inputs, contexts)
        self.inputs_mean = inputs.mean(0)
        self.inputs_std = inputs.std(0).clamp(min=1e-8)
        self.contexts_mean = contexts.mean(0)
        self.contexts_std = contexts.std(0).clamp(min=1e-8)

        if self.features_path and self.features_path.exists():
            pass
        elif self.labels_path and self.labels_path.exists():
            self.features_mean = torch.zeros(1)
            self.features_std = torch.ones(1)
            labels = torch.from_numpy(np.load(self.labels_path), dtype=torch.float32)
            assert len(embd) == len(labels), "x and l must have the same number of samples"
            dataset = TensorDataset(embd, labels)
        else:
            self.features_mean = torch.zeros(1)
            self.features_std = torch.ones(1)
            dataset = TensorDataset(embd)

        val_size = int(len(dataset) * self.val_split)
        train_size = len(dataset) - val_size
        self.train_dataset, self.val_dataset = random_split(dataset, [train_size, val_size])

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

    def test_dataloader(self):
        return None


class CleanGlitchPairedDataset(torch.utils.data.IterableDataset):
    def __init__(self, clean_ds, glitch_ds):
        self.clean_ds = clean_ds
        self.glitch_ds = glitch_ds

    def __len__(self):
        return len(self.clean_ds)

    def __iter__(self):
        if self.glitch_ds is None:
            for clean_x in iter(self.clean_ds):
                yield clean_x, None
        else:
            for clean_x, glitch_x in zip(iter(self.clean_ds), iter(self.glitch_ds)):
                yield clean_x, glitch_x


class TimeSlidesDataloader(pl.LightningDataModule):

    def __init__(
        self,
        data_dir: Path,
        sample_rate: int,
        kernel_length: float, # how many data points
        psd_length: int, # for whitening
        fduration: int,
        fftlength: int,
        batch_size: int,
        batches_per_epoch: int,
        num_workers: int,
        glitch_root: Path,
        data_saving_file: Path = None,
        ifos: str = 'HL'
    ):
        super().__init__()
        self.train_fnames, self.val_fnames, self.test_fnames = self.train_val_test_split(data_dir)
        self.sample_rate = sample_rate
        self.kernel_length = kernel_length
        self.psd_length = psd_length
        self.fduration = fduration
        self.fftlength = fftlength
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch
        self.num_workers = num_workers
        self.glitch_root = glitch_root
        self.data_saving_file = data_saving_file
        if type(ifos) == list:
            self.ifos = ifos
        else:
            self.ifos = [f'{ifo}1' for ifo in ifos]
            if self.ifos not in [['H1', 'L1'], ['H1', 'V1'], ['L1', 'V1'], ['H1', 'L1', 'V1']]:
                print(f"Unrecognized ifo configuration {self.ifos}, please specify a valid one")
                sys.exit(1)
        if self.data_saving_file is not None:
            Path(self.data_saving_file.parents[0]).mkdir(parents=True, exist_ok=True)
            self.data_group = h5py.File(self.data_saving_file, "w")

        self._logger = self.get_logger()

        bandpass = TorchBandpassFIR(
            highpass=30,
            lowpass=2047,
            sample_rate=self.sample_rate
        )

        whitener = Whiten(
            self.fduration,
            self.sample_rate,
            highpass = 30,
        )

        spectral_density = SpectralDensity(self.sample_rate, self.fftlength, average='median')
        self.bandpass = bandpass.to('cuda') if torch.cuda.is_available() else bandpass
        self.whitener = whitener.to('cuda') if torch.cuda.is_available() else whitener
        self.spectral_density = spectral_density.to('cuda') if torch.cuda.is_available() else spectral_density

    def train_val_test_split(self, data_dir, val_split=0.1, test_split=0.1):
        all_files = list(Path(data_dir).glob('*.h5')) + list(Path(data_dir).glob('*.hdf5'))
        all_files = sorted(all_files)
        n_all_files = len(all_files)
        # adding handling for the case where data_dir has subdirs for train/test/val
        if n_all_files == 0:
            subdirs = list(Path(data_dir).glob('*'))
            train, test, val = None, None, None
            for subdir in subdirs:
                subdir_files = list(subdir.glob('*.h5')) + list(subdir.glob('*.hdf5'))
                if subdir.stem == 'train':
                    train = subdir_files
                elif subdir.stem == 'test':
                    test = subdir_files
                elif subdir.stem == 'val':
                    val = subdir_files
            if train is None:
                print("You passed a directory with no h5 files and no train/ subdir!")
                sys.exit(1)
            elif test is None and val is None:
                print("You passed a directory with no test/ or val/ subdir!")
                sys.exit(1)
            elif test is None and val is not None:
                print("You passed a directory with a val/ directory but no test/, setting test set = val set")
                test = val
            elif test is not None and val is None:
                print("You passed a directory with a test/ directory but no val/, setting val set = test set")
                val = test
            return train, val, test
        else:
            n_train_files = int(n_all_files * (1 - val_split - test_split))
            n_val_files = int(n_all_files * val_split)
            return all_files[:n_train_files], all_files[n_train_files:n_train_files+n_val_files], all_files[n_train_files+n_val_files:]

    def make_dataset(self, fnames, coincident, mode):
        return Hdf5TimeSeriesDataset(
            fnames,
            channels=self.ifos,
            kernel_length=self.kernel_length,
            fduration=self.fduration,
            psd_length=self.psd_length,
            sample_rate=self.sample_rate,
            batch_size=self.batch_size,
            batches_per_epoch=self.batches_per_epoch,
            coincident=coincident,
            mode=mode,
            glitch_root=self.glitch_root,
            ifos=self.ifos,
        )

    def setup(self, stage=None):
        if stage in ("fit", None):

            train_clean_dataset = self. make_dataset(
                self.train_fnames,
                coincident=False,
                mode="clean"
            )

            val_clean_dataset = self. make_dataset(
                self.val_fnames,
                coincident=False,
                mode="clean"
            )

            train_glitch_dataset = self. make_dataset(
                self.train_fnames,
                coincident=True,
                mode="glitch"
            )

            val_glitch_dataset = self. make_dataset(
                self.val_fnames,
                coincident=True,
                mode="glitch"
            )

            # Wrap both datasets in the paired dataset
            self.train_paired_dataset = CleanGlitchPairedDataset(
                train_clean_dataset,
                train_glitch_dataset
            )

            self.val_paired_dataset = CleanGlitchPairedDataset(
                val_clean_dataset,
                val_glitch_dataset
            )

        if stage == "test":
            test_clean_dataset = self. make_dataset(
                self.test_fnames,
                coincident=False,
                mode="clean"
            )

            test_glitch_dataset = self. make_dataset(
                self.test_fnames,
                coincident=True,
                mode="glitch"
            )

            self.test_paired_dataset = CleanGlitchPairedDataset(
                test_clean_dataset,
                test_glitch_dataset
            )

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.train_paired_dataset, batch_size=None)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val_paired_dataset, batch_size=None)

    def test_dataloader(self):
        return torch.utils.data.DataLoader(self.test_paired_dataset, batch_size=None)

    def get_logger(self):
        logger_name = 'GwakBaseDataloader'
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        return logger

    def whiten(self, batch):

        # split batch into psd data and data to be whitened
        split_size = int((self.kernel_length + self.fduration) * self.sample_rate)
        splits = [batch.size(-1) - split_size, split_size]
        psd_data, batch = torch.split(batch, splits, dim=-1)

        batch = self.bandpass(batch)

        # psd estimator
        # takes tensor of shape (batch_size, num_ifos, psd_length)
        # calculate psds
        psds = self.spectral_density(psd_data.double())

        whitened = self.whitener(batch.double(), psds.double())
        return whitened

    def on_after_batch_transfer(self, batch, dataloader_idx):

        if self.trainer.training or self.trainer.validating or self.trainer.sanity_checking:
            # unpack the batch
            clean_batch, glitch_batch = batch
            # Mix the clean and glitch data
            clean_batch[int(self.batch_size/2):] = glitch_batch[:int(self.batch_size/2)]
            # whiten
            batch = self.whiten(clean_batch)

            if self.trainer.training and (self.data_saving_file is not None):

                step_name = f"Training/Step_{self.trainer.global_step:06d}_BK"
                self.data_group.create_dataset(step_name, data = batch.cpu())

            if self.trainer.validating and (self.data_saving_file is not None):

                step_name = f"Validation/Step_{self.trainer.global_validation_step:06d}_BK"
                self.data_group.create_dataset(step_name, data = batch.cpu())

            return batch

    def generate_waveforms(self, batch_size, parameters=None, ra=None, dec=None):
        pass

    def inject(self, batch, waveforms):
        pass


class GwakBaseDataloader(pl.LightningDataModule):

    def __init__(
        self,
        data_tag: str,
        sample_rate: int,
        kernel_length: float, # how many data points
        psd_length: int, # for whitening
        fduration: int,
        fftlength: int,
        batch_size: int,
        batches_per_epoch: int,
        num_workers: int,
        glitch_root: Path = None,
        data_saving_file: Path = None,
        ifos: str = 'HL',
        remake_cache: bool = False, # whether to remake the glitch cache file for the h5s
        model_mode: Optional[str] = None,
    ):
        super().__init__()
        data_dir = gwak_data_dir(suffix=f"{ifos}/{data_tag}")()
        self.train_fnames, self.val_fnames, self.test_fnames = self.train_val_test_split(data_dir)
        self.sample_rate = sample_rate
        self.kernel_length = kernel_length
        self.psd_length = psd_length
        self.fduration = fduration
        self.fftlength = fftlength
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch
        self.num_workers = num_workers
        self.glitch_root = glitch_root
        self.data_saving_file = data_saving_file
        self.remake_cache = remake_cache
        self.model_mode = model_mode
        if type(ifos) == list:
            self.ifos = ifos
        else:
            self.ifos = [f'{ifo}1' for ifo in ifos]
            if self.ifos not in [['H1', 'L1'], ['H1', 'V1'], ['L1', 'V1'], ['H1', 'L1', 'V1']]:
                print(f"Unrecognized ifo configuration {self.ifos}, please specify a valid one")
                sys.exit(1)
        self.num_ifos = len(self.ifos)
        print("ifos are", self.ifos)
        print("data dir is", data_dir)
        print("Number of ifos are", self.num_ifos)

        if self.data_saving_file is not None:
            Path(self.data_saving_file.parents[0]).mkdir(parents=True, exist_ok=True)
            self.data_group = h5py.File(self.data_saving_file, "w")

        self._logger = self.get_logger()

        # define a config dictionary that we can manipulate downstream for signal-specific kwargs
        # to be used for e.g. additional kwargs for each signal type needed for waveform generation
        self.config = {
            "sample_rate": sample_rate,
            "kernel_length": kernel_length,
            "psd_length": psd_length,
            "fduration": fduration,
            "fftlength": fftlength,
        }
        highpass = 30
        bandpass = TorchBandpassFIR(
            highpass=highpass,
            lowpass=2047,
            sample_rate=self.sample_rate
        )

        whitener = Whiten(
            self.fduration,
            self.sample_rate,
            highpass=highpass,
        )

        spectral_density = SpectralDensity(
            self.sample_rate,
            self.fftlength,
            average='median'
        )

        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        self.device = device
        self.bandpass = bandpass.to(device)
        self.whitener = whitener.to(device)
        self.spectral_density = spectral_density.to(device)

    def train_val_test_split(self, data_dir, val_split=0.1, test_split=0.1):
        all_files = list(Path(data_dir).glob('*.h5')) + list(Path(data_dir).glob('*.hdf5'))
        all_files = sorted(all_files)
        n_all_files = len(all_files)
        # adding handling for the case where data_dir has subdirs for train/test/val
        if n_all_files == 0:
            subdirs = list(Path(data_dir).glob('*'))
            train, test, val = None, None, None
            for subdir in subdirs:
                subdir_files = list(subdir.glob('*.h5')) + list(subdir.glob('*.hdf5'))
                if subdir.stem == 'train':
                    train = subdir_files
                elif subdir.stem == 'test':
                    test = subdir_files
                elif subdir.stem == 'val':
                    val = subdir_files
            if train is None:
                print("You passed a directory with no h5 files and no train/ subdir!")
                sys.exit(1)
            elif test is None and val is None:
                print("You passed a directory with no test/ or val/ subdir!")
                sys.exit(1)
            elif test is None and val is not None:
                print("You passed a directory with a val/ directory but no test/, setting test set = val set")
                test = val
            elif test is not None and val is None:
                print("You passed a directory with a test/ directory but no val/, setting val set = test set")
                val = test
            return train, val, test
        else:
            n_train_files = int(n_all_files * (1 - val_split - test_split))
            n_val_files = int(n_all_files * val_split)
            return all_files[:n_train_files], all_files[n_train_files:n_train_files+n_val_files], all_files[n_train_files+n_val_files:]


    def train_dataloader(self):

        dataset = Hdf5TimeSeriesDataset(
                self.train_fnames,
                channels=self.ifos,
                kernel_length=self.kernel_length,
                fduration=self.fduration,
                psd_length=self.psd_length,
                sample_rate=self.sample_rate,
                batch_size=self.batch_size,
                batches_per_epoch=self.batches_per_epoch,
                coincident=False,
                mode='clean',
                glitch_root=self.glitch_root,
                ifos=self.ifos,
                remake_cache=self.remake_cache
            )
        dataloader = torch.utils.data.DataLoader(
            dataset, num_workers=self.num_workers, pin_memory=False
        )
        return dataloader

    def val_dataloader(self):

        dataset = Hdf5TimeSeriesDataset(
            self.val_fnames,
            channels=self.ifos,
            kernel_length=self.kernel_length,
            fduration=self.fduration,
            psd_length=self.psd_length,
            sample_rate=self.sample_rate,
            batch_size=self.batch_size,
            batches_per_epoch=self.batches_per_epoch,
            coincident=False,
            mode='clean',
            glitch_root=self.glitch_root,
            ifos=self.ifos,
            remake_cache=self.remake_cache
        )
        dataloader = torch.utils.data.DataLoader(
            dataset, num_workers=self.num_workers, pin_memory=False
        )

        return dataloader

    def test_dataloader(self):
        dataset = Hdf5TimeSeriesDataset(
            self.test_fnames,
            channels=self.ifos,
            kernel_length=self.kernel_length,
            fduration=self.fduration,
            psd_length=self.psd_length,
            sample_rate=self.sample_rate,
            batch_size=self.batch_size,
            batches_per_epoch=self.batches_per_epoch,
            coincident=False,
            mode='clean',
            glitch_root=self.glitch_root,
            ifos=self.ifos,
            remake_cache=self.remake_cache
        )
        dataloader = torch.utils.data.DataLoader(
            dataset, num_workers=self.num_workers, pin_memory=False
        )
        return dataloader

    def get_logger(self):
        logger_name = 'GwakBaseDataloader'
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        return logger

    def whiten(self, batch):
        batch_size = batch.shape[0]
        if self.model_mode == "random":
            return torch.randn(
                (batch_size,self.num_ifos,self.sample_rate),
                device=self.device
            )
        # split batch into psd data and data to be whitened
        split_size = int((self.kernel_length + self.fduration) * self.sample_rate)
        splits = [batch.size(-1) - split_size, split_size]
        psd_data, batch = torch.split(batch, splits, dim=-1)

        batch = self.bandpass(batch)

        # psd estimator
        # takes tensor of shape (batch_size, num_ifos, psd_length)
        # calculate psds
        psds = self.spectral_density(psd_data.double())

        whitened = self.whitener(batch.double(), psds.double())
        return whitened

    def on_after_batch_transfer(self, batch, dataloader_idx):

        if self.trainer.training or self.trainer.validating or self.trainer.sanity_checking:
            # unpack the batch
            [batch] = batch
            # inject waveforms; maybe also whiten data preprocess etc..
            batch = self.whiten(batch)
            batch_size = batch.shape[0]
            if self.model_mode == "random":
                label = torch.ones(batch_size)
                return batch, label
            if self.trainer.training and (self.data_saving_file is not None):

                step_name = f"Training/Step_{self.trainer.global_step:06d}_BK"
                self.data_group.create_dataset(step_name, data = batch.cpu())

            if self.trainer.validating and (self.data_saving_file is not None):

                step_name = f"Validation/Step_{self.trainer.global_validation_step:06d}_BK"
                self.data_group.create_dataset(step_name, data = batch.cpu())

            return batch

    def generate_waveforms(self, batch_size, parameters=None, ra=None, dec=None):
        pass

    def inject(self, batch, waveforms):
        pass


class SignalDataloader(GwakBaseDataloader):
    def __init__(
        self,
        signal_classes, # string names of signal class(es) desired
        priors, # priors for each class
        waveforms, # waveforms for each class
        extra_kwargs, # any additional kwargs a particular signal needs to generate waveforms (e.g. ringdown duration)
        cache_dir: Optional[str] = None,
        *args,

        loader_mode: str = "clean",
        fakeGlitch_types: Optional[List[str]] = None, # if we want to specify set of signals for fakeGlitch generation, otherwise use all available
        anneal_snr: bool = False, # whether to anneal the SNR of the generated waveforms (curriculum learning
        snr_prior: Union[TransformedDistribution,Distribution],
        snr_init_factor: float = 1.0, # initial multiplier for SNR if we are annealing it i.e. curriculum learning
        snr_anneal_epochs: float = 10, # number of epochs to anneal SNR over
        rebalance_classes: bool = True, # whether to rebalance the classes (e.g. waveforms with same label but different names)
        whiten: bool = True,   # make whitening optional
        ccsn_on_gpu: bool = False, # simulate CCSN on the GPU instead of with numpy
        **kwargs
    ):

        for name, value in {
            "signal_classes": signal_classes,
            "waveforms": waveforms,
            "priors": priors,
            "extra_kwargs": extra_kwargs,
        }.items():
            if not isinstance(value, list):
                raise TypeError(
                    f"{name} must be a list, got {type(value).__name__}"
                )
        super().__init__(*args, **kwargs)
        self.num_classes = len(signal_classes)
        self.signal_classes = signal_classes
        self.waveforms = waveforms
        self.priors = priors
        self.extra_kwargs = extra_kwargs
        self.loader_mode = loader_mode
        self.anneal_snr = anneal_snr
        self.snr_init_factor = snr_init_factor
        self.snr_anneal_epochs = snr_anneal_epochs
        self.has_glitch = "Glitch" in self.signal_classes
        self.cache_dir = cache_dir
        self.rebalance_classes = rebalance_classes
        self.do_whiten = whiten
        self.ccsn_on_gpu = ccsn_on_gpu
        if ccsn_on_gpu and not torch.cuda.is_available():
            raise RuntimeError("ccsn_on_gpu is set but CUDA is not available")
        self.num_workers = kwargs["num_workers"]

        self.all_signal_labels = {
            "SineGaussian":1,
            "BBH":2,
            "Gaussian":3,
            "Cusp":4,
            "Kink":4,
            "KinkKink":4,
            "WhiteNoiseBurst":5,
            "CCSN":6,
            "Background":7,
            # "Glitch":7,
            # "FakeGlitch":8,
            # "MultiSineGaussian":9
            "Glitch":8,
            "FakeGlitch":9,
            "MultiSineGaussian":10
        }
        self.all_signal_label_names = {
            1:"SineGaussian",
            2:"BBH",
            3:"Gaussian",
            4:"Strings (Cusp/Kink/2Kink)",
            5:"WhiteNoiseBurst",
            6:"CCSN",
            # 7:"Bkg/Glitch",
            # 8:"FakeGlitch",
            # 9:"MultiSineGaussian"
            7: "Background",
            8: "Glitch",
            9: "FakeGlitch",
            10: "MultiSineGaussian"
        }
        # self.noise_type = ["Bkg/Glitch"]
        self.noise_type = ["Glitch", "Background"]
        self.signal_configs = []
        for i in range(len(signal_classes)):
            signal_config = copy.deepcopy(self.config)
            if extra_kwargs[i] is not None:
                signal_config.update(extra_kwargs[i])
            self.signal_configs.append(signal_config)

        # Projection parameters
        self.ra_prior =  Uniform(0, 2*torch.pi)
        self.dec_prior = Cosine(-np.pi/2, torch.pi/2)
        self.phic_prior = Uniform(0, 2 * torch.pi)

        # CCSN second-derivitive waveform data if using
        self.ccsn_dict = load_h5_as_dict(
            chosen_signals=gwak_dir(suffix="gwak/data/configs")("ccsn.yaml"),
            source_file=gwak_dir(suffix="gwak-dlc")("Resampled"),
        )
        self.generate_waveforms_ccsn = CCSN_Injector(
            ifos=self.ifos,
            signals_dict=self.ccsn_dict,
            sample_rate=self.sample_rate,
            sample_duration=0.8,
            buffer_duration=self.kernel_length + self.fduration,
            time_shift=-0.25
        )

        # compute number of events to generate per class per batch
        self.num_per_class = self.num_classes * [self.batch_size//self.num_classes]
        for i in range(self.batch_size % self.num_classes):
            self.num_per_class[i] += 1

        # new computation for when several classes have the same label (e.g. merging strings)
        if self.rebalance_classes:
            uniq, counts = np.unique([self.all_signal_labels[signal_class] for signal_class in self.signal_classes], return_counts=True)
            frac_per_label = 1.0/len(uniq)
            counts_per_label = {}
            for label,ct in zip(uniq,counts):
                frac = 1.0 / ct
                counts_per_label[label] = floor(frac*frac_per_label*self.batch_size)
            self.num_per_class = [counts_per_label[self.all_signal_labels[signal_class]] for signal_class in self.signal_classes]
            if np.sum(self.num_per_class) != self.batch_size:
                if np.sum(self.num_per_class) > self.batch_size:
                    extra = np.sum(self.num_per_class) - self.batch_size
                    for i in range(extra):
                        self.num_per_class[i] -= 1
                else:
                    deficit = self.batch_size - np.sum(self.num_per_class)
                    for i in range(deficit):
                        self.num_per_class[i] += 1

        # make a list of signals we can use for "fake" glitch generation
        # i.e. where we populate one ifo with a signal and the other with nothing
        # use only signals for which waveforms/priors are easy
        if "FakeGlitch" in self.signal_classes:
            fakeGlitch_config = copy.deepcopy(self.config)
            fakeGlitch_config['ringdown_duration'] = 0.9 # need to set this by hand if there are BBHs included in fake glitch set
            self.fakeGlitchMaker = FakeGlitchMaker(config=fakeGlitch_config,signals=fakeGlitch_types)

        self.snr_prior = snr_prior
        highpass = 30
        bandpass = TorchBandpassFIR(
            highpass=highpass,
            lowpass=2047,
            sample_rate=self.sample_rate
        )
        rescaler = SnrRescaler_Online(
            sample_rate = self.sample_rate,
            highpass = highpass
        )
        whitener = Whiten(
            self.fduration,
            self.sample_rate,
            highpass = highpass,
        )

        self.bandpass = bandpass.to('cuda') if torch.cuda.is_available() else bandpass
        self.whitener = whitener.to('cuda') if torch.cuda.is_available() else whitener
        self.rescaler = rescaler.to('cuda') if torch.cuda.is_available() else rescaler

    def get_snr_factor(self,current_epoch):
        f = (1.0/self.snr_init_factor)**(1.0/self.snr_anneal_epochs)
        if current_epoch <= self.snr_anneal_epochs:
            #m = (1.0 - self.snr_init_factor)/self.snr_anneal_epochs
            #snr_factor = m*current_epoch + self.snr_init_factor
            snr_factor = (f**current_epoch)*self.snr_init_factor
        else:
            snr_factor = 1.0
        return snr_factor

    def make_dataset(self, fnames, coincident, mode):
        if mode == "glitch":
            batch_size = self.num_per_class[self.signal_classes.index("Glitch")]
        else:
            batch_size = self.batch_size
        return Hdf5TimeSeriesDataset(
            fnames,
            channels=self.ifos,
            kernel_length=self.kernel_length,
            fduration=self.fduration,
            psd_length=self.psd_length,
            sample_rate=self.sample_rate,
            batch_size=batch_size,
            batches_per_epoch=self.batches_per_epoch,
            coincident=coincident,
            mode=mode,
            glitch_root=self.glitch_root,
            ifos=self.ifos,
            remake_cache=self.remake_cache,
            cache_dir=self.cache_dir,
        )

    def train_dataloader(self):
        train_clean_dataset = self.make_dataset(
            self.train_fnames,
            coincident=False,
            mode=self.loader_mode
        )

        train_glitch_dataset = None
        if self.has_glitch:
            train_glitch_dataset = self.make_dataset(
                self.train_fnames,
                coincident=True,
                mode="glitch"
            )

        train_paired_dataset = CleanGlitchPairedDataset(
            train_clean_dataset,
            train_glitch_dataset
        )

        return torch.utils.data.DataLoader(
            train_paired_dataset,
            batch_size=None,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        val_clean_dataset = self.make_dataset(
            self.val_fnames,
            coincident=False,
            mode=self.loader_mode
        )

        val_glitch_dataset = None
        if self.has_glitch:
            val_glitch_dataset = self.make_dataset(
                self.val_fnames,
                coincident=True,
                mode="glitch"
            )
            
        val_paired_dataset = CleanGlitchPairedDataset(
            val_clean_dataset,
            val_glitch_dataset
        )
        return torch.utils.data.DataLoader(
            val_paired_dataset,
            batch_size=None
        )

    def test_dataloader(self):
        test_clean_dataset = self.make_dataset(
            self.test_fnames,
            coincident=False,
            mode=self.loader_mode
        )
        if self.has_glitch:
            test_glitch_dataset = self.make_dataset(
                self.test_fnames,
                coincident=True,
                mode="glitch"
            )
        else:
            test_glitch_dataset = None
        test_paired_dataset = CleanGlitchPairedDataset(test_clean_dataset,test_glitch_dataset)
        return torch.utils.data.DataLoader(test_paired_dataset, batch_size=None)

    def generate_waveforms(self, batch_size, parameters=None, ras=None, decs=None):
        all_responses = []
        output_params = [] if parameters is None else parameters
        output_ras = [] if ras is None else ras
        output_decs = [] if decs is None else decs
        output_phics = []
        output_hrss_raw = []
        for i, signal_class in enumerate(self.signal_classes):
            if signal_class == 'BBH':
                responses, params, ra, dec, phic, hrss_raw = generate_waveforms_bbh(
                    self.num_per_class[i],
                    self.priors[i],
                    self.waveforms[i],
                    self,
                    self.signal_configs[i],
                    self.ifos,
                    parameters=parameters[i] if parameters is not None else None,
                    ra=ras[i] if ras is not None else None,
                    dec=decs[i] if decs is not None else None
                )
            elif signal_class == "CCSN":
                # the current device, so it also works when each process uses its own GPU
                device = torch.device("cuda", torch.cuda.current_device()) if self.ccsn_on_gpu else None
                responses, dec, phic, hrss_raw = self.generate_waveforms_ccsn(
                    total_counts=self.num_per_class[i],
                    device=device,
                )
                params, ra = None, None
            elif signal_class in ["Background", "Glitch"]:
                responses, params, ra, dec, phic = None, None, None, None, None
                hrss_raw = torch.zeros(self.num_per_class[i])
            elif signal_class == "FakeGlitch":
                responses, params, ra, dec, phic = self.fakeGlitchMaker.generate_waveforms(self.num_per_class[i],self,self.ifos)
                hrss_raw = torch.zeros(self.num_per_class[i])
                for j in range(len(responses)):
                    B, F, T = responses[j].shape
                    # for each waveform randomly select one ifo to be nonzero
                    random_features = torch.randint(0, F, (B,))
                    # Create a mask of zeros, then put 1s in selected ifo for each waveform
                    mask = torch.zeros_like(responses[j])
                    mask[torch.arange(B), random_features, :] = 1.0
                    responses[j] = responses[j] * mask
            else:
                responses, params, ra, dec, phic, hrss_raw = generate_waveforms_standard(
                    self.num_per_class[i],
                    self.priors[i],
                    self.waveforms[i],
                    self,
                    self.signal_configs[i],
                    self.ifos,
                    parameters=parameters[i] if parameters is not None else None,
                    ra=ras[i] if ras is not None else None,
                    dec=decs[i] if decs is not None else None
                )

            all_responses.append(responses)
            if parameters is None:
                output_params.append(params)
            if ras is None:
                output_ras.append(ra)
            if decs is None:
                output_decs.append(dec)
            output_phics.append(phic)
            output_hrss_raw.extend(hrss_raw.detach().cpu().tolist())

        return all_responses, output_params, output_ras, output_decs, output_phics, output_hrss_raw

    def inject(self, batch, waveforms, waveform_class, output_snrs=False):
        # split batch into psd data and data to be whitened
        split_size = int((self.kernel_length + self.fduration) * self.sample_rate)
        splits = [batch.size(-1) - split_size, split_size]
        psd_data, batch = torch.split(batch, splits, dim=-1)

        # psd estimator
        # takes tensor of shape (batch_size, num_ifos, psd_length)
        # calculate psds
        psds = self.spectral_density(psd_data.double())
        if torch.any(torch.isnan(psds)):
            self._logger.info('psds fucked')

        curriculum_factor = self.get_snr_factor(self.trainer.current_epoch) if self.anneal_snr else 1.0
        # Waveform padding
        if waveform_class not in ["Background", "Glitch", "FakeGlitch", "CCSN"]:

            inj_len = waveforms.shape[-1]
            window_len = splits[1]

            # new implementation: center the window of length window_len
            # about the max amplitude point in the signal waveform
            max_channel = torch.max(torch.abs(waveforms),dim=1)[0] # get largest of [H1,L1] for every timestep
            imax = torch.argmax(max_channel,dim=1).cpu().numpy() # get index of largest time value
            waveforms = list(torch.unbind(waveforms,dim=0))
            left = window_len//2
            right = window_len - left

            for i in range(len(waveforms)):
                left_idx = imax[i] - left
                right_idx = imax[i] + right - 1
                left_pad = max(0,-left_idx)
                right_pad = max(0, -((inj_len-1)-right_idx))
                new_left_idx = max(0,left_idx)
                new_right_idx = left_pad + right_idx
                waveforms[i] = F.pad(waveforms[i], (left_pad, right_pad), mode='constant', value=0)[..., new_left_idx:new_right_idx+1].unsqueeze(0)
            waveforms = torch.cat(waveforms,dim=0)

            if torch.any(torch.isnan(waveforms)):
                self._logger.info('centered waveforms fucked')

            target_snrs = curriculum_factor * self.snr_prior.rsample((waveforms.shape[0],)).to(waveforms.device)

            rescaled_waveforms, snrs_scaling = self.rescaler.forward(
                responses=waveforms,
                psds=psds,
                target_snrs=target_snrs
            )

            injected = batch + rescaled_waveforms

        elif waveform_class == "CCSN":

            target_snrs = curriculum_factor * self.snr_prior.rsample((waveforms.shape[0],)).to(waveforms.device)
            rescaled_waveforms, snrs_scaling = self.rescaler.forward(
                responses=waveforms,
                psds=psds,
                target_snrs=target_snrs
            )

            injected = batch + rescaled_waveforms

        else:
            injected = batch

        injected = self.bandpass(injected)

        whitened = self.whitener(injected.double(), psds.double())
        if torch.any(torch.isnan(whitened)):
            self._logger.info('whitened fucked')

        if output_snrs:
            psd_resample_size = 1+injected.shape[-1]//2 if injected.shape[-1] % 2 == 0 else (injected.shape[-1]+1)//2
            #psds_resampled = F.interpolate(psds.double(), size=psd_resample_size, mode='linear', align_corners=False)
            psds_resampled = F.interpolate(psds.double(), size=psd_resample_size, mode='nearest')
            # use same resampling mode ('nearest', default) as the rescaler

            snrs = torch.zeros(len(whitened)).to('cuda' if torch.cuda.is_available() else 'cpu')
            # if waveforms is not None:
            if waveform_class not in ["Background", "Glitch", "FakeGlitch"]:
                snrs = compute_network_snr(rescaled_waveforms, psds_resampled, self.sample_rate, highpass=30)

            if waveform_class in ["Background", "Glitch", "FakeGlitch"]:
                snrs_scaling = torch.zeros(len(whitened)).to('cuda' if torch.cuda.is_available() else 'cpu')

            snrs_scaling = snrs_scaling.squeeze(-1).squeeze(-1)
            return whitened, snrs, snrs_scaling
        else:
            return whitened

    def multiInject(self,waveforms,batch):
        """
        waveforms: whole list of waveforms for each class
        """
        sub_batches = []
        idx_lo = 0
        for i in range(self.num_classes):
            wave_cl = self.signal_classes[i]
            if type(waveforms[i]) == list:
                # multiple waveforms for a given class: relevant for the fake glitch where it uses several classes
                whitened = []
                i1 = idx_lo
                for wf in waveforms[i]:
                    whitened.append(
                        self.inject(
                            batch[i1:i1+wf.shape[0]],
                            wf,
                            wave_cl
                        )
                    )
                    i1 += wf.shape[0]
                whitened = torch.cat(whitened, dim=0)
            else:
                whitened = self.inject(
                    batch[idx_lo:idx_lo+self.num_per_class[i]],
                    waveforms[i],
                    wave_cl
                )
            sub_batches.append(whitened)
            idx_lo += self.num_per_class[i]
            if torch.any(torch.isnan(sub_batches[-1])):
                self._logger.info(f'had a nan batch with class {self.signal_classes[i]}')
        batch = torch.cat(sub_batches)
        return batch

    def multiInject_SNR_hrss(self, waveforms, batch, hrss_raw):
        sub_batches = []
        sub_batches_snr = []
        sub_batches_snr_scaling = []
        idx_lo = 0
        for i in range(self.num_classes):
            wave_cl = self.signal_classes[i]
            if type(waveforms[i]) == list:
                # multiple waveforms for a given class: relevant for the fake glitch where it uses several classes
                whitened = []
                snrs = []
                snr_scaling = []
                i1 = idx_lo
                for wf in waveforms[i]:
                    iw_, isnr_, isnr_scaling_ = self.inject(
                        batch[i1:i1+wf.shape[0]],
                        wf,
                        wave_cl,
                        output_snrs=True,
                    )
                    whitened.append(iw_)
                    snrs.append(isnr_)
                    snr_scaling.append(isnr_scaling_)
                    i1 += wf.shape[0]
                whitened = torch.cat(whitened, dim=0)
                snrs = torch.cat(snrs, dim=0)
                snr_scaling = torch.cat(snr_scaling, dim=0)
            else:
                whitened, snrs, snr_scaling = self.inject(
                    batch[idx_lo:idx_lo+self.num_per_class[i]],
                    waveforms[i],
                    wave_cl,
                    output_snrs=True,
                )
            sub_batches.append(whitened)
            sub_batches_snr.append(snrs)
            sub_batches_snr_scaling.append(snr_scaling)
            idx_lo += self.num_per_class[i]
            if torch.any(torch.isnan(sub_batches[-1])):
                self._logger.info(f'had a nan batch with class {self.signal_classes[i]}')
        batch = torch.cat(sub_batches)
        snrs = torch.cat(sub_batches_snr)
        snr_scaling = torch.cat(sub_batches_snr_scaling)
        hrss_raw = torch.tensor(hrss_raw, device=snr_scaling.device, dtype=snr_scaling.dtype)
        hrss = hrss_raw * snr_scaling
        return batch, snrs, hrss

    def align_params(self, params, ras, decs, phics, perm):
        # Per-class parameters in the order of the permuted batch: entry k of
        # class i belongs to the k-th sample with indexed label i+1.
        aligned = []
        idx_lo = 0
        for i in range(self.num_classes):
            n = self.num_per_class[i]
            order = perm[(perm >= idx_lo) & (perm < idx_lo + n)] - idx_lo
            class_params = dict(params[i]) if isinstance(params[i], dict) else {}
            for name, value in [("ra", ras[i]), ("dec", decs[i]), ("phic", phics[i])]:
                if value is not None:
                    class_params[name] = value
            for name, value in class_params.items():
                value = torch.as_tensor(value)
                # Constant priors give a single value rather than one per sample
                if value.numel() == 1:
                    value = value.flatten().expand(n)
                class_params[name] = value.to(order.device)[order]
            aligned.append(class_params)
            idx_lo += n
        return aligned

    def on_after_batch_transfer(self, batch, dataloader_idx, local_test=False):

        if local_test or self.trainer.training or self.trainer.validating or self.trainer.sanity_checking:
            clean_batch, glitch_batch = batch
            clean_batch = clean_batch.to('cuda' if torch.cuda.is_available() else 'cpu')
            glitch_batch = glitch_batch.to('cuda' if torch.cuda.is_available() else 'cpu') if glitch_batch is not None else glitch_batch

            waveforms, params, ras, decs, phics, hrss_raw = self.generate_waveforms(clean_batch.shape[0])

            for wf in waveforms:
                if wf is None:
                    continue
                if type(wf) == list:
                    for wff in wf:
                        if torch.any(torch.isnan(wff)):
                            self._logger.info('waveforms fucked')
                else:
                    if torch.any(torch.isnan(wf)):
                        self._logger.info('waveforms fucked')
            if torch.any(torch.isnan(clean_batch)):
                self._logger.info('batch fucked')
            # inject waveforms; maybe also whiten data preprocess etc..
            if local_test:
                _clean_batch, _snrs, _hrss = self.multiInject_SNR_hrss(waveforms, clean_batch, hrss_raw)
            else:
                _clean_batch = self.multiInject(waveforms, clean_batch)
            if self.has_glitch:
                glitch_batch = self.inject(glitch_batch, waveforms[self.signal_classes.index("Glitch")], "Glitch")

            while torch.any(torch.isnan(_clean_batch)):
                self._logger.info('batch fucked after inject, regenerating')
                waveforms, params, ras, decs, phics, hrss_raw = self.generate_waveforms(_clean_batch.shape[0])
                if local_test:
                    _clean_batch, _snrs, _hrss = self.multiInject_SNR_hrss(waveforms, clean_batch, hrss_raw)
                else:
                    _clean_batch = self.multiInject(waveforms, clean_batch)


            clean_batch = _clean_batch
            # new labeling scheme
            labels = torch.cat([self.all_signal_labels[c]*torch.ones(self.num_per_class[i]) for i,c in zip(np.arange(self.num_classes),self.signal_classes)])
            indexed_labels = torch.cat([(i+1)*torch.ones(self.num_per_class[i]) for i in range(self.num_classes)])
            labels = labels.to('cuda') if torch.cuda.is_available() else labels

            if "Glitch" in self.signal_classes:
                glitch_mask = (torch.where(indexed_labels == self.signal_classes.index("Glitch")+1))[0]
                #glitch_chunk = glitch_batch[:glitch_mask.shape[0]]
                clean_batch[glitch_mask] = glitch_batch[:glitch_mask.shape[0]]
            perm = torch.randperm(clean_batch.size(0)).to('cuda') if torch.cuda.is_available() else torch.randperm(clean_batch.size(0))
            perm = perm.to('cuda') if torch.cuda.is_available() else perm
            batch = clean_batch[perm]
            if local_test:
                snrs = _snrs[perm]
                hrss = _hrss[perm]
                params = self.align_params(params, ras, decs, phics, perm)
            labels = labels[perm]
            indexed_labels = indexed_labels.to('cuda') if torch.cuda.is_available() else indexed_labels
            indexed_labels = indexed_labels[perm]

        if local_test:
            return batch, indexed_labels, snrs, hrss, params

        if self.trainer.training and (self.data_saving_file is not None):
            # Set a warning that when the global_step exceed 1e6,
            # the data will have duplications.
            # Replace this with a data saving function.
            for i,cls in enumerate(self.signal_classes):
                bk_step = f"Training/Step_{self.trainer.global_step:06d}_BK{cls}"
                inj_step = f"Training/Step_{self.trainer.global_step:06d}_INJ{cls}"
                label_step = f"Training/Step_{self.trainer.global_step:06d}_LABEL{cls}"
                prem_mask = torch.where(indexed_labels == self.signal_classes.index(cls) + 1)

                self.data_group.create_dataset(bk_step, data = batch[prem_mask].cpu())
                self.data_group.create_dataset(label_step, data = labels[prem_mask].cpu())
                if waveforms[i] is not None:
                    self.data_group.create_dataset(inj_step, data = waveforms[i].cpu())

        if self.trainer.validating and (self.data_saving_file is not None):
            for i,cls in enumerate(self.signal_classes):
                bk_step = f"Validation/Step_{self.trainer.global_validation_step:06d}_BK{cls}"
                inj_step = f"Validation/Step_{self.trainer.global_validation_step:06d}_INJ{cls}"
                label_step = f"Validation/Step_{self.trainer.global_validation_step:06d}_LAB{cls}"
                prem_mask = torch.where(indexed_labels == self.signal_classes.index(cls) + 1)

                self.data_group.create_dataset(bk_step, data = batch[prem_mask].cpu())
                self.data_group.create_dataset(label_step, data = labels[prem_mask].cpu())
                if waveforms[i] is not None:
                    self.data_group.create_dataset(inj_step, data = waveforms[i].cpu())

        return batch, labels,


class AugmentationSignalDataloader(SignalDataloader):
    def __init__(
            self,
            ra_prior=None,
            dec_prior=None,
            sky_location_augmentation=True,
            distance_augmentation=False,
            tc_augmentation=False,
            *args,
            **kwargs
        ):
        super().__init__(*args, **kwargs)

        # override default priors if provided
        if ra_prior is not None:
            self.ra_prior = ra_prior
        if dec_prior is not None:
            self.dec_prior = dec_prior

        self.sky_location_augmentation = sky_location_augmentation
        self.distance_augmentation = distance_augmentation
        self.tc_augmentation = tc_augmentation

    def on_after_batch_transfer(self, batch, dataloader_idx):

        if self.trainer.training or self.trainer.validating or self.trainer.sanity_checking:
            # unpack the batch
            [batch] = batch

            # generate waveforms with one set of parameters
            waveforms_aug0, params, ras, decs, phics = self.generate_waveforms(batch.shape[0])

            # resample various parameters depending on augmentation settings
            if self.sky_location_augmentation:
                for i in range(self.num_classes):
                    ras[i] = self.ra_prior.sample((self.num_per_class[i],))
                    decs[i] = self.dec_prior.sample((self.num_per_class[i],))
            if self.distance_augmentation:
                for i in range(self.num_classes):
                    params[i]['distance'] = self.priors[i].sample(self.num_per_class[i])['distance']
            if self.tc_augmentation:
                pass # not sure what this one is meant to be, but it wasn't implemented yet

            # generate another set of waveforms with augmented parameters
            waveforms_aug1, _, _, _, _ = self.generate_waveforms(batch.shape[0], parameters=params, ras=ras, decs=decs)

            # inject waveforms; maybe also whiten data preprocess etc..

            batch_aug0 = self.multiInject(batch, waveforms_aug0)
            batch_aug1 = self.multiInject(batch, waveforms_aug1)
            batch = torch.stack([batch_aug0, batch_aug1])
            labels = torch.cat([(i+1)*torch.ones(self.num_per_class[i]) for i in range(self.num_classes)])
            labels = labels.to('cuda') if torch.cuda.is_available() else labels

            if self.trainer.training and (self.data_saving_file is not None):

                # Set a warning that when the global_step exceed 1e6,
                # the data will have duplications.
                # Replace this with a data saving function.
                bk_step = f"Training/Step_{self.trainer.global_step:06d}_BK"
                inj_step = f"Training/Step_{self.trainer.global_step:06d}_INJ"
                label_step = f"Training/Step_{self.trainer.global_step:06d}_LABEL"

                self.data_group.create_dataset(bk_step, data = batch.cpu())
                self.data_group.create_dataset(inj_step, data = waveforms.cpu())
                self.data_group.create_dataset(label_step, data = labels.cpu())

            if self.trainer.validating and (self.data_saving_file is not None):

                bk_step = f"Validation/Step_{self.trainer.global_validation_step:06d}_BK"
                inj_step = f"Validation/Step_{self.trainer.global_validation_step:06d}_INJ"
                label_step = f"Validation/Step_{self.trainer.global_validation_step:06d}_LAB"

                self.data_group.create_dataset(bk_step, data = batch.cpu())
                self.data_group.create_dataset(inj_step, data = waveforms.cpu())
                self.data_group.create_dataset(label_step, data = labels.cpu())

            return batch, labels


def generate_waveforms_standard(
    batch_size,
    prior,
    waveform,
    loader,
    config,
    ifos,
    parameters=None,
    ra=None,
    dec=None
):
    # get detector orientations
    tensors, vertices = get_ifo_geometry(*ifos)

    # sample from prior and generate waveforms
    if parameters is None:
        # The type control of this sampling isn't working correctly
        # Check the type with KinkkinkBBC f_high = Conston(2048)
        parameters = prior.sample(batch_size) # dict[str, torch.tensor]
    if ra is None:
        ra = loader.ra_prior.sample((batch_size,))
    if dec is None:
        dec = loader.dec_prior.sample((batch_size,))
    phic = loader.phic_prior.sample((batch_size,))

    cross, plus = waveform(**parameters)
    hrss = hrrs_value(plus, cross, dt=1.0/config['sample_rate'])

    # compute detector responses
    responses = compute_observed_strain(
        dec,
        phic,
        ra,
        tensors,
        vertices,
        config['sample_rate'],
        cross=cross.float(),
        plus=plus.float()
    )
    responses = responses.to('cuda') if torch.cuda.is_available() else responses

    return responses, parameters, ra, dec, phic, hrss

def generate_waveforms_bbh(
    batch_size,
    prior,
    waveform,
    loader,
    config,
    ifos,
    parameters=None,
    ra=None,
    dec=None
):
    # get detector orientations
    tensors, vertices = get_ifo_geometry(*ifos)

    if parameters is None:
        # sample from prior and generate waveforms
        parameters = prior.sample(batch_size) # dict[str, torch.tensor]
    if ra is None:
        ra = loader.ra_prior.sample((batch_size,))
    if dec is None:
        dec = loader.dec_prior.sample((batch_size,))

    cross, plus = waveform(**parameters)
    cross, plus = torch.fft.irfft(cross), torch.fft.irfft(plus)
    # Normalization
    cross *= config['sample_rate']
    plus *= config['sample_rate']

    # roll the waveforms to join
    # the coalescence and ringdown
    ringdown_size = int(config['ringdown_duration'] * config['sample_rate'])
    cross = torch.roll(cross, -ringdown_size, dims=-1)
    plus = torch.roll(plus, -ringdown_size, dims=-1)
    hrss = hrrs_value(plus,cross)

    # compute detector responses
    responses = compute_observed_strain(
        # parameters['dec'],
        dec,
        parameters['phic'], # psi
        # parameters['ra'],
        ra,
        tensors,
        vertices,
        config['sample_rate'],
        cross=cross.float(),
        plus=plus.float()
    )
    responses = responses.to('cuda') if torch.cuda.is_available() else responses

    return responses, parameters, ra, dec, parameters['phic'], hrss


from ml4gw.waveforms import MultiSineGaussian, IMRPhenomPv2, Gaussian, GenerateString, WhiteNoiseBurst
class FakeGlitchWaveform:
    def __init__(self,config,selected_signals=None):
        sample_rate = config['sample_rate']
        duration = config['fduration'] + config['kernel_length']
        all_wfs = {
            "MultiSineGaussian":MultiSineGaussian(sample_rate=sample_rate,duration=duration),
            "BBH":IMRPhenomPv2(),
            "Gaussian":Gaussian(sample_rate=sample_rate,duration=duration),
            "Cusp":GenerateString(sample_rate=sample_rate),
            "Kink":GenerateString(sample_rate=sample_rate),
            "Kinkkink":GenerateString(sample_rate=sample_rate),
            "WhiteNoiseBurst":WhiteNoiseBurst(sample_rate=sample_rate,duration=duration),
            "CCSN":WhiteNoiseBurst(sample_rate=sample_rate,duration=duration) # dummy value, not used for CCSN. we use Andy's custom implementation
        }
        if selected_signals is None:
            self.selected_signals = all_wfs.keys()
        else:
            self.selected_signals = selected_signals
        self.waveforms = {}
        for s in self.selected_signals:
            self.waveforms[s] = all_wfs[s]

class FakeGlitchMaker:
    def __init__(self, config, signals):
        self.prior = FakeGlitchPrior(selected_signals=signals)
        self.waveform = FakeGlitchWaveform(config,selected_signals=signals)
        self.config = config
        self.signals = self.prior.selected_signals

    def generate_waveforms(self,batch_size,loader,ifos):
        num_per = self.prior.num_per_signal(batch_size)
        all_responses = []
        all_params = []
        all_ras = []
        all_decs = []
        all_phics = []
        for i in range(len(self.signals)):
            signal_class = self.signals[i]
            num = num_per[i]
            prior = self.prior.selected_priors[signal_class]
            waveform = self.waveform.waveforms[signal_class]
            if signal_class == 'BBH':
                responses, params, ra, dec, phic = generate_waveforms_bbh(
                    num,
                    prior,
                    waveform,
                    loader,
                    self.config,
                    ifos,
                    parameters=None,
                    ra=None,
                    dec=None
                )
            elif signal_class == "CCSN":
                responses, dec, phic = loader.generate_waveforms_ccsn(
                    total_counts=num
                )
                params, ra = None, None
            else:
                responses, params, ra, dec, phic, _ = generate_waveforms_standard(
                    num,
                    prior,
                    waveform,
                    loader,
                    self.config,
                    ifos,
                    parameters=None,
                    ra=None,
                    dec=None
                )
            all_responses.append(responses)
            all_params.append(params)
            all_ras.append(ra)
            all_decs.append(dec)
            all_phics.append(phic)
        return all_responses, all_params, all_ras, all_decs, all_phics

class GenericDataModule(pl.LightningDataModule):

    def __init__(
        self,
        batch_size=512,
        num_workers=4,
        pin_memory=False,
        **kwargs
    ):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.loader_kwargs = {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory
        }

class OfflineLIGOData(GenericDataModule):
    def __init__(
        self,
        signal_classes,
        chunk_size=10_000,
        data_dir=None,
        ifos=None,
        glitch_root=None,
        sample_rate:int=4096,
        kernel_length:float=1.0,
        psd_length:float=64,
        fduration:float=1,
        fftlength:float=2,
        data_saving_file:Optional[str]=None,
        **kwargs):

        super().__init__(**kwargs)
        self.signal_classes = signal_classes
        self.chunk_size = chunk_size
        self.data_dir = data_dir # not used, but snakemake complains about needing it since default loader uses it
        self.ifos = ifos # same story
        self.glitch_root = glitch_root # same story

        # self.data_dir = "/n/holystore01/LABS/iaifi_lab/Lab/sambt/LIGO/O4_MDC_background/offline_dataset_v2/"
        # self.data_dir = "/fred/oz016/Andy/Data/gwak/HL_offline_dataset/"
        self.train_files = [
            self.data_dir + "/dataset_train_HL_PowerLaw-3_4-50.h5"
        ]
        self.val_files = [
            self.data_dir + "/dataset_train_HL_PowerLaw-3_4-50.h5"
        ]
        self.test_files = [
            self.data_dir + "/dataset_train_HL_PowerLaw-3_4-50.h5"
        ]
        self.all_signal_label_names = {i:c for i,c in enumerate(self.signal_classes)}

    def train_dataloader(self):

        dataset = HDF5FullLoader(
            self.train_files,
            self.signal_classes,
            subset_size=self.chunk_size,
            seed=1683
        )
        loader = DataLoader(
            dataset,
            persistent_workers=True,
            **self.loader_kwargs
        )

        return loader

    def val_dataloader(self):

        dataset = HDF5FullLoader(
            self.val_files,
            self.signal_classes,
            subset_size=self.chunk_size,
            seed=1683
        )
        loader = DataLoader(
            dataset,
            persistent_workers=True,
            **self.loader_kwargs
        )

        return loader

    def test_dataloader(self):

        dataset = HDF5FullLoader(
            self.test_files,
            self.signal_classes,
            subset_size=self.chunk_size,
            seed=1683
        )
        loader = DataLoader(
            dataset,
            persistent_workers=True,
            **self.loader_kwargs
        )

        return loader

class HDF5FullLoader(IterableDataset):
    def __init__(
        self,
        file_paths,
        signal_classes,
        subset_size=10000,
        seed=23234,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.file_paths = file_paths
        self.signal_classes = signal_classes
        self.subset_size = subset_size
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.num_per_class_per_file = int(subset_size / (len(self.signal_classes) * len(self.file_paths)))


        # Map the full dataset structure
        self.total_size = 0

        for f in file_paths:
            with h5py.File(f, "r") as fcurr:
                for isig, sig_class in enumerate(signal_classes):
                    key = f"{sig_class}_data"
                    size = fcurr[key].shape[0]
                    self.total_size += size

        # Current batch tracking
        self.current_data = None
        self.current_labels = None
        self.current_index = 0


        # Load the first batch
        self._load_next_batch()

    def _load_next_batch(self):
        """Load a new batch of data"""
        data_list = []
        labels_list = []

        for f in self.file_paths:
            with h5py.File(f, "r") as fcurr:
                for isig, sig_class in enumerate(self.signal_classes):
                    key = f"{sig_class}_data"
                    size = fcurr[key].shape[0]
                    # Randomly select indices for this class
                    # indices = np.sort(self.rng.choice(size, self.num_per_class_per_file, replace=False))
                    n = min(size, self.num_per_class_per_file)
                    indices = np.sort(self.rng.choice(size, n, replace=False))
                    data_list.append(fcurr[key][indices])
                    labels_list.append(isig * np.ones(n, dtype=int))

        data = np.concatenate(data_list, axis=0)
        labels = np.concatenate(labels_list, axis=0)
        
        # Shuffle the loaded subset
        shuf = self.rng.permutation(len(data))
        data = data[shuf]
        labels = labels[shuf]

        # Convert to torch tensors
        self.current_data = torch.tensor(data, dtype=torch.float32)
        self.current_labels = torch.tensor(labels, dtype=torch.int32)
        self.current_index = 0
        # print(f"Loaded new data batch with {len(self.current_data)} samples")

    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self.current_data is None or self.current_index >= len(self.current_data):
            # Load the next batch
            self._load_next_batch()
            
        item = self.current_data[self.current_index], self.current_labels[self.current_index]
        self.current_index += 1
        return item
    
    def __len__(self):
        # Return the total size of all data
        return self.total_size
