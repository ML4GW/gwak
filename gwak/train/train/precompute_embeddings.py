import yaml
import argparse
import numpy as np
from pathlib import Path
import h5py

import torch

from ml4gw.distributions import PowerLaw
from ml4gw.waveforms import (
    SineGaussian,
    IMRPhenomPv2,
    Gaussian,
    GenerateString,
    WhiteNoiseBurst
)

from train.dataloader import SignalDataloader
from trainer.prior import (
    SineGaussianBBC,
    LAL_BBHPrior,
    GaussianBBC,
    CuspBBC,
    KinkBBC,
    KinkkinkBBC,
    WhiteNoiseBurstBBC
)
from transforms.preprocess import FeatureExtractor

device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'


# ---------- helpers to load saved datasets ----------
def _pick_data_and_labels_from_npz(npz):
    candidates_data = ['data', 'X', 'inputs', 'waves', 'pulses', 'processed']
    candidates_labels = ['labels', 'y', 'targets', 'class', 'classes']
    data = None
    for k in candidates_data:
        if k in npz and npz[k].ndim == 3:
            data = npz[k]
            break
    if data is None:
        for k in npz.files:
            if npz[k].ndim == 3:
                data = npz[k]
                break
    labels = None
    for k in candidates_labels:
        if k in npz and npz[k].ndim == 1 and npz[k].shape[0] == data.shape[0]:
            labels = npz[k]
            break
    return data, labels

def _pick_data_and_labels_from_h5(h5):
    candidates_data = ['data', 'X', 'inputs', 'waves', 'pulses', 'processed']
    candidates_labels = ['labels', 'y', 'targets', 'class', 'classes']
    data = None
    for k in candidates_data:
        if k in h5 and len(h5[k].shape) == 3:
            data = h5[k]
            break
    if data is None:
        for k in h5.keys():
            if len(h5[k].shape) == 3:
                data = h5[k]
                break
    labels = None
    for k in candidates_labels:
        if k in h5 and len(h5[k].shape) == 1 and h5[k].shape[0] == data.shape[0]:
            labels = h5[k][:]
            break
    return data, labels

def load_saved_dataset(path):
    """
    Returns (data_like, labels_array_or_None, length, is_memmapped_like)
    data_like supports slicing: data_like[i0:i1] -> (B, 2, T)
    """
    ext = str(path).lower()
    if ext.endswith('.npz'):
        npz = np.load(path, mmap_mode='r')
        data, labels = _pick_data_and_labels_from_npz(npz)
        if data is None:
            raise ValueError("Could not find a 3D array in NPZ for data (expected shape (N,2,T)).")
        return data, (labels if labels is not None else None), data.shape[0], True
    elif ext.endswith('.h5') or ext.endswith('.hdf5'):
        h5 = h5py.File(path, 'r')
        data, labels = _pick_data_and_labels_from_h5(h5)
        if data is None:
            raise ValueError("Could not find a 3D dataset in H5 for data (expected shape (N,2,T)).")
        return (h5, data), (labels if labels is not None else None), data.shape[0], False
    else:
        raise ValueError(f"Unsupported dataset extension: {path}. Use .npz or .h5")

# ----------------------------------------------------

if __name__=='__main__':

    parser = argparse.ArgumentParser(description='Process and merge ROOT files into datasets.')

    parser.add_argument('--data_tag', type=str)
    parser.add_argument('--config', type=str)
    parser.add_argument('--ifos', type=str)

    parser.add_argument('--embedding-model', type=str, default=None)
    parser.add_argument('--embeddings', type=str)
    parser.add_argument('--labels', type=str)
    parser.add_argument('--correlations', type=str)
    parser.add_argument(
        '--latent', type=str, default=None,
        help='Optional .npy for the latent vector [embedding | correlations] (needs --correlations).'
    )
    parser.add_argument('--feature_mode', type=str)
    parser.add_argument('--glitch-root', type=str)
    parser.add_argument('--means', type=str, default=None)
    parser.add_argument('--stds', type=str, default=None)
    parser.add_argument('--nevents', type=int, default=10000)
    parser.add_argument('--signal-type', default=None, help='Use signal_classes, priors, waveforms from config if set')
    parser.add_argument('--glitch-shrink', type=float, default=None,
                        help='Shrink Glitch kernels that peak above this many sigma before embedding them '
                             '(two_distance.shrink_glitches); on-the-fly branch only')
    parser.add_argument('--glitch-shrink-labels', type=int, nargs=2, default=[1, 2], metavar=('GLITCH', 'BACKGROUND'),
                        help='labels of Glitch and Background kernels in this run (--signal-type noise: 1 2)')
    parser.add_argument('--kernels', type=str, default=None,
                        help='Optional .npy for the whitened kernels (N, C, T) themselves, float16, in the order of '
                             '--labels: the training set of glitch_classifier.py; on-the-fly branch only')
    parser.add_argument('--dataset-path', type=str, default=None,
                        help='Path to a saved dataset (.npz or .h5) with shape (N,2,T). If provided, embeddings are computed on it instead of generating on the fly.')
    

    args = parser.parse_args()

    embed_model = torch.jit.load(args.embedding_model)
    _ = embed_model.eval()
    embed_model.to(device=device)

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    sample_rate = config['data']['init_args']['sample_rate']
    kernel_length = config['data']['init_args']['kernel_length']
    psd_length = config['data']['init_args']['psd_length']
    psd_length = 16
    fduration = config['data']['init_args']['fduration']
    fftlength = config['data']['init_args']['fftlength']
    batch_size = config['data']['init_args']['batch_size']
    batch_size = 512
    batches_per_epoch = 2000000
    num_workers = 0
    data_saving_file = config['data']['init_args']['data_saving_file']
    feature_extractor = FeatureExtractor(mode="corr21").to(device)
    duration = fduration + kernel_length
    if args.signal_type in ['All', 'ALL', 'all']:
        signal_classes = [
            "SineGaussian",
            "BBH",
            "Gaussian",
            "Cusp",
            "Kink",
            "KinkKink",
            "WhiteNoiseBurst",
            "CCSN",
            "Background",
            "Glitch",
        ]
        priors = [
            SineGaussianBBC(),
            LAL_BBHPrior(),
            GaussianBBC(),
            CuspBBC(),
            KinkBBC(),
            KinkkinkBBC(),
            WhiteNoiseBurstBBC(),
            None,
            None,
            None,
        ]
        waveforms = [
            SineGaussian(sample_rate=sample_rate, duration=duration),
            IMRPhenomPv2(),
            Gaussian(sample_rate=sample_rate, duration=duration),
            GenerateString(sample_rate=sample_rate, duration=duration),
            GenerateString(sample_rate=sample_rate, duration=duration),
            GenerateString(sample_rate=sample_rate, duration=duration),
            WhiteNoiseBurst(sample_rate=sample_rate, duration=duration),
            None,
            None,
            None,
        ]
        extra_kwargs = [
            None, {"ringdown_duration": 0.9}, None, 
            None, None, None, 
            None, 
            None, 
            None, None
        ]

    elif args.signal_type in ['WNB', 'wnb']:
        signal_classes = ["WhiteNoiseBurst", "Background", "Glitch"]
        priors = [WhiteNoiseBurstBBC(), None, None]
        waveforms = [WhiteNoiseBurst(sample_rate=sample_rate, duration=duration), None, None]
        extra_kwargs = [None, None, None]
    elif args.signal_type in ['SG', 'sg']:
        signal_classes = ["SineGaussian", "Background", "Glitch"]
        priors = [SineGaussianBBC(), None, None]
        waveforms = [SineGaussian(sample_rate=sample_rate, duration=duration), None, None]
        extra_kwargs = [None, None, None]
    elif args.signal_type in ["Noise", "noise"]:
        signal_classes = ['Glitch', 'Background']
        priors = [None, None]
        waveforms = [None, None]
        extra_kwargs = [None, None]

    all_labels = []
    all_embeddings = []
    all_correlations = []
    all_kernels = []
    if args.kernels and args.dataset_path is not None:
        raise ValueError("--kernels is only implemented for on-the-fly generation")

    # ========== BRANCH: use saved dataset if provided ==========
    if args.dataset_path is not None:
        ds_path = Path(args.dataset_path)
        if not ds_path.exists():
            raise FileNotFoundError(f"--dataset-path not found: {ds_path}")

        loaded, labels_arr, n_samples, is_memmap = load_saved_dataset(str(ds_path))

        h5_handle = None
        data_ds = None
        if isinstance(loaded, tuple) and len(loaded) == 2:
            h5_handle, data_ds = loaded
        else:
            data_ds = loaded

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_np = np.asarray(data_ds[start:end])
            if batch_np.ndim != 3 or batch_np.shape[1] != 2:
                raise ValueError(f"Expected batch shape (B,2,T); got {batch_np.shape}")

            processed = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32)

            labels_chunk = labels_arr[start:end] if labels_arr is not None else None

            embeddings = embed_model(processed).numpy(force=True)
            embeddings = np.random.rand(*embeddings.shape)
            if args.correlations:
                correlations = feature_extractor(
                    processed,
                ).numpy(force=True)

            if labels_chunk is None:
                labels_chunk = -1 * np.ones((embeddings.shape[0],), dtype=np.int32)

            all_labels.append(np.asarray(labels_chunk))
            all_embeddings.append(embeddings)
            if args.correlations:
                all_correlations.append(correlations)

            del processed, embeddings
            torch.cuda.empty_cache()

        if h5_handle is not None:
            h5_handle.close()

    # ========== BRANCH: generate on the fly ==========
    else:
        with torch.no_grad():
            loader = SignalDataloader(
                signal_classes, priors, waveforms, extra_kwargs,
                data_tag=args.data_tag,
                sample_rate=sample_rate,
                kernel_length=kernel_length,
                psd_length=psd_length,
                fduration=fduration,
                fftlength=fftlength,
                batch_size=batch_size,
                batches_per_epoch=batches_per_epoch,
                num_workers=num_workers,
                data_saving_file=data_saving_file,
                ifos=args.ifos,
                snr_prior=torch.distributions.Uniform(6, 40),
                glitch_root=args.glitch_root
            )

            n_iter = args.nevents // batch_size
            n_shrunk = 0
            train_loader = loader.train_dataloader()
            train_iter = iter(train_loader)

            for i in range(n_iter):

                if i % 10 == 0:
                    print(f"Processed batch {i}/{n_iter}")

                clean_batch, glitch_batch = next(train_iter)
                clean_batch = clean_batch.to(device)
                glitch_batch = glitch_batch.to(device)

                processed, labels, _, _, _ = loader.on_after_batch_transfer(
                    [clean_batch, glitch_batch],
                    None, local_test=True
                )
                del clean_batch, glitch_batch
                torch.cuda.empty_cache()
                if processed.shape[0] == 0:
                    continue
                if args.glitch_shrink is not None:
                    from two_distance import shrink_glitches
                    flat = labels.reshape(-1)
                    if flat.numel() != processed.shape[0]:
                        raise ValueError(f"--glitch-shrink: one label per kernel expected, got {tuple(labels.shape)}")
                    is_glitch = flat == args.glitch_shrink_labels[0]
                    quiet = processed[flat == args.glitch_shrink_labels[1]]
                    if bool(is_glitch.any()) and len(quiet):
                        processed = shrink_glitches(processed, is_glitch, quiet, t_min=args.glitch_shrink)
                        n_shrunk += int(is_glitch.sum())
                embeddings = embed_model(processed).numpy(force=True)
                correlations = feature_extractor(
                    processed,
                ).numpy(force=True)
                if args.kernels:
                    all_kernels.append(processed.to(torch.float16).numpy(force=True))

                # Save inputs
                all_labels.append(labels.numpy(force=True))
                all_embeddings.append(embeddings)
                all_correlations.append(correlations)

                del processed, embeddings
                torch.cuda.empty_cache()


    if args.glitch_shrink is not None:
        if args.dataset_path is not None:
            raise ValueError("--glitch-shrink is only implemented for on-the-fly generation")
        if n_shrunk == 0:
            raise ValueError(f"--glitch-shrink: no batch had both labels {args.glitch_shrink_labels} "
                             "(Glitch, Background); check --glitch-shrink-labels")
        print(f"glitch shrink: {n_shrunk} Glitch kernels passed through shrink_glitches")

    # ---------- save outputs ----------
    all_labels = (
        np.concatenate(all_labels, axis=0)
        if len(all_labels)
        else np.empty((0,), dtype=np.int32)
    )
    all_embeddings = (
        np.concatenate(all_embeddings, axis=0)
        if len(all_embeddings)
        else np.empty((0, 0), dtype=np.float32)
    )
    all_correlations = (
        np.concatenate(all_correlations, axis=0)
        if len(all_correlations)
        else np.empty((0, 1), dtype=np.float32)
    )

    saving_dir = Path(args.labels).parent
    saving_dir.mkdir(parents=True, exist_ok=True)

    np.save(args.embeddings, all_embeddings)
    print('Embeddings shape', all_embeddings.shape)

    np.save(args.correlations, all_correlations)
    print('Correlation shape', all_correlations.shape)

    np.save(args.labels, all_labels)
    print('Labels shape', all_labels.shape)

    if args.kernels:
        all_kernels = np.concatenate(all_kernels, axis=0)
        np.save(args.kernels, all_kernels)
        print('Kernels shape', all_kernels.shape)
