#!/usr/bin/env python

import argparse
import os
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import glob
import h5py
import torch
from ml4gw.transforms.qtransform import SingleQTransform
from transforms import PreprocessBundle
from access.gwf_handler import frame_span, gwf_safe_read
from access.trigger_handler_new import load_triggers

def read_triggers(path: Path) -> dict[str, np.ndarray]:
    """Read trigger records from an Omicron-check HDF5 trigger file."""
    if not path.is_file():
        raise FileNotFoundError(f"Trigger file does not exist: {path}")
    triggers = load_triggers([path])
    if triggers.dtype.names is None or "time" not in triggers.dtype.names:
        raise KeyError(f"{path} trigger records do not contain a 'time' field")
    return {name: np.asarray(triggers[name]).copy() for name in triggers.dtype.names}


def get_source(
    start_time: float,
    end_time: float,
    ifo: str,
    hoft_dir: Path,
) -> list[str]:
    """Find frame files overlapping the requested GPS interval."""
    st_num = int(start_time // 1e7)
    ed_num = int(end_time // 1e7)
    dir_nums = set((st_num, ed_num))
    frame_dirs = [ hoft_dir / ifo / f'{ifo[0]}-{ifo}_HOFT_C00-{num}' for num in dir_nums ]
    source = []


    # for filename in sorted(frame_dir.rglob("*.gwf")):
    for frame_dir in frame_dirs:
        for filename in sorted(glob.glob(str(frame_dir / "*.gwf"))):
            try:
                segment_start, segment_end = frame_span(filename)
            except (ValueError, IndexError):
                continue
            if segment_end > start_time and segment_start < end_time:
                source.append(str(filename))

    if not source:
        raise FileNotFoundError(
            f"No {ifo} frame files overlap [{start_time}, {end_time}) "
            f"under {frame_dir}"
        )
    return source


def read_preprocessing_window(
    trigger_time: float,
    ifo: str,
    channel: str,
    hoft_dir: Path,
    sample_rate: int,
    whiten_length: float,
    duration: float,
    buffer_seconds: float,
) -> np.ndarray | None:
    """Read the raw context window needed by the batched preprocessing bundle."""
    analysis_start = trigger_time - duration / 2
    analysis_end = trigger_time + duration / 2
    read_start = analysis_start - whiten_length - 2 * buffer_seconds
    read_end = analysis_end + 2 * buffer_seconds
    source = get_source(read_start, read_end, ifo, hoft_dir)

    try:
        samples = gwf_safe_read(
            files=source,
            name=f"{ifo}:{channel}",
            start=read_start,
            end=read_end,
            file_format="gwf",
            sample_rate=sample_rate,
            nproc=1,
            verbose=True,
        )
        expected_samples = round(
            (whiten_length + duration + 4 * buffer_seconds) * sample_rate
        )
        if samples.size < expected_samples:
            raise RuntimeError(
                f"Expected at least {expected_samples} context samples, "
                f"got {samples.size}"
            )
        return np.asarray(samples[:expected_samples], dtype=np.float32)
    except Exception as exc:
        print(
            f"  Skipping {ifo} trigger at GPS {trigger_time}: "
            f"could not read strain data ({exc})"
        )
        return None

def run_qscan_batch(
    raw_waveforms: list[np.ndarray],
    trigger_qs: np.ndarray,
    preprocessor: PreprocessBundle,
    device: torch.device,
    sample_rate: int,
    duration: float,
    spectrogram_shape: tuple[int, int],
    buffer_samples: int,
    samples_per_trigger: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess a batch and transform each trigger with its source Q."""
    if len(raw_waveforms) != len(trigger_qs):
        raise ValueError("Each waveform must have a corresponding trigger Q")
    trigger_qs = np.asarray(trigger_qs, dtype=np.float64)
    if np.any(~np.isfinite(trigger_qs)) or np.any(trigger_qs <= 0):
        raise ValueError("Trigger Q values must be finite and positive")

    input_tensor = torch.as_tensor(
        np.stack(raw_waveforms),
        dtype=torch.float32,
        device=device,
    ).unsqueeze(1)
    whitened = preprocessor(input_tensor)
    input_tensor = whitened.to(dtype=torch.float32)

    if input_tensor.shape[-1] != (samples_per_trigger+ 2 * buffer_samples):
        raise RuntimeError(
            f"Expected {samples_per_trigger+ 2 * buffer_samples} preprocessed samples with buffers, "
            f"got {input_tensor.shape[-1]}"
        )
    if not torch.all(torch.isfinite(input_tensor)):
        raise ValueError("Preprocessing produced non-finite samples")

    shape_per_sample = spectrogram_shape[1] / samples_per_trigger
    buffer_bins = round(shape_per_sample * buffer_samples)
    buffer_shape = 2 * buffer_bins
    input_spectrogram_shape = (spectrogram_shape[0], spectrogram_shape[1] + buffer_shape)
    results = torch.empty(
        (input_tensor.shape[0], *input_spectrogram_shape),
        dtype=torch.float32,
        device=device,
    )
    frequency_ranges = np.empty((len(trigger_qs), 2), dtype=np.float32)

    for q_value in np.unique(trigger_qs):
        local_indices = np.flatnonzero(trigger_qs == q_value)
        batch_indices = torch.as_tensor(local_indices, device=device)
        qtransform_duration = input_tensor.shape[-1] / sample_rate
        qtransform = SingleQTransform(
            sample_rate=sample_rate,
            duration=qtransform_duration,
            spectrogram_shape=input_spectrogram_shape,
            q=float(q_value),
            # SingleQTransform derives a Nyquist-safe upper bound from q.
            frange=[10, float("inf")],
        ).to(device)
        qtransform.eval()
        qtransform.compute_qtiles(input_tensor[batch_indices], norm="median")
        interpolated = qtransform.interpolate()
        interpolated = torch.as_tensor(interpolated, device=device)
        if interpolated.ndim == 2:
            interpolated = interpolated.unsqueeze(0)
        elif interpolated.ndim == 4:
            interpolated = interpolated.squeeze(1)

        results[batch_indices] = interpolated
        frequency_ranges[local_indices] = qtransform.frange

    results = results[
        ..., buffer_bins:buffer_bins + spectrogram_shape[1]
    ]

    return (
        results.cpu().numpy(),
        trigger_qs.astype(np.float32),
        frequency_ranges,
    )


def create_ifo_datasets(ifo_group, triggers, spectrogram_shape):
    """Create and return the per-IFO trigger and Q-transform datasets."""
    trigger_group = ifo_group.create_group("trigger_info")
    for name, values in triggers.items():
        trigger_group.create_dataset(name, data=values)
    count = len(triggers["time"])
    options = ({"chunks": (1, *spectrogram_shape), "compression": "gzip", "shuffle": True}
               if count else {})
    spectrograms = ifo_group.create_dataset(
        "q_spectrograms", shape=(count, *spectrogram_shape), dtype=np.float32, **options
    )
    spectrograms.attrs["axes"] = "trigger, frequency, time"
    return (
        spectrograms,
        ifo_group.create_dataset("chosen_q", shape=(count,), dtype=np.float32),
        ifo_group.create_dataset("frequency_range_hz", shape=(count, 2), dtype=np.float32),
        ifo_group.create_dataset(
            "frequency_bins_hz", shape=(count, spectrogram_shape[0]), dtype=np.float32
        ),
    )


def preprocess_batch(
    trigger_times, batch_start, batch_stop, ifo, channel, hoft_dir,
    sample_rate, whiten_length, duration, buffer_seconds,
):
    """Read the raw context windows for one batch range."""
    indices, waveforms = [], []
    for index in range(batch_start, batch_stop):
        waveform = read_preprocessing_window(
            float(trigger_times[index]), ifo, channel, hoft_dir, sample_rate,
            whiten_length, duration, buffer_seconds,
        )
        if waveform is not None:
            indices.append(index)
            waveforms.append(waveform)
    return indices, waveforms


def store_qscan_batch(
    datasets, indices, results, used_q, ranges, spectrogram_shape,
):
    """Store an already processed batch and its frequency axes."""
    spectrograms, chosen_q, frequency_ranges, frequency_bins = datasets
    for local_index, trigger_index in enumerate(indices):
        fmin, fmax = ranges[local_index]
        spectrograms[trigger_index] = results[local_index]
        chosen_q[trigger_index] = used_q[local_index]
        frequency_ranges[trigger_index] = (fmin, fmax)
        frequency_bins[trigger_index] = np.logspace(
            np.log10(fmin), np.log10(fmax), num=spectrogram_shape[0]
        )


def process_ifo(
    triggers, outlier_name, ifo, channel, hoft_dir,
    sample_rate, whiten_length, duration, buffer_seconds,
    spectrogram_shape, batch_size, preprocessor, device,
):
    """Yield processed Q-transform batches for one detector."""
    trigger_times = triggers["time"]
    trigger_qs = np.asarray(triggers["q"], dtype=np.float64)
    count = len(trigger_times)
    print(f"{outlier_name}: processing {count} {ifo} triggers")

    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        indices, waveforms = preprocess_batch(
            trigger_times, start, stop, ifo, channel, hoft_dir, sample_rate,
            whiten_length, duration, buffer_seconds,
        )
        if waveforms:
            with torch.inference_mode():
                results, used_q, ranges = run_qscan_batch(
                    waveforms,
                    trigger_qs[indices],
                    preprocessor,
                    device,
                    sample_rate,
                    duration,
                    spectrogram_shape,
                    round(buffer_seconds * sample_rate),
                    round(duration * sample_rate),
                )
            yield indices, results, used_q, ranges
        if stop % 32 == 0 or stop == count:
            print(f"  {ifo}: {stop}/{count}")


def save_ifo(ifo_group, triggers, processed_batches, spectrogram_shape):
    """Create one detector's datasets and save its processed batches."""
    datasets = create_ifo_datasets(ifo_group, triggers, spectrogram_shape)
    for indices, results, used_q, ranges in processed_batches:
        store_qscan_batch(
            datasets, indices, results, used_q, ranges, spectrogram_shape
        )


def gwak_outlier_qtransform(
    outlier_configs: Mapping[str, Path | str],
    project_name: str,
    out_dir: Path | str | None = None,
    ifos: Iterable[str] = ("H1", "L1"),
    channel: str = "GDS-CALIB_STRAIN_CLEAN",
    hoft_dir: Path | str = "/ceph/mirror/frames/O4/hoft_C00",
    sample_rate: int = 4096,
    fft_length: float = 2,
    whiten_length: float = 60,
    duration: float = 1,
    buffer_seconds: float = 1,
    lowpass_frequency: float = 2047,
    highpass_frequency: float = 10,
    spectrogram_shape: tuple[int, int] = (256, 256),
    batch_size: int = 32,
) -> None:
    """Process Omicron triggers and save their Q-transform spectrograms."""
    if out_dir is None:
        out_dir = Path(os.environ["GWAK_OUTPUT_DIR"])
    out_dir = Path(out_dir)
    hoft_dir = Path(hoft_dir)
    ifos = tuple(ifos)
    samples_per_trigger = round(duration * sample_rate)
    if not np.isclose(samples_per_trigger, duration * sample_rate):
        raise ValueError("duration * sample_rate must be an integer")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nyquist = sample_rate / 2
    lowpass_frequency = min(lowpass_frequency, nyquist)
    preprocessor = PreprocessBundle(
        sample_rate=sample_rate, #
        fftlength=fft_length,
        fftaveraging="median",
        highpass=highpass_frequency, #
        lowpass=lowpass_frequency, #
        padding_length=2 * buffer_seconds,
        psd_length=whiten_length,
        minimal_kernel=duration,
    ).to(device)
    preprocessor.eval()
    print(f"Using {device} for Q-transform batching")

    for outlier_name in outlier_configs:
        input_dir = out_dir / "omicron_check" / project_name / outlier_name
        input_dir.mkdir(parents=True, exist_ok=True)
        output_path = input_dir / "qtransform.h5"

        with h5py.File(output_path, "w") as output_file:
            output_file.attrs["sample_rate_hz"] = sample_rate
            output_file.attrs["duration_seconds"] = duration
            output_file.attrs["whitening_length_seconds"] = whiten_length
            output_file.attrs["buffer_seconds"] = buffer_seconds
            output_file.attrs["channel"] = channel
            output_file.attrs["spectrogram_shape"] = spectrogram_shape

            for ifo in ifos:
                triggers = read_triggers(input_dir / f"{ifo}_triggers.h5")
                processed_batches = process_ifo(
                    triggers, outlier_name, ifo, channel, hoft_dir,
                    sample_rate, whiten_length, duration,
                    buffer_seconds, spectrogram_shape, batch_size,
                    preprocessor, device,
                )
                save_ifo(
                    output_file.create_group(ifo),
                    triggers,
                    processed_batches,
                    spectrogram_shape,
                )

            time_bins = output_file.create_dataset(
                "time_bins_seconds",
                data=np.arange(spectrogram_shape[1], dtype=np.float32)
                * duration
                / spectrogram_shape[1],
            )
            time_bins.attrs["description"] = "Seconds from the start of each window"

        print(f"Saved Q-transform data to {output_path}")


def parse_config_pairs(values: Iterable[str]) -> dict[str, Path]:
    configs = {}
    for value in values:
        if "=" not in value:
            raise argparse.ArgumentTypeError(
                f"Outlier config must use NAME=PATH: {value}"
            )
        name, path = value.split("=", 1)
        configs[name] = Path(path)
    return configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create ml4gw Q-transform spectrograms for Omicron-check triggers."
    )
    parser.add_argument(
        "--outlier-config",
        action="append",
        required=True,
        help="NAME=/path/to/outlier_config.h5 (repeatable)",
    )
    parser.add_argument("--project-name", default="omicron_check_new")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--ifos", nargs="+", default=["H1", "L1"])
    parser.add_argument("--channel", default="GDS-CALIB_STRAIN_CLEAN")
    parser.add_argument("--hoft-dir", type=Path, default=Path("/ceph/mirror/frames/O4/hoft_C00"))
    parser.add_argument("--sample-rate", type=int, default=4096)
    parser.add_argument("--fft-length", type=float, default=2)
    parser.add_argument("--whiten-length", type=float, default=60)
    parser.add_argument("--duration", type=float, default=1)
    parser.add_argument("--buffer-seconds", type=float, default=1)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of trigger waveforms to process on the GPU at once.",
    )
    args = parser.parse_args()
    args.outlier_configs = parse_config_pairs(args.outlier_config)
    return args


def main() -> None:
    args = parse_args()
    gwak_outlier_qtransform(
        outlier_configs=args.outlier_configs,
        project_name=args.project_name,
        out_dir=args.out_dir,
        ifos=args.ifos,
        channel=args.channel,
        hoft_dir=args.hoft_dir,
        sample_rate=args.sample_rate,
        fft_length=args.fft_length,
        whiten_length=args.whiten_length,
        duration=args.duration,
        buffer_seconds=args.buffer_seconds,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
