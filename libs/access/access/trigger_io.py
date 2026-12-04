import h5py
import re
import shutil
import logging

import numpy as np

from tqdm import tqdm
from pathlib import Path
from collections import defaultdict
# from infer_modules import accumlator
# from machinery import ordinal


def lovure_file_handler(
    model_louvre_dir: Path,
    model,
    remake: bool=False,
    caching: bool=True,
):

    model_snapshot_dir = model_louvre_dir / "snapshot"
    if (model_louvre_dir).exists() and remake:

        model_snapshot_dir.mkdir(parents=True, exist_ok=True)

        shutil.rmtree(model_louvre_dir)
        return model_louvre_dir, model_snapshot_dir

    # Check if cache exists
    if (model_louvre_dir/"cache").exists():
        shutil.rmtree(model_louvre_dir/"cache")

    if caching:
        cache_dir = model_louvre_dir / "cache"
        (cache_dir / "snapshot").mkdir(parents=True, exist_ok=True) 

        for png_file in model_louvre_dir.glob("*.png"):
            shutil.move(str(png_file), str(cache_dir / png_file.name))
        for png_file in model_louvre_dir.glob("snapshot/*.png"):
            shutil.move(str(png_file), str(cache_dir / "snapshot" /png_file.name))

    model_snapshot_dir.mkdir(parents=True, exist_ok=True)

    return model_louvre_dir, model_snapshot_dir

def select_threshold(
    tslide_dict,
    tslide_data,
    threshold_level,
    run_name,
    model,
    verbose=True
):

    if threshold_level >= 1:
        threshold = np.sort(tslide_data, axis=0)[int(threshold_level)]

        text_1 = f"    The {ordinal(threshold_level)} most outlier trigger "
        text_2 = f"of {run_name} distribution of {model} is: "
        text_3 = f"{threshold}."
        # text_3 = f"{round(threshold, 2)}."
        full_message = text_1 + text_2 + text_3

    if threshold_level < 1:
        threshold = np.quantile(tslide_data, threshold_level, axis=0)

        text_1 = f"    The {int(threshold_level*100)}% outlier from "
        text_2 = f"{run_name} distribution of {model} is: "
        text_3 = f"{threshold}."
        # text_3 = f"{round(threshold, 2)}."
        full_message = text_1 + text_2 + text_3

    if verbose:
        logging.info(f"")
        logging.info(full_message)
        logging.info(f"")

    return threshold


def unpack_timeslide(
    infer_sample_rate,
    psd_length,
    tslide_data_dir,
    full_return: bool=False,
    gwak_min_value=None,
):

    tslide_data = []
    embd_info = []
    coh_info = []
    tslide_dict = {}

    stream_cut = int(infer_sample_rate*psd_length)
    file_list = list(sorted(tslide_data_dir.glob("*.h5")))

    # The stream_cut will be effected stride_batch_size is too small/large
    for fname in tqdm(file_list):

        with h5py.File(fname, "r") as h5_file:
            tslide_data.append(h5_file["cluster_value"][:])

    # Merge all the nan-truncated timeslide in the list to
    # one numpy array with the shape of (x_n,) and find the threshold.
    tslide_data = np.concatenate(tslide_data, axis=0)

    return tslide_dict, tslide_data

def find_outlier_by_segmets(
    tslide_dict,
    threshold,
    infer_sample_rate,
    psd_length,
    accumlation_length,
    pad,
):

    stream_cut = int(infer_sample_rate*psd_length)
    outlier_dict = defaultdict(list)
    for fname, ts_data in tslide_dict.items():

        fname_re = re.compile(
            r"(?P<t0>\d{10}\.*\d*)-(?P<length>\d+\.*\d*)_(?P<shift>\d+\.*\d*)"
        )
        match = fname_re.search(str(fname))

        if match is None:
            logging.error(f"Couldn't parse file {fname.path}")
            # logging.warning(f"Couldn't parse file {fname.path}")

        start = int(match.group("t0"))
        length = int(match.group("length"))
        shift = int(float(match.group("shift")))


        # Data checking logic
        if length <= int(psd_length): # Skip data that are too short
            logging.debug(f"Data frame too short skip {fname.name}")
            continue
        if ts_data.size == 0:
            continue
        if np.any(np.isnan(ts_data)):
            logging.error(f"Found nan value in {fname}")
            continue
        if not np.any(ts_data < threshold):
            continue

        indices = np.where(ts_data < threshold)[0]
        H1_time = (indices + stream_cut)/infer_sample_rate + start
        value = ts_data[indices][:]
        outlier_info = accumlator(
            H1_time, value, 
            accumlation_length=accumlation_length, pad=pad
        )
        event_counts = outlier_info.shape[0]

        outlier_dict["seg_start"].append(np.repeat(start, event_counts))
        outlier_dict["seg_end"].append(np.repeat(length, event_counts))
        outlier_dict["shifts"].append(np.repeat(shift, event_counts))
        outlier_dict["event_start"].append(outlier_info[:, 0])
        outlier_dict["event_end"].append(outlier_info[:, 1])
        outlier_dict["dur"].append(outlier_info[:, 2])
        outlier_dict["max_value"].append(outlier_info[:, 3])
    return outlier_dict

def find_outlier_by_clusters(
    cluster_dir,
    threshold,
    accumlation_length,
    pad,
):
    """
    Scan the clustered top-hat GWAK streams (cluster_result/*.h5, written
    by triton_excution.run_infer) and keep clusters whose value is below
    the threshold (lower GWAK value = more anomalous).

    Returns a dict with the same keys as find_outlier_by_segmets, so
    resolve_oulier_config and its consumers work unchanged, plus:
        event_time: GPS time of the minimum value in each event
        n_clusters: number of non-NaN clusters scanned in that file
    """
    outlier_dict = defaultdict(list)
    file_list = sorted(Path(cluster_dir).glob("*.h5"))
    if not file_list:
        raise FileNotFoundError(f"No cluster files found in {cluster_dir}")

    n_scanned, n_nonfinite = 0, 0
    for fname in tqdm(file_list):
        with h5py.File(fname, "r") as h5_file:
            times = h5_file["cluster_time"][:]
            values = h5_file["cluster_value"][:]
            start = int(h5_file.attrs["seg_start"])
            length = int(h5_file.attrs["seg_end"])
            shift = int(float(np.max(h5_file.attrs["shifts"])))

        # NaN cannot be compared to the threshold, so drop it. -inf is
        # kept: it is below any threshold (the most extreme GWAK output).
        valid = ~np.isnan(values)
        if not valid.all():
            n_nonfinite += int((~valid).sum())
            logging.warning(
                f"{(~valid).sum()} NaN cluster values in {fname.name}, skipped"
            )
        n_neginf = int(np.isneginf(values).sum())
        if n_neginf:
            logging.info(f"{n_neginf} -inf cluster value(s) in {fname.name}, kept")
        times, values = times[valid], values[valid]
        n_scanned += len(values)

        below = values < threshold
        if not below.any():
            continue

        outlier_info = accumlator(
            times[below], values[below],
            accumlation_length=accumlation_length, pad=pad
        )
        event_counts = outlier_info.shape[0]

        outlier_dict["seg_start"].append(np.repeat(start, event_counts))
        outlier_dict["seg_end"].append(np.repeat(length, event_counts))
        outlier_dict["shifts"].append(np.repeat(shift, event_counts))
        outlier_dict["event_start"].append(outlier_info[:, 0])
        outlier_dict["event_end"].append(outlier_info[:, 1])
        outlier_dict["dur"].append(outlier_info[:, 2])
        outlier_dict["max_value"].append(outlier_info[:, 3])
        # Time of the minimum value inside each event, using the same
        # grouping rule as accumlator (split where the gap between
        # outlier times exceeds accumlation_length).
        t_below, v_below = times[below], values[below]
        breaks = np.where(np.diff(t_below) > accumlation_length)[0] + 1
        min_times = np.array([
            t[np.argmin(v)] for t, v in
            zip(np.split(t_below, breaks), np.split(v_below, breaks))
        ])
        outlier_dict["event_time"].append(min_times)
        outlier_dict["n_clusters"].append(np.repeat(len(values), event_counts))

    logging.info(
        f"Scanned {n_scanned} clusters in {len(file_list)} files "
        f"({n_nonfinite} NaN skipped)."
    )
    return outlier_dict

class resolve_oulier_config():

    def __init__(self, outlier_config):

        self.key_list = [
            "seg_start", "seg_end", "shifts",
            "event_start", "event_end", "dur", "max_value",
        ]

        # Add csv reader here so it can become an new entry point
        with h5py.File(outlier_config, "r") as h5_file:   
            self.outlier_dict = {key: h5_file[key][:] for key in h5_file}

        self.key_list = list(self.outlier_dict.keys())
        _, self.idx, self.counts = np.unique(
            self.outlier_dict["seg_start"], 
            return_index=True, 
            return_counts=True
        )

    def get_full_result(self, verbose=False):
        if verbose:
            logging.info(self.key_list)
        return self.outlier_dict
    
    def get_result_by_key(self, key_list:list):

        return {key: self.outlier_dict[key] for key in key_list}

    def find_exotic_segs_by_count(self, num:int):

        seg_list = []
        # Sort by count
        sorted_count_idx = np.argsort(self.counts)[::-1]
        max_count_segs_idx = self.idx[sorted_count_idx[:num]]
        seg_starts = self.outlier_dict["seg_start"][max_count_segs_idx]
        seg_ends = self.outlier_dict["seg_end"][max_count_segs_idx]
        event_count = self.counts[sorted_count_idx][:num]
        event_rate = event_count/seg_ends

        for i in range(num):
            seg_list.append((
                f"{seg_starts[i]}-{seg_ends[i]}", 
                event_count[i], 
                event_rate[i]
            ))
        return seg_list

    def find_exotic_segs_by_rate(self, num:int):

        seg_list = []
        # Sort by rate
        event_rate = self.counts/self.outlier_dict["seg_end"][self.idx]
        sorted_rate_idx = np.argsort(event_rate)[::-1]
        max_rate_segs_idx = self.idx[sorted_rate_idx[:num]]
        seg_starts = self.outlier_dict["seg_start"][max_rate_segs_idx]
        seg_ends = self.outlier_dict["seg_end"][max_rate_segs_idx]
        event_count = self.counts[sorted_rate_idx][:num]
        event_rate = event_rate[sorted_rate_idx][:num]

        for i in range(num):
            seg_list.append((
                f"{seg_starts[i]}-{seg_ends[i]}", 
                event_count[i], 
                event_rate[i]
            ))
        return seg_list

    def get_long_events(self, num:int):

        data_dict = {}
        dur_idx = np.argsort(self.outlier_dict["dur"])[::-1]
        for key in self.key_list:
            data_dict[key] = self.outlier_dict[key][dur_idx][:num]

        return data_dict

    def get_loud_events(self, num:int):
        data_dict = {}
        val_idx = np.argsort(self.outlier_dict["max_value"])
        for key in self.key_list:
            data_dict[key] = self.outlier_dict[key][val_idx][:num]
        
        return data_dict


# Online
# stream acculmiater