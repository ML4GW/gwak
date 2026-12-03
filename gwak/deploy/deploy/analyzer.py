import h5py
import yaml
import logging
import numpy as np

from typing import Optional

import matplotlib.pyplot as plt
from pathlib import Path
from machinery import gwak_logger
from infer_modules.infer_utils import noise_runs_list
from transforms import cohmode_to_dim
from access.trigger_io import (
    lovure_file_handler,
    unpack_timeslide,
    select_threshold,
    find_outlier_by_segmets,
    find_outlier_by_clusters,
    resolve_oulier_config
)
from machinery import (
    gwak_output_dir,
    gwak_louvre_dir,
    gwak_logging_dir,
    ordinal,
    gwak_container_output_dir,
    convert_path_to_public_html_link
)
from access.analysis_utils import (
    get_bbc_inj_names,
    bbc_inj_info,
    find_valid_triggers
)


def threshold_lock(
    ifo_mode: str,
    ana_ver: str,
    data_ver: str,
    cl_config: str,
    coh_mode: str,
    fm_config: str,
    run_name: str,
    infer_sample_rate: int,
    psd_length: float,
    threshold_level: float,
    **kwargs
):

    if run_name not in noise_runs_list:
        print(f"Warning! Run name {run_name} not in {noise_runs_list}")

    ana_mode = f"{ifo_mode}/{ana_ver}"
    model = f"{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
    log_dir = gwak_logging_dir(
        suffix=f"infer/{ana_mode}/{model}/{run_name}"
    )()
    log_dir.mkdir(parents=True, exist_ok=True)
    gwak_logger(log_dir / "threshold_lock.log")
    louvre_dir = gwak_louvre_dir(
        suffix=f"{ana_mode}/{model}/{run_name}"
    )()
    model_louvre_dir, model_snapshot_dir = lovure_file_handler(
        model_louvre_dir=louvre_dir, model=model
    )

    tslide_data_dir = gwak_output_dir(
        suffix=f"infer/{ana_mode}/{model}/{run_name}/cluster_result"
    )()
    threshold_file = gwak_output_dir(
        suffix=f"infer/{ana_mode}/{model}"
    )(append_path="threshold.h5")

    # Main operation
    _, tslide_data = unpack_timeslide(
        psd_length=psd_length,
        infer_sample_rate=infer_sample_rate,
        tslide_data_dir=tslide_data_dir,
        full_return=True,
    )

    # Save threshold data
    with h5py.File(threshold_file, "a") as h:
        if run_name in h:
            del h[run_name]
        _data = np.array([tslide_data.min()])
        h.create_dataset(run_name, data=_data)

    # Plotting
    hist_label = f"Max Outlier: {np.min(tslide_data):.2f}"

    # Plot Timeslide outputs
    plt.title(f"{run_name.capitalize()} \n{model} \nTimeslide Output distribution")
    plt.hist(tslide_data, bins=100, zorder=2, label=hist_label,)
    plt.legend()
    # plt.axvline(threshold, color="red")
    plt.grid(zorder=0)
    plt.yscale("log")
    plt.xlabel("Metric")
    plt.ylabel("Data Counts")
    plt.savefig(model_louvre_dir/"TS_ana.png", dpi=300, bbox_inches='tight')
    plt.close()

    # convert_path_to_public_html_link(model_louvre_dir/"TS_ana.png")

def scan_outlier(
    ifo_mode: str,
    ana_ver: str,
    data_ver: str,
    cl_config: str,
    coh_mode: str,
    fm_config: str,
    run_name: str,
    threshold_setting: str,
    infer_sample_rate: int,
    psd_length: float,
    accumlation_length:float,
    pad:float,
    threshold_value: Optional[float]=None,
    **kwargs
):

    ana_mode = f"{ifo_mode}/{ana_ver}"
    model = f"{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
    stream_cut = int(infer_sample_rate*psd_length)

    # Initialize file paths
    log_dir = gwak_logging_dir(
        suffix=f"{ana_mode}/{model}/{run_name}_{threshold_setting}"
    )()
    log_dir.mkdir(parents=True, exist_ok=True)
    gwak_logger(log_dir / "scan_outlier.log")

    threshold_file = gwak_output_dir(
        suffix=f"infer/{ana_mode}/{model}"
    )(append_path="threshold.h5")

    tslide_data_dir = gwak_output_dir(
        suffix=f"infer/{ana_mode}/{model}/{run_name}/cluster_result"
    )()

    outlier_file = gwak_output_dir(
        suffix=f"infer/{ana_mode}/{model}/{run_name}"
    )(append_path="outlier_config.h5")

    # Determine threshold
    if threshold_value is not None:
        threshold = threshold_value
    else:
        logging.info(f"{threshold_file}")
        with h5py.File(threshold_file, "r") as h5:
            threshold = float(h5[f"{threshold_setting}"][-1])

    # Main operation: keep clusters of the top-hat integrated stream
    # (cluster_result/*.h5) whose value is below the threshold.
    if isinstance(threshold, np.ndarray):
        threshold = threshold[-1]
    logging.info(f"Threshold ({threshold_setting}): {threshold}")

    outlier_dict = find_outlier_by_clusters(
        cluster_dir=tslide_data_dir,
        threshold=threshold,
        accumlation_length=accumlation_length,
        pad=pad,
    )
    if not outlier_dict:
        logging.info("No clusters below threshold, nothing to save.")
        return

    # Data saving
    logging_list = []
    with h5py.File(outlier_file, "w") as h:
        for key, item in outlier_dict.items():
            logging_list.append(key)
            h.create_dataset(
                key,
                data=np.concatenate(outlier_dict[key])
            )
    logging.info(f" ")
    logging.info(
        f"{sum(len(x) for x in outlier_dict['event_start'])} outlier events saved at: {outlier_file}."
    )
    logging.info(f" ")


def bbc_benchmark(
    ifo_mode: str,
    ana_ver: str,
    data_ver: str,
    cl_config: str,
    coh_mode: str,
    fm_config: str,
    foreground: str,
    threshold_setting: str,
    fduration: float = 2,
    # This needs versioning, and should propergate to plot_bbc_benchmark
    outlier_cfg_name: str = "outlier_config.h5",
    **kwargs
):
    """
    Match clustered GWAK outlier events to BBC injections.

    Each event is one cluster, i.e. the extreme of a cluster_window_length
    window, so an injection is recovered when the nearest event lies
    within half a cluster window of it. Event times are first shifted
    back by fduration/2 + integration_window_length (as aframe's
    Postprocessor does): the whitening filter and the causal top-hat
    both delay the GWAK response. cluster_window_length and
    integration_window_length are read from cluster_result/*.h5.

    fduration:
        Whitening filter duration (s) used at export (not stored in the
        cluster files).
    """

    # Init
    ana_mode = f"{ifo_mode}/{ana_ver}"
    model = f"{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
    log_dir = gwak_logging_dir(
        suffix=f"{ana_mode}/{model}/{foreground}_{threshold_setting}"
    )()
    log_dir.mkdir(parents=True, exist_ok=True)
    gwak_logger(log_dir / "benchmark.log")

    # Input setting
    O4_bbc_dir = Path(
        # "/home/burst.benchmark/unblinded_o4b-2_injections/injections/"
        "/n/holystore01/LABS/iaifi_lab/Lab/andy/Data/GWAK_data/"
    )
    unbind_file_dict = {
        "bbc-short-0": O4_bbc_dir / "burst_benchmark_short-0.h5",
        "bbc-short-1": O4_bbc_dir / "burst_benchmark_short-1.h5"
    }
    unblind_file = unbind_file_dict[foreground]
    signal_groups = get_bbc_inj_names(unblind_file)

    output_dir = gwak_output_dir(
        suffix=f"infer/{ana_mode}/{model}/{foreground}")()
    outlier_config = output_dir / outlier_cfg_name
    cluster_dir = output_dir / "cluster_result"

    # Output setting
    louvre_dir = gwak_louvre_dir(suffix=f"{ana_mode}/{model}/{foreground}")()
    model_louvre_dir, model_snapshot_dir = lovure_file_handler(
        model_louvre_dir=louvre_dir,
        model=model,
    )
    benchmark_result = output_dir / "bbc-unpack.h5"
    false_trigger_config = output_dir / "false_triggers.h5"

    logging.info(f"Unpacking {foreground}")

    # ---- Clustering settings and analysed (zero-lag) time ----
    seg_bounds, window_settings = [], set()
    for fname in sorted(cluster_dir.glob("*.h5")):
        with h5py.File(fname, "r") as h:
            a = h.attrs
            if np.any(np.asarray(a["shifts"]) != 0):
                continue
            window_settings.add((
                float(a["cluster_window_length"]),
                float(a["integration_window_length"]),
            ))
            start = float(a["seg_start"]) + a["stream_cut"] / a["inference_sampling_rate"]
            seg_bounds.append((start, start + float(a["Tb"])))
    if not seg_bounds:
        raise FileNotFoundError(f"No zero-lag cluster files in {cluster_dir}")
    if len(window_settings) > 1:
        raise ValueError(f"Mixed clustering settings in {cluster_dir}: {window_settings}")
    cluster_window_length, integration_window_length = window_settings.pop()

    trigger_time_offset = fduration / 2 + integration_window_length
    half_window = cluster_window_length / 2
    analysed = np.array(sorted(seg_bounds)) - trigger_time_offset
    logging.info(
        f"    cluster_window_length = {cluster_window_length} s, "
        f"integration_window_length = {integration_window_length} s"
    )
    logging.info(
        f"    trigger_time_offset = {trigger_time_offset} s, "
        f"matching window = +/-{half_window} s"
    )

    # ---- Triggers (zero-lag only) ----
    outlier_info = resolve_oulier_config(outlier_config).get_full_result()
    zero_lag = outlier_info["shifts"] == 0
    outlier_info = {k: v[zero_lag] for k, v in outlier_info.items()}
    if "event_time" in outlier_info:
        raw_time = outlier_info["event_time"]
    else:  # outlier configs written before event_time existed
        raw_time = (outlier_info["event_start"] + outlier_info["event_end"]) / 2
    trigger_time = raw_time - trigger_time_offset
    n_trig = len(trigger_time)
    logging.info(f"    {n_trig} zero-lag triggers ({(~zero_lag).sum()} time-shifted dropped)")

    # ---- Injections from every signal, labelled ----
    inj_time, inj_signal = [], []
    with h5py.File(unblind_file, "r") as h:
        for signals in signal_groups.values():
            for signal in signals:
                t = h[signal]["PARAMETERS"][:]["time"]
                inj_time.append(t)
                inj_signal.append(np.full(len(t), signal, dtype=object))
    inj_time = np.concatenate(inj_time)
    inj_signal = np.concatenate(inj_signal)
    order = np.argsort(inj_time)
    inj_time, inj_signal = inj_time[order], inj_signal[order]

    seg_idx = np.searchsorted(analysed[:, 0], inj_time, side="right") - 1
    inj_analysed = (seg_idx >= 0) & (inj_time <= analysed[np.clip(seg_idx, 0, None), 1])

    # ---- Match each trigger to its nearest injection ----
    j = np.clip(np.searchsorted(inj_time, trigger_time), 1, len(inj_time) - 1)
    left_closer = np.abs(trigger_time - inj_time[j - 1]) <= np.abs(inj_time[j] - trigger_time)
    nearest = np.where(left_closer, j - 1, j)
    dt = trigger_time - inj_time[nearest]
    matched = np.abs(dt) <= half_window

    inj_found = np.zeros(len(inj_time), dtype=bool)
    inj_found[nearest[matched]] = True
    n_dup = matched.sum() - inj_found.sum()
    # An injection found just outside the analysed edges still counts
    inj_counted = inj_analysed | inj_found

    # ---- Per-signal performance: [recovered, injected in analysed time] ----
    performance = {}
    for signals in signal_groups.values():
        for signal in signals:
            sel = inj_signal == signal
            performance[signal] = np.array(
                [int(inj_found[sel].sum()), int(inj_counted[sel].sum())]
            )

    n_recovered = int(inj_found.sum())
    n_inj = int(inj_counted.sum())
    err_count = int((~matched).sum())
    logging.info(f"    Injections: {len(inj_time)} total, {n_inj} in analysed time")
    logging.info(f"    Recovered injections = {n_recovered} ({n_recovered / max(n_inj, 1):.4f})")
    logging.info(f"    Matched triggers = {int(matched.sum())} ({n_dup} extra on already-found injections)")
    logging.info(f"    False triggers = {err_count} ({err_count / max(n_trig, 1):.4f} of triggers)")
    if matched.any():
        logging.info(
            f"    Residual dt (trigger - injection) of matches: median "
            f"{np.median(dt[matched]):+.3f} s, range "
            f"[{dt[matched].min():+.3f}, {dt[matched].max():+.3f}] s"
        )
    logging.info("")

    logging.info("    Recovery by family (recovered / injected in analysed time):")
    for family, signals in signal_groups.items():
        rec = sum(performance[s][0] for s in signals)
        tot = sum(performance[s][1] for s in signals)
        logging.info(
            f"        {family:8s} {rec:6d} / {tot:6d} = {rec / max(tot, 1):.4f}"
            f"  ({len(signals)} signals)"
        )
    logging.info("")

    logging.info(f"    False events ({err_count}):")
    for k in np.argsort(raw_time[~matched]):
        k = np.flatnonzero(~matched)[k]
        logging.info(
            f"        t = {raw_time[k]:.3f}  value = {outlier_info['max_value'][k]:.4g}"
            f"  seg = {int(outlier_info['seg_start'][k])}-{int(outlier_info['seg_end'][k])}"
            f"  nearest inj = {inj_signal[nearest[k]]} (dt = {dt[k]:+.2f} s)"
        )
    logging.info("")

    # ---- Saving ----
    with h5py.File(benchmark_result, "w") as h:
        h.attrs["err_count"] = err_count
        h.attrs["n_triggers"] = n_trig
        h.attrs["n_recovered"] = n_recovered
        h.attrs["n_injections_analysed"] = n_inj
        h.attrs["n_injections_total"] = len(inj_time)
        h.attrs["trigger_time_offset"] = trigger_time_offset
        h.attrs["cluster_window_length"] = cluster_window_length
        h.attrs["integration_window_length"] = integration_window_length
        h.attrs["threshold_setting"] = threshold_setting
        for name, values in performance.items():
            h.create_dataset(name, data=values)

        # Per-trigger detail (not a signal name, so plot readers skip it)
        g = h.create_group("matches")
        g.create_dataset("trigger_time", data=raw_time)
        g.create_dataset("trigger_time_corrected", data=trigger_time)
        g.create_dataset("max_value", data=outlier_info["max_value"])
        g.create_dataset("matched", data=matched)
        g.create_dataset("nearest_inj_time", data=inj_time[nearest])
        g.create_dataset("nearest_inj_signal", data=inj_signal[nearest].astype("S"))
        g.create_dataset("dt", data=dt)
    logging.info(f"Benchmark_result saved at: {benchmark_result}")

    with h5py.File(false_trigger_config, "w") as h:
        for key, values in outlier_info.items():
            h.create_dataset(key, data=values[~matched])
        h.create_dataset("nearest_inj_dt", data=dt[~matched])
    logging.info(f"False triggers ({err_count}) saved at: {false_trigger_config}")
