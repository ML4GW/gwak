'''
run example:
cd <gwak_dir>
source .gwak/env.sh; \
uv run --project /home/shihhong.hsu/gwak/gwak/data/pyproject.toml \
    python /home/shihhong.hsu/gwak/gwak/data/data/omicron_check.py \
        --project-name omicron_check_test \
            --outlier-config ResNet_6d_narrow_band_corr15_NF_from_file=/home/hongyin.chen/Container/GWAK/Outputs/infer/HL/O4b_gwak_cat12/O4b_cat1-chunked/ResNet_6d_narrow_band_corr15_NF_from_file/one_decade/outlier_config.h5 \
            --outlier-config ResNet_6d_narrow_band_selected-9_NF_features-no_context=/home/hongyin.chen/Container/GWAK/Outputs/infer/HL/O4b_gwak_cat12/O4b_cat1-loud_glitch/ResNet_6d_narrow_band_selected-9_NF_features-no_context/one_decade/outlier_config.h5
'''

import argparse
from pathlib import Path
import re
from typing import Iterable, Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator

from machinery.loggers import gwak_output_dir

from access.trigger_io import resolve_oulier_config
from access.trigger_handler_new import (
    categorize_triggers,
    find_missing_intervals,
    find_trigger_files,
    load_triggers,
    select_triggers_in_intervals,
    write_triggers,
)


HISTOGRAM_RANGES = {
    "frequency": (30, 10000),
    "snr": (4, 3000),
    "q": (4, 150),
}
SEGMENT_PATTERN = re.compile(r"-(\d+)-(\d+)\.h5$")


def apply_omicron_event_windows(
    outlier_result: Mapping[str, np.ndarray],
    ifo: str,
    check_buffer: float = 5.0,
    correction: float = -1.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply GWAK-to-IFO timing offsets and the Omicron comparison buffer."""
    event_starts = np.asarray(outlier_result["event_start"], dtype=float)
    event_ends = np.asarray(outlier_result["event_end"], dtype=float)
    shifts = np.asarray(outlier_result["shifts"], dtype=float)

    if ifo == "H1":
        starts = event_starts - check_buffer
        ends = event_ends + check_buffer
    elif ifo == "L1":
        starts = event_starts + shifts - check_buffer
        ends = event_ends + shifts + check_buffer
    else:
        raise ValueError(f"Unsupported IFO: {ifo}")

    return starts + correction, ends + correction


def omicron_trigger_path(
    trigger_root: Path | str,
    ifo: str,
    channel: str,
) -> Path:
    """Build the standard Omicron archive directory for an IFO/channel."""
    channel_tag = channel.replace(":", "_")
    return Path(trigger_root) / ifo / f"{channel_tag}_OMICRON"


def plot_trigger_comparison(
    triggers: np.ndarray,
    outlier_triggers: np.ndarray,
    ifo: str,
    channel: str,
    segment_time: float,
    outlier_time: float,
    output_path: Path | str,
    category: str | None = None,
) -> None:
    """Save normalized Omicron histograms and a category-specific comparison."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    histogram_names = tuple(HISTOGRAM_RANGES)
    figure = plt.figure(figsize=(14, 7))
    grid = figure.add_gridspec(2, 3, height_ratios=(1, 1))
    axes = [figure.add_subplot(grid[0, 0])]
    axes.extend(
        figure.add_subplot(grid[0, column], sharey=axes[0])
        for column in range(1, 3)
    )
    for axis in axes[1:]:
        axis.tick_params(axis="y", labelleft=False)

    for name, axis in zip(histogram_names, axes):
        bins = np.geomspace(*HISTOGRAM_RANGES[name], 20)
        trigger_counts, _ = np.histogram(triggers[name], bins=bins)
        outlier_counts, _ = np.histogram(outlier_triggers[name], bins=bins)

        axis.stairs(
            trigger_counts / len(triggers)
            if len(triggers)
            else np.zeros_like(trigger_counts),
            bins,
            label="omicron",
        )
        if len(outlier_triggers):
            axis.stairs(
                outlier_counts / len(outlier_triggers),
                bins,
                label="outlier",
            )
        else:
            axis.plot([], [], label="outlier (no triggers)")
        axis.set_xlabel(name)
        axis.set_xscale("log")
        axis.xaxis.set_major_locator(LogLocator(base=10))
        if category:
            axis.set_ylim(1e-5, 1)
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10))
        axis.grid(True, axis="x", which="major")
        axis.grid(True, axis="y", which="major")

    axes[0].set_ylabel("ratio")
    category_label = f"_{category.upper()}" if category else ""
    axes[1].set_title(f"Normalized Histogram: {ifo}:{channel}{category_label}")
    axes[-1].legend()

    comparison_axis = figure.add_subplot(grid[1, :])
    if category:
        if len(triggers):
            comparison_axis.scatter(
                triggers["frequency"],
                triggers["snr"],
                s=10,
                alpha=0.5,
                label=f"omicron: {len(triggers)} trg. in {segment_time:.0f} s",
            )
        if len(outlier_triggers):
            comparison_axis.scatter(
                outlier_triggers["frequency"],
                outlier_triggers["snr"],
                s=10,
                label=f"outlier: {len(outlier_triggers)} trg. in {outlier_time:.0f} s",
            )
        comparison_axis.set_title("SNR - Frequency")
        comparison_axis.set_xlabel("frequency [Hz]")
        comparison_axis.set_ylabel("snr")
        comparison_axis.set_ylim(5, 1500)
        comparison_axis.set_xscale("log")
        comparison_axis.set_yscale("log")
        if len(triggers) or len(outlier_triggers):
            comparison_axis.legend()
        else:
            comparison_axis.text(
                0.5,
                0.5,
                "No triggers in this category",
                ha="center",
                va="center",
                transform=comparison_axis.transAxes,
            )
    else:
        t_window = 600
        if len(triggers):
            t_min = np.min(triggers["time"])
            t_max = np.max(triggers["time"])
            bins = np.arange(t_min, t_max + t_window, t_window)
            if len(bins) < 2:
                bins = np.array([t_min, t_min + t_window])
            omi_counts, _ = np.histogram(triggers["time"], bins=bins)
            comparison_axis.stairs(
                omi_counts,
                bins,
                label=f"omicron: {len(triggers)} trg. in {segment_time:.0f} s",
            )
        if len(outlier_triggers):
            if not len(triggers):
                t_min = np.min(outlier_triggers["time"])
                t_max = np.max(outlier_triggers["time"])
                bins = np.arange(t_min, t_max + t_window, t_window)
                if len(bins) < 2:
                    bins = np.array([t_min, t_min + t_window])
            out_counts, _ = np.histogram(outlier_triggers["time"], bins=bins)
            comparison_axis.stairs(
                out_counts,
                bins,
                label=f"outlier: {len(outlier_triggers)} trg. in {outlier_time:.0f} s",
            )
        comparison_axis.set_title(
            f"Trigger times (bin width: {t_window} s): {ifo}:{channel}"
        )
        comparison_axis.set_xlabel("Trigger time [GPS seconds]")
        comparison_axis.set_ylabel("Number of triggers")
        comparison_axis.set_yscale("log")
        comparison_axis.legend(loc=1)

    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_path)
    plt.close(figure)


def run_omicron_check(
    outlier_configs: Mapping[str, Path | str],
    project_name: str,
    out_dir: Path | str | None = None,
    trigger_root: Path | str = "/home/detchar/triggers",
    ifos: Iterable[str] = ("H1", "L1"),
    channel: str = "GDS_CALIB_STRAIN_NOLINES",
    check_buffer: float = 5.0,
    correction: float = -1.25,
) -> None:
    """Run the Omicron comparison workflow for each outlier model."""
    for outlier_name, outlier_path in outlier_configs.items():
        # 1. Load outlier-event metadata and create the model output directory.
        outlier_result = resolve_oulier_config(outlier_path).get_full_result()
        output_dir = gwak_output_dir( suffix=f'omicron_check/{project_name}/{outlier_name}' )()
        print(f'the output_dir: {output_dir}')
        output_dir.mkdir(parents=True, exist_ok=True)

        for ifo in ifos:
            # 2. Translate GWAK intervals to detector time, including margins.
            interval_starts, interval_ends = apply_omicron_event_windows(
                outlier_result,
                ifo,
                check_buffer=check_buffer,
                correction=correction,
            )
            if interval_starts.size == 0:
                raise ValueError(
                    f"{outlier_path} contains no outlier intervals for {ifo}"
                )

            # 3. Find and load Omicron files covering the requested intervals.
            trigger_dir = omicron_trigger_path(trigger_root, ifo, channel)
            files, segments = find_trigger_files(
                trigger_dir,
                interval_starts,
                interval_ends,
                segment_pattern=SEGMENT_PATTERN,
            )
            if not files:
                raise FileNotFoundError(
                    f"No Omicron trigger files for {ifo}:{channel} overlap "
                    f"{outlier_name}"
                )
            triggers = load_triggers(files)

            # 4. Select coincident triggers and split both populations by DQ.
            outlier_triggers = select_triggers_in_intervals(
                triggers,
                interval_starts,
                interval_ends,
            )
            categorized_triggers = categorize_triggers(triggers)
            categorized_outliers = categorize_triggers(outlier_triggers)
            segment_time = sum(end - start for start, end in segments)
            outlier_time = sum(
                ends - starts
                for starts, ends in zip(interval_starts, interval_ends)
            )

            # 5. Plot overall and category-specific trigger comparisons.
            plot_trigger_comparison(
                triggers,
                outlier_triggers,
                ifo,
                channel,
                segment_time,
                outlier_time,
                output_dir / f"{ifo}:{channel}.png",
            )
            for category in ("cat1", "cat2"):
                plot_trigger_comparison(
                    categorized_triggers[category],
                    categorized_outliers[category],
                    ifo,
                    channel,
                    segment_time,
                    outlier_time,
                    output_dir / f"{ifo}:{channel}_{category}.png",
                    category=category,
                )

            # 6. Save selected triggers and intervals with no selected trigger.
            missing = find_missing_intervals(
                outlier_triggers,
                interval_starts,
                interval_ends,
            )
            write_triggers(
                outlier_triggers,
                output_dir / f"{ifo}_triggers.h5",
                missing,
            )
            print(
                f"{outlier_name} {ifo}: "
                f"{len(outlier_triggers)} outlier triggers, "
                f"{len(missing)} missing intervals"
            )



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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare GWAK outliers against Omicron triggers."
    )
    parser.add_argument(
        "--outlier-config",
        action="append",
        required=True,
        help="NAME=/path/to/outlier_config.h5 (repeatable)",
    )
    parser.add_argument("--project-name", default="omicron_check_new")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=gwak_output_dir()(),
    )
    parser.add_argument(
        "--trigger-root",
        type=Path,
        default=Path("/home/detchar/triggers"),
    )
    parser.add_argument("--ifos", nargs="+", default=["H1", "L1"])
    parser.add_argument("--channel", default="GDS_CALIB_STRAIN_NOLINES")
    parser.add_argument("--check-buffer", type=float, default=5.0)
    parser.add_argument("--correction", type=float, default=-1.25)
    args = parser.parse_args()
    args.outlier_configs = parse_config_pairs(args.outlier_config)
    return args


def main() -> None:
    args = parse_args()
    run_omicron_check(
        outlier_configs=args.outlier_configs,
        project_name=args.project_name,
        out_dir=args.out_dir,
        trigger_root=args.trigger_root,
        ifos=args.ifos,
        channel=args.channel,
        check_buffer=args.check_buffer,
        correction=args.correction,
    )


if __name__ == "__main__":
    main()
