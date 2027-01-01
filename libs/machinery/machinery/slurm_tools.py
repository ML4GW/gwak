
import re
import io
import os
import time
import yaml
import logging
import subprocess

from typing import Union, Optional
from pathlib import Path
from textwrap import dedent
from machinery import gwak_logger, gwak_dir

def wait_for_file(path, timeout=6000, interval=1):
    start = time.time()
    while not os.path.exists(path):
        if time.time() - start > timeout:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(interval)

def write_export_config(
    **export_kwargs
):

    # Load the arguments in main eport file
    with open(export_kwargs["export_config_file"], "r") as yaml_file:
        export_args = yaml.safe_load(yaml_file)

    # Replace the arguments for inference
    for key, item in export_kwargs.items():

        if key in ("export_config_file", "export_job_dir"):
            continue
        export_args[key] = item

    # Write the and save the new arguments
    export_config = Path(export_kwargs["export_job_dir"]) / "export.yaml"
    with open(export_config, "w") as yaml_file:

        for key, value in export_args.items():
            if value is None:
                value = "null"
            yaml_file.write(f"{key}: {value}\n")

    return export_config


def _symlinks_killer() -> str:
    """Return a Bash EXIT trap that replaces symlinks with actual files."""
    return dedent("""\
        flatten_symlinks() {
            while IFS= read -r -d '' symlink; do
                if target=$(readlink -f "$symlink") && [[ -f "$target" ]]; then
                    cp --remove-destination "$target" "$symlink"
                else
                    rm -f "$symlink"
                fi
            done < <(find "$CONTAINER_OUTPUT_DIR" -type l -print0)
        }

        trap flatten_symlinks EXIT
    """)

def write_trainer_bash_file(
    job_dir: Path,
    ifo_mode: str,
    data_tag: str,
    prefix: str,
    osdf_data_root: str,
    wandb_mode: str = "offline",
    num_cores: int = 4,
):
    """ Bash executable for one condor_train job.

    Arguments:
        osdf_data_url -- OSDF collection holding {ifo_mode}/{data_tag},
            pulled into the EP scratch before training.
        wandb_mode -- WANDB_MODE inside the job; the EP has no wandb key.
    """

    bash_file = job_dir / "condor_train.sh"
    # Add the symlinks killer to the bash script
    header = [
        "#!/bin/bash",
        "set -euo pipefail",
        "",
        "SCRATCH=${_CONDOR_SCRATCH_DIR:-$PWD}",
        "GWAK_ROOT=${GWAK_ROOT:-/opt/gwak}",
        "",
        "# Update environment variables for GWAK directories",
        "export GWAK_OUTPUT_DIR=$SCRATCH/muted_dir",
        "export GWAK_DATA_DIR=$SCRATCH/Data",
        "export CONTAINER_OUTPUT_DIR=$SCRATCH/Outputs",
        "export GWAK_LOG_DIR=$CONTAINER_OUTPUT_DIR/logs",
        "export GWAK_LOUVRE_DIR=$CONTAINER_OUTPUT_DIR/louvre",
        "export IMAGE_DIR=$SCRATCH/images",
        f"export WANDB_MODE={wandb_mode}",
        "",
        f"OSDF_SRC={osdf_data_root}",
        f"DEST=$GWAK_DATA_DIR/{ifo_mode}/{data_tag}",
        "",
        "# Enforce snakemake to use the correct paths settings.",
        "cat > \"$SCRATCH/paths.yaml\" <<EOF",
        "paths:",
        "    gwak_root: $GWAK_ROOT",
        "    gwak_output_dir: $GWAK_OUTPUT_DIR",
        "    gwak_data_dir: $GWAK_DATA_DIR",
        "    gwak_log_dir: $GWAK_LOG_DIR",
        "    gwak_louvre_dir: $GWAK_LOUVRE_DIR",
        "    image_dir: $IMAGE_DIR",
        "    container_output_dir: $CONTAINER_OUTPUT_DIR",
        "EOF",
        "",
        f"mkdir -p \"$GWAK_DATA_DIR/{ifo_mode}\"",
        "mkdir -p \"$CONTAINER_OUTPUT_DIR\"",
    ]

    with bash_file.open("w") as sh_file:
        sh_file.write("\n".join(header))
        sh_file.write("\n")
        sh_file.write("\n")
        # Register cleanup handler
        sh_file.write("# Replace symlinks with actual files on exit\n")
        sh_file.write(_symlinks_killer())
        sh_file.write("\n")
        # Transfer data
        sh_file.write("# Transfer data from OSDF to local scratch\n")
        sh_file.write('pelican object get -r "$OSDF_SRC" "$DEST"\n')
        sh_file.write('du -sh "$DEST"\n')
        sh_file.write("\n")
        # Run training
        sh_file.write("# Run snakemake for the condor_train job\n")
        sh_file.write('cd "$GWAK_ROOT"\n')
        sh_file.write('snakemake --directory "$CONTAINER_OUTPUT_DIR" \\\n')
        sh_file.write('    --configfile "$SCRATCH/paths.yaml" \\\n')
        sh_file.write(f'    -c{num_cores} \\\n')
        sh_file.write(f'    "$CONTAINER_OUTPUT_DIR/models/{prefix}/combination/model_JIT.pt"\n')

    bash_file.chmod(0o755)
    return bash_file

def write_slurm_config(
    kwargs,
    job_dir,
    export_config,
    infer_config,
    fetch_data: None
):

    deploy_dir = gwak_dir(suffix="gwak/deploy")()
    pyproject_toml = deploy_dir / "pyproject.toml"
    data_toml = gwak_dir(suffix="gwak/data")(append_path="pyproject.toml")
    env_setting = gwak_dir()(append_path=".gwak/env.sh")
    filename = job_dir / "submit.slurm" 
    deploy_app_path = deploy_dir
    # Extra commands
    if fetch_data is not None:
        # ToDo: let the data reading config trace data version
        data_cmd = (
            f"uv run --project {data_toml} "
            "python gwak/data/data/cli.py "
            "--config /n/home10/andy802/anti-gravity/gwak/gwak/data/configs/o4b.cat1-full_strain-HL.yaml "
            "get_strain "
            f"--segments {job_dir}/data/segments.npy "
            f"--logger {job_dir}/data_loadding.log"
        )
    else:
        data_cmd = " "
    # Deploy commands
    export_cmd = (
        f"uv run --project {pyproject_toml} "
        f"{kwargs['deploy_cmd']['export'][0]} "
        f"--config {export_config} " # Modify this to follow run dir
        # f"--output_dir {job_dir}/export"
    )

    infer_cmd = (
        f"uv run --project {pyproject_toml} "
        f"{kwargs['deploy_cmd']['infer'][0]} "
        f"--config {infer_config}"
    )

    # GPU setting
    kwargs["gres"] = f"gpu:{kwargs['gpu_per_node']}"
    if kwargs["gpu_card"] is not None:
        kwargs["gres"] = f"gpu:{kwargs['gpu_card']}:{kwargs['gpu_per_node']}"


    config_content = ["#!/bin/bash"]
    for item, key in kwargs.items():

        if item in (
            "gpu_card", 
            "gpu_per_node", 
            "cmd", 
            "deploy_cmd"
        ):
            continue

        config_content.append(f"#SBATCH --{item}={key}")

    config_content.append("")
    config_content.append(f"source {env_setting}")
    config_content.append(f"cd $GWAK_ROOT")
    cmds = kwargs.get("cmd") or []
    for cmd in cmds:
        config_content.append(cmd)
    config_content.append(export_cmd)
    config_content.append(data_cmd)
    config_content.append(infer_cmd)
    config_content.append("")

    with open(filename, "w") as f:
        f.write("\n".join(config_content))

    logging.info(f"SLURM script written to: {filename}")
    return filename

def write_infer_core_config(
    keep_fname_dir: bool = False,
    **infer_core_kwargs
):
    """ keep_fname_dir -- Write full strain paths instead of basenames. """

    yaml_file = Path(infer_core_kwargs["job_dir"]) / "infer.yaml"

    with open(yaml_file, "w") as f:
        for key, value in infer_core_kwargs.items():
            if key == "fnames" and isinstance(value, list):
                f.write(f"{key}:\n")
                for item in value:
                    item = Path(item) if keep_fname_dir else Path(item).name
                    f.write(f"  - {item}\n")

            elif key == "segments" and isinstance(value, list):
                f.write(f"{key}:\n")
                for item in value:
                    f.write(f"  - {item}\n")

            else:
                if value is None:
                    value = "null"
                f.write(f"{key}: {value}\n")

    return yaml_file

def write_infer_config(
    job_dir: Path,
    result_dir: Path,
    triton_server_ip,
    grpc_port,
    gwak_streamer,
    sequence_id,
    strain_file: Union[str, Path],
    data_format: str,
    shifts:list,
    psd_length:float,
    stride_batch_size:int,
    ifos:list,
    kernel_size:int,
    dim_split:list,
    sample_rate=2048,
    inference_sampling_rate=1,
):

    job_dir.mkdir(parents=True, exist_ok=True)
    config_file = job_dir / "config.yaml"

    with open(config_file, "w") as f:
        for key, value in locals().items():  # Loop through all function arguments
            if key in ("config_file", "f"):
                continue

            f.write(f"{key}: {value}\n")  # Write each key-value pair

    return config_file
