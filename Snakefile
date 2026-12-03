import os
from copy import deepcopy
from pathlib import Path


GWAK_ROOT = Path(workflow.basedir).resolve()
DEFAULT_CONFIG = GWAK_ROOT / "setups" / "config.yaml"
LOCAL_SETUP_CONFIG_FILE = GWAK_ROOT / "setups" / "config.local.yaml"

include: GWAK_ROOT / "setups/smk_keyword.smk"
include: GWAK_ROOT / "setups/setup.smk"
include: GWAK_ROOT / "gwak/data/data.smk"
include: GWAK_ROOT / "gwak/train/train.smk"
include: GWAK_ROOT / "gwak/deploy/deploy.smk"
include: GWAK_ROOT / "gwak/postselection/postselection.smk"

# Working config
ana_ver_list = [
    "O4b_gwak_cat12"
]
ifos_list = ["HL"]
data_ver_list = [
    "O4b_cat1-loud_glitch",
]
cl_config_list = [
    "ResNet_6d_narrow_band",
    # "StratRes_TF_gwak",       # SNR-stratified residual child (gwak/train/README_stratres.md); use with fm "Mahalanobis"
]
coh_mode_list = [
    "selected-9",
]
fm_config_list = [
    # "NF_em-feature_context",
    "NF_features-no_context.test",
    # "NF_features-em_context",
    # "Mahalanobis",            # Mahalanobis distance from the background (gwak/train/train/mahalanobis.py)
]
noise_run_list = [
    "one_decade"
]
foreground_run_list = [
    "bbc-short-0", "bbc-short-1"
]
run_name_list = noise_run_list + foreground_run_list

rule gwak_init:
    input: rules.bootstrap_complete.output

rule build_containers:
    input: 
        expand(rules.build_project_container.output,
            project_name=[
                # "data",
                "train",
                "deploy"
            ]
        )

rule build_containers_to_osdf:
    input:
        expand(rules.build_project_container_to_osdf.output,
            project_name=[
                # "data",
                "train",
                "deploy"
            ]
        )

rule pull_all:
    input:
        expand(rules.pull_data_from_segments.output,
            segment_type=[
                # "o4.strain",
                "o4.cat3-strain",
                # 'o4b.bbc-background-2',
                # 'o4b.short-0-2',
                # 'o4b.short-1-2',
                # 'o4b.short-0-0',
                # 'o4b.short-1-0'
            ],
            ifos=ifos_list
        )

rule train_all:
    input:
        expand(
            rules.combine_models.output,
            data_ver=data_ver_list,
            ifo_mode=ifos_list,
            cl_config=cl_config_list,
            coh_mode=coh_mode_list,
            fm_config=fm_config_list,
        )

rule condor_train_all:
    input:
        expand(
            rules.condor_train_rules.output,
            ifo_mode=ifos_list,
            data_ver=data_ver_list,
            cl_config=cl_config_list,
            coh_mode=coh_mode_list,
            fm_config=fm_config_list,
        )

rule scan_all:
    input:
        expand(
            rules.condor_infer.output,
            ifo_mode=ifos_list,
            ana_ver=ana_ver_list,
            data_ver=data_ver_list,
            cl_config=cl_config_list,
            coh_mode=coh_mode_list,
            fm_config=fm_config_list,
            run_name=run_name_list
        )

rule benchmark:
    input:
        expand(
            rules.scan_outlier.output \
            + rules.find_outlier_segs.output \
            + rules.plot_bbc_benchmark.output,
            ifo_mode=ifos_list,
            ana_ver=ana_ver_list,
            data_ver=data_ver_list,
            cl_config=cl_config_list,
            coh_mode=coh_mode_list,
            fm_config=fm_config_list,
            noise_run=noise_run_list,
            run_name=run_name_list,
        )

rule save_all_embd: 
    input:
        expand(
            rules.make_signal_embeddings.output,
            ifo_mode=ifos_list,
            data_ver=data_ver_list,
            cl_config=cl_config_list,
            coh_mode=coh_mode_list
        )