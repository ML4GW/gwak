cl_configs = [
    'Astroconformer',
    'iTransformer',
    'ResNet',
    "ResNet_6d",
    "ResNet_6d_split",
    "ResNet_6d_narrow_band",
    "ResNet_6d_narrow_band.test",
    "Random_6d",
    "ResNet_6d.test",
    "SupCon_TF_gwak",
    "StratRes_TF_gwak",
    "SupCon_TF_study",
    "CurRes_TF_study",
]
# Two-stage embedders: child config -> parent config.
# Rule train_cl_child trains the child from the parent's model_JIT.pt.
cl_parents = {
    "StratRes_TF_gwak": "SupCon_TF_gwak",
    "CurRes_TF_study": "SupCon_TF_study",     # SNR-curriculum child, all signal classes (README_curriculum.md)
}
feature_modes = [
    "real",
    "real_imag",
    "abs",
    "random",
    "random2",
    "corr15",
    "corr21",
    "selected-9",
    "selected-8",
]
fm_configs = [
    'NF_onlyBkg',
    "NF_from_file",

    "NF_em-no_context",
    "NF_em-no_context.test",
    "NF_em-feature_context",
    "NF_em-feature_context.test",
    "NF_features-no_context",
    "NF_features-no_context_s8",
    "NF_features-no_context.test",
    "NF_features-em_context",
    "NF_features-em_context.test",

    "NF_from_file.test",
    'FM_multiSignalAndBkg',
    "Mahalanobis",
    "TwoDistance",
    "TwoDistanceStrain",
]

wildcard_constraints:
    ifo_mode   = '|'.join([x for x in ifo_modes]),
    data_ver   = '|'.join([x for x in data_ver_to_path.keys()]),
    cl_config  = '|'.join([x for x in cl_configs]),
    coh_mode = '|'.join([x for x in feature_modes]),
    fm_config  = '|'.join([x for x in fm_configs]),

ruleorder: train_cl_child > train_cl
ruleorder: production_train_cl_child > production_train_cl
ruleorder: train_mahalanobis > train_fm
ruleorder: production_train_mahalanobis > production_train_fm
ruleorder: train_two_distance > train_fm
ruleorder: production_train_two_distance > production_train_fm
ruleorder: train_two_distance_strain > train_fm
ruleorder: combine_models_strain > combine_models

rule train_cl:
    input:
        arg = GWAK_ROOT / "gwak/train/train/cli.py",
        config = GWAK_ROOT / 'gwak/train/configs/{cl_config}.yaml',
    output:
        model = Path(
            OUTPUT_DIR 
            / "models/{ifo_mode}/{data_ver}/{cl_config}/model_JIT.pt"
        )
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        logger_dir = directory(
            OUTPUT_DIR / "models/{ifo_mode}/{data_ver}/{cl_config}"
        ),
        # The omicron triggers can only generate on LDG cluster.
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
        num_ifos = lambda wildcards: ifos_to_ifo_num[wildcards.ifo_mode],
    shell:
        'source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} fit \
            --config {input.config} \
            --trainer.logger.save_dir {params.logger_dir} \
            --data.init_args.data_tag {params.data_tag} \
            --data.ifos {wildcards.ifo_mode} \
            --model.num_ifos {params.num_ifos} \
            --data.init_args.glitch_root {params.omicron}'

# Same as train_cl, but runs inside the train.sif container
rule production_train_cl:
    input:
        arg = GWAK_ROOT / "gwak/train/train/cli.py",
        config = GWAK_ROOT / 'gwak/train/configs/{cl_config}.yaml',
    output:
        model = Path(
            CONTAINER_OUTPUT_DIR
            / "models/{ifo_mode}/{data_ver}/{cl_config}/model_JIT.pt"
        )
    params:
        logger_dir = directory(
            CONTAINER_OUTPUT_DIR / "models/{ifo_mode}/{data_ver}/{cl_config}"
        ),
        # The omicron triggers can only generate on LDG cluster.
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
        num_ifos = lambda wildcards: ifos_to_ifo_num[wildcards.ifo_mode],
    shell:
        "/opt/env/bin/python {input.arg} fit \
            --config {input.config} \
            --trainer.logger.save_dir {params.logger_dir} \
            --data.init_args.data_tag {params.data_tag} \
            --data.ifos {wildcards.ifo_mode} \
            --model.num_ifos {params.num_ifos} \
            --data.init_args.glitch_root {params.omicron}"

# Second-stage embedder: same as train_cl, initialised from the model_JIT.pt
# of the parent config (cl_parents)
rule train_cl_child:
    wildcard_constraints:
        cl_config = '|'.join(cl_parents)
    input:
        arg = GWAK_ROOT / "gwak/train/train/cli.py",
        config = GWAK_ROOT / 'gwak/train/configs/{cl_config}.yaml',
        parent = lambda wildcards: (
            OUTPUT_DIR / "models" / wildcards.ifo_mode / wildcards.data_ver
            / cl_parents[wildcards.cl_config] / "model_JIT.pt"
        ),
    output:
        model = Path(
            OUTPUT_DIR
            / "models/{ifo_mode}/{data_ver}/{cl_config}/model_JIT.pt"
        )
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        logger_dir = directory(
            OUTPUT_DIR / "models/{ifo_mode}/{data_ver}/{cl_config}"
        ),
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
        num_ifos = lambda wildcards: ifos_to_ifo_num[wildcards.ifo_mode],
    shell:
        'source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} fit \
            --config {input.config} \
            --trainer.logger.save_dir {params.logger_dir} \
            --data.init_args.data_tag {params.data_tag} \
            --data.ifos {wildcards.ifo_mode} \
            --model.num_ifos {params.num_ifos} \
            --model.init_args.init_from {input.parent} \
            --data.init_args.glitch_root {params.omicron}'

# Same as train_cl_child, but runs inside the train.sif container
rule production_train_cl_child:
    wildcard_constraints:
        cl_config = '|'.join(cl_parents)
    input:
        arg = GWAK_ROOT / "gwak/train/train/cli.py",
        config = GWAK_ROOT / 'gwak/train/configs/{cl_config}.yaml',
        parent = lambda wildcards: (
            CONTAINER_OUTPUT_DIR / "models" / wildcards.ifo_mode / wildcards.data_ver
            / cl_parents[wildcards.cl_config] / "model_JIT.pt"
        ),
    output:
        model = Path(
            CONTAINER_OUTPUT_DIR
            / "models/{ifo_mode}/{data_ver}/{cl_config}/model_JIT.pt"
        )
    params:
        logger_dir = directory(
            CONTAINER_OUTPUT_DIR / "models/{ifo_mode}/{data_ver}/{cl_config}"
        ),
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
        num_ifos = lambda wildcards: ifos_to_ifo_num[wildcards.ifo_mode],
    shell:
        "/opt/env/bin/python {input.arg} fit \
            --config {input.config} \
            --trainer.logger.save_dir {params.logger_dir} \
            --data.init_args.data_tag {params.data_tag} \
            --data.ifos {wildcards.ifo_mode} \
            --model.num_ifos {params.num_ifos} \
            --model.init_args.init_from {input.parent} \
            --data.init_args.glitch_root {params.omicron}"

rule precompute_embeddings:
    input:
        arg = GWAK_ROOT / "gwak/train/train/precompute_embeddings.py",
        config = GWAK_ROOT / "gwak/train/configs/{cl_config}.yaml",
        embedding_model = expand(
            rules.train_cl.output.model,
            ifo_mode="{ifo_mode}",
            data_ver="{data_ver}",
            cl_config="{cl_config}",
        ),
    output:
        precom_data_dir = directory(
            OUTPUT_DIR / "data/{ifo_mode}/{data_ver}/{cl_config}/noise"
        )
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
    shell:
        "source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            --config {input.config} \
            --ifos {wildcards.ifo_mode} \
            --data_tag {params.data_tag} \
            --embedding-model {input.embedding_model} \
            --glitch-root {params.omicron} \
            --embeddings {output.precom_data_dir}/embeddings.npy \
            --correlations {output.precom_data_dir}/correlations.npy \
            --labels {output.precom_data_dir}/labels.npy \
            --means {output.precom_data_dir}/means.npy \
            --stds {output.precom_data_dir}/stds.npy \
            --signal-type noise \
            --nevents 1209600"

# --latent {output.precom_data_dir}/latent.npy \
# --feature_mode {wildcards.coh_mode} \

rule production_precompute_embeddings:
    input:
        arg = GWAK_ROOT / "gwak/train/train/precompute_embeddings.py",
        config = GWAK_ROOT / "gwak/train/configs/{cl_config}.yaml",
        embedding_model = expand(
            rules.production_train_cl.output.model,
            ifo_mode="{ifo_mode}",
            data_ver="{data_ver}",
            cl_config="{cl_config}",
        ),
    output:
        precom_data_dir = directory(
            CONTAINER_OUTPUT_DIR / "data/{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}/noise"
        )
    params:
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
    shell:
        "/opt/env/bin/python {input.arg} \
            --data_tag {params.data_tag} \
            --ifos {wildcards.ifo_mode} \
            --config {input.config} \
            --embedding-model {input.embedding_model} \
            --feature_mode {wildcards.coh_mode} \
            --glitch-root {params.omicron} \
            --means {output.precom_data_dir}/means.npy \
            --stds {output.precom_data_dir}/stds.npy \
            --embeddings {output.precom_data_dir}/embeddings.npy \
            --labels {output.precom_data_dir}/labels.npy \
            --correlations {output.precom_data_dir}/correlations.npy \
            --latent {output.precom_data_dir}/latent.npy \
            --signal-type noise \
            --nevents 100000"

# The same noise embeddings with loud Glitch kernels amplitude-shrunk before
# they are embedded (two_distance.shrink_glitches): the reference of rule
# train_two_distance. See README_two_distance.md.
rule precompute_embeddings_shrunk:
    input:
        arg = GWAK_ROOT / "gwak/train/train/precompute_embeddings.py",
        config = GWAK_ROOT / "gwak/train/configs/{cl_config}.yaml",
        embedding_model = expand(
            rules.train_cl.output.model,
            ifo_mode="{ifo_mode}",
            data_ver="{data_ver}",
            cl_config="{cl_config}",
        ),
    output:
        precom_data_dir = directory(
            OUTPUT_DIR / "data/{ifo_mode}/{data_ver}/{cl_config}/noise_shrunk"
        )
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
    shell:
        "source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            --config {input.config} \
            --ifos {wildcards.ifo_mode} \
            --data_tag {params.data_tag} \
            --embedding-model {input.embedding_model} \
            --glitch-root {params.omicron} \
            --embeddings {output.precom_data_dir}/embeddings.npy \
            --correlations {output.precom_data_dir}/correlations.npy \
            --labels {output.precom_data_dir}/labels.npy \
            --means {output.precom_data_dir}/means.npy \
            --stds {output.precom_data_dir}/stds.npy \
            --signal-type noise \
            --glitch-shrink 4.5 \
            --nevents 1209600"

rule production_precompute_embeddings_shrunk:
    input:
        arg = GWAK_ROOT / "gwak/train/train/precompute_embeddings.py",
        config = GWAK_ROOT / "gwak/train/configs/{cl_config}.yaml",
        embedding_model = expand(
            rules.production_train_cl.output.model,
            ifo_mode="{ifo_mode}",
            data_ver="{data_ver}",
            cl_config="{cl_config}",
        ),
    output:
        precom_data_dir = directory(
            CONTAINER_OUTPUT_DIR / "data/{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}/noise_shrunk"
        )
    params:
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
    shell:
        "/opt/env/bin/python {input.arg} \
            --data_tag {params.data_tag} \
            --ifos {wildcards.ifo_mode} \
            --config {input.config} \
            --embedding-model {input.embedding_model} \
            --feature_mode {wildcards.coh_mode} \
            --glitch-root {params.omicron} \
            --means {output.precom_data_dir}/means.npy \
            --stds {output.precom_data_dir}/stds.npy \
            --embeddings {output.precom_data_dir}/embeddings.npy \
            --labels {output.precom_data_dir}/labels.npy \
            --correlations {output.precom_data_dir}/correlations.npy \
            --latent {output.precom_data_dir}/latent.npy \
            --signal-type noise \
            --glitch-shrink 4.5 \
            --nevents 100000"

rule train_fm:
    input:
        arg = GWAK_ROOT / "gwak/train/train/cli_fm.py",
        config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
        precom_data_dir = rules.precompute_embeddings.output.precom_data_dir
    output:
        model = Path(
            OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "model_JIT.pt"
        ),
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        logger_dir = directory(
            OUTPUT_DIR / "models" 
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
        ),
    shell:
        'source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} fit \
            --config {input.config} \
            --trainer.logger.save_dir {params.logger_dir} \
            --model.feature_mode {wildcards.coh_mode} \
            --data.ifo {wildcards.ifo_mode} \
            --data.model_version {wildcards.cl_config} \
            --data.data_ver {wildcards.data_ver} '

rule production_train_fm:
    input:
        arg = GWAK_ROOT / "gwak/train/train/cli_fm.py",
        config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
        precom_data_dir = rules.production_precompute_embeddings.output.precom_data_dir
    output:
        model = Path(
            CONTAINER_OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "model_JIT.pt"
        ),
    params:
        logger_dir = directory(
            CONTAINER_OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
        ),
    shell:
        "/opt/env/bin/python {input.arg} fit \
            --config {input.config} \
            --trainer.logger.save_dir {params.logger_dir} \
            --model.feature_mode {wildcards.coh_mode} \
            --data.embedding_path {input.precom_data_dir}/embeddings.npy \
            --data.features_path {input.precom_data_dir}/correlations.npy"

# Mahalanobis background model in place of the flow: fitted in closed form from
# the precomputed background embeddings. Same output path as train_fm, so
# combine_models is unchanged.
rule train_mahalanobis:
    wildcard_constraints:
        fm_config = "Mahalanobis"
    input:
        arg = GWAK_ROOT / "gwak/train/train/mahalanobis.py",
        config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
        precom_data_dir = rules.precompute_embeddings.output.precom_data_dir
    output:
        model = Path(
            OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "model_JIT.pt"
        ),
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
    shell:
        'source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            --reference-dir {input.precom_data_dir} \
            --config {input.config} \
            --outfile {output.model}'

rule production_train_mahalanobis:
    wildcard_constraints:
        fm_config = "Mahalanobis"
    input:
        arg = GWAK_ROOT / "gwak/train/train/mahalanobis.py",
        config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
        precom_data_dir = rules.production_precompute_embeddings.output.precom_data_dir
    output:
        model = Path(
            CONTAINER_OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "model_JIT.pt"
        ),
    shell:
        "/opt/env/bin/python {input.arg} \
            --reference-dir {input.precom_data_dir} \
            --config {input.config} \
            --outfile {output.model}"

# Two-distance score in place of the flow (train/two_distance.py, README_two_distance.md):
# Mahalanobis distance from the background (with a glitch classifier) and from
# the glitches, combined into one score. Fitted from the precomputed noise
# embeddings; the signal embeddings are "not a glitch" examples for the
# classifier. Same output path as train_fm, so combine_models is unchanged.
rule train_two_distance:
    wildcard_constraints:
        fm_config = "TwoDistance"
    input:
        arg = GWAK_ROOT / "gwak/train/train/two_distance.py",
        config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
        precom_data_dir = rules.precompute_embeddings_shrunk.output.precom_data_dir,
        # output of rule make_signal_embeddings (defined further down)
        signal_data_dir = OUTPUT_DIR / "data/{ifo_mode}/{data_ver}/{cl_config}/all",
    output:
        model = Path(
            OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "model_JIT.pt"
        ),
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
    shell:
        'source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            --reference-dir {input.precom_data_dir} \
            --signal-dir {input.signal_data_dir} \
            --config {input.config} \
            --outfile {output.model}'

# The container path has no signal-embedding rule, so the glitch classifier is
# trained against background only there (see README_two_distance.md).
rule production_train_two_distance:
    wildcard_constraints:
        fm_config = "TwoDistance"
    input:
        arg = GWAK_ROOT / "gwak/train/train/two_distance.py",
        config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
        precom_data_dir = rules.production_precompute_embeddings_shrunk.output.precom_data_dir
    output:
        model = Path(
            CONTAINER_OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "model_JIT.pt"
        ),
    shell:
        "/opt/env/bin/python {input.arg} \
            --reference-dir {input.precom_data_dir} \
            --config {input.config} \
            --outfile {output.model}"

# ---------------------------------------------------------------------------
# Strain-level glitch classifier for arm A (train/glitch_classifier.py,
# fm_config TwoDistanceStrain). A copy of the trained embedder is fine-tuned
# as glitch-versus-rest classifier on saved kernels; the embedder is then
# rewritten to return [embedding ; glitch logit], and the two-distance score
# reads the logit from the last column. Not run in the container path.
rule make_classifier_kernels:
    input:
        arg = GWAK_ROOT / "gwak/train/train/precompute_embeddings.py",
        config = GWAK_ROOT / "gwak/train/configs/{cl_config}.yaml",
        embedding_model = expand(
            rules.train_cl.output.model,
            ifo_mode="{ifo_mode}",
            data_ver="{data_ver}",
            cl_config="{cl_config}",
        )
    output:
        kernel_dir = directory(
            OUTPUT_DIR / "data/{ifo_mode}/{data_ver}/{cl_config}/all_kernels"
        )
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
    shell:
        "source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            --config {input.config} \
            --ifos {wildcards.ifo_mode} \
            --data_tag {params.data_tag} \
            --embedding-model {input.embedding_model} \
            --glitch-root {params.omicron} \
            --embeddings {output.kernel_dir}/embeddings.npy \
            --correlations {output.kernel_dir}/correlations.npy \
            --labels {output.kernel_dir}/labels.npy \
            --kernels {output.kernel_dir}/kernels.npy \
            --signal-type all \
            --nevents 300000"

rule train_glitch_classifier:
    input:
        arg = GWAK_ROOT / "gwak/train/train/glitch_classifier.py",
        kernel_dir = rules.make_classifier_kernels.output.kernel_dir,
        embedding_model = rules.train_cl.output.model,
    output:
        model = Path(
            OUTPUT_DIR
            / "models/{ifo_mode}/{data_ver}/{cl_config}/glitch_classifier/model_JIT.pt"
        ),
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
    shell:
        "source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} train \
            --kernel-dir {input.kernel_dir} \
            --init-embedder {input.embedding_model} \
            --outfile {output.model}"

rule join_glitch_classifier:
    input:
        arg = GWAK_ROOT / "gwak/train/train/glitch_classifier.py",
        embedding_model = rules.train_cl.output.model,
        classifier = rules.train_glitch_classifier.output.model,
    output:
        model = Path(
            OUTPUT_DIR
            / "models/{ifo_mode}/{data_ver}/{cl_config}/with_glitch_logit/model_JIT.pt"
        ),
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
    shell:
        "source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} join \
            {input.embedding_model} {input.classifier} {output.model}"

# precompute_embeddings_shrunk with the joined embedder: [embedding ; logit]
rule precompute_embeddings_shrunk_logit:
    input:
        arg = GWAK_ROOT / "gwak/train/train/precompute_embeddings.py",
        config = GWAK_ROOT / "gwak/train/configs/{cl_config}.yaml",
        embedding_model = rules.join_glitch_classifier.output.model,
    output:
        precom_data_dir = directory(
            OUTPUT_DIR / "data/{ifo_mode}/{data_ver}/{cl_config}/noise_shrunk_logit"
        )
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
    shell:
        "source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            --config {input.config} \
            --ifos {wildcards.ifo_mode} \
            --data_tag {params.data_tag} \
            --embedding-model {input.embedding_model} \
            --glitch-root {params.omicron} \
            --embeddings {output.precom_data_dir}/embeddings.npy \
            --correlations {output.precom_data_dir}/correlations.npy \
            --labels {output.precom_data_dir}/labels.npy \
            --means {output.precom_data_dir}/means.npy \
            --stds {output.precom_data_dir}/stds.npy \
            --signal-type noise \
            --glitch-shrink 4.5 \
            --nevents 1209600"

rule train_two_distance_strain:
    wildcard_constraints:
        fm_config = "TwoDistanceStrain"
    input:
        arg = GWAK_ROOT / "gwak/train/train/two_distance.py",
        config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
        precom_data_dir = rules.precompute_embeddings_shrunk_logit.output.precom_data_dir,
    output:
        model = Path(
            OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "model_JIT.pt"
        ),
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
    shell:
        'source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            --reference-dir {input.precom_data_dir} \
            --config {input.config} \
            --outfile {output.model}'

# combine_models with the joined embedder in the embedder slot
rule combine_models_strain:
    wildcard_constraints:
        fm_config = "TwoDistanceStrain"
    input:
        arg = GWAK_ROOT / "gwak/train/train/combine_models.py",
        embedding_model = rules.join_glitch_classifier.output.model,
        fm_model = rules.train_two_distance_strain.output.model,
        embd_config = GWAK_ROOT / 'gwak/train/configs/{cl_config}.yaml',
        fm_config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
    output:
        model = Path(
            OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "combination/model_JIT.pt"
        ),
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
    shell:
        'source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            {input.embedding_model} \
            {input.fm_model} \
            --feature_mode {wildcards.coh_mode} \
            --embd_config {input.embd_config} \
            --fm_config {input.fm_config} \
            --outfile {output.model} '

rule combine_models:
    input:
        arg = GWAK_ROOT / "gwak/train/train/combine_models.py",
        config = GWAK_ROOT / 'gwak/train/configs/{cl_config}.yaml',
        embedding_model = rules.train_cl.output.model,
        fm_model = rules.train_fm.output.model,
        embd_config = GWAK_ROOT / 'gwak/train/configs/{cl_config}.yaml',
        fm_config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
    output:
        model = Path(
            OUTPUT_DIR / "models" 
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "combination/model_JIT.pt"
        ),
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
    shell:
        'source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            {input.embedding_model} \
            {input.fm_model} \
            --feature_mode {wildcards.coh_mode} \
            --embd_config {input.embd_config} \
            --fm_config {input.fm_config} \
            --outfile {output.model} '

rule production_combine_models:
    input:
        arg = GWAK_ROOT / "gwak/train/train/combine_models.py",
        embd_config = GWAK_ROOT / 'gwak/train/configs/{cl_config}.yaml',
        fm_config = GWAK_ROOT / "gwak/train/configs/{fm_config}.yaml",
        embedding_model = rules.production_train_cl.output.model,
        fm_model = rules.production_train_fm.output.model,
    output:
        model = Path(
            CONTAINER_OUTPUT_DIR / "models"
            / "{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
            / "combination/model_JIT.pt"
        ),
    shell:
        "/opt/env/bin/python {input.arg} \
            {input.embedding_model} \
            {input.fm_model} \
            --feature_mode {wildcards.coh_mode} \
            --embd_config {input.embd_config} \
            --fm_config {input.fm_config} \
            --outfile {output.model} "

# snakemake -c1 $CONTAINER_OUTPUT_DIR/condor/train/HL/O4b_cat1-chunked/ResNet_6d.test/Outputs/model_JIT.pt
rule condor_train_rules:
    input:
        arg = GWAK_ROOT / "gwak/train/train/condor_handler.py",
        config = GWAK_ROOT / "gwak/train/configs/train_condor.yaml",
        cl_config = GWAK_ROOT / "gwak/train/configs/{cl_config}.yaml",
        image = IMAGE_DIR / "train.sif"
    output:
        directory(
            CONTAINER_OUTPUT_DIR
            / "condor/train/{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
        )
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
    shell:
        "source {params.gwak_env}; set -x; uv run \
            --project {params.pyproject} python {input.arg} \
            --config {input.config} \
            --ifo_mode {wildcards.ifo_mode} \
            --data_ver {wildcards.data_ver} \
            --data_tag {params.data_tag} \
            --cl_config {wildcards.cl_config} \
            --feature_mode {wildcards.coh_mode} \
            --fm_config {wildcards.fm_config}"


rule make_offline_dataset:
    input:
        arg = GWAK_ROOT / "gwak/train/train/make_offline_dataset.py"
    output:
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        ifo_mode = 'HL',
        num_samples = 1_000_000,
        # dataset = 'train',
        # dataset = 'val',
        dataset = 'test',
        # data_tag = "O4b_cat1-loud_glitch"
        data_tag = lambda wildcards: data_ver_to_path["O4b_cat1-loud_g-16_psd"],
    shell:
        "source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            {params.ifo_mode} \
            {params.num_samples} \
            {params.dataset} \
            {params.data_tag}"


rule make_signal_embeddings:
    input:
        arg = GWAK_ROOT / "gwak/train/train/precompute_embeddings.py",
        config = GWAK_ROOT / "gwak/train/configs/{cl_config}.yaml",
        embedding_model = expand(
            rules.train_cl.output.model,
            ifo_mode="{ifo_mode}",
            data_ver="{data_ver}",
            cl_config="{cl_config}",
        )
    output:
        precom_data_dir = directory(
            OUTPUT_DIR / "data/{ifo_mode}/{data_ver}/{cl_config}/all"
        )
    params:
        gwak_env = GWAK_ROOT / ".gwak/env.sh",
        pyproject = GWAK_ROOT / "gwak/train/pyproject.toml",
        omicron = lambda wildcards: (
            DATA_DIR / wildcards.ifo_mode / "omicron" / "O4_MDC_background_snr-g10"
        ),
        data_tag = lambda wildcards: data_ver_to_path[wildcards.data_ver],
    shell:
        "source {params.gwak_env}; uv run \
            --project {params.pyproject} python {input.arg} \
            --config {input.config} \
            --ifos {wildcards.ifo_mode} \
            --data_tag {params.data_tag} \
            --embedding-model {input.embedding_model} \
            --glitch-root {params.omicron} \
            --embeddings {output.precom_data_dir}/embeddings.npy \
            --correlations {output.precom_data_dir}/correlations.npy \
            --labels {output.precom_data_dir}/labels.npy \
            --means {output.precom_data_dir}/means.npy \
            --stds {output.precom_data_dir}/stds.npy \
            --signal-type all \
            --nevents 100000"

# rule compare_embeddings:
#     input:
#         data_dir = DATA_DIR / "O4_MDC_background_snr-g10-chunked/HL/"
#     params:
#         config = GWAK_ROOT / 'gwak/train/configs/resnet_kl1.0_bs512.yaml',
#         models_to_compare = [OUTPUT_DIR / 'resnet_kl1.0_bs512_HL/model_JIT.pt', OUTPUT_DIR / 's4_kl1.0_bs256_HL/model_JIT.pt'],
#         plot_dir = OUTPUT_DIR / 'plots/compare_embeddings/'
#     shell:
#         'mkdir -p {params.plot_dir}; '
#         'cd gwak/train; uv run python train/compare_embeddings.py {params.models_to_compare} \
#             --config {params.config} \
#             --data-dir {input.data_dir} \
#             --output {params.plot_dir} \
#             --nevents 1024'


# rule train_wnb_classifier:
#     params:
#         artefact = directory(OUTPUT_DIR / 'ResNet_HL_FM_multiSignalAndBkg/'),
#         embeddings = OUTPUT_DIR / 'ResNet_signals_HL/embeddings.npy',
#         data_dir = DATA_DIR / 'O4_MDC_background_snr-g10-chunked/HL/',
#         config = GWAK_ROOT / 'gwak/train/configsFM_multiSignalAndBkg.yaml',
#         means = OUTPUT_DIR / 'ResNet_signals_HL/means.npy',
#         stds = OUTPUT_DIR / 'ResNet_signals_HL/stds.npy',
#         labels = OUTPUT_DIR / 'ResNet_signals_HL/labels.npy'
#     shell:
#         'cd gwak/train; uv run python train/cli_fm.py fit --config {params.config} \
#             --trainer.logger.save_dir {params.artefact} \
#             --model.means {params.means} \
#             --model.stds {params.stds} \
#             --data.embedding_path {params.embeddings} \
#             --data.labels_path {params.labels} '

# rule train_sg_classifier:
#     params:
#         artefact = directory(OUTPUT_DIR / 'ResNet_HL_FM_multiSignalAndBkg/'),
#         embeddings = OUTPUT_DIR / 'ResNet_signals_HL/embeddings.npy',
#         data_dir = DATA_DIR / 'O4_MDC_background_snr-g10-chunked/HL/',
#         config = GWAK_ROOT / 'gwak/train/configsFM_multiSignalAndBkg.yaml',
#         means = OUTPUT_DIR / 'ResNet_signals_HL/means.npy',
#         stds = OUTPUT_DIR / 'ResNet_signals_HL/stds.npy',
#         labels = OUTPUT_DIR / 'ResNet_signals_HL/labels.npy'
#     shell:
#         'cd gwak/train; uv run python train/cli_fm.py fit --config {params.config} \
#             --trainer.logger.save_dir {params.artefact} \
#             --model.means {params.means} \
#             --model.stds {params.stds} \
#             --data.embedding_path {params.embeddings} \
#             --data.labels_path {params.labels} '


# rule make_plots_i:
#     input:
#         embedding_model = expand(rules.train_cl.output.model,
#             cl_config='{cl_config}',
#             ifos='{ifos}'),
#         fm_model = expand(rules.train_fm.output.model,
#             fm_config='{fm_config}',
#             cl_config='{cl_config}',
#             ifos='{ifos}'),
#     params:
#         data_dir = 'output/BBC_AnalysisReady_Cat12/{ifos}/',
#         config = 'train/configs/{cl_config}.yaml',
#         conditioning = lambda wildcards: "True" if "conditioning" in wildcards.fm_config else "False"
#     output:
#         directory('output/plots/{cl_config}_{fm_config}_{ifos}/'),
#     shell:
#         'mkdir -p {output}; '
#         'cd gwak/train; uv run python train/plots.py \
#             --embedding-model {input.embedding_model} \
#             --fm-model {input.fm_model} \
#             --data-dir {params.data_dir} \
#             --ifos {wildcards.ifos} \
#             --config {params.config} \
#             --output {output} \
#             --conditioning {params.conditioning} \
#             --nevents 15000 \
#             --threshold-1yr 48 '

# rule make_plots:
#     input:
#         expand(rules.make_plots_i.output,
#             cl_config='ResNet',
#             fm_config='NF_from_file_conditioning',
#             ifos=['HL'])

# rule run_evaluate_one_month:
#     input:
#         expand(OUTPUT_DIR / '{cl_config}_{fm_config}_{ifos}/evaluation/scores.npy',
#             cl_config='torch_rbw_zp_resnet_do6_dcs128_epoch25', fm_config='NF_from_file_6d', ifos='HL')


# rule run_evaluate_one_month_if:
#     input:
#         expand(OUTPUT_DIR / '{cl_config}_{ifos}_IF/evaluation/scores.npy',
#             cl_config='ResNet_6d', ifos='HL')




# rule train_isolation_forest:
#     input:
#         embeddings   = OUTPUT_DIR / '{cl_config}_{ifos}/embeddings.npy',
#         labels       = OUTPUT_DIR / '{cl_config}_{ifos}/labels.npy',
#         correlations = OUTPUT_DIR / '{cl_config}_{ifos}/correlations.npy',
#         means        = OUTPUT_DIR / '{cl_config}_{ifos}/means.npy',
#         stds         = OUTPUT_DIR / '{cl_config}_{ifos}/stds.npy',
#     output:
#         OUTPUT_DIR / '{cl_config}_{ifos}/isolation_forest.joblib'
#     shell:
#         'cd gwak/train; uv run python train/train_if.py \
#             --embeddings {input.embeddings} \
#             --labels {input.labels} \
#             --correlations {input.correlations} \
#             --means {input.means} \
#             --stds {input.stds} \
#             --output {output}'

# rule evaluate_one_month_if:
#     input:
#         embedding_model = OUTPUT_DIR / '{cl_config}_{ifos}/model_JIT.pt',
#         if_model        = OUTPUT_DIR / '{cl_config}_{ifos}/isolation_forest.joblib',
#         means           = OUTPUT_DIR / '{cl_config}_{ifos}/means.npy',
#         stds            = OUTPUT_DIR / '{cl_config}_{ifos}/stds.npy',
#     params:
#         inference_dir = "/home/hongyin.chen/anti_gravity/gwak/gwak/output/infer/torch_rbw_zp_resnet_do6_dcs128_epoch25_NF_from_file_conditioning_HL/one_month/inference_result",
#         output_dir    = lambda wildcards: str(OUTPUT_DIR / f'{wildcards.cl_config}_{wildcards.ifos}_IF/evaluation/'),
#     output:
#         scores = OUTPUT_DIR / '{cl_config}_{ifos}_IF/evaluation/scores.npy',
#     shell:
#         'cd gwak/train; uv run python ../evaluate_one_month.py \
#             --model-path {input.embedding_model} \
#             --if-model {input.if_model} \
#             --means {input.means} \
#             --stds {input.stds} \
#             --inference-dir {params.inference_dir} \
#             --output-dir {params.output_dir} \
#             --smooth-window 1 \
#             --veto-duration 10'

# rule evaluate_one_month:
#     input:
#         model = OUTPUT_DIR / '{cl_config}_{fm_config}_{ifos}/combination/model_JIT.pt',
#     params:
#         inference_dir = "/home/hongyin.chen/anti_gravity/gwak/gwak/output/infer/torch_rbw_zp_resnet_do6_dcs128_epoch25_NF_from_file_conditioning_HL/one_month/inference_result",
#         output_dir = lambda wildcards: str(OUTPUT_DIR / f'{wildcards.cl_config}_{wildcards.fm_config}_{wildcards.ifos}/evaluation/'),
#     output:
#         scores = OUTPUT_DIR / '{cl_config}_{fm_config}_{ifos}/evaluation/scores.npy',
#     shell:
#         'cd gwak/train; uv run python ../evaluate_one_month.py \
#             --model-path {input.model} \
#             --inference-dir {params.inference_dir} \
#             --output-dir {params.output_dir} \
#             --smooth-window 4 \
#             --veto-duration 10'

# rule efficiency_plots:
#     input:
#         model = OUTPUT_DIR / '{cl_config}_{fm_config}_{ifos}/combination/model_JIT.pt',
#         scores = OUTPUT_DIR / '{cl_config}_{fm_config}_{ifos}/evaluation/scores.npy',
#     params:
#         signal_dataset = OUTPUT_DIR / 'dataset_train_HL_SR4096_kernel1.0_hrss.h5',
#         output_dir = lambda wildcards: str(OUTPUT_DIR / f'{wildcards.cl_config}_{wildcards.fm_config}_{wildcards.ifos}/evaluation/'),
#     output:
#         snr_plot  = OUTPUT_DIR / '{cl_config}_{fm_config}_{ifos}/evaluation/efficiency_vs_snr.png',
#         hrss_plot = OUTPUT_DIR / '{cl_config}_{fm_config}_{ifos}/evaluation/efficiency_vs_hrss.png',
#     shell:
#         'cd gwak/train; uv run python ../efficiency_plots.py \
#             --model-path {input.model} \
#             --background-scores {input.scores} \
#             --signal-dataset {params.signal_dataset} \
#             --output-dir {params.output_dir}'

# rule efficiency_plots_if:
#     input:
#         embedding_model = OUTPUT_DIR / '{cl_config}_{ifos}/model_JIT.pt',
#         if_model        = OUTPUT_DIR / '{cl_config}_{ifos}/isolation_forest.joblib',
#         means           = OUTPUT_DIR / '{cl_config}_{ifos}/means.npy',
#         stds            = OUTPUT_DIR / '{cl_config}_{ifos}/stds.npy',
#         scores          = OUTPUT_DIR / '{cl_config}_{ifos}_IF/evaluation/scores.npy',
#     params:
#         signal_dataset = OUTPUT_DIR / 'dataset_train_HL_SR4096_kernel1.0_hrss.h5',
#         output_dir     = lambda wildcards: str(OUTPUT_DIR / f'{wildcards.cl_config}_{wildcards.ifos}_IF/evaluation/'),
#     output:
#         snr_plot  = OUTPUT_DIR / '{cl_config}_{ifos}_IF/evaluation/efficiency_vs_snr.png',
#         hrss_plot = OUTPUT_DIR / '{cl_config}_{ifos}_IF/evaluation/efficiency_vs_hrss.png',
#     shell:
#         'cd gwak/train; uv run python ../efficiency_plots.py \
#             --model-path {input.embedding_model} \
#             --if-model {input.if_model} \
#             --means {input.means} \
#             --stds {input.stds} \
#             --background-scores {input.scores} \
#             --signal-dataset {params.signal_dataset} \
#             --output-dir {params.output_dir}'

# rule run_efficiency_plots_if:
#     input:
#         expand(
#             OUTPUT_DIR / '{cl_config}_{ifos}_IF/evaluation/efficiency_vs_snr.png',
#             cl_config=cl_config_list,
#             ifos=ifos_list
#         )

# rule run_efficiency_plots:
#     input:
#         expand(
#             OUTPUT_DIR / '{cl_config}_{fm_config}_{ifos}/evaluation/efficiency_vs_snr.png',
#             cl_config=cl_config_list,
#             fm_config=fm_config_list,
#             ifos=ifos_list
#         )
