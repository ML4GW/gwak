#!/usr/bin/env python3
"""Convert encoder weights of the reference implementation (``TFEncoder`` state dicts) into a
gwak embedder model_JIT.pt, so that they can go through precompute_embeddings -> mahalanobis -> combine_models ->
deploy without retraining:

  python import_study_encoder.py res_s0.pt <models/.../StratRes_TF_gwak/model_JIT.pt> --parent supcon_s0.pt

With ``--parent`` the output is the joined [parent ; child] encoder (the default of configs/StratRes_TF_gwak.yaml);
without it, the single encoder. Placed at the train_cl output path of a config, Snakemake treats it as trained.
"""
import argparse
from pathlib import Path

import torch

from tf_encoder import JoinedTFEncoder, TFEncoder


def load(path, emb_dim):
    return TFEncoder(emb_dim=emb_dim).load_study_state_dict(torch.load(path, map_location="cpu")).eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("state_dict")
    ap.add_argument("outfile")
    ap.add_argument("--parent", default=None, help="state dict of the parent: write [parent ; child]")
    ap.add_argument("--emb-dim", type=int, default=64)
    a = ap.parse_args()
    enc = load(a.state_dict, a.emb_dim)
    if a.parent:
        enc = JoinedTFEncoder(load(a.parent, a.emb_dim), enc).eval()
    out = Path(a.outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(enc), str(out))
    print("saved", out)


if __name__ == "__main__":
    main()
