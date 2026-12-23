# Build interscale_final_hyperparameters.xlsx (2026-12-21). Run, with HPARAM_CACHE set to a work dir:
#   python pull.py $HPARAM_CACHE/wb.json; python pull.py $HPARAM_CACHE/wb_extra.json extra
#   python pull_old.py $HPARAM_CACHE/wb_old.json; python build.py; python write_xlsx.py <out.xlsx>
# Needs wandb, pandas, pyyaml, openpyxl (wandb is in no project env; use a throwaway venv).
"""Build the supplementary InterScale hyperparameter table from W&B run configs."""
import json, os, statistics as st, yaml, collections
import pandas as pd
S = os.environ["HPARAM_CACHE"]  # pull.py / pull_old.py write their JSON here
SWEEPS = "/home/icb/francesca.drummer/1-Projects/A3_InterScale/interscale/config_files/sweeps"
d = json.load(open(f"{S}/wb.json")); d.update(json.load(open(f"{S}/wb_extra.json")))
old = json.load(open(f"{S}/wb_old.json"))

def arm_select(runs):
    """graph_clas_figure.select_arms: highest mean val_f1_macro, ties -> lower mean val_loss."""
    g = collections.defaultdict(list)
    for r in runs: g[r["cfg"]["arm"]].append(r)
    rows = []
    for a, rs in g.items():
        f = st.mean(x["summary"]["val_f1_macro"] for x in rs); l = st.mean(x["summary"]["val_loss"] for x in rs)
        rows.append((round(f, 10), -l, a))
    rows.sort(reverse=True)
    return rows[0][2], rows

def pick(key, flt=None, arm_yaml=None):
    runs = [r for r in d[key]["runs"] if r["state"] == "finished"]
    if flt: runs = [r for r in runs if flt(r["cfg"])]
    note = ""
    if arm_yaml:
        arm, ranking = arm_select(runs)
        runs = [r for r in runs if r["cfg"]["arm"] == arm]
        ov = yaml.safe_load(open(f"{SWEEPS}/{arm_yaml}"))["arms"][arm]
        for r in runs: r["cfg"] = {**r["cfg"], **ov}
        note = arm
    # config must be identical across seeds apart from the seed
    ref = {k: v for k, v in runs[0]["cfg"].items() if k not in ("optim.seed",) and "save" not in k}
    for r in runs[1:]:
        diff = [k for k in ref if json.dumps(r["cfg"].get(k), default=str) != json.dumps(ref[k], default=str)]
        assert not diff, (key, diff)
    return runs, note

COLS = [
 # label, source
 ("Legnini et al. 2023|graph classification", dict(old="o7wazwe2")),
 ("Legnini et al. 2023|regression (gene expression prediction)", dict(key="legnini23|node_reg|models.yml", sweep="txiad640", focus_seed=43)),
 ("CosMx pancreas (Melton/Jimenez et al. 2025)|graph classification", dict(old="nokz6xxu")),
 ("CosMx pancreas (Melton/Jimenez et al. 2025)|node classification", dict(old="mup84drw")),
 ("CosMx pancreas (Melton/Jimenez et al. 2025)|regression (gene expression prediction)", dict(key="melton25|node_reg|models.yml", sweep="p5q4yr1n", focus_seed=40)),
 ("Damond et al. 2019 (IMC pancreas)|graph classification", dict(key="damond19|graph|PCATransformer", sweep="463vbe99",
     flt=lambda c: c["dataset.pct_mask_nodes"] == 0 and c["dataset.spatial_neigbors_kwargs.radius"] == 0, arm="masking 0, radius 0")),
 ("Chen et al. 2022 (spatial AD cortex)|graph classification", dict(key="chen22|graph|PCATransformer", sweep="3pfj292b",
     flt=lambda c: c["dataset.pct_mask_nodes"] == 0.5, arm="masking 0.5")),
 ("Chen et al. 2022 (spatial AD cortex)|node classification", dict(key="chen22|node|PCATransformer", sweep="mg6bc24j",
     flt=lambda c: c["dataset.pct_mask_nodes"] == 0.5, arm="masking 0.5")),
 ("Vannan et al. 2025 (Xenium lung fibrosis)|graph classification", dict(key="vannan25|graph|InterScale", sweep="eafccnt9", arm_yaml="stability_vannan25_combined_candidates.yaml")),
 ("Gabitto et al. 2024 (SEA-AD MERFISH)|graph classification", dict(key="gabitto24|graph|InterScale", sweep="vng1c3zh", arm_yaml="stability_gabitto24_combined_candidates.yaml")),
]

def g(c, *keys, default="not logged"):
    for k in keys:
        if k in c and c[k] is not None and c[k] != "": return c[k]
    return default

def fmt_list(v):
    return ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else v

table = {}
for label, src in COLS:
    if "old" in src:
        o = old[src["old"]]; c = o["cfg"]; runs = [dict(cfg=c, summary=o["summary"])]
        source = f"run {src['old']} ({o['project']})"; seeds = str(c.get("optim.seed")); arm = "single run"
        ep = str(o["summary"].get("epoch")); params = o["summary"].get("trainable_parameters")
    else:
        runs, armname = pick(src["key"], src.get("flt"), src.get("arm_yaml"))
        c = runs[0]["cfg"]; proj = d[src["key"]]["project"]
        source = f"sweep {src['sweep']} ({proj})"
        arm = src.get("arm") or (f"{armname} (best mean val F1 macro, ties broken on val loss)" if armname else "single configuration")
        ss = sorted((r["cfg"]["optim.seed"], r["summary"].get("epoch")) for r in runs)
        seeds = ", ".join(str(s) for s, _ in ss) + (f" (default seed {src['focus_seed']})" if src.get("focus_seed") else "")
        ep = "; ".join(f"{s}: {e}" for s, e in ss)
        ps = sorted(set(r["summary"].get("trainable_parameters") for r in runs)); assert len(ps) == 1, ps; params = ps[0]
    sk = c.get("dataset.sample_key")
    mask = g(c, "dataset.mask_percentage", "dataset.pct_mask_nodes")
    table[label] = {
      "Source (W&B)": source,
      "Configuration (arm)": arm,
      "Random seeds": seeds,
      "Data and graph construction": None,
      "AnnData file": os.path.basename(str(c.get("dataset.h5ad_data"))),
      "Expression layer (dataset.layer_key)": g(c, "dataset.layer_key", default=".X"),
      "Graph unit (dataset.sample_key)": fmt_list(sk),
      "Neighbour graph: coord_type": g(c, "dataset.spatial_neigbors_kwargs.coord_type"),
      "Neighbour graph: radius": g(c, "dataset.spatial_neigbors_kwargs.radius", default="None"),
      "Neighbour graph: n_neighs": (g(c, "dataset.spatial_neigbors_kwargs.n_neighs", default="None")
          if c.get("dataset.spatial_neigbors_kwargs.coord_type") == "grid" else "unused (radius graph)"),
      "Neighbour graph: library_key": g(c, "dataset.spatial_neigbors_kwargs.library_key", default="None"),
      "Split column (dataset.split_key)": g(c, "dataset.split_key"),
      "Prediction task": g(c, "dataset.prediction_task"),
      "Prediction level": g(c, "dataset.prediction_level"),
      "Prediction target (dataset.prediction_obs)": g(c, "dataset.prediction_obs", default="expression layer (all genes)"),
      "Batch size (graphs / step)": g(c, "dataset.batch_size"),
      "Node masking rate": mask,
      "Masking granularity (mask_strategy)": g(c, "dataset.mask_strategy", default="node (default)"),
      "Mask fill value (mask_value)": g(c, "dataset.mask_value", default="not logged"),
      "Local component (GNN)": None,
      "Local component": g(c, "model.local_component.name"),
      "hidden_dim": g(c, "model.local_component.parameters.hidden_dim"),
      "num_layers (local)": g(c, "model.local_component.parameters.num_layers"),
      "dropout_local": g(c, "model.local_component.parameters.dropout_local"),
      "Global component (transformer)": None,
      "Global component": g(c, "model.global_component.name"),
      "num_layers (global)": g(c, "model.global_component.parameters.num_layers"),
      "n_heads": g(c, "model.global_component.parameters.n_heads"),
      "dim_feedforward": g(c, "model.global_component.parameters.dim_feedforward"),
      "dropout_global": g(c, "model.global_component.parameters.dropout_global"),
      "activation_func": g(c, "model.global_component.parameters.activation_func"),
      "max_seq_len (cells / window)": g(c, "model.global_component.parameters.max_seq_len"),
      "long_range_attention": g(c, "model.global_component.parameters.long_range_attention"),
      "type_gex_embedding": g(c, "model.global_component.parameters.type_gex_embedding", default="None (raw expression)"),
      "latent_obsm_key": g(c, "model.global_component.latent_obsm_key", default="None"),
      "Shared embedding and decoder": None,
      "n_embed (joint embedding dim)": g(c, "model.n_embed"),
      "Decoder type": g(c, "model.decoder.type"),
      "Decoder hidden_dims": fmt_list(g(c, "model.decoder.hidden_dims")),
      "dropout_decoder": g(c, "model.decoder.dropout_decoder"),
      "dual_decoder (separate local / global head)": g(c, "model.decoder.dual_decoder", default="False (default)"),
      "Decoder mean offset (mean_offset)": g(c, "model.decoder.mean_offset", default="not logged"),
      "Optimisation": None,
      "Loss": g(c, "optim.loss", "model.loss"),
      "Optimiser": "AdamW",
      "Learning rate": g(c, "optim.lr"),
      "Weight decay": g(c, "optim.wd"),
      "LR scheduler": g(c, "optim.lr_scheduler"),
      "LR warm-up epochs": g(c, "optim.lr_warmup"),
      "lr_max_epochs (cosine period)": g(c, "optim.lr_max_epochs"),
      "Max epochs (optim.n_epochs)": g(c, "optim.n_epochs"),
      "Min epochs (optim.min_epochs)": g(c, "optim.min_epochs"),
      "Early stopping": g(c, "optim.early_stopping"),
      "Early-stopping patience": g(c, "optim.patience"),
      "Early-stopping min_delta": g(c, "optim.min_delta"),
      "Monitored metric (optim.monitor)": g(c, "optim.monitor"),
      "What the runs did": None,
      "Epochs trained (last epoch, per seed)": ep,
      "Trainable parameters": params,
    }
df = pd.DataFrame(table)
df.columns = pd.MultiIndex.from_tuples([tuple(x.split("|")) for x in df.columns])
df.to_pickle(f"{S}/table.pkl")
import sys; sys.exit(0)
pd.set_option("display.width", 400, "display.max_columns", 20, "display.max_colwidth", 28, "display.max_rows", 200)
print(df.T.to_string() if False else df.to_string())
