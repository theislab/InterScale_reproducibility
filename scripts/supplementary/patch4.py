"""Append vannan25 (eafccnt9) and gabitto24 (vng1c3zh) InterScale columns K, L to Suppl. Table 3."""
import json, re, zipfile, sys, statistics as st, collections, yaml
from xml.sax.saxutils import escape
S = "/tmp/claude-1000044/s/790588106861/scratchpad"
SWEEPS = "/home/icb/francesca.drummer/1-Projects/A3_InterScale/interscale/config_files/sweeps"
src, dst = sys.argv[1], sys.argv[2]
d = json.load(open(f"{S}/wb.json"))
NIC = "not in this run's config"

def chosen(key, cand_yaml):
    runs = [r for r in d[key]["runs"] if r["state"] == "finished"]
    g = collections.defaultdict(list)
    for r in runs: g[r["cfg"]["arm"]].append(r)
    # graph_clas_figure.select_arms(rule="mean"): best mean val_f1_macro, ties -> lower mean val_loss
    arm = sorted(g, key=lambda a: (-round(st.mean(x["summary"]["val_f1_macro"] for x in g[a]), 10),
                                   st.mean(x["summary"]["val_loss"] for x in g[a])))[0]
    ov = yaml.safe_load(open(f"{SWEEPS}/{cand_yaml}"))["arms"][arm]
    rs = sorted(g[arm], key=lambda x: x["cfg"]["optim.seed"])
    return arm, rs, {**rs[0]["cfg"], **ov}

def column(header, rs, c):
    assert len({x["summary"]["trainable_parameters"] for x in rs}) == 1 and len(rs) == 5
    return {1: header, 2: "graph classification",
     4: c["dataset.h5ad_data"].rsplit("/", 1)[1], 5: c["dataset.layer_key"], 6: "sliding_window",
     7: c["dataset.spatial_neigbors_kwargs.coord_type"], 8: c["dataset.spatial_neigbors_kwargs.radius"], 9: "None",
     10: "sliding_window", 11: c["dataset.split_key"], 12: c["dataset.prediction_task"], 13: c["dataset.prediction_level"],
     14: c["dataset.prediction_obs"], 15: c["dataset.batch_size"], 16: c["dataset.mask_percentage"], 17: "node (default)",
     19: c["model.local_component.name"], 20: c["model.local_component.parameters.hidden_dim"],
     21: c["model.local_component.parameters.num_layers"], 22: c["model.local_component.parameters.dropout_local"],
     24: c["model.global_component.name"], 25: c["model.global_component.parameters.num_layers"],
     26: c["model.global_component.parameters.n_heads"], 27: c["model.global_component.parameters.dim_feedforward"],
     28: c["model.global_component.parameters.dropout_global"], 29: c["model.global_component.parameters.activation_func"],
     30: c["model.global_component.parameters.max_seq_len"], 31: c["model.global_component.parameters.long_range_attention"],
     32: c["model.global_component.parameters.type_gex_embedding"] or "None (raw expression)", 33: "—",
     35: c["model.n_embed"], 36: c["model.decoder.type"], 37: ", ".join(map(str, c["model.decoder.hidden_dims"])),
     38: c["model.decoder.dropout_decoder"], 39: c["model.decoder.dual_decoder"], 41: c["optim.loss"], 42: "AdamW",
     43: c["optim.lr"], 44: c["optim.wd"], 45: c["optim.lr_scheduler"], 46: c["optim.lr_warmup"], 47: c["optim.lr_max_epochs"],
     48: c["optim.n_epochs"], 49: c.get("optim.min_epochs", NIC), 50: c["optim.early_stopping"],
     51: c.get("optim.patience", NIC), 52: c.get("optim.min_delta", NIC), 53: c.get("optim.monitor", NIC),
     54: ", ".join(str(x["cfg"]["optim.seed"]) for x in rs),
     56: "; ".join(f'{x["cfg"]["optim.seed"]}: {x["summary"]["epoch"]}' for x in rs),
     57: rs[0]["summary"]["trainable_parameters"]}

av, rv, cv = chosen("vannan25|graph|InterScale", "stability_vannan25_combined_candidates.yaml")
ag, rg, cg = chosen("gabitto24|graph|InterScale", "stability_gabitto24_combined_candidates.yaml")
assert d["vannan25|graph|InterScale"]["id"] == "eafccnt9" and d["gabitto24|graph|InterScale"]["id"] == "vng1c3zh"
print("arms:", av, ag)
NEW = {"K": column("Vannan et al. 2025\n (Xenium lung fibrosis)", rv, cv),
       "L": column("Gabitto et al. 2024\n (SEA-AD MTG, MERSCOPE)", rg, cg)}

def cell_xml(ref, attrs, v):
    attrs = re.sub(r'\s+t="[^"]*"', "", attrs)
    if isinstance(v, bool): return f'<c r="{ref}"{attrs} t="b"><v>{int(v)}</v></c>'
    if isinstance(v, (int, float)):
        if float(v) == int(v): return f'<c r="{ref}"{attrs}><v>{int(v)}</v></c>'
        v = f"{v:.10f}".rstrip("0").replace(".", ",")
    return f'<c r="{ref}"{attrs} t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>'

zin = zipfile.ZipFile(src); xml = zin.read("xl/worksheets/sheet3.xml").decode()
CELL = re.compile(r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', re.S)
def fix_row(m):
    rnum, rattrs, body = int(m.group(1)), m.group(2), m.group(3)
    cells = {mm.group(1): mm for mm in CELL.finditer(body)}
    style_src = cells.get("I" if rnum == 1 else "J")        # header style from I1; body style from J
    attrs = style_src.group(3) if style_src else ""
    add = ""
    for col, vals in NEW.items():
        add += cell_xml(f"{col}{rnum}", attrs, vals[rnum]) if rnum in vals else (f'<c r="{col}{rnum}"{re.sub(r"\s+t=\"[^\"]*\"", "", attrs)}/>' if style_src else "")
    return f'<row r="{rnum}"{rattrs}>{body}{add}</row>'
xml = re.sub(r'<row r="(\d+)"([^>]*)>(.*?)</row>', fix_row, xml, flags=re.S)
xml = xml.replace('</cols>', '<col customWidth="1" min="11" max="11" width="25.0"/><col customWidth="1" min="12" max="12" width="25.0"/></cols>')
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        zout.writestr(item, xml.encode() if item.filename == "xl/worksheets/sheet3.xml" else zin.read(item.filename))
