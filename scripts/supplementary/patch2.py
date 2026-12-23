import json, re, zipfile, sys
from xml.sax.saxutils import escape
S = "/tmp/claude-1000044/s/790588106861/scratchpad"
src, dst = sys.argv[1], sys.argv[2]
d = json.load(open(f"{S}/wb.json"))
NL = "\n "
def arm(key):
    r = [x for x in d[key]["runs"] if x["state"] == "finished" and x["cfg"]["dataset.spatial_neigbors_kwargs.radius"] == 0
         and x["cfg"]["dataset.pct_mask_nodes"] == 0]
    r.sort(key=lambda x: x["cfg"]["optim.seed"]); return r
def column(runs, local=True):
    c = runs[0]["cfg"]; L = (lambda v: v) if local else (lambda v: "—")
    return {
     2: "graph classification" + NL + ("(InterScale)" if local else "(PCATransformer)"),
     4: c["dataset.h5ad_data"].rsplit("/", 1)[1], 5: c["dataset.layer_key"], 6: "sliding_window",
     7: c["dataset.spatial_neigbors_kwargs.coord_type"], 8: c["dataset.spatial_neigbors_kwargs.radius"], 9: "None",
     10: c["dataset.spatial_neigbors_kwargs.library_key"], 11: c["dataset.split_key"], 12: c["dataset.prediction_task"],
     13: c["dataset.prediction_level"], 14: c["dataset.prediction_obs"], 15: c["dataset.batch_size"],
     16: c["dataset.pct_mask_nodes"], 17: "node (default)",
     19: c["model.local_component.name"] if local else "— (no local component)",
     20: L(c["model.local_component.parameters.hidden_dim"]), 21: L(c["model.local_component.parameters.num_layers"]),
     22: L(c["model.local_component.parameters.dropout_local"]),
     24: c["model.global_component.name"], 25: c["model.global_component.parameters.num_layers"],
     26: c["model.global_component.parameters.n_heads"], 27: c["model.global_component.parameters.dim_feedforward"],
     28: c["model.global_component.parameters.dropout_global"], 29: c["model.global_component.parameters.activation_func"],
     30: c["model.global_component.parameters.max_seq_len"], 31: c["model.global_component.parameters.long_range_attention"],
     32: c["model.global_component.parameters.type_gex_embedding"] or "None (raw expression)", 33: "—",
     35: c["model.n_embed"], 36: c["model.decoder.type"], 37: ", ".join(map(str, c["model.decoder.hidden_dims"])),
     38: c["model.decoder.dropout_decoder"], 39: c["model.decoder.dual_decoder"], 41: c["optim.loss"], 42: "AdamW",
     43: c["optim.lr"], 44: c["optim.wd"], 45: c["optim.lr_scheduler"], 46: c["optim.lr_warmup"], 47: c["optim.lr_max_epochs"],
     48: c["optim.n_epochs"], 49: "not in this run's config", 50: c["optim.early_stopping"], 51: "not in this run's config",
     52: "not in this run's config", 53: "not in this run's config",
     54: ", ".join(str(x["cfg"]["optim.seed"]) for x in runs),
     56: "; ".join(f'{x["cfg"]["optim.seed"]}: {x["summary"]["epoch"]}' for x in runs),
     57: runs[0]["summary"]["trainable_parameters"]}
inter = arm("damond19|graph|PCATransformer")   # sweep 463vbe99: --model_type CombinedModel
trans = arm("damond19|graph|InterScale")       # sweep 8jvwjnba: --model_type GlobalModel
assert d["damond19|graph|PCATransformer"]["id"] == "463vbe99" and d["damond19|graph|InterScale"]["id"] == "8jvwjnba"
assert len(inter) == len(trans) == 5 and len({x["summary"]["trainable_parameters"] for x in inter + trans}) == 2
G, H = column(inter), column(trans, local=False)
# learning-rate / weight-decay import errors, values from each column's run of record
FIX = {"B43": 0.001, "B44": 0.0001, "D43": 0.001, "D44": 0.0001, "E43": 0.001, "E44": 0.0001,
       "H43": 0.0001, "H44": 1e-05, "I43": 0.001, "I44": 0.0001}

def cell_xml(ref, attrs, v):
    attrs = re.sub(r'\s+t="[^"]*"', "", attrs)
    if isinstance(v, bool): return f'<c r="{ref}"{attrs} t="b"><v>{int(v)}</v></c>'
    if isinstance(v, (int, float)):
        if float(v) == int(v): return f'<c r="{ref}"{attrs}><v>{int(v)}</v></c>'
        v = f"{v:.10f}".rstrip("0").replace(".", ",")
    return f'<c r="{ref}"{attrs} t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>'

CELL = re.compile(r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', re.S)
zin = zipfile.ZipFile(src); xml = zin.read("xl/worksheets/sheet3.xml").decode()
def fix_row(m):
    rnum = int(m.group(2)); body = m.group(3)
    cells = {mm.group(1): mm for mm in CELL.finditer(body)}
    out = {}
    for col, mm in cells.items():
        ref = f"{col}{rnum}"; attrs = mm.group(3)
        if ref in FIX: x = cell_xml(ref, attrs, FIX[ref])
        elif col == "G" and rnum in G: x = cell_xml(ref, attrs, G[rnum])
        else: x = mm.group(0)
        newcol = {"H": "I", "I": "J"}.get(col, col)
        if newcol != col: x = x.replace(f'r="{col}{rnum}"', f'r="{newcol}{rnum}"', 1)
        out[newcol] = x
    if "G" in cells:
        gattrs = cells["G"].group(3)
        hattrs = ' s="13"' if rnum == 1 else gattrs
        out["H"] = cell_xml(f"H{rnum}", hattrs, H[rnum]) if rnum in H else f'<c r="H{rnum}"{re.sub(chr(32)+"t=\"[^\"]*\"", "", hattrs)}/>'
    order = lambda c: sum((ord(ch) - 64) * 26 ** i for i, ch in enumerate(reversed(c)))
    return f'<row r="{rnum}"{m.group(1) or ""}>' + "".join(out[c] for c in sorted(out, key=order)) + "</row>"
xml, n = re.subn(r'<row r="(?:\d+)"([^>]*)>(?P<b>)', lambda m: m.group(0), xml)  # no-op count
xml = re.sub(r'<row r="(\d+)"([^>]*)>(.*?)</row>', lambda m: fix_row(type("M", (), {"group": lambda self, i: {1: m.group(2), 2: m.group(1), 3: m.group(3)}[i]})()), xml, flags=re.S)
xml = xml.replace('<mergeCell ref="H1:I1"/>', '<mergeCell ref="G1:H1"/><mergeCell ref="I1:J1"/>').replace('<mergeCells count="4">', '<mergeCells count="5">')
xml = re.sub(r'<cols>.*</cols>', '<cols><col customWidth="1" min="1" max="1" width="16.75"/><col customWidth="1" min="2" max="2" width="20.0"/><col customWidth="1" min="3" max="3" width="20.13"/><col customWidth="1" min="4" max="4" width="21.25"/><col customWidth="1" min="5" max="5" width="31.0"/><col customWidth="1" min="6" max="6" width="25.25"/><col customWidth="1" min="7" max="7" width="28.25"/><col customWidth="1" min="8" max="8" width="28.25"/><col customWidth="1" min="9" max="9" width="25.5"/><col customWidth="1" min="10" max="10" width="23.13"/></cols>', xml, flags=re.S)
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        zout.writestr(item, xml.encode() if item.filename == "xl/worksheets/sheet3.xml" else zin.read(item.filename))
print("ok")
