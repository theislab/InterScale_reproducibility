import os, pandas as pd, openpyxl, sys
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter
df = pd.read_pickle(os.path.join(os.environ.get("HPARAM_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_wandb_cache")), "table.pkl"))
out = sys.argv[1]
wb = openpyxl.Workbook(); ws = wb.active; ws.title = "InterScale hyperparameters"
bold = Font(bold=True); wrap = Alignment(wrap_text=True, vertical="top")
sec = PatternFill("solid", fgColor="E7E6E6")
ws.cell(1, 1, "Hyperparameter").font = bold
# header rows: dataset (merged over its tasks), task
col = 2
datasets = list(dict.fromkeys(df.columns.get_level_values(0)))
for ds in datasets:
    tasks = [t for d, t in df.columns if d == ds]
    ws.cell(1, col, ds).font = bold
    if len(tasks) > 1: ws.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col + len(tasks) - 1)
    for i, t in enumerate(tasks): ws.cell(2, col + i, t).font = bold
    col += len(tasks)
r = 3
for name, row in df.iterrows():
    ws.cell(r, 1, name.replace(" (local)", "").replace(" (global)", ""))
    if row.isna().all():
        for c in range(1, col): ws.cell(r, c).fill = sec
        ws.cell(r, 1).font = bold
    else:
        for i, v in enumerate(row):
            if isinstance(v, bool): v = str(v).upper()
            ws.cell(r, 2 + i, v)
    r += 1
for c in range(1, col):
    ws.column_dimensions[get_column_letter(c)].width = 44 if c == 1 else 24
    for rr in range(1, r): ws.cell(rr, c).alignment = wrap
ws.freeze_panes = "B3"
wb.save(out); print("wrote", out, r - 1, "rows", col - 1, "cols")
