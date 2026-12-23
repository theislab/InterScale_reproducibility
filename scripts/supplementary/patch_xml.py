import json, re, zipfile, shutil, sys
from xml.sax.saxutils import escape
S = "/tmp/claude-1000044/s/790588106861/scratchpad"
src, dst = sys.argv[1], sys.argv[2]
changes = [c for c in json.load(open(f"{S}/changes.json")) if c["cell"] != "F6"]

def render(v):
    """Sheet convention: decimals as comma text ('0,2'), integers as numbers, other values as text."""
    try:
        f = float(v)
        if isinstance(v, str) and not re.fullmatch(r"-?[\d.eE+-]+", v): raise ValueError
        if f == int(f): return ("n", str(int(f)))
        return ("s", f"{f:.10f}".rstrip("0").replace(".", ","))
    except (ValueError, TypeError):
        return ("s", str(v))

zin = zipfile.ZipFile(src)
xml = zin.read("xl/worksheets/sheet3.xml").decode("utf-8")
for c in changes:
    ref = c["cell"]
    pat = re.compile(rf'<c r="{ref}"(?P<attrs>[^>]*?)(?:/>|>(?P<body>.*?)</c>)', re.S)
    m = pat.search(xml); assert m, ref
    attrs = re.sub(r'\s+t="[^"]*"', "", m.group("attrs"))
    kind, val = render(c["new"])
    new = (f'<c r="{ref}"{attrs}><v>{val}</v></c>' if kind == "n"
           else f'<c r="{ref}"{attrs} t="inlineStr"><is><t>{escape(val)}</t></is></c>')
    xml = xml[:m.start()] + new + xml[m.end():]
    print(f"{ref:4s} {str(c['old'])[:24]:24s} -> {val}")
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = xml.encode("utf-8") if item.filename == "xl/worksheets/sheet3.xml" else zin.read(item.filename)
        zout.writestr(item, data)
