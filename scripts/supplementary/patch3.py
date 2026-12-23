import re, zipfile, sys
from xml.sax.saxutils import escape
src, dst = sys.argv[1], sys.argv[2]
NL = "not in this run's config"
# Local GCN num_layers as logged (2) in the classification columns; melton25 graph min_epochs as logged (20);
# fields the melton25 node (E) and Chen22 node (J) runs never logged.
SET = {"B21": 2, "D21": 2, "E21": 2, "I21": 2, "J21": 2, "D49": 20,
       "E49": NL, "E51": NL, "E52": NL, "E53": NL, "J49": NL, "J51": NL, "J52": NL}
zin = zipfile.ZipFile(src); xml = zin.read("xl/worksheets/sheet3.xml").decode()
for ref, v in SET.items():
    m = re.search(rf'<c r="{ref}"([^>]*?)(?:/>|>(.*?)</c>)', xml, re.S); assert m, ref
    attrs = re.sub(r'\s+t="[^"]*"', "", m.group(1))
    new = (f'<c r="{ref}"{attrs}><v>{v}</v></c>' if isinstance(v, int)
           else f'<c r="{ref}"{attrs} t="inlineStr"><is><t xml:space="preserve">{escape(v)}</t></is></c>')
    xml = xml[:m.start()] + new + xml[m.end():]
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        zout.writestr(item, xml.encode() if item.filename == "xl/worksheets/sheet3.xml" else zin.read(item.filename))
