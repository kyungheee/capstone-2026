"""Inject results.json into template.html -> index.html (single self-contained page)."""
from pathlib import Path

here = Path(__file__).resolve().parent
data = (here / "results.json").read_text()
html = (here / "template.html").read_text().replace("/*__DATA__*/", data.replace("</", "<\\/"))
(here / "index.html").write_text(html)
print("wrote", here / "index.html", f"{len(html)/1e3:.0f} kB")
