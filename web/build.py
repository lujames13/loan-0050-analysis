"""組出 web/index.html：把 engine.js 與 data.json 內嵌進 template.html。"""
from pathlib import Path
d = Path(__file__).parent
html = (d / "template.html").read_text()
html = html.replace("/*ENGINE*/", (d / "engine.js").read_text().replace("if (typeof module !== 'undefined') module.exports = E;", ""))
html = html.replace("/*DATA*/", (d / "data.json").read_text())
(d / "index.html").write_text(html)
print("ok", len(html))
