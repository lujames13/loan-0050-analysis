"""把互動網頁需要的資料輸出成 web/data.json（加權指數月報酬、配息、情境路徑）。"""
import json
from pathlib import Path

import returns
from prices import load_monthly
from simulate import replays_taiex, replays_0050, stress_paths

ROOT = Path(__file__).resolve().parent.parent
t = returns.taiex_monthly()
m = load_monthly()
scen = replays_taiex(t) + replays_0050(m) + stress_paths()
data = {
    "months": [d.strftime("%Y-%m") for d in t.index],
    "close": [round(float(x), 2) for x in t.close],
    "d": [0.0] + [round(float(x), 6) for x in t.d.iloc[1:]],
    "scen": [{"name": s.name, "p": [round(float(x), 5) for x in s.p], "d": [round(float(x), 6) for x in s.d]} for s in scen],
}
(ROOT / "web" / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
print("ok", len(json.dumps(data)))
