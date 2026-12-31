"""Fill docs/README.in.md with the numbers in results/ and write README.md."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
SHOW = {"pct": lambda v: "0%" if v == 0 else "under 0.1%" if v < 0.0005 else f"{v * 100:.1f}%", "n0": lambda v: f"{v:,.0f}",
        "n2": lambda v: f"{v:.2f}", "n3": lambda v: f"{v:.3f}"}
STOPS = {"0": "0 m", "50": "50 m", "100": "100 m", "200": "200 m", "400": "400 m", "1000": "1,000 m", "city": "raw city map, km away"}


def render():
    r = lambda n: json.loads((ROOT / "results" / f"{n}.json").read_text())
    env = dict(a=r("fp32"), b=r("bf16"), c=r("bf16_recentred"), cause=r("cause"))
    cell = lambda s, k: SHOW["pct"](env["a"]["open"][f"{s}|{k}"]["moving"]["flip"])
    rows = "\n".join(f"| {l} | " + " | ".join(cell(s, k) for k in ("bf16|plain", "bf16|recentred", "bf16|split", "fp16|plain", "fp16|recentred")) + " |"
                     for s, l in STOPS.items())
    text = (ROOT / "docs/README.in.md").read_text().replace("{{rows}}", rows)
    return re.sub(r"\{\{(\w+) (.+?)\}\}", lambda m: SHOW[m[1]](eval(m[2], {}, env)), text)


if __name__ == "__main__":
    (ROOT / "README.md").write_text(render())
