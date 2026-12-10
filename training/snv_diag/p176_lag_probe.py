import json
import sys
from pathlib import Path

R = Path("/home/kojirotanaka/kjranyone/LightVC")
sys.path.insert(0, str(R / "training"))
import numpy as np
import torch
import rvoc as RV
import train_snv_p123 as T

dev = "cuda"
split = json.loads((R / "results/snv_p1_n/split.json").read_text())
out = {}
for tag, ck, smooth, sync in (("p123_s", "results/snv_p123_s/snap/ema_20k.pt", 0.25, True), ("r240", "results/snv_p176_r240/snap/ema_20k.pt", 0.0, False)):
    st = torch.load(R / ck, map_location="cpu", weights_only=False)
    cfg = st["cfg"]
    g = RV.RVoc(ch=cfg["ch"], kernels=tuple(cfg["kernels"]), dils=tuple(cfg["dils"]), d_cond=cfg["d_cond"]).to(dev)
    g.load_state_dict(st["ema"])
    g.eval()
    items = T.val_items(split["val"], smooth, sync)
    lags = []
    for it in items:
        with torch.no_grad():
            y = T.render(g, it, dev)
        x = it["x"]
        n = min(len(x), len(y) - 1200) - 1200
        best = max(range(0, 1001), key=lambda L: float(np.dot(y[L:L + n], x[:n])) / (np.linalg.norm(y[L:L + n]) + 1e-9))
        lags.append(best)
    out[tag] = {"delay": st.get("delay"), "lag_median": float(np.median(lags)), "lag_p10_p90": [float(np.percentile(lags, 10)), float(np.percentile(lags, 90))]}
    print(tag, out[tag], flush=True)
