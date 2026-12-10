import os
import sys
from pathlib import Path

for k, v in {"SNV_WIN_CAP_MS": "7.5", "SNV_W_YIN": "600", "SNV_TAU_UV": "500", "SNV_F0V4": "1", "SNV_F0V5": "results/snv_p133_t5/last.pt", "SNV_F0V5_VETO": "1", "SNV_GATE_IF0": "none"}.items():
    os.environ.setdefault(k, v)
R = Path("/home/kojirotanaka/kjranyone/LightVC")
sys.path.insert(0, str(R / "training"))
sys.path.insert(0, str(R / "training/snv_diag"))
import numpy as np
import pyworld
import torch
import p108_lab as L
import snv_f0v4 as F

torch.set_num_threads(1)
tot = {}
for p in L.sets()["real"]:
    x = L.load(p)
    f = F.f0_net_track(torch.from_numpy(x))[0].numpy()
    r = L.ref(p, x, 700)
    h = pyworld.harvest(x.astype(np.float64), L.P.SR, frame_period=5.0, f0_floor=60.0, f0_ceil=700.0)[0]
    n = min(len(f), len(r), len(h))
    f, r, h = f[:n], r[:n], h[:n]
    a, b, c = f > 0, r > 0, h > 0
    oo = a & ~b & (r >= 0)
    agree = oo & c & (np.abs(np.log2(np.maximum(f, 1) / np.maximum(h, 1))) < 0.2)
    dj = np.abs(np.diff(np.log2(np.maximum(f, 1.0))))
    jm = np.zeros(n, bool)
    jm[1:] = a[1:] & a[:-1] & (dj > 0.4)
    hj = np.zeros(n, bool)
    hj[1:] = c[1:] & c[:-1] & (np.abs(np.diff(np.log2(np.maximum(h, 1.0)))) > 0.4)
    row = {"own_only": int(oo.sum()), "harvest_voiced_in_own_only": int((oo & c).sum()), "harvest_agrees_pitch": int(agree.sum()), "jumps_t5": int(jm.sum()), "jumps_harvest": int(hj.sum()), "v_t5": int(a.sum()), "v_h": int(c.sum()), "v_pyin": int(b.sum())}
    print(p.parent.name, row)
    for k, v in row.items():
        tot[k] = tot.get(k, 0) + v
print("total", tot, "frac harvest voiced in own_only", round(tot["harvest_voiced_in_own_only"] / tot["own_only"], 3), "pitch agree", round(tot["harvest_agrees_pitch"] / tot["own_only"], 3), "jumps/s t5", round(tot["jumps_t5"] / tot["v_t5"] * 200, 2), "harvest", round(tot["jumps_harvest"] / tot["v_h"] * 200, 2))
