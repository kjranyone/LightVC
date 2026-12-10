import os
import sys
from pathlib import Path

for k, v in {"SNV_WIN_CAP_MS": "7.5", "SNV_W_YIN": "600", "SNV_TAU_UV": "500", "SNV_F0V4": "1", "SNV_F0V5": "results/snv_p133_t5/last.pt", "SNV_F0V5_VETO": "1", "SNV_GATE_IF0": "none"}.items():
    os.environ.setdefault(k, v)
R = Path("/home/kojirotanaka/kjranyone/LightVC")
sys.path.insert(0, str(R / "training"))
sys.path.insert(0, str(R / "training/snv_diag"))
import numpy as np
import torch
import p108_lab as L
import snv_f0v4 as F

torch.set_num_threads(1)
rows = []
for p in L.sets()["real"]:
    x = L.load(p)
    f = F.f0_net_track(torch.from_numpy(x))[0].numpy()
    r = L.ref(p, x, 700)
    n = min(len(f), len(r))
    f, r = f[:n], r[:n]
    fr = x[: n * L.P.H].reshape(n, L.P.H)
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    e = e - np.percentile(e, 99)
    a, b = f > 0, r > 0
    oo = a & ~b & (r >= 0)
    both = a & b
    dj = np.abs(np.diff(np.log2(np.maximum(f, 1.0))))
    jm = np.zeros(n, bool)
    jm[1:] = a[1:] & a[:-1] & (dj > 0.4)
    print(p.parent.name, "n", n, "own_only", round(oo.mean(), 3), "jumps", int(jm.sum()), "jumps in own_only-adjacent", int((jm & (oo | np.roll(oo, 1))).sum()))
    print("  energy dB(own_only) pct10/50/90", np.round(np.percentile(e[oo], [10, 50, 90]), 1), "energy dB(both voiced)", np.round(np.percentile(e[both], [10, 50, 90]), 1), "energy(unvoiced both)", np.round(np.percentile(e[~a & ~b], [10, 50, 90]), 1))
    print("  f0(own_only) pct10/50/90", np.round(np.percentile(f[oo], [10, 50, 90]), 0), "f0(both) pct", np.round(np.percentile(f[both], [10, 50, 90]), 0))
    runs, c = [], 0
    for q in oo:
        if q:
            c += 1
        elif c:
            runs.append(c)
            c = 0
    runs = np.array(runs)
    print("  own_only runs: count", len(runs), "len pct50/90 frames", np.percentile(runs, [50, 90]) if len(runs) else None, "frac adjacent to ref-voiced", round(float(((oo & (np.roll(b, 1) | np.roll(b, -1) | np.roll(b, 3) | np.roll(b, -3)))).sum() / max(1, oo.sum())), 3))
