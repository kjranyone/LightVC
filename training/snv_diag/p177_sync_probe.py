import json
import os
import sys
from pathlib import Path

for k, v in {"SNV_RCK": "results/snv_p123_s/snap/ema_20k.pt", "SNV_ESM": "1", "SNV_WIN_CAP_MS": "7.5", "SNV_W_YIN": "600", "SNV_TAU_UV": "500", "SNV_F0V4": "1",
             "SNV_F0V5": "results/snv_p133_t5/last.pt", "SNV_F0V5_VETO": "1", "SNV_GATE_IF0": "none", "SNV_FEAT": "data/snv_p_feat_v5t5f"}.items():
    os.environ.setdefault(k, v)
R = Path("/home/kojirotanaka/kjranyone/LightVC")
sys.path.insert(0, str(R / "training"))
sys.path.insert(0, str(R / "training/snv_diag"))
import numpy as np
import soundfile as sf
import torch
import eval_nvoc as EN
import p125_eval as PE
import snv_p1_eval as EV
import train_rvoc as TR

gen = EV.load_gen()
print("renderer", os.environ["SNV_RCK"], "delay", gen.delay, "env_smooth", gen.env_smooth, flush=True)
split = json.loads((R / "results/snv_p1_n/split.json").read_text())
items = [("ef100", "t05"), ("ef032", "t05")] + [(v, "t09") for v in sorted(split["val"])[:6]] + [("real", sp) for sp in ("ca91ecce", "cb87e9f4", "cc5576e7", "cd094b9e")]
sh1 = lambda a: np.concatenate([a[..., :1], a[..., :-1]], -1)
res = {m: [] for m in ("f0_t", "f0_tm1", "f0per_tm1")}
for v, t in items:
    x = np.fromfile(R / "results/snv_p96/probe_in" / t / "in.f32", np.float32) if v == "real" else sf.read(str(R / f"data/snv_p97_wav/e1/{v}/{t}.flac"), dtype="float32")[0]
    u = PE.raw_utt(x)
    y, f0 = u["y"], u["f0"]
    for m in res:
        ff = sh1(f0) if m in ("f0_tm1", "f0per_tm1") else f0
        pp = sh1(y[25:29]) if m == "f0per_tm1" else y[25:29]
        vv = (ff > 0).astype(np.float32)
        lf = np.where(ff > 0, np.log(np.maximum(ff, 1.0) / 200.0), 0.0).astype(np.float32)
        yt = torch.from_numpy(y[None, :25]).to(EV.DEV)
        cond = torch.cat([EV.smooth_env(gen, yt), torch.from_numpy(lf)[None, None].to(EV.DEV), torch.from_numpy(vv)[None, None].to(EV.DEV), torch.from_numpy(np.clip(pp, 0, 1.5) * vv[None])[None].to(EV.DEV)], 1)
        with torch.no_grad():
            w = gen(cond, TR.excitation(torch.from_numpy(ff.astype(np.float32))[None].to(EV.DEV), cond.shape[-1] * 240, torch.Generator().manual_seed(0)))[0].cpu().numpy()
        xx = u["wav"]
        pf = float(EN.metrics(w, xx, gen.delay, EV.DEV)["pesq"])
        pb = PE.wb_pesq_opt(xx, w[gen.delay:])
        res[m].append((pf, pb))
    print(v, t, {m: tuple(round(q, 3) for q in res[m][-1]) for m in res}, flush=True)
for m in res:
    a = np.array(res[m])
    print(m, "pesq_fix", round(a[:, 0].mean(), 4), "pesq_best", round(a[:, 1].mean(), 4), "anchors_fix", np.round(a[:2, 0], 3), "syn_fix", round(a[:8, 0].mean(), 4), "real_fix", round(a[8:, 0].mean(), 4), "real_best", round(a[8:, 1].mean(), 4))
