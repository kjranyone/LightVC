"""段 P138 step d3(探り・学習なし): ECAPA の余弦が音素の無い発声で話者を見分けるかの較正。合成の検証の女声 30 声の音素の無い発声と、自分の声 / 他の声の読み上げの埋め込みの余弦。\n    cd training && uv run --no-sync python snv_diag/p138_nv_cal.py\n"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

ROOT = Path("/home/kojirotanaka/kjranyone/LightVC")
ec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "training/hf_models/spkrec-ecapa"), run_opts={"device": "cuda"})


@torch.no_grad()
def emb(y: np.ndarray) -> np.ndarray:
    y = librosa.effects.trim(y, top_db=40)[0]
    return torch.nn.functional.normalize(ec.encode_batch(torch.from_numpy(y).float()[None].to("cuda")).reshape(-1), dim=0).cpu().numpy()


lw = lambda p: librosa.load(str(p), sr=16000, mono=True)[0].astype(np.float32)
val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
fem = [v for v in val if v.startswith("ef")]
sp = {v: emb(np.concatenate([lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav") for j in range(3)])) for v in fem}
sp2 = {v: emb(np.concatenate([lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav") for j in (5, 6, 7)])) for v in fem}
own, oth, kinds = [], [], {}
for v in fem:
    for p in sorted((ROOT / f"data/snv_e1nv/{v}").glob("*.wav")):
        e = emb(lw(p))
        o = float(e @ sp[v])
        x = float(np.mean([e @ sp[u] for u in fem if u != v]))
        own.append(o)
        oth.append(x)
        kinds.setdefault(p.stem.split("_")[0], []).append(o - x)
so = float(np.mean([sp2[v] @ sp[v] for v in fem]))
sx = float(np.mean([np.mean([sp2[v] @ sp[u] for u in fem if u != v]) for v in fem]))
out = {"n_voices": len(fem), "n_nv": len(own), "speech_own": round(so, 4), "speech_other": round(sx, 4), "nv_own": round(float(np.mean(own)), 4), "nv_other": round(float(np.mean(oth)), 4), "nv_spec_by_kind": {k: round(float(np.mean(x)), 4) for k, x in kinds.items()}}
print(json.dumps(out, ensure_ascii=False))
(ROOT / "results/snv_p138/nv_cal.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
