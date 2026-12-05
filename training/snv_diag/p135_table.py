"""段 P135 step c(diag): 目標の参照の表を正解の鍵で引く理想の表引き(最近傍 k 個の平均)の取りこぼしを、帯 × 行ごとに測る。検証の女声 30 声・参照 = 教師の包絡の t00〜t02・正解 = t05。
    cd training && uv run --no-sync python snv_diag/p135_table.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_snv_p1 as T
from p135_suff import B, G, lost, sums

ROOT = Path(__file__).resolve().parent.parent.parent
KS = (1, 4, 16, 64)
KEYS = {"full": slice(0, 25), "rows0_12": slice(0, 13), "rows0_6": slice(0, 7)}
REFS = {"3": (0, 1, 2), "9": (0, 1, 2, 3, 4, 6, 7, 8, 9)}


def env(v: str, j: int) -> np.ndarray:
    d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t0{j}.npz")
    return T.to_y(d["env"], d["per"], d["f0"].astype(np.float32))[:25] * 10.0


def main() -> None:
    voices = json.loads((ROOT / "results/snv_p134/wav/meta_base.json").read_text())["voices"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows: dict = {}
    for v in voices:
        yt = env(v, 5)
        r: dict = {}
        for rn, js in REFS.items():
            ref = np.concatenate([env(v, j) for j in js], 1)
            ref = ref[:, ref[0] > ref[0].max() - 60.0]
            sd = ref.std(1, keepdims=True) + 1e-6
            for kn, sl in KEYS.items():
                if rn == "9" and kn != "full":
                    continue
                a = torch.from_numpy((yt / sd)[sl].T.copy()).to(dev)
                b = torch.from_numpy((ref / sd)[sl].T.copy()).to(dev)
                idx = torch.cdist(a, b).topk(max(KS), largest=False).indices.cpu().numpy()
                for k in KS:
                    if kn != "full" and k not in (1, 4):
                        continue
                    y = ref[:, idx[:, :k]].mean(2)
                    r[f"ref{rn}|{kn}|k{k}"] = sums(y, yt)
            r[f"ref{rn}_frames"] = int(ref.shape[1])
        rows[v] = r
    pk = [f"{g}|{b}" for g in ("r7_12", "r13_24") for b in ("lt2", "2_8")]
    arms = [a for a in rows[voices[0]] if not a.endswith("_frames")]
    summ: dict = {"ref_frames": {rn: float(np.mean([rows[v][f"ref{rn}_frames"] for v in voices])) for rn in REFS}}
    for a in arms:
        tot = {q: [sum(rows[v][a][q][i] for v in voices) for i in range(3)] for q in rows[voices[0]][a]}
        summ[a] = {"primary": round(lost(tot, pk), 4), "by": {q: [round(1.0 - t[2] * t[2] / (t[0] * t[1]), 3), round(float(np.sqrt(t[0] / t[1])), 3)] for q, t in tot.items()}}
        print(f"{a:22s} primary {summ[a]['primary']:.3f} | " + " ".join(f"{g}:" + "/".join(f"{summ[a]['by'][g + '|' + b][0]:.2f}" for b in B) for g in G) + " | ratio r13_24: " + "/".join(f"{summ[a]['by']['r13_24|' + b][1]:.2f}" for b in B), flush=True)
    (ROOT / "results/snv_p135/table.json").write_text(json.dumps({"summary": summ}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
