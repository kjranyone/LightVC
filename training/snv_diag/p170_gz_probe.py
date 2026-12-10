"""段 P170 step a(学習なし): 凍結した製品の回路の構造の要約 gz が、ff の 432 本で源の引きを見分けるか。
系ごとに変換の出力の包絡 ŷ(描画の前の 29 次元・Ens は部品の平均)を作り、製品の回路 snv_p144{a,b,e}_c の z(y) = gz(genc(y) の全フレームの平均)を求める。
試行ごとに z(ŷ) と 24 声の参照(j 0〜2 の保存の特徴を繋いだ y)の z の余弦を取り、gsv(目標 v)・gsu(源 u)・gso(他の 22 声の平均)・1 位を残す(3 つの回路の余弦の平均)。
床と天井: copy = 源 u の発話の保存の特徴 y・ceil = 目標 v の同じ番号の発話の保存の特徴 y。試行と対の作りは p3_ff_probe.py と同じ(js=3..8 = 432 本)。
    cd training && uv run --no-sync python snv_diag/p170_gz_probe.py copy ceil <系> ... js=3,4,5,6,7,8 out=results/snv_p170/gz432.json [lim=n]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PRODUCT_ENV = {"SNV_RCK": "results/snv_p123_s/snap/ema_20k.pt", "SNV_ESM": "1", "SNV_WIN_CAP_MS": "7.5", "SNV_W_YIN": "600", "SNV_TAU_UV": "500", "SNV_F0V4": "1"}
for _k, _v in PRODUCT_ENV.items():
    os.environ.setdefault(_k, _v)

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import snv_p1_eval as EV
import train_snv_p1 as T

ROOT = EV.ROOT
DEV = EV.DEV
CRITICS = ("snv_p144a_c", "snv_p144b_c", "snv_p144e_c")


def load_critic(name: str) -> T.Circ:
    st = torch.load(ROOT / "results" / name / "last.pt", map_location="cpu", weights_only=True)
    C = T.Circ().to(DEV).eval()
    C.load_state_dict(st["C"])
    return C.requires_grad_(False)


@torch.no_grad()
def zvec(Cs: list[T.Circ], y: torch.Tensor) -> list[torch.Tensor]:
    return [torch.nn.functional.normalize(C.gz(C.genc(y[:, : T.D_Y]).mean(-1)), dim=-1)[0] for C in Cs]


def main() -> int:
    tags = [x for x in sys.argv[1:] if "=" not in x]
    opt = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    gen = EV.load_gen()
    Cs = [load_critic(c) for c in CRITICS]
    tgts = json.loads((EV.A1 / "convert_meta.json").read_text())["targets"]
    trefs = {v: [EV.utt(f"a0/{v}_{j}") for j in (0, 1, 2)] for v in tgts}
    ty = lambda us: torch.from_numpy(np.concatenate([u["y"] for u in us], 1))[None].to(DEV)
    Zt = {v: zvec(Cs, ty(trefs[v])) for v in tgts}
    js = [int(x) for x in opt.get("js", "3").split(",")]
    play = {(v, j): EV.utt(f"a0/{v}_{j}") for v in tgts for j in js}
    pairs = [(tgts[(i + d) % len(tgts)], v, j) for i, v in enumerate(tgts) for d in (1, 8, 15) for j in js]
    if "lim" in opt:
        pairs = pairs[: int(opt["lim"])]

    def score(y: torch.Tensor, u: str, v: str) -> dict:
        z = zvec(Cs, y)
        sc = {t: float(np.mean([float(a @ b) for a, b in zip(z, Zt[t])])) for t in tgts}
        t1 = max(tgts, key=lambda t: sc[t])
        return {"u": u, "v": v, "gsv": round(sc[v], 5), "gsu": round(sc[u], 5), "gso": round(float(np.mean([x for t, x in sc.items() if t not in (u, v)])), 5), "ghit": int(t1 == v), "gsrc": int(t1 == u)}

    res: dict = {"probe": "段 P170 step a: 凍結した製品の回路の gz が源の引きを見分けるか", "critics": CRITICS, "pairs": len(pairs), "js": js, "env": {k: os.environ.get(k) for k in list(PRODUCT_ENV) + ["SNV_FEAT", "SNV_F0V5", "SNV_F0V5_VETO", "SNV_GATE_IF0"]}, "trials": {}}
    for tag in [t for t in tags if t in ("copy", "ceil")]:
        rows = []
        for u, v, j in pairs:
            src = play[(u, j)] if tag == "copy" else play[(v, j)]
            rows.append(score(torch.from_numpy(src["y"])[None].to(DEV), u, v) | {"j": j})
        res["trials"][tag] = rows
        print(tag, "n", len(rows), flush=True)
    for tag in [t for t in tags if t not in ("copy", "ceil")]:
        s = EV.System(tag, gen)
        parts = s.parts if hasattr(s, "parts") else [s]
        rows = []
        for u, v, j in pairs:
            S = [p.structure(f"t|{v}", trefs[v]) for p in parts]
            with torch.no_grad():
                yo = sum(p.convert(play[(u, j)], trefs[u], q, 0, with_y=True, draw=False)[1][:, : T.D_Y] for p, q in zip(parts, S)) / len(parts)
            rows.append(score(yo, u, v) | {"j": j})
        res["trials"][tag] = rows
        print(tag[:60], "n", len(rows), flush=True)
        del s
        torch.cuda.empty_cache()
    out = ROOT / opt.get("out", "results/snv_p170/gz432.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
