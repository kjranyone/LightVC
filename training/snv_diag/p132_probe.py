"""段 P132 step b(diag・検査 I): 製品の符号の文脈から教師の読みの有声を因果に当てる探り。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p132_probe.py
"""
from __future__ import annotations

import json

import librosa
import numpy as np
import torch

import p127_probe as PR
import p130_where as W
import snv_f0v4 as V4

EV, P, PE, ROOT, DEV = W.EV, W.P, W.PE, W.ROOT, W.DEV
NV = ("cry_0", "laugh_0", "mixed_0", "moan_0", "pant_0", "scream_0", "sigh_0")
LAGS = (0, 1, 2, 3, 4, 6, 8, 12)
SHIFT = 3
SETS = {"none": ("aux",), "ctx": ("aux", "ctx"), "ctx_c0": ("aux", "ctx", "c0"), "ctx_c0_voc": ("aux", "ctx", "c0", "voc")}


def stack(z: np.ndarray) -> np.ndarray:
    idx = np.arange(z.shape[1])
    return np.concatenate([z[:, np.maximum(idx - l, 0)] for l in LAGS], 0).T.astype(np.float32)


@torch.no_grad()
def collect(E: EV.Ens, v: str, kinds: list[tuple[str, str, str]]) -> list[dict]:
    lw = lambda p: librosa.load(str(p), sr=EV.SR, mono=True)[0].astype(np.float32)
    part = E.parts[0]
    enr = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
    out = []
    for kind, wav, npz in kinds:
        u = PE.raw_utt(lw(wav))
        sd = PR.stages(part, u, enr, 0.0)
        f = part.prep(u)
        ft = np.load(npz)["f0"]
        n = min(sd["ctx"].shape[1], len(ft), len(f["f0"]))
        c0 = V4.short_c0(u["wav"], len(f["f0"]), 20.0)[:n] * 10.0
        vt = np.concatenate([np.zeros(SHIFT, bool), (ft[:n] > 0)[: n - SHIFT]])
        ct = np.concatenate([np.full(SHIFT, c0[0]), c0[: n - SHIFT]])
        sil = ~vt & (ct < c0.max() - 40.0)
        z = {"aux": sd["aux"][:, :n], "ctx": sd["ctx"][:, :n], "c0": (c0 - c0.max())[None] / 10.0, "voc": (f["f0_voc"][:n] > 0).astype(np.float32)[None]}
        out.append({"kind": kind, "z": z, "vt": vt, "sil": sil, "act": ~vt & ~sil, "vs": f["f0"][:n] > 0})
        part.pcache.clear()
    return out


def fit(X: torch.Tensor, y: torch.Tensor) -> tuple:
    torch.manual_seed(0)
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-4)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, 256), torch.nn.GELU(), torch.nn.Linear(256, 1)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    g = torch.Generator().manual_seed(0)
    with torch.enable_grad():
        for _ in range(3000):
            i = torch.randint(0, X.shape[0], (4096,), generator=g).to(DEV)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(((X[i] - mu) / sd))[:, 0], y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mu, sd


def operating(s: np.ndarray, vt: np.ndarray, sil: np.ndarray, act: np.ndarray) -> dict:
    th = max(float(np.quantile(s[sil], 1 - 0.045)) if sil.any() else -9e9, float(np.quantile(s[act], 1 - 0.12)) if act.any() else -9e9)
    v = s > th
    return {"miss": float((vt & ~v).sum() / max(1, vt.sum())), "false_sil": float((sil & v).sum() / max(1, sil.sum())), "false_act": float((act & v).sum() / max(1, act.sum()))}


def main() -> None:
    E = EV.Ens(W.SYS, EV.load_gen())
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    te = set(val[::3])
    data = {"tr": [], "te": []}
    for v in val:
        kinds = [("syn", ROOT / f"data/snv_e1/{v}/t{t:02d}.wav", ROOT / f"data/snv_p122_feat/e1/{v}/t{t:02d}.npz") for t in (5, 6, 7)]
        kinds += [("nv", ROOT / f"data/snv_e1nv/{v}/{k}.wav", ROOT / f"data/snv_p122_feat/e1nv/{v}/{k}.npz") for k in NV if (ROOT / f"data/snv_e1nv/{v}/{k}.wav").exists()]
        data["te" if v in te else "tr"] += collect(E, v, kinds)
        print(v, flush=True)
    res: dict = {}
    for name, keys in SETS.items():
        X = lambda rows: torch.from_numpy(np.concatenate([stack(np.concatenate([r["z"][k] for k in keys], 0)) for r in rows], 0)).to(DEV)
        net, mu, sd = fit(X(data["tr"]), torch.from_numpy(np.concatenate([r["vt"] for r in data["tr"]]).astype(np.float32)).to(DEV))
        res[name] = {}
        for kind in ("syn", "nv"):
            rows = [r for r in data["te"] if r["kind"] == kind]
            with torch.no_grad():
                s = net((X(rows) - mu) / sd)[:, 0].cpu().numpy()
            cat = lambda k: np.concatenate([r[k] for r in rows])
            res[name][kind] = operating(s, cat("vt"), cat("sil"), cat("act")) | {"miss_where_strict_unvoiced": float(((s <= max(np.quantile(s[cat("sil")], 0.955), np.quantile(s[cat("act")], 0.88))) & cat("vt") & ~cat("vs")).sum() / max(1, (cat("vt") & ~cat("vs")).sum()))}
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    rows = data["te"]
    for kind in ("syn", "nv"):
        rr = [r for r in rows if r["kind"] == kind]
        cat = lambda k: np.concatenate([r[k] for r in rr])
        res.setdefault("strict_same_frames", {})[kind] = {"miss": float((cat("vt") & ~cat("vs")).sum() / max(1, cat("vt").sum())), "false_sil": float((cat("sil") & cat("vs")).sum() / max(1, cat("sil").sum())), "false_act": float((cat("act") & cat("vs")).sum() / max(1, cat("act").sum()))}
    print("strict", json.dumps(res["strict_same_frames"], ensure_ascii=False), flush=True)
    (ROOT / "results/snv_p132/probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
