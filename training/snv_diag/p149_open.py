"""段 P149 step c の設計の確かめ(登録の前・開示する): 伴奏の出だし lead0 の声の無い時間で、持続の門が開いたフレームの錨(マスクの残り)と回路の平均の出力のどちらが静かか、有声と無声のどちらに漏れが在るかを、少数の試行で見る。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p149_open.py [nv=12]
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p149"
P147 = ROOT / "results/snv_p147/bgm3.json"


def tag(fb: str | None) -> str:
    return "ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80" + (f"+fb:{fb}" if fb else "") for q in "abe")


def main(nv: int) -> None:
    import librosa
    import torch
    import i13_bgm_dev_probe as B
    import snv_p1_eval as EV
    import train_snv_sep as SEP

    d = json.loads(P147.read_text())
    voices = d["voices"][:nv]
    pool = SEP.bg_split()["dev"]["music"]
    load = lambda p: librosa.load(str(p), sr=B.SR, mono=True)[0].astype(np.float64)
    gen = EV.load_gen()
    sn, sm = EV.System(tag(None), gen), EV.System(tag("anchmu"), gen)
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    tgt = meta["targets"][0]
    tref = [EV.utt(f"a0/{tgt}_{j}") for j in (0, 1, 2)]
    H, a = B.P.H, int(B.LEAD * B.SR)
    name, kind, lead, lvl = B.parse("lead0")
    rows = []
    for vi, vv in enumerate(voices):
        wavs = sorted((ROOT / "data/snv_e1" / vv).glob("t*.wav"))
        xs, xr = load(wavs[0]), [load(p) for p in wavs[1:4]]
        src = pool[zlib.crc32(vv.encode()) % len(pool)]
        st = [B.utt_of(B.with_music(x, src, 7 + j, False, lvl)[1]) for j, x in enumerate(xr)]
        _, z = B.with_music(xs, src, 1 + vi, lead, lvl)
        u = B.utt_of(z)
        out = {}
        with torch.no_grad():
            for key, s in (("none", sn), ("mu", sm)):
                S = s.structure(f"t|{tgt}", tref)
                out[key] = s.convert(u, st, S, 0, with_y=True)[1]
            p0 = sm.parts[0]
            f = p0.prep(u)
            Tn = min(len(f["gate"]), out["mu"].shape[-1])
            t = np.arange(Tn)
            pad = (t < a // H) | (t >= (a + len(xs)) // H)
            op = f["gate"][:Tn] > 0.5
            vo = f["v"][:Tn] > 0.5
            cn, cm = out["none"][0, 0, :Tn].cpu().numpy(), out["mu"][0, 0, :Tn].cpu().numpy()
            wav = EV.src_wav(u) if (getattr(gen, "fast", 0) or getattr(gen, "msub", 0)) else None
            res = {"voice": vv, "n_pad": int(pad.sum()), "open_pad": int((pad & op).sum()), "open_pad_voiced": int((pad & op & vo).sum())}
            for vk, vm in (("uv", ~vo), ("all", np.ones_like(vo))):
                sel = pad & op & vm
                res[f"circ_quieter_{vk}"] = float((cn[sel] < cm[sel]).mean()) if sel.any() else None
                res[f"c0_gap_{vk}_median"] = float(np.median(cn[sel] - cm[sel])) if sel.any() else None
            ws = {}
            for vk, vm in (("mu", None), ("mo", ~vo), ("mov", np.ones_like(vo))):
                yo = out["mu"].clone()
                if vm is not None:
                    full_op = torch.from_numpy(np.pad(op & vm, (0, yo.shape[-1] - Tn)))[None, None].to(yo.device)
                    yo = torch.where(full_op & (out["none"][:, :1] < yo[:, :1]), out["none"], yo)
                w = np.asarray(p0.render(f, yo, 0, wav), np.float64)
                ws[vk] = B.pad_stats(w, len(xs))
                Tw = min(Tn, len(w) // H)
                e = (w[: Tw * H].reshape(Tw, H) ** 2).mean(1)
                if vk == "mu":
                    tot = e[pad[:Tw]].sum() + 1e-30
                    res["share_open_voiced"] = float(e[pad[:Tw] & op[:Tw] & vo[:Tw]].sum() / tot)
                    res["share_open_unvoiced"] = float(e[pad[:Tw] & op[:Tw] & ~vo[:Tw]].sum() / tot)
            for vk in ("mo", "mov"):
                res[f"{vk}_minus_mu"] = {q: round(ws[vk][q] - ws["mu"][q], 3) for q in ("pad_db", "pad_abs_db", "sp_abs_db")}
        for s in (sn, sm):
            for p in s.parts:
                p.pcache.clear()
        rows.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    summ = {k: float(np.mean([r[k][q] for r in rows])) for k in ("mo_minus_mu", "mov_minus_mu") for q in ("pad_db",)}
    summ |= {f"{k}|sp_abs_db": float(np.mean([r[k]["sp_abs_db"] for r in rows])) for k in ("mo_minus_mu", "mov_minus_mu")}
    summ |= {k: float(np.nanmean([np.nan if r[k] is None else r[k] for r in rows])) for k in ("circ_quieter_uv", "circ_quieter_all", "share_open_voiced", "share_open_unvoiced")}
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    (O / "c_design.json").write_text(json.dumps({"rows": rows, "summary": summ}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    main(int(opt.get("nv", "12")))
