"""段 P130 step d(diag): 教師の特徴の写し(T)と因果の前段の写し(C)の差を運ぶ行を、1 種類ずつの差し替えで測る。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p130_copyswap.py
"""
from __future__ import annotations

import json
import shutil

import librosa
import numpy as np
import soundfile as sf
import torch

import p119_copy as C9
import p130_where as W
import train_snv_p1 as T

EV, P, PE, DEV, ROOT = W.EV, W.P, W.PE, W.DEV, W.ROOT
OUT = ROOT / "results/snv_p130/ear_d"
VOICES = ("ef032", "ef100", "ef096", "em594")
ARMS = ("T", "T_f0C", "T_f0voc", "T_envC", "T_c0C", "T_perC", "C_f0T", "C")


def sh(a: np.ndarray, d: int) -> np.ndarray:
    if d == 0:
        return a.copy()
    o = np.empty_like(a)
    if d > 0:
        o[..., d:] = a[..., :-d]
        o[..., :d] = a[..., :1]
    else:
        o[..., :d] = a[..., -d:]
        o[..., d:] = a[..., -1:]
    return o


def lag_row(c: np.ndarray, t: np.ndarray) -> int:
    best, bd = -9.0, 0
    for d in range(-3, 7):
        r = float(np.corrcoef(c, sh(t, d))[0, 1])
        if r > best:
            best, bd = r, d
    return bd


def lag_f0(c: np.ndarray, t: np.ndarray) -> int:
    best, bd = -1.0, 0
    for d in range(-3, 9):
        r = float(((c > 0) == (sh(t, d) > 0)).mean())
        if r > best:
            best, bd = r, d
    return bd


@torch.no_grad()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gen = EV.load_gen()
    E = EV.Ens(W.SYS, gen)
    rows: dict = {}
    wr = lambda fn, w, ref: sf.write(OUT / fn, np.clip(w * float(np.sqrt((ref.astype(np.float64) ** 2).mean()) / (np.sqrt((np.asarray(w, np.float64) ** 2).mean()) + 1e-9)), -0.99, 0.99), EV.SR, subtype="PCM_16")
    for v in VOICES:
        x = librosa.load(str(ROOT / f"data/snv_e1/{v}/t05.wav"), sr=EV.SR, mono=True)[0].astype(np.float32)
        d = np.load(ROOT / f"data/snv_p122_feat/e1/{v}/t05.npz")
        fh, per = d["f0"].astype(np.float32), d["per"]
        if getattr(gen, "delay", 240) == 480:
            fh, per = np.concatenate([fh[:1], fh[:-1]]), np.concatenate([per[:, :1], per[:, :-1]], 1)
        yt = T.to_y(d["env"], per, fh)[:29]
        f = E.parts[0].prep(PE.raw_utt(x))
        n = min(yt.shape[1], f["y"].shape[1], len(fh))
        yt, fh, yc, fc, fv = yt[:, :n], fh[:n], f["y"][:29, :n], f["f0"][:n], f["f0_voc"][:n]
        dy, df = lag_row(yc[0], yt[0]), lag_f0(fc, fh)
        yca, fca, fva = sh(yc, -dy), sh(fc, -df), sh(fv, -df)
        mix = {
            "T": (yt, fh), "T_f0C": (yt, fca), "T_f0voc": (yt, fva),
            "T_envC": (np.concatenate([yt[:1], yca[1:25], yt[25:]], 0), fh), "T_c0C": (np.concatenate([yca[:1], yt[1:]], 0), fh), "T_perC": (np.concatenate([yt[:25], yca[25:]], 0), fh),
            "C_f0T": (yc, sh(fh, df)), "C": (yc, fc),
        }
        r = {"lag_env": dy, "lag_f0": df, "voiced_T": float((fh > 0).mean()), "voiced_C": float((fc > 0).mean()), "voiced_voc": float((fv > 0).mean())}
        def play(y: np.ndarray, f0: np.ndarray) -> np.ndarray:
            ym = torch.from_numpy(np.ascontiguousarray(y))[None].to(DEV).float()
            vv = torch.from_numpy((f0 > 0).astype(np.float32))[None].to(DEV)
            lf = torch.from_numpy(np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32))[None].to(DEV)
            cond = torch.cat([EV.smooth_env(gen, ym[:, :25]), lf[:, None], vv[:, None], ym[:, 25:29].clamp(0, 1.5) * vv[:, None]], 1)
            return np.asarray(EV.draw(gen, cond, torch.from_numpy(np.ascontiguousarray(f0))[None].to(DEV), x, f0), np.float32)

        raw = {"T_f0C": (yt, fc), "T_f0voc": (yt, fv), "C_f0T": (yc, fh)}
        for a, (y, f0) in mix.items():
            if a in raw:
                cand = [(float(PE.wb_pesq_opt(x[: n * P.H], q)), dd, q) for dd in range(-4, 5) for q in [play(raw[a][0], sh(raw[a][1], dd))]]
                ps, dd, w = max(cand, key=lambda c: c[0])
                r[a] = {"pesq": ps, "lm": float(C9.lm(x[: n * P.H], w)), "lag": dd}
            else:
                w = play(y, f0)
                r[a] = {"pesq": float(PE.wb_pesq_opt(x[: n * P.H], w)), "lm": float(C9.lm(x[: n * P.H], w))}
            if v in ("ef032", "em594"):
                wr(f"{v}_{a}.wav", w, x)
        if v in ("ef032", "em594"):
            wr(f"{v}_natural.wav", x, x)
        rows[v] = r
        print(v, json.dumps(r, ensure_ascii=False), flush=True)
    mean = {a: {k: float(np.mean([rows[v][a][k] for v in VOICES])) for k in ("pesq", "lm")} for a in ARMS}
    drop = {a: mean[a]["pesq"] - mean["T"]["pesq"] for a in ARMS if a.startswith("T_")}
    summ = {"mean": mean, "drop_from_T": drop, "carriers": [a for a, q in drop.items() if q <= -0.25]}
    print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p130/copyswap.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))
    row = lambda fn, label, note: f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'
    lab = {"T": ("A 教師の特徴の写し", "描画器が学んだ条件そのまま"), "T_f0C": ("B A の高さだけ製品の前段", "厳しい側の高さと有声"), "T_f0voc": ("C A の高さだけ寛容な側", ""), "T_envC": ("D A の包絡だけ製品の前段", ""), "T_c0C": ("E A の音量だけ製品の前段", ""), "T_perC": ("F A の周期性だけ製品の前段", ""), "C_f0T": ("G 製品の写しの高さだけ教師", ""), "C": ("H 製品の写し", "前の梯子の 1 番と同じ作り")}
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P130 写しの差し替え</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:6px 0}.r span{min-width:14em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px}</style>",
        "<h1>段 P130 写しの差し替え — 写しの乱れはどの読みから来るか</h1>",
        "<p>問い: 基準と比べて、(1) A は澄んでいるか、(2) B〜F のどれで乱れが出るか。全て変換なしの写しです。女声だけで分かれば十分です。</p>",
    ]
    for v, title in (("ef032", "合成の女声"), ("em594", "合成の男声")):
        parts.append(f"<section><h2>{title}</h2>" + row(f"{v}_natural.wav", "基準: 元の音", "") + "".join(row(f"{v}_{a}.wav", lab[a][0], (lab[a][1] + "・" if lab[a][1] else "") + f"PESQ {rows[v][a]['pesq']:.2f}") for a in ARMS) + "</section>")
    parts.append("</html>")
    html = "\n".join(parts)
    (OUT / "index.html").write_text(html)
    site = ROOT / "results/snv_p104/ear_site" / (ROOT / "results/snv_p104/ear_site.token").read_text().strip() / "p130d"
    site.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("*.wav"):
        shutil.copy2(p, site / p.name)
    (site / "index.html").write_text(html)
    print("ok", len(list(site.glob("*.wav"))))


if __name__ == "__main__":
    main()
