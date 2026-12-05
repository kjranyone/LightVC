"""段 P129 step b の聴き比べの材料: 製品(K3G-v4 + snv_p123_s)対 候補(K3G-v4 + 後段の倍率 + snv_p128_y)。合成の男声 → ef100 / ef032 と、本物の男声 4 人(半音 0 / +12)。
    cd training && SNV_GUARD=1 uv run --no-sync python snv_diag/p129_make_ear.py
"""
from __future__ import annotations

import os

os.environ.setdefault("SNV_WIN_CAP_MS", "7.5")
os.environ.setdefault("SNV_W_YIN", "600")
os.environ.setdefault("SNV_TAU_UV", "500")
os.environ.setdefault("SNV_ENVC", "1")
os.environ.setdefault("SNV_ESM", "1")
os.environ.setdefault("SNV_WF16", "1")
os.environ.setdefault("SNV_KV16", "1")
os.environ.setdefault("SNV_FEAT", "data/snv_p_feat_v4")
os.environ["SNV_F0V4"] = "1"

import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p125_eval as PE
import snv_out_guard as OG
import snv_p0_front as P
import snv_p1_eval as EV
from p97_probe import IN, SPS

ROOT = EV.ROOT
OUT = ROOT / "results/snv_p129/ear"
VOICES = ("ef100", "ef032")
SYS = "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ("snv_p125a_c", "snv_p125b_c", "snv_p125e_c"))
GV = "results/snv_p128/gv_gain.npy"
RCK = {"product": "results/snv_p123_s/snap/ema_20k.pt", "cand": "results/snv_p128_y/snap/ema_20k.pt"}
NOTE = {"product": "K3G-v4 + 描画器 snv_p123_s", "cand": "K3G-v4 + 包絡の動きの量を戻す後段 + 描画器 snv_p128_y"}
LABEL = {"product": "製品", "cand": "候補"}


def conv(E: dict, name: str, key: str, refs: list[dict], u: dict, enr: list[dict], k: float) -> np.ndarray:
    os.environ.pop("SNV_YGV", None)
    if name == "cand":
        os.environ["SNV_YGV"] = GV
    w = E[name].convert(u, enr, E[name].structure(key, refs), k)
    os.environ.pop("SNV_YGV", None)
    return np.asarray(w, np.float32)


def level(ws: dict) -> dict:
    r = lambda x: float(np.sqrt((np.asarray(x, np.float64) ** 2).mean()) + 1e-9)
    return {"product": ws["product"], "cand": np.asarray(ws["cand"], np.float32) * (r(ws["product"]) / r(ws["cand"]))}


def row(fn: str, label: str, note: str) -> str:
    return f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'


def build_html() -> str:
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P129 聴き比べ</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}h3{font-size:.95rem;margin:14px 0 4px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:6px 0}.r span{min-width:11em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px}</style>",
        "<h1>段 P129 聴き比べ — 製品 対 候補(質感)</h1>",
        "<p>問い: (1) 目標の声(基準)に対して、製品と候補のどちらが目標の声らしく自然に聴こえるか(こもり・平板さ・ざらつき)。(2) 候補で言葉が聴き取りにくくなる所が在るか(特に +0 半音)。差が分からなければ「差なし」で構いません。<br>数値(本物の男声 64 人): 候補は目標の声への着地が 0.25 → 0.41 に良くなり、文字の誤り率が +0.03 悪くなります(+0 半音で +0.05・+7 で +0.005・+12 で +0.014)。この交換を耳で決めたい、というのが今回の問いです。<br>候補 = 変換網の出力の包絡の動きの量を戻す後段 + 変換網の出力で学び足した描画器。変換網と前段は製品と同じです。候補の音量は製品の RMS に合わせてあります(素の候補は 0.3〜1.2 dB 大きい)。</p>",
    ]
    for v in VOICES:
        parts.append(f"<section><h2>{v} — 合成の男声からの変換(同じ文・同じ声の元の音が基準)</h2>")
        parts += [row(f"{v}_orig.wav", "基準: 元の音", "目標の声の同じ発話"), row(f"{v}_src.wav", "入力の男声", "同じ内容の合成の男声"),
                  *[row(f"{v}_{n}.wav", LABEL[n], NOTE[n]) for n in ("product", "cand")], "</section>"]
    parts.append("<section><h2>本物の男声 4 人(半音 0 / +12)</h2>" + row("tg_ref.wav", "基準: 目標の声", "目標の声の参照の発話(内容は別)"))
    for idx, sp in enumerate(SPS, 1):
        parts.append(f"<h3>話者 {idx}</h3>" + row(f"spk{idx}_src.wav", "入力(本物の男声)", ""))
        for ks in (0, 12):
            parts += [row(f"spk{idx}_k{ks}_{n}.wav", f"{LABEL[n]}(+{ks} 半音)", NOTE[n]) for n in ("product", "cand")]
    parts.append("</section></html>")
    return "\n".join(parts)


@torch.no_grad()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lw = lambda p: librosa.load(p, sr=EV.SR, mono=True)[0].astype(np.float32)
    wr = lambda fn, w: sf.write(OUT / fn, np.clip(w, -0.99, 0.99), EV.SR, subtype="PCM_16")
    E = {}
    for name, ck in RCK.items():
        os.environ["SNV_RCK"] = ck
        E[name] = EV.Ens(SYS, EV.load_gen())
    med = lambda us: float(np.median(np.concatenate([q["f0"][q["f0"] > 0] for q in us])))
    for v in VOICES:
        x0 = lw(ROOT / f"data/snv_e1/{v}/t05.wav")
        wr(f"{v}_orig.wav", x0[: P.n_frames(len(x0)) * P.H])
        refs = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        enr = [PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav")) for j in (0, 1, 2)]
        u = PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
        wr(f"{v}_src.wav", u["wav"])
        k = float(12.0 * np.log2(med(refs) / med([E["product"].parts[0].prep(q) for q in enr])))
        for name, w in level({name: conv(E, name, f"t{v}|{name}", refs, u, enr, k) for name in RCK}).items():
            wr(f"{v}_{name}.wav", w)
    rd = lambda p: np.fromfile(p, np.float32)
    tg = [PE.raw_utt(rd(p)) for p in sorted((IN / "tg").glob("*.f32"))]
    wr("tg_ref.wav", tg[0]["wav"])
    p_out = OG.speech_level([q["wav"] for q in tg])
    for idx, sp in enumerate(SPS, 1):
        u = PE.raw_utt(rd(IN / sp / "in.f32"))
        enr = [PE.raw_utt(rd(p)) for p in sorted((IN / sp / "op").glob("*.f32"))]
        p_in = OG.speech_level([e["wav"] for e in enr])
        wr(f"spk{idx}_src.wav", u["wav"])
        for ks in (0, 12):
            for name, w in level({name: OG.apply(u["wav"], conv(E, name, f"tg|{name}", tg, u, enr, ks), p_in, p_out) for name in RCK}).items():
                wr(f"spk{idx}_k{ks}_{name}.wav", w)
        for e in E.values():
            for p in e.parts:
                p.pcache.clear()
    html = build_html()
    (OUT / "index.html").write_text(html)
    tok_p = ROOT / "results/snv_p104/ear_site.token"
    if tok_p.exists():
        site = ROOT / "results/snv_p104/ear_site" / tok_p.read_text().strip() / "p129"
        site.mkdir(parents=True, exist_ok=True)
        for p in OUT.glob("*.wav"):
            shutil.copy2(p, site / p.name)
        (site / "index.html").write_text(html)
    print("wrote ear package ->", OUT, flush=True)


if __name__ == "__main__":
    main()
