"""段 P133 の聴き比べの材料: 製品(前段 v4 + snv_p125{a,b,e}_c)対 候補(arm=x: 前段 v5 + snv_p125{a,b,e}_c = step e の候補 X、arm=cand: 前段 v5 + snv_p133{a,b,e}_c、arm=cand4 / cand5: 同じ回路で追跡器だけ SNV_F0V5=results/snv_p133_t4 / t5/last.pt)。描画器は同じ snv_p123_s。合成の男声 → 同じ文の目標の声、本物の男声 4 人(半音 0 / +12)、合成の男声の音素の無い発声(+12)。
    cd training && SNV_GUARD=1 SNV_DEV=cuda uv run --no-sync python snv_diag/p133_make_ear.py arm=product
    cd training && SNV_GUARD=1 SNV_DEV=cuda SNV_FEAT=data/snv_p_feat_v5 SNV_F0V5=results/snv_p132_t3/last.pt SNV_GATE_IF0=none uv run --no-sync python snv_diag/p133_make_ear.py arm=x
    cd training && uv run --no-sync python snv_diag/p133_make_ear.py arm=page vs=x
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
os.environ.setdefault("SNV_RCK", "results/snv_p123_s/snap/ema_20k.pt")
os.environ["SNV_F0V4"] = "1"

import json
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import pyworld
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
OUT = ROOT / "results/snv_p133/ear"
VOICES = ("ef100", "ef032")
NV_SRC = ("em594", "em596")
NV_KIND = ("moan", "scream")
NV_TG = "ef032"
SYS = {a: "ens:" + "|".join(f"snv_{t}{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in "abe") for a, t in (("product", "p125"), ("cand", "p133"), ("x", "p125"), ("cand4", "p133"), ("cand5", "p133"), ("candf", "p133"), ("cand5f", "p133"), ("r5", "p138"), ("r5f", "p138"), ("cand5fm", "p133"), ("cand5fc", "p133"), ("cand6", "p133"), ("cand6f", "p133"))}
SYS["c5fk64"] = "ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in "abe")
SYS["c5fk128"] = "ens:" + "|".join(f"snv_p145{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in "abe")
SYS["c5fk64b2"] = "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ('snv_p144a_c', 'snv_p150b_c', 'snv_p144e_c'))
SYS["c5fk128b2"] = "ens:" + "|".join(f"{t}+mask:snv_p126_gate_i80+fb:anch" for t in ('snv_p145a_c', 'snv_p150b128_c', 'snv_p145e_c'))
SYS["c5fab"] = "ens:" + "|".join(f"snv_p133{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in "ab")


def lw(p: Path) -> np.ndarray:
    return librosa.load(str(p), sr=EV.SR, mono=True)[0].astype(np.float32)


def med_f0(ws: list[np.ndarray]) -> float:
    fs = []
    for w in ws:
        f, _ = pyworld.harvest(w.astype(np.float64), EV.SR, f0_floor=55.0, f0_ceil=800.0, frame_period=5.0)
        fs.append(f[f > 0])
    return float(np.median(np.concatenate(fs)))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt((np.asarray(x, np.float64) ** 2).mean()) + 1e-9)


@torch.no_grad()
def make(arm: str) -> None:
    assert (arm != "product") == bool(os.environ.get("SNV_F0V5")), "腕と前段の環境変数が合わない"
    raw = OUT / f"raw_{arm}"
    raw.mkdir(parents=True, exist_ok=True)
    wr = lambda d, fn, w: sf.write(d / fn, np.clip(w, -0.99, 0.99), EV.SR, subtype="PCM_16")
    E = EV.Ens(SYS[arm], EV.load_gen())
    clear = lambda: [p.pcache.clear() for p in E.parts]
    meta: dict = {}
    for v in VOICES:
        x0 = lw(ROOT / f"data/snv_e1/{v}/t05.wav")
        rw = [lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav") for j in (0, 1, 2)]
        ew = [lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t0{j}.wav") for j in (0, 1, 2)]
        u = PE.raw_utt(lw(ROOT / f"data/snv_p_wav_x16/e1/{v}/t05.wav"))
        k = int(round(12.0 * np.log2(med_f0(rw) / med_f0(ew))))
        w = E.convert(u, [PE.raw_utt(e) for e in ew], E.structure(f"t{v}", [PE.raw_utt(r) for r in rw]), k)
        wr(raw, f"syn_{v}.wav", np.asarray(w, np.float32))
        wr(OUT, f"syn_{v}_ref.wav", x0[: P.n_frames(len(x0)) * P.H])
        wr(OUT, f"syn_{v}_src.wav", u["wav"])
        meta[f"syn_{v}"] = k
        clear()
    rd = lambda p: np.fromfile(p, np.float32)
    tg = [PE.raw_utt(rd(p)) for p in sorted((IN / "tg").glob("*.f32"))]
    wr(OUT, "tg_ref.wav", tg[0]["wav"])
    st = E.structure("tg", tg)
    p_out = OG.speech_level([q["wav"] for q in tg])
    for idx, sp in enumerate(SPS, 1):
        u = PE.raw_utt(rd(IN / sp / "in.f32"))
        enr = [PE.raw_utt(rd(p)) for p in sorted((IN / sp / "op").glob("*.f32"))]
        p_in = OG.speech_level([e["wav"] for e in enr])
        wr(OUT, f"real{idx}_src.wav", u["wav"])
        for ks in (0, 12):
            wr(raw, f"real{idx}_k{ks}.wav", OG.apply(u["wav"], np.asarray(E.convert(u, enr, st, ks), np.float32), p_in, p_out))
        clear()
    tr = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{NV_TG}/t0{j}.wav")) for j in range(5)]
    st = E.structure("nvtg", tr)
    for v in NV_SRC:
        enr = [PE.raw_utt(lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav")) for j in range(3)]
        for kind in NV_KIND:
            x = lw(ROOT / f"data/snv_e1nv/{v}/{kind}_0.wav")
            u = PE.raw_utt(x)
            wr(raw, f"nv_{v}_{kind}.wav", np.asarray(E.convert(u, enr, st, 12), np.float32))
            wr(OUT, f"nv_{v}_{kind}_src.wav", u["wav"])
        clear()
    for kind in NV_KIND:
        wr(OUT, f"nv_ref_{kind}.wav", lw(ROOT / f"data/snv_e1nv/{NV_TG}/{kind}_0.wav"))
    (raw / "meta.json").write_text(json.dumps(meta))
    print("wrote", raw, flush=True)


def row(fn: str, label: str, note: str = "") -> str:
    return f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'


def page(vs: str) -> None:
    tag = os.environ.get("P133_PAGE_TAG", "p133")
    dst = OUT if tag == "p133" else ROOT / f"results/snv_{tag}/ear"
    dst.mkdir(parents=True, exist_ok=True)
    what = os.environ.get("P133_PAGE_WHAT", "候補(前段の高さの追跡を替えた版)")
    base = os.environ.get("P133_PAGE_BASE", "product")
    rng = np.random.default_rng(133 if tag == "p133" else int(tag[1:]))
    items = [(f"syn_{v}", f"合成の男声 → {v}(同じ文)", [(f"syn_{v}_ref.wav", "基準: 目標の声の同じ発話"), (f"syn_{v}_src.wav", "入力の男声")]) for v in VOICES]
    for idx in range(1, len(SPS) + 1):
        for ks in (0, 12):
            items.append((f"real{idx}_k{ks}", f"本物の男声 {idx}(+{ks} 半音)", [("tg_ref.wav", "基準: 目標の声(内容は別)"), (f"real{idx}_src.wav", "入力")]))
    for v in NV_SRC:
        for kind in NV_KIND:
            items.append((f"nv_{v}_{kind}", f"音素の無い発声 {kind}(合成の男声 {v}・+12 半音)", [(f"nv_ref_{kind}.wav", "基準: 目標の声の同じ種類の発声(別の演技)"), (f"nv_{v}_{kind}_src.wav", "入力")]))
    key: dict = {}
    first = rng.permutation(len(items)) < len(items) // 2
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 {TAG} 聴き比べ</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;align-items:center;gap:10px;margin:6px 0;flex-wrap:wrap}.r span{min-width:11em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px}@media(prefers-color-scheme:dark){body{background:#181818;color:#ddd}section{background:#222;border-color:#444}.r i{color:#999}}</style>",
        "<h1>段 {TAG} 聴き比べ — 製品 対 {WHAT}</h1>",
        "<p>各番号に A と B が在ります。片方が今の製品、片方が候補で、並びは番号ごとに入れ替えてあります。音量は揃えてあります。<br>問い: 基準に対して、<b>A と B のどちらが乱れが少なく、質感が良いか</b>。差が分からなければ「差なし」、どちらも駄目なら「両方だめ」で構いません。途中で打ち切って構いません。</p>",
    ]
    for i, (stem, title, refs) in enumerate(items, 1):
        a, b = sf.read(OUT / f"raw_{base}" / f"{stem}.wav")[0], sf.read(OUT / f"raw_{vs}" / f"{stem}.wav")[0]
        g = min(rms(a), rms(b))
        ws = {base: a * (g / rms(a)), vs: b * (g / rms(b))}
        order = [base, vs] if first[i - 1] else [vs, base]
        key[str(i)] = {"stem": stem, "A": order[0], "B": order[1]}
        parts.append(f"<section><h2>{i}. {title}</h2>" + "".join(row(fn, lb) for fn, lb in refs))
        for lab, arm in zip("AB", order):
            fn = f"i{i:02d}_{lab}.wav"
            sf.write(dst / fn, np.clip(ws[arm], -0.99, 0.99), EV.SR, subtype="PCM_16")
            parts.append(row(fn, lab, f"<!--{arm}-->"))
        parts.append("</section>")
    parts.append("</html>")
    html = "\n".join(parts).replace("{TAG}", tag.upper()).replace("{WHAT}", what)
    lab = html.replace(f"<!--{base}-->", "= 製品").replace(f"<!--{vs}-->", "= 候補").replace("聴き比べ —", "聴き比べ(答えつき) —")
    blind = html.replace(f"<!--{base}-->", "").replace(f"<!--{vs}-->", "")
    (dst / "index.html").write_text(blind)
    (dst / "answers.html").write_text(lab)
    (dst / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    tok_p = ROOT / "results/snv_p104/ear_site.token"
    if tok_p.exists():
        site = ROOT / "results/snv_p104/ear_site" / tok_p.read_text().strip() / tag
        site.mkdir(parents=True, exist_ok=True)
        srcs = [q for q in OUT.glob("*.wav") if not q.name.startswith("i")] + list(dst.glob("i*.wav"))
        for q in srcs:
            shutil.copy2(q, site / q.name)
        (site / "index.html").write_text(blind)
        (site / "answers.html").write_text(lab)
    print("wrote page ->", dst, flush=True)


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    page(opt.get("vs", "x")) if opt["arm"] == "page" else make(opt["arm"])
