"""段 P148 step b の fork B_cand(results/snv_p148/prereg.yaml): 製品 K64 対 候補(瞬時の錨・b_judge.json の pick)の答えつきの聴き比べ。
第 1 部 = 伴奏の 8 試行(段 P147 の第 2 部と同じ試行・i13_bgm_dev_probe.py と同じ手順で作り直す)。
第 2 部 = 本物の男声の澄んだ発話 6 本(devB・候補で錨へ切り替わるフレームの割合が多い 4 人と中央値に近い 2 人・b_sw.json から規則で選ぶ・+12 半音・出力の番を通す)。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p148_ear.py            (make)
    cd training && uv run --no-sync python snv_diag/p148_ear.py arm=page
"""
from __future__ import annotations

import json
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "results/snv_p148"
EAR = O / "ear"
RAW = EAR / "raw"
PROD = "ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in "abe")
K_REAL = 12


def cand() -> str:
    return json.loads((O / "b_judge.json").read_text())["pick"]


def sw_frac(arm: str) -> dict:
    if arm in ("anchm", "anchmu"):
        man = json.loads((ROOT / "data/cv22_ja/dev_manifest.json").read_text())
        spk_of = {f"{s['speaker']}_{c['name']}": s["speaker"] for s in man["speakers"] if s["split"] == "devB" for c in s["src"]}
        acc: dict = {}
        for ln in (O / f"swlog_devb_k12_{arm}.jsonl").read_text().splitlines():
            r = json.loads(ln)
            if r["src"] in spk_of:
                a = acc.setdefault(spk_of[r["src"]], [0, 0])
                a[0] += r["sw"]
                a[1] += r["T"]
        return {q: a[0] / a[1] for q, a in acc.items()}
    per = json.loads((O / "b_sw.json").read_text())["devB"]["per_spk"]
    return {q: ((d["i_v"] + d["i_u"]) if arm == "anchi" else d["i_u"]) / d["T"] for q, d in per.items()}


def real_pick(arm: str) -> list[str]:
    f = sw_frac(arm)
    spk = sorted(f, key=lambda q: (-f[q], q))
    top = spk[:4]
    med = float(np.median(list(f.values())))
    rest = sorted((q for q in spk if q not in top), key=lambda q: (abs(f[q] - med), q))[:2]
    return top + rest


def make() -> None:
    import librosa
    import soundfile as sf
    import torch
    import i13_bgm_dev_probe as B
    import snv_dev_eval as DE
    import snv_out_guard as OG
    import snv_p1_eval as EV
    import train_snv_sep as SEP

    RAW.mkdir(parents=True, exist_ok=True)
    arm = cand()
    gen = EV.load_gen()
    sy = {"prod": EV.System(PROD, gen), "cand": EV.System(PROD.replace("fb:anch", f"fb:{arm}"), gen)}
    load = lambda p: librosa.load(str(p), sr=B.SR, mono=True)[0].astype(np.float64)
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    out: dict = {"cand": arm, "bgm": [], "real": []}

    d = json.loads((ROOT / "results/snv_p147/bgm3.json").read_text())
    voices = d["voices"]
    items = json.loads((ROOT / "results/snv_p147/ear/raw/items.json").read_text())
    pool = SEP.bg_split()["dev"]["music"]
    evp = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]
    trefs = {t: [EV.utt(f"a0/{t}_{j}") for j in (0, 1, 2)] for t in meta["targets"][:4]}

    def degrade(x: np.ndarray, kind: str, lead: bool, lvl: float, src: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        if kind in ("mus", "lead"):
            return B.with_music(x, src, seed, lead, lvl)
        return B.with_events(x, evp["clap" if kind.startswith("clap") else "op"], seed, lead, lvl, 3 if lead else 4)

    for n, it in enumerate(items, 1):
        cond, vv, tgt = it["cond"], it["voice"], it["tgt"]
        vi = voices.index(vv)
        _, kind, lead, lvl = B.parse(cond)
        wavs = sorted((ROOT / "data/snv_e1" / vv).glob("t*.wav"))
        xs, xr = load(wavs[0]), [load(p) for p in wavs[1:4]]
        src = pool[zlib.crc32(vv.encode()) % len(pool)]
        st = [B.utt_of(degrade(x, kind if kind in ("mus", "lead") else kind.replace("lead", ""), False, lvl, src, 7 + j)[1]) for j, x in enumerate(xr)]
        _, z = degrade(xs, kind, lead, lvl, src, 1 + vi)
        u = B.utt_of(z)
        a = int(B.LEAD * B.SR)
        ws: dict = {}
        rec = {"n": n, "cond": cond, "voice": vv, "tgt": tgt, "pad_db": {}, "pad_abs_db": {}}
        for nm, s in sy.items():
            S = s.structure(f"t|{tgt}", trefs[tgt])
            with torch.no_grad():
                w = np.asarray(s.convert(u, st, S, 0), np.float64)
            ps = B.pad_stats(w, len(xs))
            rec["pad_db"][nm], rec["pad_abs_db"][nm] = ps["pad_db"], ps["pad_abs_db"]
            ws[nm] = w
        g = min(float(np.sqrt((w[a:a + len(xs)] ** 2).mean())) for w in ws.values())
        for nm, w in ws.items():
            sf.write(RAW / f"b{n:02d}_{nm}.wav", np.clip(w * g / float(np.sqrt((w[a:a + len(xs)] ** 2).mean())), -0.99, 0.99), B.SR, subtype="PCM_16")
        sf.write(RAW / f"b{n:02d}_in.wav", np.clip(z[: len(ws["prod"])], -0.99, 0.99), B.SR, subtype="PCM_16")
        out["bgm"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    chosen = real_pick(arm)
    swf = sw_frac(arm)
    wav48 = lambda q: librosa.load(q["wav_path"], sr=EV.SR, mono=True)[0].astype(np.float32)
    tgts = meta["targets"][:4]
    by = {}
    for it in DE.cv_items("devB", 81, 0):
        by.setdefault(it["spk"], it)
    for n, spk in enumerate(chosen, 1):
        it = by[spk]
        u, enr = it["u"], it["enr"]
        v = tgts[it["idx"] % 4]
        lo, lt = OG.speech_level([wav48(q) for q in enr]), OG.speech_level([wav48(q) for q in trefs[v]])
        ws = {}
        for nm, s in sy.items():
            S = s.structure(f"t|{v}", trefs[v])
            with torch.no_grad():
                w = np.asarray(s.convert(u, enr, S, K_REAL), np.float32)
            ws[nm] = OG.apply(wav48(u), w, lo, lt)
        g = min(float(np.sqrt((w.astype(np.float64) ** 2).mean())) for w in ws.values())
        for nm, w in ws.items():
            sf.write(RAW / f"r{n:02d}_{nm}.wav", np.clip(w * g / float(np.sqrt((w.astype(np.float64) ** 2).mean())), -0.99, 0.99), EV.SR, subtype="PCM_16")
        sf.write(RAW / f"r{n:02d}_in.wav", np.clip(wav48(u), -0.99, 0.99), EV.SR, subtype="PCM_16")
        rec = {"n": n, "spk": spk, "src": it["src"], "tgt": v, "k": K_REAL, "sw_frac": round(swf[spk], 4), "max_abs_diff": float(np.abs(ws["prod"] - ws["cand"]).max())}
        out["real"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    for t in tgts:
        tw = trefs[t][0].get("wav_path")
        if tw:
            sf.write(RAW / f"ref_{t}.wav", load(tw).astype(np.float32), B.SR, subtype="PCM_16")
    (RAW / "items.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def row(fn: str, label: str, note: str = "") -> str:
    return f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'


def page() -> None:
    rng = np.random.default_rng(148)
    it = json.loads((RAW / "items.json").read_text())
    label = {"prod": "今の製品 K64", "cand": f"候補 = 瞬時の錨({it['cand']})"}
    key: dict = {"cand": it["cand"], "items": {}}
    copies: list[Path] = []
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P148 聴き比べ</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;align-items:center;gap:10px;margin:6px 0;flex-wrap:wrap}.r span{min-width:11em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px;max-width:100%}@media(prefers-color-scheme:dark){body{background:#181818;color:#ddd}section{background:#222;border-color:#444}.r i{color:#999}}</style>",
        "<h1>段 P148 聴き比べ{ANS} — 製品 K64 対 候補(瞬時の錨)</h1>",
        "<p>候補は回路を替えず、門の確率が閾を越えた瞬間から源の包絡(錨)へ切り替える形です。各番号に A と B が在り、片方が製品、片方が候補です(並びは番号ごとに入れ替え)。</p>",
        "<h2>第 1 部(1〜8): 伴奏の漏れ</h2><p>段 P147 の第 2 部と同じ試行です。問い: <b>声の無い時間に伴奏が声のように鳴る量が少ないのはどちらか</b>。声の時間の質も気になれば一言ください。</p>",
    ]
    n = 0
    for r in it["bgm"]:
        n += 1
        order = ["prod", "cand"] if rng.random() < 0.5 else ["cand", "prod"]
        key["items"][str(n)] = {"part": "bgm", "cond": r["cond"], "voice": r["voice"], "tgt": r["tgt"], "A": order[0], "B": order[1]}
        what = "伴奏(声と同じ大きさ)" if r["cond"] == "lead0" else "手拍子(声より 15 dB 大きい)"
        parts.append(f"<section><h2>{n}. {what} → 目標の声 {r['tgt']}</h2>" + row(f"b{r['n']:02d}_in.wav", "入力") + row(f"ref_{r['tgt']}.wav", "基準: 目標の声(内容は別)"))
        copies += [RAW / f"b{r['n']:02d}_in.wav", RAW / f"ref_{r['tgt']}.wav"]
        for lab, a in zip("AB", order):
            fn = f"i{n:02d}_{lab}.wav"
            shutil.copy2(RAW / f"b{r['n']:02d}_{a}.wav", EAR / fn)
            parts.append(row(fn, lab, f"<!--{a}-->"))
        parts.append("</section>")
    parts.append("<h2>第 2 部(9〜14): 本物の男声の澄んだ発話(+12 半音)</h2><p>伴奏の無い発話です。候補は、門が誤って伴奏と読んだ瞬間に変換しない源の色へ戻ります。そうなりやすい話者 4 人と普通の話者 2 人です。問い: <b>A と B のどちらが乱れが少ないか</b>。差が分からなければ「差なし」で構いません。</p>")
    for r in it["real"]:
        n += 1
        order = ["prod", "cand"] if rng.random() < 0.5 else ["cand", "prod"]
        key["items"][str(n)] = {"part": "real", "spk": r["spk"], "src": r["src"], "tgt": r["tgt"], "sw_frac": r["sw_frac"], "A": order[0], "B": order[1]}
        parts.append(f"<section><h2>{n}. 本物の男声 → 目標の声 {r['tgt']}</h2>" + row(f"r{r['n']:02d}_in.wav", "入力") + row(f"ref_{r['tgt']}.wav", "基準: 目標の声(内容は別)"))
        copies += [RAW / f"r{r['n']:02d}_in.wav", RAW / f"ref_{r['tgt']}.wav"]
        for lab, a in zip("AB", order):
            fn = f"i{n:02d}_{lab}.wav"
            shutil.copy2(RAW / f"r{r['n']:02d}_{a}.wav", EAR / fn)
            parts.append(row(fn, lab, f"<!--{a}-->"))
        parts.append("</section>")
    parts.append("</html>")
    html = "\n".join(parts)
    lab = html.replace("{ANS}", "(答えつき)")
    blind = html.replace("{ANS}", "")
    for k, v in label.items():
        lab = lab.replace(f"<!--{k}-->", "= " + v)
        blind = blind.replace(f"<!--{k}-->", "")
    (EAR / "index.html").write_text(blind)
    (EAR / "answers.html").write_text(lab)
    (EAR / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    tok = (ROOT / "results/snv_p104/ear_site.token").read_text().strip()
    site = ROOT / "results/snv_p104/ear_site" / tok / "p148"
    site.mkdir(parents=True, exist_ok=True)
    for q in set(copies) | set(EAR.glob("i*.wav")):
        shutil.copy2(q, site / q.name)
    (site / "index.html").write_text(blind)
    (site / "answers.html").write_text(lab)
    print("wrote page ->", EAR, site, flush=True)


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    EAR.mkdir(parents=True, exist_ok=True)
    page() if opt.get("arm") == "page" else make()
