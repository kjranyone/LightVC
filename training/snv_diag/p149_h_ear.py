"""段 P149 step h の追補(results/snv_p149/prereg.yaml の step_h): anchmu が錨へ替えるフレームが 5 % を超えた本物の音素の無い発声(JNV)の 4 本を、段 P148 の聴き比べのページに追補として足す(製品 K64 対 K64mu・答えつきの版も)。
    cd training && [製品の環境変数] uv run --no-sync python snv_diag/p149_h_ear.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
EAR = ROOT / "results/snv_p148/ear"
RAW = EAR / "raw"
PROD = "ens:" + "|".join(f"snv_p144{q}_c+mask:snv_p126_gate_i80+fb:anch" for q in "abe")
ITEMS = (("M1", "M1_surprise_00_R", 12), ("M1", "M1_angry_03_R", 12), ("M2", "M2_surprise_00_F", 12), ("F2", "F2_surprise_08_R", 0))


def main() -> None:
    import librosa
    import soundfile as sf
    import torch
    import i13_bgm_dev_probe as B
    import snv_out_guard as OG
    import snv_p1_eval as EV
    from p148_ear import row

    gen = EV.load_gen()
    sy = {"prod": EV.System(PROD, gen), "cand": EV.System(PROD.replace("fb:anch", "fb:anchmu"), gen)}
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    tgt = meta["targets"][0]
    tref = [EV.utt(f"a0/{tgt}_{j}") for j in (0, 1, 2)]
    load = lambda q: librosa.load(str(q), sr=B.SR, mono=True)[0].astype(np.float32)
    lt = OG.speech_level([load(q["wav_path"]) for q in tref])
    sw = json.loads((ROOT / "results/snv_p149/h_jnv_switch.json").read_text())
    rng = np.random.default_rng(1492)
    key: dict = {}
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P148 追補</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;align-items:center;gap:10px;margin:6px 0;flex-wrap:wrap}.r span{min-width:11em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px;max-width:100%}@media(prefers-color-scheme:dark){body{background:#181818;color:#ddd}section{background:#222;border-color:#444}.r i{color:#999}}</style>",
        "<h1>段 P148 追補{ANS} — 本物の音素の無い発声(15〜18)</h1>",
        "<p>候補(瞬時の錨)は、本物の男声の読み上げでは 0.5〜0.7 % のフレームしか源の色へ戻しません。笑いや驚きの声のように息の多い発声では、門が誤って伴奏と読むフレームが増え、源の色へ戻る割合が増えます(男声 2 人の 204 本では 1 本だけ 5 % 超え・女声の F2 では半分)。そうなった発話で最も多い 4 本です(15〜17 は男声・+12 半音、18 は女声・半音 0)。問い: <b>A と B のどちらが乱れが少ないか</b>。差が分からなければ「差なし」で構いません。</p>",
    ]
    copies: list[Path] = []
    for n, (sp, fn, k) in enumerate(ITEMS, 15):
        fs = sorted((ROOT / f"data/jnv/JNV/{sp}").glob("*.wav"))
        enr = [load(q) for q in fs[:3]]
        st = [B.utt_of(x.astype(np.float64)) for x in enr]
        x = load(ROOT / f"data/jnv/JNV/{sp}/{fn}.wav")
        u = B.utt_of(x.astype(np.float64))
        lo = OG.speech_level(enr)
        ws = {}
        for nm, s in sy.items():
            S = s.structure(f"t|{tgt}", tref)
            with torch.no_grad():
                w = np.asarray(s.convert(u, st, S, k), np.float32)
            ws[nm] = OG.apply(x[: len(w)], w, lo, lt)
            for p in s.parts:
                p.pcache.clear()
        g = min(float(np.sqrt((w.astype(np.float64) ** 2).mean())) for w in ws.values())
        for nm, w in ws.items():
            sf.write(RAW / f"h{n:02d}_{nm}.wav", np.clip(w * g / float(np.sqrt((w.astype(np.float64) ** 2).mean())), -0.99, 0.99), B.SR, subtype="PCM_16")
        sf.write(RAW / f"h{n:02d}_in.wav", np.clip(x, -0.99, 0.99), B.SR, subtype="PCM_16")
        wr = next(r for r in sw[sp]["worst"] if r["file"] == fn) if any(r["file"] == fn for r in sw[sp]["worst"]) else None
        order = ["prod", "cand"] if rng.random() < 0.5 else ["cand", "prod"]
        key[str(n)] = {"spk": sp, "file": fn, "k": k, "tgt": tgt, "A": order[0], "B": order[1], "sw": wr["sw"] if wr else None, "act": wr["act"] if wr else None, "max_abs_diff": float(np.abs(ws["prod"] - ws["cand"]).max())}
        parts.append(f"<section><h2>{n}. 本物の{'男' if sp[0] == 'M' else '女'}声の音素の無い発声({fn.split('_')[1]})→ 目標の声 {tgt}</h2>" + row(f"h{n:02d}_in.wav", "入力") + row(f"ref_{tgt}.wav", "基準: 目標の声(内容は別)"))
        copies += [RAW / f"h{n:02d}_in.wav"]
        for lab, a in zip("AB", order):
            out = f"i{n:02d}_{lab}.wav"
            shutil.copy2(RAW / f"h{n:02d}_{a}.wav", EAR / out)
            parts.append(row(out, lab, f"<!--{a}-->"))
        parts.append("</section>")
        print(json.dumps(key[str(n)], ensure_ascii=False), flush=True)
    parts.append("</html>")
    html = "\n".join(parts)
    lab = html.replace("{ANS}", "(答えつき)").replace("<!--prod-->", "= 今の製品 K64").replace("<!--cand-->", "= 候補 = 瞬時の錨(anchmu)")
    blind = html.replace("{ANS}", "").replace("<!--prod-->", "").replace("<!--cand-->", "")
    (EAR / "hosoku.html").write_text(blind)
    (EAR / "hosoku_answers.html").write_text(lab)
    (EAR / "hosoku_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    tok = (ROOT / "results/snv_p104/ear_site.token").read_text().strip()
    site = ROOT / "results/snv_p104/ear_site" / tok / "p148"
    for q in copies + [EAR / f"i{n:02d}_{lab}.wav" for n in range(15, 15 + len(ITEMS)) for lab in "AB"]:
        shutil.copy2(q, site / q.name)
    if not (site / f"ref_{tgt}.wav").exists():
        shutil.copy2(RAW / f"ref_{tgt}.wav", site / f"ref_{tgt}.wav")
    (site / "hosoku.html").write_text(blind)
    (site / "hosoku_answers.html").write_text(lab)
    for nm, link in (("index.html", "hosoku.html"), ("answers.html", "hosoku_answers.html")):
        t = (site / nm).read_text()
        if "hosoku" not in t:
            t = t.replace("</html>", f'<section><h2>追補(15〜18)</h2><p>本物の音素の無い発声で候補が源の色へ戻る割合の多い 4 本: <a href="{link}">追補のページ</a></p></section>\n</html>')
            (site / nm).write_text(t)
    print("wrote", site, flush=True)


if __name__ == "__main__":
    main()
