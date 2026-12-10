"""段 P147 の後の聴き比べ(オーナー 2026-12-06「伴奏つきの聴き比べ」): 第 1 部 = 製品 K64 対 K128 の 14 項目(段 P144 と同じ材料・results/snv_p133/ear/raw_c5fk64・raw_c5fk128)、第 2 部 = 伴奏の試行 8 本の C5F・K64・K128。
第 2 部の試行は bgm3.json(段 P147)の行を i13_bgm_dev_probe.py と同じ手順で作り直し(声の位置 vi・曲・種・登録・目標の構造が同じ)、pad_db が bgm3 と合う事を確かめてから書く。音量は声の時間の RMS で揃える(声の無い時間との比は変えない)。
    cd training && bash snv_diag/p147_ear.sh            (make: 環境は p147_run.sh と同じ)
    cd training && uv run --no-sync python snv_diag/p147_ear.py arm=page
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
O = ROOT / "results/snv_p147"
EAR = O / "ear"
RAW = EAR / "raw"
P133 = ROOT / "results/snv_p133/ear"
SYSN = {"133": "C5F", "144": "K64", "145": "K128"}
LABEL = {"C5F": "C5F(前の製品)", "K64": "K64(今の製品)", "K128": "K128(候補)"}
FIXED = [("lead0", "ef048", "pf000"), ("lead0", "ef016", "pf000"), ("lead0", "ef464", "pf000"), ("lead0", "ef064", "pf000"), ("claplead15", "ef272", "pf000"), ("claplead15", "ef368", "pf001")]


def short(tag: str) -> str:
    return SYSN[tag.split("snv_p")[1][:3]]


def pick() -> list[tuple[str, str, str]]:
    d = json.loads((O / "bgm3.json").read_text())
    by: dict = {}
    for r in d["rows"]:
        if "pad_db" in r:
            by.setdefault((r["cond"], r["voice"], r["tgt"]), {})[short(r["sys"])] = r["pad_db"]
    ks = [k for k in by if k[0] == "lead0" and k[2] is not None and len(by[k]) == 3]
    d1 = np.array([by[k]["K128"] - by[k]["K64"] for k in ks])
    d2 = np.array([by[k]["K64"] - by[k]["C5F"] for k in ks])
    score = np.abs(d1 - np.median(d1)) + np.abs(d2 - np.median(d2))
    used = {v for _, v, _ in FIXED}
    typ: list = []
    for i in np.argsort(score):
        if ks[i][1] not in used and len(typ) < 2:
            typ.append(ks[i])
            used.add(ks[i][1])
    return FIXED[:4] + typ + FIXED[4:]


def make() -> None:
    import librosa
    import soundfile as sf
    import torch
    import i13_bgm_dev_probe as B
    import snv_p1_eval as EV
    import train_snv_sep as SEP

    RAW.mkdir(parents=True, exist_ok=True)
    d = json.loads((O / "bgm3.json").read_text())
    voices, tags = d["voices"], d["tags"]
    rows = {(r["cond"], r["voice"], r["tgt"], short(r["sys"])): r for r in d["rows"] if "pad_db" in r}
    items = pick()
    pool = SEP.bg_split()["dev"]["music"]
    evp = json.loads((ROOT / "data/snv_sep/fsd50k_eval_sources.json").read_text())["pools"]
    load = lambda p: librosa.load(str(p), sr=B.SR, mono=True)[0].astype(np.float64)
    gen = EV.load_gen()
    systems = [EV.System(t, gen) for t in tags]
    meta = json.loads((EV.A1 / "convert_meta.json").read_text())
    trefs = {t: [EV.utt(f"a0/{t}_{j}") for j in (0, 1, 2)] for t in meta["targets"][:2]}

    def degrade(x: np.ndarray, kind: str, lead: bool, lvl: float, src: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        if kind in ("mus", "lead"):
            return B.with_music(x, src, seed, lead, lvl)
        return B.with_events(x, evp["clap" if kind.startswith("clap") else "op"], seed, lead, lvl, 3 if lead else 4)

    out: list = []
    for n, (cond, vv, tgt) in enumerate(items, 1):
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
        rec = {"n": n, "cond": cond, "voice": vv, "tgt": tgt, "src": Path(src).name, "pad_db": {}, "pad_db_bgm3": {}}
        for s in systems:
            S = s.structure(f"t|{tgt}", trefs[tgt])
            with torch.no_grad():
                w = np.asarray(s.convert(u, st, S, 0), np.float64)
            nm = short(s.tag)
            ps = B.pad_stats(w, len(xs))
            rec["pad_db"][nm], rec["pad_db_bgm3"][nm] = ps["pad_db"], rows[(cond, vv, tgt, nm)]["pad_db"]
            ws[nm] = w
        g = min(float(np.sqrt((w[a:a + len(xs)] ** 2).mean())) for w in ws.values())
        for nm, w in ws.items():
            sc = g / float(np.sqrt((w[a:a + len(xs)] ** 2).mean()))
            sf.write(RAW / f"b{n:02d}_{nm}.wav", np.clip(w * sc, -0.99, 0.99), B.SR, subtype="PCM_16")
        zi = z[: len(next(iter(ws.values())))]
        sf.write(RAW / f"b{n:02d}_in.wav", np.clip(zi, -0.99, 0.99), B.SR, subtype="PCM_16")
        tw = trefs[tgt][0].get("wav_path")
        if tw:
            sf.write(RAW / f"ref_{tgt}.wav", load(tw).astype(np.float32), B.SR, subtype="PCM_16")
        rec["max_abs_diff_db"] = round(max(abs(rec["pad_db"][k] - rec["pad_db_bgm3"][k]) for k in rec["pad_db"]), 3)
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (RAW / "items.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def row(fn: str, label: str, note: str = "") -> str:
    return f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'


def rms(x: np.ndarray) -> float:
    return float(np.sqrt((np.asarray(x, np.float64) ** 2).mean()) + 1e-9)


def page() -> None:
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "training"))
    from p97_probe import SPS

    rng = np.random.default_rng(147)
    key: dict = {"part1": {}, "part2": {}}
    sr = 48000
    p1 = [(f"syn_{v}", f"合成の男声 → {v}(同じ文)", [(f"syn_{v}_ref.wav", "基準: 目標の声の同じ発話"), (f"syn_{v}_src.wav", "入力の男声")]) for v in ("ef100", "ef032")]
    for idx in range(1, len(SPS) + 1):
        for ks in (0, 12):
            p1.append((f"real{idx}_k{ks}", f"本物の男声 {idx}(+{ks} 半音)", [("tg_ref.wav", "基準: 目標の声(内容は別)"), (f"real{idx}_src.wav", "入力")]))
    for v in ("em594", "em596"):
        for kind in ("moan", "scream"):
            p1.append((f"nv_{v}_{kind}", f"音素の無い発声 {kind}(合成の男声 {v}・+12 半音)", [(f"nv_ref_{kind}.wav", "基準: 目標の声の同じ種類の発声(別の演技)"), (f"nv_{v}_{kind}_src.wav", "入力")]))
    first = rng.permutation(len(p1)) < len(p1) // 2
    copies: list[Path] = [q for q in P133.glob("*.wav") if not q.name.startswith("i")]
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P147 聴き比べ</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;align-items:center;gap:10px;margin:6px 0;flex-wrap:wrap}.r span{min-width:11em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px;max-width:100%}@media(prefers-color-scheme:dark){body{background:#181818;color:#ddd}section{background:#222;border-color:#444}.r i{color:#999}}</style>",
        "<h1>段 P147 聴き比べ{ANS} — 製品 K64 対 候補 K128(符号の次元 128)・伴奏の漏れ</h1>",
        "<h2>第 1 部(1〜14): 製品 対 候補</h2><p>各番号に A と B が在ります。片方が今の製品 K64、片方が候補 K128 で、並びは番号ごとに入れ替えてあります。音量は揃えてあります。<br>問い: 基準に対して、<b>A と B のどちらが乱れが少なく、質感が良いか</b>。差が分からなければ「差なし」で構いません。</p>",
    ]
    for i, (stem, title, refs) in enumerate(p1, 1):
        a, b = sf.read(P133 / "raw_c5fk64" / f"{stem}.wav")[0], sf.read(P133 / "raw_c5fk128" / f"{stem}.wav")[0]
        g = min(rms(a), rms(b))
        ws = {"K64": a * (g / rms(a)), "K128": b * (g / rms(b))}
        order = ["K64", "K128"] if first[i - 1] else ["K128", "K64"]
        key["part1"][str(i)] = {"stem": stem, "A": order[0], "B": order[1]}
        parts.append(f"<section><h2>{i}. {title}</h2>" + "".join(row(fn, lb) for fn, lb in refs))
        for lab, arm in zip("AB", order):
            fn = f"i{i:02d}_{lab}.wav"
            sf.write(EAR / fn, np.clip(ws[arm], -0.99, 0.99), sr, subtype="PCM_16")
            parts.append(row(fn, lab, f"<!--{arm}-->"))
        parts.append("</section>")
    items = json.loads((RAW / "items.json").read_text())
    parts.append("<h2>第 2 部(15〜22): 伴奏の漏れ</h2><p>入力は合成の声に、最初の 3 秒と最後の 2 秒に伴奏だけ(または手拍子だけ)が鳴る時間を足したものです。各番号に A・B・C の 3 つ(前の製品 C5F・今の製品 K64・候補 K128 を番号ごとに入れ替え)が在ります。音量は声の時間の大きさで揃えてあります(声の無い時間との比はそのまま)。<br>問い: <b>声の無い時間に、伴奏が声のように鳴ってしまう量が少ないのはどれか</b>。声の時間の質も気になれば一言ください。漏れの差が大きかった例と、普通の例を混ぜてあります。</p>")
    for j, it in enumerate(items, len(p1) + 1):
        order = list(rng.permutation(["C5F", "K64", "K128"]))
        key["part2"][str(j)] = {"cond": it["cond"], "voice": it["voice"], "tgt": it["tgt"]} | dict(zip("ABC", order))
        what = "伴奏(声と同じ大きさ)" if it["cond"] == "lead0" else "手拍子(声より 15 dB 大きい)"
        parts.append(f"<section><h2>{j}. {what} → 目標の声 {it['tgt']}</h2>" + row(f"b{it['n']:02d}_in.wav", "入力") + row(f"ref_{it['tgt']}.wav", "基準: 目標の声(内容は別)"))
        copies += [RAW / f"b{it['n']:02d}_in.wav", RAW / f"ref_{it['tgt']}.wav"]
        for lab, arm in zip("ABC", order):
            fn = f"j{j:02d}_{lab}.wav"
            shutil.copy2(RAW / f"b{it['n']:02d}_{arm}.wav", EAR / fn)
            parts.append(row(fn, lab, f"<!--{arm}-->"))
        parts.append("</section>")
    parts.append("</html>")
    html = "\n".join(parts)
    lab = html.replace("{ANS}", "(答えつき)")
    for k, v in LABEL.items():
        lab = lab.replace(f"<!--{k}-->", "= " + v)
    blind = html.replace("{ANS}", "")
    for k in LABEL:
        blind = blind.replace(f"<!--{k}-->", "")
    (EAR / "index.html").write_text(blind)
    (EAR / "answers.html").write_text(lab)
    (EAR / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    tok = (ROOT / "results/snv_p104/ear_site.token").read_text().strip()
    site = ROOT / "results/snv_p104/ear_site" / tok / "p147"
    site.mkdir(parents=True, exist_ok=True)
    for q in copies + list(EAR.glob("[ij]*.wav")):
        shutil.copy2(q, site / q.name)
    (site / "index.html").write_text(blind)
    (site / "answers.html").write_text(lab)
    print("wrote page ->", EAR, site, flush=True)


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv[1:])
    EAR.mkdir(parents=True, exist_ok=True)
    page() if opt.get("arm") == "page" else make()
