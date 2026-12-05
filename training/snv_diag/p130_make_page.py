"""段 P130 step a の聴き比べのページ: 本物の男声 4 人で、製品 / 高さだけ正しくした製品 / 門なし / 男声の写し を並べる(results/snv_p130/ear → ear_site/<token>/p130)。
    cd training && uv run --no-sync python snv_diag/p130_make_page.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/snv_p130/ear"
ARMS = (("product", "製品", "今の製品そのまま"), ("oracle", "高さだけ正しく", "高さの読みだけを後から読んだ正しい値に差し替え(他は製品と同じ)"), ("nogate", "門なし", "雑音よけの門を外した版(他は製品と同じ)"))


def row(fn: str, label: str, note: str) -> str:
    return f'<div class=r><span>{label}</span><audio controls preload=none src="{fn}"></audio><i>{note}</i></div>'


def main() -> None:
    d = json.loads((ROOT / "results/snv_p130/where.json").read_text())["rows"]
    g = json.loads((ROOT / "results/snv_p130/gate_rate.json").read_text())["rows"]
    shutil.copy2(ROOT / "results/snv_p129/ear/tg_ref.wav", OUT / "tg_ref.wav")
    parts = [
        '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>段 P130 聴き比べ</title>',
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.6;background:#fafafa;color:#222}h1{font-size:1.3rem}h2{font-size:1.05rem;margin:0 0 6px}h3{font-size:.95rem;margin:14px 0 4px}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:14px 0}.r{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:6px 0}.r span{min-width:9em;font-weight:600}.r i{color:#666;font-size:.85rem}audio{height:34px}small{color:#666}</style>",
        "<h1>段 P130 聴き比べ — 乱れはどこで生まれるか</h1>",
        "<p>問い: 「製品」で聴こえる乱れは、(1)「高さだけ正しく」で消える / 減るか、(2)「門なし」で消える / 減るか、(3)「男声の写し」(変換せずに描き直しただけ)の時点で既に在るか。1〜2 人ぶんで分かれば十分です。<br>どれも製品にする候補ではなく、原因を切り分けるための音です(「高さだけ正しく」は後から読んだ高さを使うので、そのままでは実時間で動きません)。</p>",
        "<section>" + row("tg_ref.wav", "基準: 目標の声", "目標の声の参照の発話(内容は別)") + "</section>",
    ]
    for i in range(1, 5):
        r, q = d[f"ear{i}"], g[f"ear{i}"]
        f = r["front"]
        parts.append(f"<section><h2>話者 {i}</h2><small>製品の高さの読み: 有声の読み落とし {100 * f['miss']:.0f} %・1 半音を超える外れ {100 * f['gross']:.0f} %(うちオクターブ {100 * f['octave']:.0f} %)／門が掛かるフレーム {100 * q['mask_on']:.0f} %</small>")
        parts += [row(f"ear{i}_src.wav", "入力(本物の男声)", ""), row(f"ear{i}_copy.wav", "男声の写し", "変換なし。入力を前段で読んで描画器で描き直しただけ")]
        for k in (12, 0):
            parts.append(f"<h3>+{k} 半音</h3>")
            parts += [row(f"ear{i}_k{k}_{a}.wav", lab, note) for a, lab, note in ARMS]
        parts.append("</section>")
    parts.append("</html>")
    html = "\n".join(parts)
    (OUT / "index.html").write_text(html)
    tok = (ROOT / "results/snv_p104/ear_site.token").read_text().strip()
    site = ROOT / "results/snv_p104/ear_site" / tok / "p130"
    site.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("*.wav"):
        shutil.copy2(p, site / p.name)
    (site / "index.html").write_text(html)
    print("ok", len(list(site.glob("*.wav"))))


if __name__ == "__main__":
    main()
