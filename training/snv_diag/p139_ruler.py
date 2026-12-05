"""段 P139 step a(diag・学習なし): 音素の無い発声の本人らしさの物差しの較正。埋め込み(ECAPA・WavLM-SV・WavLM-large の層の平均)× 基準(読み上げ / 同じ声の別の種類の発声)で、検証の女声 30 声の中の 1 位の率と話者の特異度を測る。登録は results/snv_p139/prereg.yaml。
    cd training && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 uv run --no-sync python snv_diag/p139_ruler.py
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def lw(p: Path) -> np.ndarray:
    y = librosa.load(str(p), sr=16000, mono=True)[0].astype(np.float32)
    return librosa.effects.trim(y, top_db=40)[0]


def embedders() -> dict:
    from speechbrain.inference.speaker import EncoderClassifier
    from transformers import AutoFeatureExtractor, WavLMForXVector, WavLMModel
    ec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(ROOT / "training/hf_models/spkrec-ecapa"), run_opts={"device": DEV})
    fx = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(DEV).eval()
    wl = WavLMModel.from_pretrained("microsoft/wavlm-large").to(DEV).eval()
    n = lambda e: torch.nn.functional.normalize(e.reshape(-1), dim=0).cpu().numpy()

    @torch.no_grad()
    def f_ec(y: np.ndarray) -> np.ndarray:
        return n(ec.encode_batch(torch.from_numpy(y)[None].to(DEV)))

    @torch.no_grad()
    def f_sv(y: np.ndarray) -> np.ndarray:
        i = fx([y], sampling_rate=16000, return_tensors="pt", padding=True)
        return n(sv(**{k: v.to(DEV) for k, v in i.items()}).embeddings)

    @torch.no_grad()
    def f_wl(y: np.ndarray) -> dict:
        x = torch.from_numpy((y - y.mean()) / (y.std() + 1e-7))[None].to(DEV)
        h = wl(x, output_hidden_states=True).hidden_states
        return {"wl6": n(h[6].mean(1)), "wl12": n(h[12].mean(1))}

    return {"ecapa": f_ec, "wavlmsv": f_sv, "wl": f_wl}


def main() -> None:
    val = json.loads((ROOT / "results/snv_i8_m13/split.json").read_text())["val"]
    F = embedders()
    names = ("ecapa", "wavlmsv", "wl6", "wl12")

    def emb(y: np.ndarray) -> dict:
        y = y[: 16000 * 30]
        return {"ecapa": F["ecapa"](y), "wavlmsv": F["wavlmsv"](y)} | F["wl"](y)

    data: dict = {}
    for v in val:
        nv = {p.stem.split("_")[0]: lw(p) for p in sorted((ROOT / f"data/snv_e1nv/{v}").glob("*.wav"))}
        sp = np.concatenate([lw(ROOT / f"data/snv_e1/{v}/t0{j}.wav") for j in range(3)])
        data[v] = {"utt": {k: emb(y) for k, y in nv.items()}, "S": emb(sp), "N": {k: emb(np.concatenate([y for q, y in nv.items() if q != k])) for k in nv}}
        print(v, len(nv), flush=True)
    out: dict = {}
    for sex, grp in (("f", [v for v in val if v.startswith("ef")]), ("m", [v for v in val if v.startswith("em")])):
        for e in names:
            for ref in ("S", "N"):
                rows = []
                for v in grp:
                    for k, u in data[v]["utt"].items():
                        cs = np.array([u[e] @ (data[w]["S"][e] if ref == "S" else data[w]["N"][k][e] if k in data[w]["N"] else data[w]["S"][e]) for w in grp])
                        i = grp.index(v)
                        rows.append((k, int(int(np.argmax(cs)) == i), float(cs[i] - np.delete(cs, i).mean())))
                kinds = sorted({r[0] for r in rows})
                out[f"{sex}_{e}_{ref}"] = {"n": len(rows), "top1": round(float(np.mean([r[1] for r in rows])), 3), "spec": round(float(np.mean([r[2] for r in rows])), 4), "by_kind": {k: {"top1": round(float(np.mean([r[1] for r in rows if r[0] == k])), 3), "spec": round(float(np.mean([r[2] for r in rows if r[0] == k])), 4)} for k in kinds}}
                print(sex, e, ref, json.dumps(out[f"{sex}_{e}_{ref}"]), flush=True)
    ok = {k: bool(r["top1"] >= 0.50 and r["by_kind"].get("scream", {"top1": 0})["top1"] >= 0.30 and r["by_kind"].get("laugh", {"top1": 0})["top1"] >= 0.30) for k, r in out.items() if k.startswith("f_")}
    out["usable"] = ok
    out["branch"] = "R_have" if any(ok.values()) else "R_none"
    print(json.dumps({"usable": ok, "branch": out["branch"]}, ensure_ascii=False))
    (ROOT / "results/snv_p139/ruler.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
