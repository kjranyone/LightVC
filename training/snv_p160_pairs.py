"""段 P160(current/paper_snv.md 系 5e・results/snv_p160/prereg.yaml): Irodori の流れの途中で声の条件を切り替える分岐の生成器。
同じ雑音と長さから、流れの時刻 t ≥ t* を声 A の条件(説明文 + 参照 t00)、t < t* を声 B の条件で運ぶ。文の条件は A と B で同じ。
独立の CFG の式は irodori_tts.rf.sample_euler_rf_cfg の写し。復号と透かしは InferenceRuntime.synthesize のまま。
    cd training && uv run --no-sync python snv_p160_pairs.py --plan                                   # 対と文の台帳だけ(LightVC の環境)
    cd ../../Irodori-TTS && uv run --no-sync python ../LightVC/training/snv_p160_pairs.py --test       # 単体の確かめ
    cd ../../Irodori-TTS && uv run --no-sync python ../LightVC/training/snv_p160_pairs.py              # 生成
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IRODORI = ROOT.parent / "Irodori-TTS"
E1 = ROOT / "data/snv_e1"
OUT = ROOT / "results/snv_p160"
TS = (1.0, 0.9, 0.8, 0.7, 0.6)
STATE: dict = {"mode": "plain"}


def plan() -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import snv_e1_gen as G
    e1 = json.loads((E1 / "manifest.json").read_text())
    dm = json.loads((ROOT / "data/snv_d/manifest.json").read_text())
    used = {f["text"] for v in e1["voices"] for f in v["files"]} | {f["text"] for v in dm["voices"] for f in v["files"]}
    pool = [t for t in G.text_pool() if t not in used]
    random.Random(160).shuffle(pool)
    voices = json.loads((ROOT / "results/snv_p134/wav/meta_base.json").read_text())["voices"]
    vm = {v["voice"]: v for v in e1["voices"]}
    pairs = []
    for d in (1, 11):
        for i, a in enumerate(voices):
            b = voices[(i + d) % len(voices)]
            k = len(pairs)
            pairs.append({"k": k, "A": a, "B": b, "text": pool[k], "seed": 160000 + k, "seed_ind": 210000 + k,
                          "capA": vm[a]["caption"], "capB": vm[b]["caption"], "refA": f"{a}/t00.wav", "refB": f"{b}/t00.wav"})
    return {"stage": "P160", "model": e1["model"], "steps": e1["steps"], "ts": list(TS), "voices": voices, "pairs": pairs}


def build(model, kw: dict) -> dict:
    ts, tm, ss, sm, cs, cm = model.encode_conditions(
        text_input_ids=kw["text_input_ids"], text_mask=kw["text_mask"], ref_latent=kw["ref_latent"], ref_mask=kw["ref_mask"],
        caption_input_ids=kw["caption_input_ids"], caption_mask=kw["caption_mask"],
        speaker_state_override=kw["speaker_state_override"], speaker_mask_override=kw["speaker_mask_override"],
        speaker_uncond_mode=kw["speaker_uncond_mode"])
    spk = bool(model.cfg.use_speaker_condition_resolved)
    s_un = (torch.zeros_like(ss), torch.zeros_like(sm)) if spk else (None, None)
    c_un = (torch.zeros_like(cs), torch.zeros_like(cm)) if model.cfg.use_caption_condition else (None, None)
    on = {"text": kw["cfg_scale_text"] > 0, "speaker": spk and kw["cfg_scale_speaker"] > 0,
          "caption": model.cfg.use_caption_condition and kw["cfg_scale_caption"] > 0 and cm is not None and bool(cm.any().item())}
    names = [n for n in ("text", "speaker", "caption") if on[n]]
    scales = {n: float(kw[f"cfg_scale_{n}"]) for n in names}
    bundles = [(ts, tm, ss, sm, cs, cm)]
    for n in names:
        bundles.append((torch.zeros_like(ts) if n == "text" else ts, torch.zeros_like(tm) if n == "text" else tm,
                        s_un[0] if n == "speaker" else ss, s_un[1] if n == "speaker" else sm,
                        c_un[0] if n == "caption" else cs, c_un[1] if n == "caption" else cm))
    cat = lambda q: None if any(b[q] is None for b in bundles) else torch.cat([b[q] for b in bundles], 0)
    ind = tuple(cat(q) for q in range(6))
    return {"cond": bundles[0], "ind": ind, "names": names, "scales": scales, "mult": len(bundles),
            "kv_cond": model.build_context_kv_cache(text_state=ts, speaker_state=ss, caption_state=cs),
            "kv_cfg": model.build_context_kv_cache(text_state=ind[0], speaker_state=ind[2], caption_state=ind[4]) if len(bundles) > 1 else None}


def velocity(model, c: dict, x: torch.Tensor, t: torch.Tensor, use_cfg: bool, dtype: torch.dtype) -> torch.Tensor:
    tt = torch.full((x.shape[0],), t, device=x.device, dtype=dtype)
    if use_cfg and c["names"]:
        i = c["ind"]
        out = model.forward_with_encoded_conditions(x_t=torch.cat([x] * c["mult"], 0).to(dtype), t=tt.repeat(c["mult"]), text_state=i[0], text_mask=i[1],
                                                    speaker_state=i[2], speaker_mask=i[3], caption_state=i[4], caption_mask=i[5], context_kv_cache=c["kv_cfg"])
        ch = out.chunk(c["mult"], 0)
        v = ch[0]
        for n, q in zip(c["names"], ch[1:], strict=True):
            v = v + c["scales"][n] * (ch[0] - q)
        return v
    b = c["cond"]
    return model.forward_with_encoded_conditions(x_t=x.to(dtype), t=tt, text_state=b[0], text_mask=b[1], speaker_state=b[2], speaker_mask=b[3],
                                                 caption_state=b[4], caption_mask=b[5], context_kv_cache=c["kv_cond"])


def branch_sample(**kw) -> torch.Tensor:
    if STATE["mode"] == "plain":
        return ORIG(**kw)
    if STATE["mode"] == "record":
        STATE["A"] = dict(kw)
        return ORIG(**kw)
    ka = STATE["A"]
    assert kw["sequence_length"] == ka["sequence_length"], (kw["sequence_length"], ka["sequence_length"])
    assert kw["cfg_guidance_mode"] == "independent" and kw["truncation_factor"] is None and kw["rescale_k"] is None
    assert kw["speaker_kv_scale"] is None and kw["t_schedule_mode"] == "linear"
    model = kw["model"]
    dev, dtype = model.device, model.dtype
    rng, rdev = RF._make_rng(seed=kw["seed"], device=dev)
    x = torch.randn((kw["text_input_ids"].shape[0], kw["sequence_length"], model.cfg.patched_latent_dim), device=rdev, dtype=dtype, generator=rng).to(dev)
    ca, cb = build(model, ka), build(model, kw)
    n = kw["num_steps"]
    sched = (1.0 - torch.linspace(0.0, 1.0, n + 1, device=dev)) * 0.999
    tsw = float(STATE["t"])
    for i in range(n):
        t, tn = sched[i], sched[i + 1]
        use_cfg = kw["cfg_min_t"] <= t.item() <= kw["cfg_max_t"]
        v = velocity(model, ca if t.item() >= tsw else cb, x, t, use_cfg, dtype)
        x = x + v * (tn - t)
    return x


def frames_of(msgs: list[str]) -> int:
    for m in msgs:
        q = re.search(r"using_frames=(\d+)", m)
        if q:
            return int(q.group(1))
    raise RuntimeError("予測の長さが読めない: " + " | ".join(msgs))


def gen(rt, p: dict, who: str, seed: int, seconds: float | None) -> tuple[np.ndarray, int, int | None]:
    cap, ref = (p["capA"], p["refA"]) if who == "A" else (p["capB"], p["refB"])
    r = rt.synthesize(IR.SamplingRequest(text=p["text"], caption=cap, ref_wav=str(E1 / ref), no_ref=False, num_steps=MAN["steps"], seed=seed, seconds=seconds), log_fn=None)
    y = r.audio.detach().float().cpu().numpy().reshape(-1).astype(np.float32)
    return y, r.sample_rate, (frames_of(r.messages) if seconds is None else None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.plan:
        man = plan()
        (OUT / "plan.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
        print("pairs", len(man["pairs"]), "texts", len({p["text"] for p in man["pairs"]}), flush=True)
        return 0
    global MAN, ORIG, RF, IR, torch
    import torch
    MAN = json.loads((OUT / "plan.json").read_text())
    sys.path.insert(0, str(IRODORI))
    import soundfile as sf
    from huggingface_hub import snapshot_download
    import irodori_tts.inference_runtime as IR
    import irodori_tts.rf as RF
    ORIG = IR.sample_euler_rf_cfg
    IR.sample_euler_rf_cfg = branch_sample
    ck = Path(snapshot_download(MAN["model"])) / "model.safetensors"
    rt = IR.InferenceRuntime.from_key(IR.RuntimeKey(checkpoint=str(ck), model_device=a.device, codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
                                                    model_precision="fp32", codec_device=a.device, codec_precision="fp32",
                                                    codec_deterministic_encode=True, codec_deterministic_decode=True, compile_model=False, compile_dynamic=False))
    hop = int(rt.codec.model.hop_length)
    if a.test:
        p = MAN["pairs"][0]
        STATE["mode"] = "record"
        ya, sr, fa = gen(rt, p, "A", p["seed"], None)
        sec = fa * hop / sr
        STATE["mode"] = "plain"
        yb, _, _ = gen(rt, p, "B", p["seed"], sec)
        res = {}
        for tsw, who, ref in ((0.0, "B", ya), (1.0, "B", yb)):
            STATE.update(mode="branch", t=tsw)
            y, _, _ = gen(rt, p, who, p["seed"], sec)
            m = min(len(y), len(ref))
            res[f"t{tsw}"] = {"len": [len(y), len(ref)], "maxabs": float(np.abs(y[:m] - ref[:m]).max()), "ref_peak": float(np.abs(ref).max())}
        STATE["mode"] = "plain"
        ya2, _, _ = gen(rt, p, "A", p["seed"], None)
        m = min(len(ya2), len(ya))
        res["plain_repeat"] = {"len": [len(ya2), len(ya)], "maxabs": float(np.abs(ya2[:m] - ya[:m]).max())}
        print("TEST", json.dumps(res), flush=True)
        ok = all(v["maxabs"] <= max(1e-3, 10 * res["plain_repeat"]["maxabs"]) and abs(v["len"][0] - v["len"][1]) <= hop for k, v in res.items() if k != "plain_repeat")
        print("TEST", "PASS" if ok else "FAIL", flush=True)
        return 0 if ok else 1
    ps = MAN["pairs"][: a.limit] if a.limit else MAN["pairs"]
    meta = {}
    for p in ps:
        d = OUT / "wav" / f"{p['k']:02d}_{p['A']}_{p['B']}"
        d.mkdir(parents=True, exist_ok=True)
        if (d / "B060.wav").exists():
            continue
        STATE["mode"] = "record"
        ya, sr, fa = gen(rt, p, "A", p["seed"], None)
        sf.write(d / "A.wav", ya, sr)
        sec = fa * hop / sr
        for tsw in TS:
            STATE.update(mode="branch", t=tsw)
            y, _, _ = gen(rt, p, "B", p["seed"], sec)
            sf.write(d / f"B{int(round(tsw * 100)):03d}.wav", y, sr)
        STATE["mode"] = "plain"
        for who in ("A", "B"):
            y, _, _ = gen(rt, p, who, p["seed_ind"], None)
            sf.write(d / f"{who}_ind.wav", y, sr)
        meta[p["k"]] = {"frames_A": fa, "seconds": sec}
        print(p["k"], p["A"], p["B"], fa, flush=True)
    (OUT / "gen_meta.json").write_text(json.dumps(meta, indent=1))
    print("done", len(ps), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
