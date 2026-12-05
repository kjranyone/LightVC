"""段 P134 step a の物差し: results/snv_p134/wav/<腕>/<声>.wav を 48 kHz の 4 つの物差し(40 帯の包絡の統計・ケプストラムの山の高さ・WavLM の層の特徴・帯ごとの多重解像度の差)で元の音 N と比べ、描画器だけの写し T・前段の写し F が製品の変換 K の隔たりの何割を占めるかを出す。
    cd training && uv run --no-sync python snv_diag/p134_rule.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import librosa
import numpy as np
import pyworld
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent.parent
W = ROOT / "results/snv_p134/wav"
SR, H, NFFT = 48000, 240, 2048
ARMS = ("N2", "T", "F", "K", "K129", "K133")
PAIRED = ("T", "F", "K", "K129", "K133")
MODB = ((2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 100))
REG = {"lt8k": (50.0, 8000.0), "ge8k": (8000.0, 20000.0)}
BANDS = {"0_4k": (0, 4000), "4_8k": (4000, 8000), "8_16k": (8000, 16000), "16_24k": (16000, 24000)}
LAYERS = (6, 12, 18, 24)
_FB = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=40, fmin=50, fmax=20000)
_FC = librosa.mel_frequencies(n_mels=42, fmin=50, fmax=20000)[1:-1]


def load(arm: str, v: str) -> np.ndarray:
    x, sr = sf.read(W / arm / f"{v}.wav", dtype="float32")
    assert sr == SR
    return x


def logenv(x: np.ndarray) -> np.ndarray:
    S = np.abs(librosa.stft(x, n_fft=NFFT, hop_length=H, window="hann", center=True)) ** 2
    return 10.0 * np.log10(_FB @ S + 1e-10)


def active(E: np.ndarray) -> np.ndarray:
    lv = E.max(0)
    return lv >= lv.max() - 40.0


def env_stats(x: np.ndarray) -> dict:
    E = logenv(x)
    E = E[:, active(E)]
    d = np.diff(E, axis=1)
    z = (E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-9)
    n = E.shape[1]
    F = np.abs(np.fft.rfft((E - E.mean(1, keepdims=True)) * np.hanning(n)[None], axis=1)) ** 2
    fr = np.fft.rfftfreq(n, H / SR)
    mod = np.stack([10.0 * np.log10(F[:, (fr >= lo) & (fr < hi)].mean(1) + 1e-10) for lo, hi in MODB], 1)
    return {"mean": E.mean(1), "std": E.std(1), "dstd": d.std(1), "mod": mod, "corr": np.concatenate([(z[:-1] * z[1:]).mean(1), [0.0]]), "skew": (z ** 3).mean(1), "kurt": (z ** 4).mean(1)}


def cpp(x: np.ndarray, lo: float, hi: float, f0: np.ndarray | None = None) -> tuple[float, float]:
    if f0 is None:
        f0, _ = pyworld.harvest(x.astype(np.float64), SR, f0_floor=70.0, f0_ceil=600.0, frame_period=5.0)
    S = np.abs(librosa.stft(x, n_fft=NFFT, hop_length=H, window="hann", center=True))
    n = min(S.shape[1], len(f0))
    fq = np.fft.rfftfreq(NFFT, 1.0 / SR)
    m = (fq >= lo) & (fq < hi)
    vm = f0[:n] > 0
    L = 20.0 * np.log10(S[m][:, :n] + 1e-7)[:, vm]
    fv = f0[:n][vm]
    if L.shape[1] < 10:
        return 0.0, 0.0
    L = L - L.mean(0, keepdims=True)
    C = np.abs(np.fft.rfft(L * np.hanning(L.shape[0])[:, None], axis=0))
    q = np.fft.rfftfreq(L.shape[0], fq[1] - fq[0])
    qm = (q >= 1.0 / 600.0) & (q <= 1.0 / 70.0)
    Cq = 20.0 * np.log10(C[qm] + 1e-9)
    qq = q[qm]
    out = []
    for t in range(Cq.shape[1]):
        a, b = np.polyfit(qq, Cq[:, t], 1)
        w = np.flatnonzero((qq >= 0.9 / fv[t]) & (qq <= 1.1 / fv[t]))
        if len(w) == 0:
            continue
        i = w[int(Cq[w, t].argmax())]
        out.append(Cq[i, t] - (a * qq[i] + b))
    return float(np.mean(out)), float(np.std(out))


def lag_align(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    n = min(len(x), len(r))
    ex, er = (np.abs(librosa.stft(q[:n], n_fft=512, hop_length=48, center=True)).sum(0) for q in (x, r))
    best, bl = -2.0, 0
    for l in range(-20, 21):
        a, b = (ex[l:], er[: len(er) - l]) if l >= 0 else (ex[:l], er[-l:])
        c = float(np.corrcoef(a, b)[0, 1])
        if c > best:
            best, bl = c, l
    s = bl * 48
    y = x[s:] if s >= 0 else np.concatenate([np.zeros(-s, np.float32), x])
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return y


def mrstft(x: np.ndarray, r: np.ndarray) -> dict:
    out = {k: 0.0 for k in BANDS}
    for nfft in (512, 1024, 2048):
        X, R = (20.0 * np.log10(np.abs(librosa.stft(q, n_fft=nfft, hop_length=nfft // 4, center=True)) + 1e-5) for q in (x, r))
        act = R.max(0) >= R.max() - 50.0
        fq = np.fft.rfftfreq(nfft, 1.0 / SR)
        for k, (lo, hi) in BANDS.items():
            m = (fq >= lo) & (fq < hi)
            out[k] += float(np.abs(X[m][:, act] - R[m][:, act]).mean()) / 3.0
    return out


class Ssl:
    def __init__(self) -> None:
        from transformers import WavLMModel
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = WavLMModel.from_pretrained("microsoft/wavlm-large").to(self.dev).eval()

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> dict:
        x16 = resample_poly(x.astype(np.float64), 1, 3).astype(np.float32)
        x16 = (x16 - x16.mean()) / (x16.std() + 1e-7)
        hs = self.m(torch.from_numpy(x16)[None].to(self.dev), output_hidden_states=True).hidden_states
        return {l: hs[l][0].float().cpu().numpy() for l in LAYERS}


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.linalg import sqrtm
    ma, mb = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = sqrtm(ca @ cb)
    return float(((ma - mb) ** 2).sum() + np.trace(ca + cb - 2.0 * np.real(cs)))


def boot(d: np.ndarray) -> list[float]:
    g = np.random.default_rng(0)
    m = [float(d[g.integers(0, len(d), len(d))].mean()) for _ in range(4000)]
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def main() -> None:
    voices = json.loads((W / "meta_base.json").read_text())["voices"]
    arms = [a for a in ARMS if (W / a).exists()]
    ssl = Ssl()
    rows: dict = {}
    st: dict = {}
    pool: dict = {l: {a: [] for a in ("N", "N2", "K", "T")} for l in LAYERS}
    for v in voices:
        xn = load("N", v)
        sn = env_stats(xn)
        hn = ssl(xn)
        cn = {b: cpp(xn, lo, hi) for b, (lo, hi) in (("full", (0, 12000)), ("0_4k", (0, 4000)), ("4_12k", (4000, 12000)))}
        st[v] = {"N": sn}
        r: dict = {"cpp_N": cn}
        for l in LAYERS:
            pool[l]["N"].append(hn[l][::4])
        for a in arms:
            x = load(a, v)
            if a in PAIRED:
                x = lag_align(x, xn)
            st[v][a] = env_stats(x)
            ca = {b: cpp(x, lo, hi) for b, (lo, hi) in (("full", (0, 12000)), ("0_4k", (0, 4000)), ("4_12k", (4000, 12000)))}
            e: dict = {"cpp": ca}
            h = ssl(x)
            if a in PAIRED:
                e["mrstft"] = mrstft(x, xn[: len(x)])
                e["ssl"] = {}
                for l in LAYERS:
                    n = min(len(h[l]), len(hn[l]))
                    p, q = h[l][:n], hn[l][:n]
                    e["ssl"][str(l)] = float(1.0 - ((p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-9)).mean())
            if a in pool[LAYERS[0]]:
                for l in LAYERS:
                    pool[l][a].append(h[l][::4])
            r[a] = e
        rows[v] = r
        print(v, json.dumps({a: [round(r[a].get("ssl", {}).get("12", 0.0), 4), round(r[a].get("mrstft", {}).get("8_16k", 0.0), 2)] for a in arms}), flush=True)
    groups = ("mean", "std", "dstd", "mod", "corr", "skew", "kurt")
    scale = {g: np.std(np.stack([st[v]["N2"][g] - st[v]["N"][g] for v in voices]), 0) + 1e-6 for g in groups}
    regm = {k: (_FC >= lo) & (_FC < hi) for k, (lo, hi) in REG.items()}
    env: dict = {}
    for a in arms:
        env[a] = {}
        for g in groups:
            d = np.stack([np.abs(st[v][a][g] - st[v]["N"][g]) / scale[g] for v in voices])
            sg = np.stack([(st[v][a][g] - st[v]["N"][g]) / scale[g] for v in voices])
            for k, m in regm.items():
                env[a][f"{g}|{k}"] = {"abs": float(d[:, m].mean()), "per_voice": d[:, m].reshape(len(voices), -1).mean(1).tolist(), "signed": float(sg[:, m].mean())}
    summ: dict = {"env48": {}, "cpp": {}, "ssl": {}, "mrstft": {}, "ssl_frechet": {}}
    per = lambda a, key: np.array(env[a][key]["per_voice"])
    for key in env["K"]:
        fl = per("N2", key)
        dK = per("K", key)
        e = {a: round(float(per(a, key).mean()), 3) for a in arms}
        e["signed_K"] = round(env["K"][key]["signed"], 3)
        e["signed_T"] = round(env["T"][key]["signed"], 3)
        e["usable"] = bool(fl.mean() <= dK.mean() / 3.0)
        den = dK.mean() - fl.mean()
        for a in ("T", "F", "K129", "K133"):
            if a in arms:
                e[f"share_{a}"] = round(float((per(a, key).mean() - fl.mean()) / den), 3) if den > 0 else None
        summ["env48"][key] = e
    for b in ("full", "0_4k", "4_12k"):
        for j, nm in enumerate(("mean", "std")):
            base = np.array([rows[v]["cpp_N"][b][j] for v in voices])
            e = {"N": round(float(base.mean()), 3)}
            for a in arms:
                d = np.array([rows[v][a]["cpp"][b][j] for v in voices]) - base
                e[a] = {"diff": round(float(d.mean()), 3), "ci": boot(d), "abs": round(float(np.abs(d).mean()), 3)}
            fl, dK = e["N2"]["abs"], e["K"]["abs"]
            e["usable"] = bool(fl <= dK / 3.0)
            for a in ("T", "F", "K129", "K133"):
                if a in arms:
                    e[f"share_{a}"] = round((e[a]["abs"] - fl) / (dK - fl), 3) if dK > fl else None
            summ["cpp"][f"{b}|{nm}"] = e
    for kind, keys in (("ssl", [str(l) for l in LAYERS]), ("mrstft", list(BANDS))):
        for k in keys:
            col = lambda a: np.array([rows[v][a][kind][k] for v in voices])
            e = {a: round(float(col(a).mean()), 4) for a in arms if a in PAIRED}
            dKT = col("K") - col("T")
            e["K_minus_T_ci"] = boot(dKT)
            e["usable"] = bool(boot(dKT)[0] > 0)
            for a in ("T", "F", "K129", "K133"):
                if a in arms:
                    e[f"share_{a}"] = round(float(col(a).mean() / col("K").mean()), 3)
            for a in ("K129", "K133"):
                if a in arms:
                    e[f"{a}_minus_K_ci"] = boot(col(a) - col("K"))
            summ[kind][k] = e
    for l in LAYERS:
        cat = {a: np.concatenate(q) for a, q in pool[l].items() if q}
        from sklearn.decomposition import PCA
        pc = PCA(64, random_state=0).fit(cat["N"])
        z = {a: pc.transform(q) for a, q in cat.items()}
        e = {a: round(frechet(z[a], z["N"]), 3) for a in z if a != "N"}
        e["usable"] = bool(e["N2"] <= e["K"] / 3.0)
        e["share_T"] = round((e["T"] - e["N2"]) / (e["K"] - e["N2"]), 3) if e["K"] > e["N2"] else None
        summ["ssl_frechet"][str(l)] = e
    print("SUMMARY", json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (ROOT / "results/snv_p134/rule.json").write_text(json.dumps({"summary": summ, "rows": rows, "voices": voices, "arms": arms}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
