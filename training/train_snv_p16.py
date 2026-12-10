"""段 P16(paper_snv rev44 §5 M29): P8 の型(凍結した CPC の文脈 → PCA 32 × 遅れ 4 → 登録の統計で白くする → 線形 64 → 表の型の C)を、
束の一部の源を擬似の操作者の版(data/snv_p_feat_x16・snv_p16_feat.py = WORLD で高さ r 倍・声道 α 倍 → 録音の鎖 v2)に替えた自己の reamp で学ぶ。
源の演奏 = 版の白くした演奏(統計 = 同じ版の参照 = 操作者の登録)。構造 = 加工しない参照。C の高さ = 版の高さ − ln r(出力を描く高さ = 運用の「源の高さ + k」)・有声 = 版の判定。
当てる先 = 加工しない Y(有声の判定が食い違うフレームも含める = 雑音を有声と読んだフレームは周期性 0 の無声の包絡を描く)。rend の項・網・データ(E1 + E1-NV の全量)・step・学習率は P8(train_snv_p3 --play wst)と同じ。
事前登録 = results/snv_p16/prereg.yaml。保存の形は P3 / P8 と同じ(snv_p1_eval.System がそのまま読む)。
    cd training && uv run --no-sync python train_snv_p16.py --tag snv_p16_x
--vsel f(段 P70 step b・paper_snv 系 2x・診断)= 学習の声から男声(em*)を除く(検証の声はそのまま)。
--ndir <dir> --p_n p(段 P57 step b・paper_snv rev134 §5 M42): 源の側を確率 p で「前段を通った入力」(snv_p57_feat.py の特徴・k0 = Irodori の声・k1 = 擬似の操作者の版・源が版なら k1)に替える。
発話の前後の背景だけの時間も源に含め、その時間の当てる先は無音(Y = 0・有声 0)。操作者の登録の統計は、確率 --p_nref で同じ種類の足した版の参照から、残りは足さない参照から。構造(目標)は加工しない参照のまま・当てる先は加工しない Y。
--n_plain = 足した版が Irodori の声そのままの 2 版だけの置き場(data/snv_p_feat_rec2・擬似の操作者の版が無い)で使う: 源が版でないときだけ足した版に替え、k0 / k1 を半々で選ぶ(診断用)。
    cd training && uv run --no-sync python train_snv_p16.py --tag snv_p57_c --cpc results/snv_p30_dcpc/last.pt ... --ndir data/snv_p_feat_fr57 --p_n 0.5
--w_bt w(段 P78 step b・paper_snv 系 2x (xiv)): 源が擬似の操作者の版の発話で、今の回路が束の隣の声の構造へ描いた出力(勾配なし・高さは隣の声の平均へ)を源の側に置き、元の声の構造で描き直して加工しない Y に当てる項。操作者の統計は隣の声の参照。
--init <ckpt> = 線形と回路の初めの値(診断の短い学習用)。
--no_rend(段 P91)= rend の項を外す。環境変数 SNV_ENVC=1(段 P91)= 符号の入力(源・操作者の登録・目標の構造の鍵)を、固定の窓の包絡(data/snv_p_feat_st・data/snv_p_feat_st_x16 = snv_p91_stenv.py)に替える。当てる先と構造の値は今の包絡のまま。rend の項は符号の入力の型と合わないので --no_rend と組む。
--sdir <dir> --dly d(段 P102・results/snv_p102/prereg.yaml): 源が元の声の発話のとき、源と操作者の登録を --sdir の特徴(速い前段で読んだ同じ発話)から取る(当てる先・構造は T.FEAT のまま = 目標の側は元の前段)。--dly d = 源の側(包絡・高さ・有声)だけを d フレーム遅らせる(当てる先は加工しない Y のまま)。推論は遅らせない = 回路は d フレーム先の Y を描くよう学ぶ。rend の項の入力も同じだけ遅らせる。
--p_s p(段 P156)= 源が元の声の発話のとき、確率 p で --sdir の特徴に替え、残りは元の声のまま(既定 1.0 = 全て替える・段 P155 の形)。p < 1 のとき検証の c は元の声・s は --sdir の源。
--train_cpc(段 P156・paper_snv 命題 6・results/snv_p156/prereg.yaml)= --init の線形と回路を凍結し、符号器(CPC)だけを --lr_cpc で学ぶ。登録の統計(平均・白くする行列・符号帳の補正)は勾配を止める。
--anchor λ = 凍結した元の符号器が目標の参照(きれいな声)に出す白くした符号との二乗の差を λ 倍で足す。学んだ符号器は results/<tag>/cpc.pt に保存し、last.pt の cpc はそれを指す(推論の経路は同じ形)。
--joint_x の符号器が升の枝(nb > 0・段 P165)を持つときは、--bins と同じ升の特徴と床(源と操作者の登録は源の版の登録・目標の参照は目標の参照)を合わせ読みの入力 [Y; Y_c] の後に足す。
--init の回路が固定の窓の包絡で学んだ組 e(ckpt の envc)のとき(段 P167)は、主の項がその包絡を読み、--joint_b・--joint_e にはピッチ適応の包絡の組 2 つ(a・b)を置く。--no_rend と組む。追加の見方(--joint_x)は組 a・b と同じくピッチ適応の包絡(と升)を読む(段 P168)。
--freeze_c(段 P169)= 合わせ読みで回路 C を --init の値に凍結し、線形と M だけを学ぶ(回路の動きと見方の情報を分ける)。
--xz w(段 P170・--freeze_c と組む)= 声を跨ぐ目標の構造の一致: 束を 1 つずらした表(別の声)で源を変換した ŷX の z = gz(genc(ŷX) の有効フレームの平均)の、その声の参照の z との余弦 cx が、
自己の再構成 ŷA の自分の参照との余弦 cs(勾配を止める)を下回る分 relu(cs − cx) を w 倍で足す(高さは back と同じく目標の声の有声の中央値へずらす・z は凍結した製品の回路の genc と gz)。
--xm λ(段 P173・paper_snv 系 5f)= 声を跨ぐ変換の分布の項: 束を 1 つずらした表(別の声 v)で源を変換した ŷX(高さは v の有声の中央値へずらす)の包絡 0〜24 行の、
有効フレームの平均と共分散(行ごとに学習の声の標準偏差で割る)を、v の参照(表)の平均と共分散に比べた距離 Dx が、v の自然な切り出し(束の v の当てる先)の同じ距離 Dn(勾配なし)を超える分 relu(Dx − Dn) を λ 倍で足す。
平均だけの一致(--xz)は潰れで満たせる(段 P170)ので 2 次まで置く。回路は凍結しない(製品の形の回路の学び足し・--joint・--side・--bins・--train_cpc とは組まない)。
--xadv λ --xcyc μ(段 P174・paper_snv 系 5g)= 声を跨ぐ変換の分布の敵対項と戻しの一致: 束を 1 つずらした表(別の声 v)で源を変換した ŷX(高さは v の有声の中央値へ・勾配を通す)を、
v の構造 z(表から・勾配を止める)を条件にした判定器(snv_p136_adv.Critic・符号の条件は 0 = 内容を見ない・最初から学ぶ・推論の経路に入らない)が、束の v の自然な切り出しと見分ける最小二乗の敵対の項を λ 倍(--adv_warm 歩の後から線形に上げる)、
ŷX を元の声の表で描き直した出力の、加工しない Y への L1(back と同じ形・ŷX に勾配を通す)を μ 倍で足す。回路は凍結しない(--joint・--side・--bins・--train_cpc・--adv・--xz・--xm とは組まない)。
--bins(段 P157・paper_snv 命題 6g・results/snv_p157/prereg.yaml)= 符号器に升の枝(train_snv_p2_cpc.CPC の nb = 256・0 で始める)を足し、源・操作者の登録・目標の参照の符号の入力に、門と同じ SEP.Front の升の特徴
(data/snv_p_bins_{v,x16,ch16} = snv_p157_bins.py)と場の床(登録の発話ごとの 10 百分位の平均・源と操作者の登録は源の版の登録・目標の参照は目標の参照)を足す。--train_cpc・--no_rend と組む(rend と逆訳の入力には升の特徴が無い)。
--lr_b r(段 P157)= 升の枝(eb)だけの学習率(既定 0 = --lr_cpc と同じ)。
--w_self w(段 P157 step a2・診断)= 回路の出力の L1 の項の重み(既定 1.0)。0 + --ct = 符号の回帰だけを学ぶ(回路は検証の L1 にだけ使う)。
--ct λ(段 P157)= 自己の道の源(元の声か --sdir の版)の白くした符号を、凍結した元の符号器が同じ発話のきれいな声(と、きれいな登録の統計)に出す白くした符号へ寄せる二乗の差を λ 倍で足す(版の道には掛けない)。
--cn σ(段 P83・paper_snv 系 2x (xvii))= 学習のときだけ、源の白くした符号(PlayW.feat・線形の前)に、フレームと次元ごとに独立な正規の雑音(標準偏差 σ)を足す。当てる先・構造・検証は変えない(読み違いに対する回路の頑健さを学ぶ)。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import train_snv_p1 as T
import train_snv_p3 as P3
import snv_p161_joint as JN

ROOT = Path(__file__).resolve().parent.parent
XM_R = 25


def moments(z: torch.Tensor, w: torch.Tensor) -> tuple:
    n = w.sum(-1).clamp(min=2.0)
    mu = (z * w[:, None]).sum(-1) / n[:, None]
    zc = (z - mu[..., None]) * w[:, None]
    return mu, torch.einsum("brt,bst->brs", zc, zc) / n[:, None, None]


def load_x(corpus: dict, xdir: Path) -> dict:
    out = {}
    for name in corpus:
        norm = [T.load_utt(xdir / "e1" / name / p.name) for p in sorted((T.FEAT / "e1" / name).glob("t*.npz"))]
        nv = [T.load_utt(xdir / "e1nv" / name / p.name) for p in sorted((T.FEAT / "e1nv" / name).glob("*.npz"))] if corpus[name]["nv"] else []
        assert len(norm) == len(corpus[name]["norm"]) and len(nv) == len(corpus[name]["nv"]), name
        for a, b in zip(norm + nv, corpus[name]["norm"] + corpus[name]["nv"]):
            assert a["y"].shape == b["y"].shape, f"{name}: 版と元のフレーム数が違う"
        out[name] = {"norm": norm, "nv": nv}
    return out


BINS_VER = {"data/snv_p_feat_v5": "v", "data/snv_p_feat_x16_v5": "x16", "data/snv_p_feat_ch16_v5": "ch16"}


def attach_bins(corpus: dict, fdir: str) -> dict:
    ver = BINS_VER[fdir.rstrip("/")]
    d = ROOT / f"data/snv_p_bins_{ver}"
    ix = json.loads((d / "index.json").read_text())
    mm = np.memmap(d / "front.f16", dtype=np.float16, mode="r", shape=(ix["frames"], ix["nb"]))
    fl = np.load(d / "floor.npy")
    for name, e in corpus.items():
        for kind, key, pat in (("norm", "e1", "t*.npz"), ("nv", "e1nv", "*.npz")):
            stems = [p.stem for p in sorted((T.FEAT / key / name).glob(pat))] if e[kind] else []
            assert len(stems) == len(e[kind]), (ver, name, kind)
            for u, s in zip(e[kind], stems):
                o, n, k = ix["utts"][f"{key}/{name}/{s}"]
                assert n == u["y"].shape[1], ("升の特徴と特徴のフレームの数が違う", ver, name, s, n, u["y"].shape[1])
                u["b"], u["fl"] = mm[o:o + n], fl[k]
    return {"ver": ver, "nb": int(ix["nb"]), "mu": np.asarray(ix["mu"], np.float32), "sd": np.asarray(ix["sd"], np.float32)}


def bins_tests(Pl, corpus: dict, va: list[str]) -> None:
    import copy

    import train_snv_p2_cpc as CP
    u, w = corpus[va[0]]["norm"][0], corpus[va[1]]["norm"][1]
    n, t = 600, 300

    def inp(q: dict) -> tuple[torch.Tensor, torch.Tensor]:
        yc = T.code_y(q)["y"][:, :n]
        return torch.from_numpy(np.concatenate([yc, np.asarray(q["b"][:n]).T.astype(np.float32), np.repeat(u["fl"][:, None], n, 1)], 0))[None], torch.from_numpy(q["v"][:n])[None]

    P = copy.deepcopy(Pl).cpu().eval()
    y, v = inp(u)
    y2, v2 = inp(w)
    y2, v2 = torch.cat([y[..., :t], y2[..., t:]], -1), torch.cat([v[..., :t], v2[..., t:]], -1)
    with torch.no_grad():
        c0 = P.ctx(y, v)
        tch = CP.CPC()
        tch.load_state_dict({k: q for k, q in P.cpc.state_dict().items() if not k.startswith(("eb.", "bmu", "bsd"))})
        assert torch.equal(c0, tch.encode(CP.x_torch(torch.cat([y[:, : T.D_Y], v[:, None]], 1), P.sig))[1]), "0 で始めた升の枝で符号が元と違う"
        g = torch.Generator().manual_seed(1)
        P.cpc.eb.weight.copy_(0.05 * torch.randn(P.cpc.eb.weight.shape, generator=g)), P.cpc.eb.bias.copy_(0.05 * torch.randn(P.cpc.eb.bias.shape, generator=g))
        c1, c2 = P.ctx(y, v), P.ctx(y2, v2)
        assert not torch.equal(c0, c1), "升の枝が符号を動かさない"
        assert torch.equal(c1[..., :t], c2[..., :t]), "升の枝が未来を読む"
        assert not torch.equal(c1[..., t:], c2[..., t:]), "書き換えが出力を動かさない(INCONCLUSIVE)"
    print("bins: 単体の確かめ ok(0 で始めた枝 = 元の符号と 1 bit 同じ・乱した枝で実音声の未来の書き換えが過去の符号を動かさない・CPU)", flush=True)


def load_n(corpus: dict, ndir: Path) -> dict:
    def part(d, sfx: str) -> dict:
        if f"f0{sfx}" not in d.files:
            return {"y": np.zeros((T.D_Y, 0), np.float32), "lf": np.zeros(0, np.float32), "v": np.zeros(0, np.float32)}
        f0, env, per = d[f"f0{sfx}"], d[f"env{sfx}"], d[f"per{sfx}"]
        lf = np.where(f0 > 0, np.log(np.maximum(f0, 1.0) / 200.0), 0.0).astype(np.float32)
        return {"y": T.to_y(env, per, f0), "lf": lf, "v": (f0 > 0).astype(np.float32)}

    def item(q: Path) -> list:
        out = []
        for k in (0, 1):
            d = np.load(q.with_name(f"{q.stem}_k{k}.npz"))
            out.append({"main": part(d, ""), "pre": part(d, "_pre"), "post": part(d, "_post")})
        return out
    out = {}
    for name in corpus:
        norm = [item(ndir / "e1" / name / p.name) for p in sorted((T.FEAT / "e1" / name).glob("t*.npz"))]
        nv = [item(ndir / "e1nv" / name / p.name) for p in sorted((T.FEAT / "e1nv" / name).glob("*.npz"))] if corpus[name]["nv"] else []
        assert len(norm) == len(corpus[name]["norm"]) and len(nv) == len(corpus[name]["nv"]), name
        for a, b in zip(norm + nv, corpus[name]["norm"] + corpus[name]["nv"]):
            assert all(abs(k["main"]["y"].shape[1] - b["y"].shape[1]) <= 2 for k in a), f"{name}: 足した版と元のフレーム数が違う"
        out[name] = {"norm": norm, "nv": nv}
    return out


def with_pads(tgt: dict, nk: dict) -> tuple[dict, dict]:
    n = min(tgt["y"].shape[1], nk["main"]["y"].shape[1])
    a, b = nk["pre"]["v"].shape[0], nk["post"]["v"].shape[0]
    src = {k: np.concatenate([nk["pre"][k], nk["main"][k][..., :n], nk["post"][k]], -1) for k in ("y", "lf", "v")}
    pad = lambda z: np.concatenate([np.zeros(z.shape[:-1] + (a,), z.dtype), z[..., :n], np.zeros(z.shape[:-1] + (b,), z.dtype)], -1)
    return {k: pad(tgt[k]) for k in ("y", "lf", "v")}, src


class XBatches:
    def __init__(self, corpus: dict, xcorpus: dict, dlf: dict, names: list[str], seed: int, p_x: float, p_nv: float = T.P_NV, ncorpus: dict | None = None, p_n: float = 0.0, p_nref: float = 0.5, n_plain: bool = False, scorpus: dict | None = None, dly: int = 0, rnv: float = 0.0, p_s: float = 1.0, joint: bool = False) -> None:
        self.c, self.x, self.dlf, self.names, self.p_x, self.p_nv = corpus, xcorpus, dlf, names, p_x, p_nv
        self.joint = joint
        self.s, self.dly, self.p_s = scorpus, dly, p_s
        self.rnv = rnv
        self.n, self.p_n, self.p_nref, self.n_plain = ncorpus, p_n, p_nref, n_plain
        self.rng = random.Random(seed)

    def _crop(self, us: tuple, L: int, dly: tuple = ()) -> tuple:
        n_all = us[0]["y"].shape[1]
        s = self.rng.randint(0, max(0, n_all - L))
        n = min(L, n_all - s)
        out = []
        for i, u in enumerate(us):
            y, lf, v = np.zeros((u["y"].shape[0], L), np.float32), np.zeros(L, np.float32), np.zeros(L, np.float32)
            j = np.maximum(np.arange(s, s + n) - (dly[i] if dly else 0), 0)
            y[:, :n], lf[:n], v[:n] = u["y"][:, j], u["lf"][j], u["v"][j]
            if "_b" in u:
                bb = np.zeros((u["_b"].shape[1], L), np.float16)
                bb[:, :n] = np.asarray(u["_b"][j]).T
                out.append((y, lf, v, bb))
            else:
                out.append((y, lf, v))
        ok = np.zeros(L, np.float32)
        ok[:n] = 1.0
        return out, ok, n

    def cyb(self, u: dict) -> dict:
        if self.joint:
            return JN.stack_y(u) | ({"_b": u["b"]} if "b" in u else {})
        c = T.code_y(u)
        return c | {"_b": u["b"]} if "b" in u else c

    def sample(self, bs: int) -> dict:
        K = ("y", "lf", "v", "ok", "xy", "xlf", "xv", "dlf", "isx", "ty")
        B: dict = {k: [] for k in K}
        RY, RV, XRY, XRV, RYC = [], [], [], [], []
        BX: dict = {k: [] for k in ("xb", "xrb", "rcb", "xfl", "rfl")}
        for _ in range(bs):
            name = self.rng.choice(self.names)
            d, x = self.c[name], self.x[name]
            idx = list(range(len(d["norm"])))
            self.rng.shuffle(idx)
            use_nv = bool(d["nv"]) and self.rng.random() < self.p_nv
            isx = self.rng.random() < self.p_x
            j = self.rng.randrange(len(d["nv"])) if use_nv else idx[0]
            tgt, xt = (d["nv"][j], x["nv"][j]) if use_nv else (d["norm"][j], x["norm"][j])
            ri = idx[:T.REF_UTT] if use_nv else idx[1:1 + T.REF_UTT]
            isn = self.n is not None and self.rng.random() < self.p_n and not (self.n_plain and isx)
            nref = isn and self.rng.random() < self.p_nref
            kn = self.rng.randrange(2) if self.n_plain else int(isx)
            use_s = self.s is not None and (self.p_s >= 1.0 or self.rng.random() < self.p_s)
            sd = self.s[name] if use_s else d
            src = xt if isx else ((sd["nv"][j] if use_nv else sd["norm"][j]) if use_s else tgt)
            if isn:
                tgt, src = with_pads(tgt, (self.n[name]["nv"] if use_nv else self.n[name]["norm"])[j][kn])
            (a, b, c3), ok, _ = self._crop((tgt, self.cyb(src), T.code_y(tgt)), T.CROP, (0, self.dly, 0))
            for k, z in zip(K, (a[0], a[1], a[2], ok, b[0], b[1], b[2], np.float32(self.dlf[name] if isx else 0.0), np.float32(isx), c3[0])):
                B[k].append(z)
            if len(b) == 4:
                BX["xb"].append(b[3])
                BX["xfl"].append(np.mean([(x["norm"][i] if isx else sd["norm"][i])["fl"] for i in ri], 0).astype(np.float32))
                BX["rfl"].append(np.mean([d["norm"][i]["fl"] for i in ri], 0).astype(np.float32))
            ry, rv, xry, xrv, ryc, xrb, rcb = [], [], [], [], [], [], []
            for i in ri:
                rs = x["norm"][i] if isx else sd["norm"][i]
                if nref:
                    nm = self.n[name]["norm"][i][kn]["main"]
                    nn_ = min(nm["y"].shape[1], rs["y"].shape[1])
                    rc, rs = {k: d["norm"][i][k][..., :nn_] for k in ("y", "lf", "v")}, {k: nm[k][..., :nn_] for k in ("y", "lf", "v")}
                else:
                    rc = d["norm"][i]
                (a, b, c), _, n = self._crop((rc, self.cyb(rs), self.cyb(rc)), T.REF_MAX)
                ry.append(a[0][:, :n]), rv.append(a[2][:n]), xry.append(b[0][:, :n]), xrv.append(b[2][:n]), ryc.append(c[0][:, :n])
                if len(b) == 4:
                    xrb.append(b[3][:, :n]), rcb.append(c[3][:, :n])
            if xrb:
                BX["xrb"].append(np.concatenate(xrb, 1)), BX["rcb"].append(np.concatenate(rcb, 1))
            if self.rnv > 0 and d["nv"] and self.rng.random() < self.rnv:
                ks = [q for q in range(len(d["nv"])) if not (use_nv and q == j)]
                if ks:
                    q = self.rng.choice(ks)
                    rc, rs = d["nv"][q], (x["nv"][q] if isx else sd["nv"][q])
                    (a, b, c), _, n = self._crop((rc, T.code_y(rs), T.code_y(rc)), T.REF_MAX)
                    ry.append(a[0][:, :n]), rv.append(a[2][:n]), xry.append(b[0][:, :n]), xrv.append(np.zeros(n, np.float32)), ryc.append(c[0][:, :n])
            RY.append(np.concatenate(ry, 1)), RV.append(np.concatenate(rv)), XRY.append(np.concatenate(xry, 1)), XRV.append(np.concatenate(xrv)), RYC.append(np.concatenate(ryc, 1))
        L = max(r.shape[1] for r in RY)
        pad_y = lambda zs: np.stack([np.pad(z, ((0, 0), (0, L - z.shape[1]))) for z in zs])
        pad_v = lambda zs: np.stack([np.pad(z, (0, L - len(z))) for z in zs])
        rm = np.stack([np.arange(L) < r.shape[1] for r in RY])
        t = lambda z: torch.from_numpy(np.stack(z) if isinstance(z, list) else z)
        out = {k: t(v) for k, v in B.items()} | {"ry": t(pad_y(RY)), "rv": t(pad_v(RV)), "xry": t(pad_y(XRY)), "xrv": t(pad_v(XRV)), "ryc": t(pad_y(RYC)), "rmask": t(rm)}
        if BX["xb"]:
            assert len(BX["xb"]) == len(BX["xrb"]) == bs, "升の特徴が無い発話が束に混ざった"
            out |= {"xb": t(BX["xb"]), "xrb": t(pad_y(BX["xrb"])), "rcb": t(pad_y(BX["rcb"])), "xfl": t(BX["xfl"]), "rfl": t(BX["rfl"])}
        return out


def data_check(corpus: dict, xcorpus: dict, dlf: dict, names: list[str]) -> dict:
    rng = random.Random(0)
    df, ag, vr = [], [], []
    for name in rng.sample(names, min(200, len(names))):
        j = rng.randrange(len(corpus[name]["norm"]))
        u, x = corpus[name]["norm"][j], xcorpus[name]["norm"][j]
        both = (u["v"] > 0) & (x["v"] > 0)
        ag.append(float(np.mean(u["v"] == x["v"])))
        vr.append(float(x["v"].mean() - u["v"].mean()))
        if both.sum() > 20:
            df.append(float(np.median(np.abs(x["lf"][both] + dlf[name] - u["lf"][both]))))
    out = {"lf_abs_diff_median": round(float(np.median(df)), 4), "lf_abs_diff_p90": round(float(np.percentile(df, 90)), 4), "voicing_agree": round(float(np.mean(ag)), 4), "voiced_rate_shift": round(float(np.mean(vr)), 4)}
    print("data check(版の高さ − ln r 対 元の高さ・有声の一致)", json.dumps(out), flush=True)
    assert out["lf_abs_diff_median"] < 0.06 and out["voicing_agree"] > 0.7, "擬似の操作者の版が元と合わない"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cpc", default="results/snv_p2b_cpc/last.pt")
    ap.add_argument("--pca", default="results/snv_p8b/pca_c_P2b.npy")
    ap.add_argument("--xdir", default="data/snv_p_feat_x16")
    ap.add_argument("--lags", default="0,8,16,24")
    ap.add_argument("--circ", choices=["x", "q", "b"], default="x")
    ap.add_argument("--bneck", type=int, default=8)
    ap.add_argument("--cb", default="")
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--p_x", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ent_w", type=float, default=0.0)
    ap.add_argument("--ent_lo", type=float, default=0.01)
    ap.add_argument("--ent_hi", type=float, default=0.04)
    ap.add_argument("--marg_lo", type=float, default=0.0)
    ap.add_argument("--l1_10k", type=float, default=0.0)
    ap.add_argument("--xc0", action="store_true")
    ap.add_argument("--ndir", default="")
    ap.add_argument("--p_n", type=float, default=0.0)
    ap.add_argument("--p_nref", type=float, default=0.5)
    ap.add_argument("--n_plain", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prereg", default="results/snv_p16/prereg.yaml")
    ap.add_argument("--ship", default="results/snv_p16/ship.json")
    ap.add_argument("--vsel", default="", choices=("", "f"))
    ap.add_argument("--w_bt", type=float, default=0.0)
    ap.add_argument("--cn", type=float, default=0.0)
    ap.add_argument("--no_rend", action="store_true")
    ap.add_argument("--init", default="")
    ap.add_argument("--sdir", default="")
    ap.add_argument("--dly", type=int, default=0)
    ap.add_argument("--rnv", type=float, default=0.0)
    ap.add_argument("--side", action="store_true")
    ap.add_argument("--side_mode", default="raw", choices=("raw", "dev", "key"))
    ap.add_argument("--adv", type=float, default=0.0)
    ap.add_argument("--adv_warm", type=int, default=1000)
    ap.add_argument("--p_s", type=float, default=1.0)
    ap.add_argument("--train_cpc", action="store_true")
    ap.add_argument("--lr_cpc", type=float, default=5e-5)
    ap.add_argument("--anchor", type=float, default=0.0)
    ap.add_argument("--bins", action="store_true")
    ap.add_argument("--ct", type=float, default=0.0)
    ap.add_argument("--lr_b", type=float, default=0.0)
    ap.add_argument("--freeze_c", action="store_true")
    ap.add_argument("--xz", type=float, default=0.0)
    ap.add_argument("--xm", type=float, default=0.0)
    ap.add_argument("--xadv", type=float, default=0.0)
    ap.add_argument("--xcyc", type=float, default=0.0)
    ap.add_argument("--w_self", type=float, default=1.0)
    ap.add_argument("--joint", action="store_true")
    ap.add_argument("--joint_b", default="results/snv_p144b_c/last.pt")
    ap.add_argument("--joint_e", default="results/snv_p144e_c/last.pt")
    ap.add_argument("--joint_x", action="append", default=[])
    ap.add_argument("--p_drop", type=float, default=0.15)
    a = ap.parse_args()
    assert not a.bins or (a.train_cpc and a.no_rend and not a.ndir and a.rnv == 0 and a.dly == 0), "--bins は --train_cpc・--no_rend と組み、--ndir・--rnv・--dly とは組まない"
    assert a.ct == 0 or a.train_cpc, "--ct は --train_cpc と組む"
    assert not a.train_cpc or (a.init and not a.side and a.adv == 0 and a.cn == 0 and a.w_bt == 0 and a.ent_w == 0), "--train_cpc は --init の線形と回路を凍結し、符号器だけを学ぶ(脇の道・敵対・cn・bt・ent とは組まない)"
    assert 0.0 <= a.p_s <= 1.0 and (a.p_s == 1.0 or a.sdir), "--p_s は --sdir と組む"
    assert not a.joint or (T.ENVC and a.init and a.cb and not (a.side or a.adv or a.train_cpc or a.bins or a.cn or a.xc0 or a.ndir or a.sdir or a.rnv or a.dly or a.w_bt or a.ent_w or a.circ != "x")), "--joint は SNV_ENVC=1・--init・--cb と組み、脇の道・敵対・符号器の学習・升・cn・xc0・ndir・sdir・rnv・dly・bt・ent とは組まない"
    out = ROOT / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if not a.smoke and not ((ROOT / a.prereg).exists() and (ROOT / a.ship).exists()):
        print(f"{a.prereg} か {a.ship} が無い: 起動しない", flush=True)
        return 1
    print("prereg", ROOT / a.prereg, "cpc", a.cpc, "xdir", a.xdir, "p_x", a.p_x, "ndir", a.ndir, "p_n", a.p_n, "p_nref", a.p_nref, flush=True)
    if (ROOT / a.ship).exists():
        sh = json.loads((ROOT / a.ship).read_text())
        fi = sh["future_invariance"]
        print("ship", a.ship, json.dumps({"future_invariance_ms": fi["ms"], "inconclusive": fi["inconclusive"], "unbounded": fi["unbounded"], "ledger_rows_ms": sh["ledger_rows_ms"], "ledger_pass": sh["ledger_pass"]}, ensure_ascii=False), flush=True)
        if not (sh["ledger_pass"] and fi["ms"] == 0 and not fi["inconclusive"] and not fi["unbounded"]):
            print("出荷の関門が PASS でない: 起動しない", flush=True)
            return 1
    torch.manual_seed(a.seed)
    P3.unit_tests(ROOT / a.cpc)
    lags = tuple(int(x) for x in a.lags.split(","))
    P3.playw_tests(ROOT / a.cpc, ROOT / a.pca, lags, a.shrink)
    if a.circ == "q":
        P3.circq_tests()
    if a.cb:
        P3.cmn_tests(ROOT / a.cpc, ROOT / a.pca, lags, a.shrink, ROOT / a.cb)
    if a.xc0:
        P3.xc0_tests(ROOT / a.cpc, ROOT / a.pca, lags, a.shrink, ROOT / a.cb if a.cb else None)
    t0 = time.time()
    corpus = T.load_corpus()
    xcorpus = load_x(corpus, ROOT / a.xdir)
    ncorpus = load_n(corpus, ROOT / a.ndir) if a.ndir else None
    scorpus = load_x(corpus, ROOT / a.sdir) if a.sdir else None
    print("rnv", a.rnv, "sdir", a.sdir, "dly", a.dly, flush=True)
    bst = None
    jbins = a.joint and any("bmu" in torch.load(ROOT / JN.x_view(d)["cpc"], map_location="cpu", weights_only=False)["cpc"] for d in a.joint_x)
    if jbins:
        bst = attach_bins(corpus, str(T.FEAT.relative_to(ROOT)))
        assert bst["ver"] == "v" and attach_bins(xcorpus, a.xdir)["ver"] == "x16", bst["ver"]
        print("joint: 升の見方が在る = 升の特徴と床を付けた(きれいな声 v・版 x16)・nb", bst["nb"], "load", f"{time.time() - t0:.0f}s", flush=True)
    if a.bins:
        bst = attach_bins(corpus, str(T.FEAT.relative_to(ROOT)))
        assert bst["ver"] == "v", bst["ver"]
        assert attach_bins(xcorpus, a.xdir)["ver"] == "x16"
        if scorpus is not None:
            assert attach_bins(scorpus, a.sdir)["ver"] == "ch16"
        print("bins: 升の特徴を付けた(きれいな声 v・版 x16" + ("・鎖だけ ch16" if scorpus is not None else "") + ")・nb", bst["nb"], "load", f"{time.time() - t0:.0f}s", flush=True)
    man = json.loads((ROOT / a.xdir / "manifest.json").read_text())["voices"]
    dlf = {v: -math.log(man[v]["r"]) for v in corpus}
    tr, va = T.split(sorted(corpus))
    if a.vsel == "f":
        tr = [v for v in tr if not v.startswith("em")]
    print(f"voices {len(corpus)} train {len(tr)} val {len(va)} load {time.time() - t0:.0f}s", flush=True)
    (out / "split.json").write_text(json.dumps({"train": tr, "val": va}))
    chk = data_check(corpus, xcorpus, dlf, tr)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    C = (T.CircQ() if a.circ == "q" else T.CircB(d=a.bneck) if a.circ == "b" else T.Circ()).to(dev)
    jinfo: dict = {}
    if a.joint:
        ckb, cke = (torch.load(ROOT / q, map_location="cpu", weights_only=False) for q in (a.joint_b, a.joint_e))
        pc = bool(torch.load(ROOT / a.init, map_location="cpu", weights_only=False).get("envc"))
        assert ckb["lags"] == cke["lags"] == list(lags) and ckb["shrink"] == cke["shrink"] == a.shrink and (not (ckb.get("envc") or cke.get("envc")) if pc else (cke.get("envc") and not ckb.get("envc"))), "組 b・e の式が合わない"
        assert not pc or a.no_rend, "主が固定の窓の組(段 P167)は --no_rend と組む(元の組 e の学習と同じ)"
        jinfo = {"b": a.joint_b, "e": a.joint_e, "cpc_b": ckb["cpc"], "pca_b": ckb["pca"], "cb_b": ckb["cb"], "cpc_e": cke["cpc"], "pca_e": cke["pca"], "cb_e": cke["cb"], "p_drop": a.p_drop, "x": [JN.x_view(d) for d in a.joint_x], "prim_c": pc}
        assert all((ROOT / q).exists() for c in jinfo["x"] for q in c.values()), jinfo["x"]
        Pl = JN.JointPlay(JN.cks_of({"cpc": a.cpc, "pca": a.pca, "cb": a.cb, "joint": jinfo}), lags, a.shrink).to(dev)
        Pl.Pb.proj.load_state_dict(ckb["proj"]), Pl.Pe.proj.load_state_dict(cke["proj"])
        print("joint: 組 b", a.joint_b, "組 e", a.joint_e, "追加の見方", a.joint_x, "落とし", a.p_drop, "主が固定の窓", pc, flush=True)
    else:
        Pl = P3.PlayW(ROOT / a.cpc, ROOT / a.pca, lags=lags, shrink=a.shrink, cb=ROOT / a.cb if a.cb else None, xc0=a.xc0).to(dev)
    if a.init:
        ck0 = torch.load(ROOT / a.init, map_location="cpu", weights_only=False)
        (Pl.Pa.proj if a.joint else Pl.proj).load_state_dict(ck0["proj"]), C.load_state_dict(ck0["C"])
        print("init", a.init, "step", ck0.get("step"), flush=True)
    assert not a.freeze_c or (a.joint and a.init), "--freeze_c は --joint --init と組む(段 P169)"
    assert a.xz == 0 or a.freeze_c, "--xz は --freeze_c と組む(物差しの回路は凍結した製品の回路・段 P170)"
    assert a.xm == 0 or not (a.joint or a.side or a.bins or a.train_cpc or a.adv > 0 or a.xz > 0), "--xm は製品の形の回路の学び足しだけ(段 P173)"
    assert (a.xadv == 0 and a.xcyc == 0) or not (a.joint or a.side or a.bins or a.train_cpc or a.adv > 0 or a.xz > 0 or a.xm > 0 or a.dly > 0), "--xadv・--xcyc は製品の形の回路の学び足しだけ(段 P174)"
    if a.freeze_c:
        C.requires_grad_(False)
    params = (Pl.trainable() if a.joint else list(Pl.proj.parameters())) + ([] if a.freeze_c else list(C.parameters()))
    gk = torch.Generator().manual_seed(a.seed + 161)
    Tpl = None
    if a.bins:
        import train_snv_p2_cpc as CP
        cb_ = CP.CPC(bst["nb"])
        miss = cb_.load_state_dict(Pl.cpc.state_dict(), strict=False)
        assert sorted(miss.missing_keys) == ["bmu", "bsd", "eb.bias", "eb.weight"] and not miss.unexpected_keys, miss
        cb_.bmu.copy_(torch.from_numpy(bst["mu"])), cb_.bsd.copy_(torch.from_numpy(np.maximum(bst["sd"], 1e-3)))
        Pl.cpc = cb_.to(dev)
        bins_tests(Pl, corpus, va)
    if a.train_cpc:
        Pl.proj.requires_grad_(False), C.requires_grad_(False)
        Pl.cpc.requires_grad_(True)
        params = list(Pl.cpc.parameters())
        if a.anchor > 0 or a.ct > 0:
            Tpl = P3.PlayW(ROOT / a.cpc, ROOT / a.pca, lags=lags, shrink=a.shrink, cb=ROOT / a.cb if a.cb else None, xc0=a.xc0).to(dev).eval()
            Tpl.requires_grad_(False)
        print("train_cpc: 符号器だけを学ぶ・線形と回路は凍結(init)・lr", a.lr_cpc, "anchor", a.anchor, "ct", a.ct, "bins", a.bins, "params", sum(q.numel() for q in params), flush=True)
    Sd = None
    if a.side:
        import snv_p135_side as SIDE
        SIDE.unit()
        g0 = random.Random(0)
        ys = np.concatenate([u["y"][:25][:, u["v"] > 0] for nm in g0.sample(tr, 60) for u in corpus[nm]["norm"][:3]], 1)
        Sd = SIDE.Side(torch.from_numpy(ys.mean(1)), torch.from_numpy(ys.std(1) + 1e-3), out=256 if a.side_mode == "key" else T.D_A).to(dev)
        params += list(Sd.parameters())
        print("side: 単体の確かめ ok(初期値 0・未来不変性)・params", sum(q.numel() for q in Sd.parameters()), flush=True)
    Dc, optD = None, None
    if a.adv > 0:
        import snv_p136_adv as ADV
        assert Sd is None, "--adv は脇の道なしの腕だけ"
        ADV.unit()
        g0 = random.Random(0)
        ys = np.concatenate([u["y"][:25][:, u["v"] > 0] for nm in g0.sample(tr, 60) for u in corpus[nm]["norm"][:3]], 1)
        Dc = ADV.Critic(torch.from_numpy(ys.mean(1)), torch.from_numpy(ys.std(1) + 1e-3)).to(dev)
        optD = torch.optim.Adam(Dc.parameters(), lr=2e-4, betas=(0.5, 0.9))
        print("adv: w", a.adv, "warm", a.adv_warm, "D params", sum(q.numel() for q in Dc.parameters()), flush=True)
    Dx, optDx = None, None
    if a.xadv > 0:
        import snv_p136_adv as ADV
        ADV.unit()
        g0 = random.Random(0)
        ys = np.concatenate([u["y"][:25][:, u["v"] > 0] for nm in g0.sample(tr, 60) for u in corpus[nm]["norm"][:3]], 1)
        Dx = ADV.Critic(torch.from_numpy(ys.mean(1)), torch.from_numpy(ys.std(1) + 1e-3)).to(dev)
        optDx = torch.optim.Adam(Dx.parameters(), lr=2e-4, betas=(0.5, 0.9))
        print("xadv: w", a.xadv, "warm", a.adv_warm, "xcyc", a.xcyc, "D params", sum(q.numel() for q in Dx.parameters()), flush=True)
    XM_SD = None
    if a.xm > 0:
        g0 = random.Random(0)
        ys = np.concatenate([u["y"][:XM_R] for nm in g0.sample(tr, 60) for u in corpus[nm]["norm"][:3]], 1)
        XM_SD = torch.from_numpy(ys.std(1) + 1e-3).float().to(dev)
        print("xm: 行の標準偏差", np.round(XM_SD.cpu().numpy(), 3).tolist(), flush=True)
    sd_add = (lambda y, v, m: Sd(y, m)) if Sd is not None else (lambda y, v, m: 0.0)
    menv = (lambda y, v, m: SIDE.mean_env(y, v, m)) if Sd is not None else (lambda y, v, m: None)
    DEVM = Sd is not None and a.side_mode == "dev"
    KEYM = Sd is not None and a.side_mode == "key"
    if KEYM:
        sd_add = lambda y, v, m: 0.0
    if DEVM or KEYM:
        assert a.cb and not a.xc0 and a.cn == 0 and a.w_bt == 0, "--side_mode dev は符号帳つき・xc0 なし・cn 0・w_bt 0 の腕だけ"

    def play_dev(yc: torch.Tensor, y: torch.Tensor, v: torch.Tensor, st: tuple, M: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        xw = Pl.white(yc, v, st)
        return Pl.proj(xw.transpose(1, 2)).transpose(1, 2) + Sd(y, m, SIDE.deviation(xw, y, Pl.cb, Pl.cb_s2, M))
    cap: list = []
    if a.ent_w > 0:
        assert a.circ == "x" and 0 < a.ent_lo < a.ent_hi < 1
        C.blocks[3].register_forward_hook(lambda _m, _i, o: cap.append(o))

    def read_spread(h: torch.Tensor, s: dict, m: torch.Tensor) -> tuple:
        B, _, L = h.shape
        q = C.q(h.transpose(1, 2)).view(B, L, C.heads, C.dk).transpose(1, 2)
        logit = (q @ s["k"].transpose(-1, -2)) / math.sqrt(C.dk)
        pr = logit.masked_fill(~s["rmask"][:, None, None, :], -1e9).softmax(-1)
        r = -(pr * pr.clamp(min=1e-12).log()).sum(-1) - s["rmask"].float().sum(-1).clamp(min=1.0).log()[:, None, None]
        w = m[:, None]
        pen = ((torch.relu(r - math.log(a.ent_hi)) + torch.relu(math.log(a.ent_lo) - r)) * w).sum() / (w.sum() * C.heads).clamp(min=1.0)
        pm = (pr * w[..., None]).sum(2) / w.sum(-1, keepdim=True).clamp(min=1.0)
        rm = -(pm * pm.clamp(min=1e-12).log()).sum(-1) - s["rmask"].float().sum(-1).clamp(min=1.0).log()[:, None]
        if a.marg_lo > 0:
            pen = pen + torch.relu(math.log(a.marg_lo) - rm).mean()
        frac = float(((r * w).sum() / (w.sum() * C.heads).clamp(min=1.0)))
        return pen, frac, float(rm.mean())
    if a.bins and a.lr_b > 0:
        eb = [q for n_, q in Pl.cpc.named_parameters() if n_.startswith("eb.")]
        rest = [q for n_, q in Pl.cpc.named_parameters() if not n_.startswith("eb.")]
        assert len(eb) == 2 and len(eb) + len(rest) == len(params)
        opt = torch.optim.AdamW([{"params": rest, "lr": a.lr_cpc}, {"params": eb, "lr": a.lr_b}], lr=a.lr_cpc, weight_decay=0.0)
        print("lr_b: 升の枝の学習率", a.lr_b, "・符号器の残り", a.lr_cpc, flush=True)
    else:
        opt = torch.optim.AdamW(params, lr=a.lr_cpc if a.train_cpc else a.lr, weight_decay=0.0)
    steps = 200 if a.smoke else a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    trb = XBatches(corpus, xcorpus, dlf, tr, a.seed, a.p_x, ncorpus=ncorpus, p_n=a.p_n, p_nref=a.p_nref, n_plain=a.n_plain, scorpus=scorpus, dly=a.dly, rnv=a.rnv, p_s=a.p_s, joint=a.joint)
    vc, vx = XBatches(corpus, xcorpus, dlf, va, 12345, 0.0, p_nv=0.0, scorpus=scorpus if a.p_s >= 1.0 else None, dly=a.dly, joint=a.joint), XBatches(corpus, xcorpus, dlf, va, 12345, 1.0, p_nv=0.0, scorpus=scorpus, dly=a.dly, joint=a.joint)
    vbs = {"c": [vc.sample(a.bs) for _ in range(8)], "x": [vx.sample(a.bs) for _ in range(8)]}
    if a.p_s < 1.0:
        vs = XBatches(corpus, xcorpus, dlf, va, 12345, 0.0, p_nv=0.0, scorpus=scorpus, dly=a.dly)
        vbs |= {"s": [vs.sample(a.bs) for _ in range(8)]}

    def anchor_loss(b: dict) -> torch.Tensor:
        with torch.no_grad():
            ft = Tpl.white(b["ryc"], b["rv"], Tpl.mean_of(b["ryc"], b["rv"], b["rmask"]))
        fs = Pl.white(b["ryc"], b["rv"], tuple(z.detach() for z in Pl.mean_of(b["ryc"], b["rv"], b["rmask"])))
        w = b["rmask"].float()[:, None]
        return ((fs - ft) ** 2 * w).sum() / (w.sum() * fs.shape[1]).clamp(min=1.0)
    if ncorpus is not None:
        vn, vxn = XBatches(corpus, xcorpus, dlf, va, 12345, 0.0, p_nv=0.0, ncorpus=ncorpus, p_n=1.0, p_nref=a.p_nref, n_plain=a.n_plain), XBatches(corpus, xcorpus, dlf, va, 12345, 1.0, p_nv=0.0, ncorpus=ncorpus, p_n=1.0, p_nref=a.p_nref)
        vbs |= {"n": [vn.sample(a.bs) for _ in range(8)]} | ({} if a.n_plain else {"xn": [vxn.sample(a.bs) for _ in range(8)]})
    def to_dev(bb: dict) -> dict:
        b = {k: x.to(dev, non_blocking=True) for k, x in bb.items()}
        if "xb" in b:
            ext = lambda y, q, f: torch.cat([y, q.float(), f[..., None].expand(-1, -1, y.shape[-1])], 1)
            b["xy"], b["xry"], b["ryc"] = ext(b["xy"], b.pop("xb"), b["xfl"]), ext(b["xry"], b.pop("xrb"), b["xfl"]), ext(b["ryc"], b.pop("rcb"), b["rfl"])
        return b

    def ct_loss(b: dict, ms: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            ft = Tpl.white(b["ty"], b["v"], Tpl.mean_of(b["ryc"], b["rv"], b["rmask"]))
        st_src = tuple(z.detach() for z in Pl.mean_of(b["xry"], b["xrv"], b["rmask"]))
        fs = Pl.white(b["xy"], b["xv"], st_src)
        w = (ms.float() * (1.0 - b["isx"])[:, None])[:, None]
        return ((fs - ft) ** 2 * w).sum() / (w.sum() * fs.shape[1]).clamp(min=1.0)

    def forward(b: dict, noisy: bool = False) -> tuple:
        st_ref = Pl.mean_of(b["ryc"], b["rv"], b["rmask"])
        st_src = Pl.mean_of(b["xry"], b["xrv"], b["rmask"])
        if a.train_cpc:
            st_ref, st_src = tuple(z.detach() for z in st_ref), tuple(z.detach() for z in st_src)
        b["_mref"], b["_msrc"] = menv(b["ry"], b["rv"], b["rmask"]), menv(b["xry"], b["xrv"], b["rmask"])
        if DEVM:
            wr = b["rv"] * b["rmask"].float()
            xr = Pl.white(b["ryc"], b["rv"], st_ref)
            b["_Mref"] = SIDE.class_means(xr, b["ry"], wr, Pl.cb, Pl.cb_s2, b["_mref"])
            b["_Msrc"] = SIDE.class_means(Pl.white(b["xry"], b["xrv"], st_src), b["xry"], b["xrv"] * b["rmask"].float(), Pl.cb, Pl.cb_s2, b["_msrc"])
            s = C.structure(b["ry"], Pl.proj(xr.transpose(1, 2)).transpose(1, 2) + Sd(b["ry"], b["_mref"], SIDE.deviation(xr, b["ry"], Pl.cb, Pl.cb_s2, b["_Mref"])), b["rmask"])
            lf = (b["xlf"] + b["dlf"][:, None]) * b["xv"]
            return st_ref, s, lf, play_dev(b["xy"], b["xy"], b["xv"], st_src, b["_Msrc"], b["_msrc"]), b["ok"].clone()
        if KEYM:
            wr = b["rv"] * b["rmask"].float()
            xr = Pl.white(b["ryc"], b["rv"], st_ref)
            b["_Mref"] = SIDE.class_means(xr, b["ry"], wr, Pl.cb, Pl.cb_s2, b["_mref"])
            b["_Msrc"] = SIDE.class_means(Pl.white(b["xry"], b["xrv"], st_src), b["xry"], b["xrv"] * b["rmask"].float(), Pl.cb, Pl.cb_s2, b["_msrc"])
            s = C.structure(b["ry"], Pl.proj(xr.transpose(1, 2)).transpose(1, 2), b["rmask"], ka=Sd(b["ry"], b["_mref"], SIDE.deviation(xr, b["ry"], Pl.cb, Pl.cb_s2, b["_Mref"])))
            lf = (b["xlf"] + b["dlf"][:, None]) * b["xv"]
            xs = Pl.white(b["xy"], b["xv"], st_src)
            b["_qa"] = Sd(b["xy"], b["_msrc"], SIDE.deviation(xs, b["xy"], Pl.cb, Pl.cb_s2, b["_Msrc"]))
            return st_ref, s, lf, Pl.proj(xs.transpose(1, 2)).transpose(1, 2), b["ok"].clone()
        s = C.structure(b["ry"], Pl(b["ryc"], b["rv"], st_ref) + sd_add(b["ry"], b["rv"], b["_mref"]), b["rmask"])
        lf = (b["xlf"] + b["dlf"][:, None]) * b["xv"]
        if noisy and a.cn > 0:
            f = Pl.feat(b["xy"], b["xv"], st_src)
            a_src = Pl.proj((f + a.cn * torch.randn_like(f)).transpose(1, 2)).transpose(1, 2)
        else:
            a_src = Pl(b["xy"], b["xv"], st_src)
        a_src = a_src + sd_add(b["xy"], b["xv"], b["_msrc"])
        return st_ref, s, lf, a_src, b["ok"].clone()

    def zof(y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        w = m.float()[:, None]
        return torch.nn.functional.normalize(C.gz((C.genc(y[:, :T.D_Y]) * w).sum(-1) / w.sum(-1).clamp(min=1.0)), dim=-1)

    def xz_loss(b: dict, s: dict, lf: torch.Tensor, a_src: torch.Tensor, yA: torch.Tensor, m: torch.Tensor) -> tuple:
        roll = lambda z: z.roll(1, 0)
        vm = lambda l, v: (l * v).sum(-1) / v.sum(-1).clamp(min=1.0)
        vb = roll(b["v"])
        d = torch.where(vb.sum(-1) > 10, vm(roll(b["lf"]), vb) - vm(lf, b["xv"]), torch.zeros_like(vb.sum(-1)))[:, None]
        yX = C(a_src, (lf + d) * b["xv"], b["xv"], {k: roll(z) for k, z in s.items()})
        with torch.no_grad():
            zt = torch.nn.functional.normalize(s["z"], dim=-1)
            cs = (zof(yA, m) * zt).sum(-1)
        cx = (zof(yX, m) * roll(zt)).sum(-1)
        return torch.relu(cs - cx).mean(), float(cs.mean()), float(cx.mean())

    def xm_loss(b: dict, s: dict, lf: torch.Tensor, a_src: torch.Tensor, m: torch.Tensor) -> tuple:
        roll = lambda z: z.roll(1, 0)
        vm = lambda l, v: (l * v).sum(-1) / v.sum(-1).clamp(min=1.0)
        vb = roll(b["v"])
        d = torch.where(vb.sum(-1) > 10, vm(roll(b["lf"]), vb) - vm(lf, b["xv"]), torch.zeros_like(vb.sum(-1)))[:, None]
        yX = C(a_src, (lf + d) * b["xv"], b["xv"], {k: roll(z) for k, z in s.items()})
        sd = XM_SD[None, :, None]
        mr, cr = moments(roll(b["ry"])[:, :XM_R] / sd, roll(b["rmask"]).float())
        dist = lambda q: ((q[0] - mr) ** 2).mean(-1) + ((q[1] - cr) ** 2).mean((-1, -2))
        dx = dist(moments(yX[:, :XM_R] / sd, m.float()))
        with torch.no_grad():
            dn = dist(moments(roll(b["y"])[:, :XM_R] / sd, roll(m).float()))
        return torch.relu(dx - dn).mean(), float(dx.mean()), float(dn.mean())

    def xcross(b: dict, st_ref: tuple, s: dict, lf: torch.Tensor, a_src: torch.Tensor, mc: torch.Tensor) -> tuple:
        roll = lambda z: z.roll(1, 0)
        vm = lambda l, v: (l * v).sum(-1) / v.sum(-1).clamp(min=1.0)
        vb = roll(b["v"])
        d = torch.where(vb.sum(-1) > 10, vm(roll(b["lf"]), vb) - vm(lf, b["xv"]), torch.zeros_like(vb.sum(-1)))[:, None]
        yX = C(a_src, (lf + d) * b["xv"], b["xv"], {k: roll(z) for k, z in s.items()})
        rst = lambda q: tuple(rst(z) if isinstance(z, tuple) else (None if z is None else roll(z)) for z in q)
        l_cyc = T.masked_l1(C(Pl(yX, b["xv"], rst(st_ref)), lf, b["xv"], s), b["y"], mc) if a.xcyc > 0 else torch.zeros((), device=yX.device)
        return yX, l_cyc

    def xadv_in(b: dict, s: dict, ms: torch.Tensor, yX: torch.Tensor) -> tuple:
        roll = lambda z: z.roll(1, 0)
        return roll(b["y"]), torch.zeros(yX.shape[0], 64, yX.shape[-1], device=yX.device), roll(s["z"]).detach(), (ms * roll(ms)).float()

    def back(b: dict, st_ref: tuple, s: dict, lf: torch.Tensor, a_src: torch.Tensor) -> torch.Tensor:
        roll = lambda z: z.roll(1, 0)
        vm = lambda l, v: (l * v).sum(-1) / v.sum(-1).clamp(min=1.0)
        vb = roll(b["v"])
        d = torch.where(vb.sum(-1) > 10, vm(roll(b["lf"]), vb) - vm(lf, b["xv"]), torch.zeros_like(vb.sum(-1)))[:, None]
        with torch.no_grad():
            yB = C(a_src, (lf + d) * b["xv"], b["xv"], {k: roll(z) for k, z in s.items()})
        if DEVM:
            return C(play_dev(yB, yB, b["xv"], tuple(roll(z) for z in st_ref), roll(b["_Mref"]), roll(b["_mref"])), lf, b["xv"], s)
        rst = lambda q: tuple(rst(z) if isinstance(z, tuple) else (None if z is None else roll(z)) for z in q)
        return C(Pl(yB, b["xv"], rst(st_ref)) + sd_add(yB, b["xv"], roll(b["_mref"]) if Sd is not None else None), lf, b["xv"], s)

    @torch.no_grad()
    def evaluate() -> dict:
        Pl.eval(), C.eval()
        if a.joint:
            Pl.keep = None
        if Sd is not None:
            Sd.eval()
        rec: dict = {}
        for name, bs_ in vbs.items():
            ls, lt, en, mx, ef, lb, lc, zs, lm, lx = [], [], [], [], [], [], [], [], [], []
            for vb in bs_:
                b = to_dev(vb)
                st_ref, s, lf, a_src, m = forward(b)
                m[:, :T.WARM_SELF] = 0
                ls.append(float(T.masked_l1(C(a_src, lf, b["xv"], s, qa=b.get("_qa")) if KEYM else C(a_src, lf, b["xv"], s), b["y"], m)))
                mb = m.clone()
                mb[:, :T.WARM_CYC] = 0
                lb.append(float("nan") if a.bins else float(T.masked_l1(back(b, st_ref, s, lf, a_src), b["y"], mb)))
                if a.ct > 0:
                    lc.append(float(ct_loss(b, m)))
                if a.xz > 0:
                    lx_, cs_, cx_ = xz_loss(b, s, lf, a_src, C(a_src, lf, b["xv"], s), m)
                    lc.append(float(lx_))
                    zs.append((cs_, cx_))
                if a.xm > 0:
                    lm_, dx_, dn_ = xm_loss(b, s, lf, a_src, m)
                    lm.append((float(lm_), dx_, dn_))
                if a.xadv > 0 or a.xcyc > 0:
                    yX_, lcy_ = xcross(b, st_ref, s, lf, a_src, mb)
                    dg_ = float(Dx.g_loss(*(lambda q: (q[0], yX_, q[1], q[2], q[3]))(xadv_in(b, s, m, yX_)))[0]) if Dx is not None else float("nan")
                    lx.append((float(lcy_), dg_))
                rmean = (b["ry"] * b["rmask"][:, None]).sum(-1, keepdim=True) / b["rmask"].sum(-1)[:, None, None].clamp(min=1)
                lt.append(float(T.masked_l1(rmean.expand_as(b["y"]), b["y"], m)))
                e_, x_, f_ = P3.attn_stats(C, a_src, lf, b["xv"], s)
                en.append(e_), mx.append(x_), ef.append(f_)
            rec |= {f"val_{name}_l1": float(np.mean(ls)), f"trivial_{name}": float(np.mean(lt)), f"attn_max_{name}": float(np.mean(mx)), f"attn_eff_{name}": float(np.mean(ef)), f"val_{name}_bt": float(np.mean(lb))} | ({f"val_{name}_{'xz' if a.xz > 0 else 'ct'}": float(np.mean(lc))} if lc else {}) | ({f"val_{name}_zs": float(np.mean([q[0] for q in zs])), f"val_{name}_zx": float(np.mean([q[1] for q in zs]))} if zs else {}) | ({f"val_{name}_xm": float(np.mean([q[0] for q in lm])), f"val_{name}_dx": float(np.mean([q[1] for q in lm])), f"val_{name}_dn": float(np.mean([q[2] for q in lm]))} if lm else {}) | ({f"val_{name}_cyc": float(np.mean([q[0] for q in lx])), f"val_{name}_xg": float(np.mean([q[1] for q in lx]))} if lx else {})
        Pl.train(), C.train()
        if Sd is not None:
            Sd.train()
        return rec

    if a.joint:
        b0 = to_dev(vbs["x"][0])
        JN.unit(Pl, b0["xry"][:, :T.D_Y], b0["xry"][:, T.D_Y:], b0["xrv"], b0["rmask"])
        if a.xz > 0:
            with torch.no_grad():
                s0 = forward(b0)[1]
                dz = float((zof(b0["ry"], b0["rmask"]) - torch.nn.functional.normalize(s0["z"], dim=-1)).abs().max())
            assert dz < 1e-5, ("z の作りが回路の structure の z と違う", dz)
            print("xz: z の作りの確かめ ok(structure の z との差", f"{dz:.2e})", flush=True)
    r0 = evaluate()
    print("floors", json.dumps(r0), flush=True)
    log = {"floors": r0, "data_check": chk, "evals": []}
    t0 = time.time()
    for step in range(1, steps + 1):
        b = to_dev(trb.sample(a.bs))
        if a.joint:
            Pl.keep = JN.draw_keep(a.bs, a.p_drop, gk, dev, Pl.n)
        st_ref, s, lf, a_src, m = forward(b, noisy=True)
        ms, mc = m.clone(), m.clone()
        ms[:, :T.WARM_SELF] = 0
        mc[:, :T.WARM_CYC] = 0
        cap.clear()
        yA = C(a_src, lf, b["xv"], s, qa=b.get("_qa")) if KEYM else C(a_src, lf, b["xv"], s)
        l_self = T.masked_l1(yA, b["y"], ms)
        yR = yA.detach() if a.dly == 0 else torch.cat([yA.detach()[..., :1].expand(-1, -1, a.dly), yA.detach()[..., :-a.dly]], -1)
        if KEYM:
            xR = Pl.white(yR, b["xv"], st_ref)
            l_rend = T.masked_l1(C(Pl.proj(xR.transpose(1, 2)).transpose(1, 2), lf, b["xv"], s, qa=Sd(yR, b["_mref"], SIDE.deviation(xR, yR, Pl.cb, Pl.cb_s2, b["_Mref"]))), b["y"], mc)
        else:
            if a.no_rend:
                l_rend = torch.zeros((), device=dev)
            else:
                a_rend = play_dev(yR, yR, b["xv"], st_ref, b["_Mref"], b["_mref"]) if DEVM else Pl(yR, b["xv"], st_ref) + sd_add(yR, b["xv"], b["_mref"])
                l_rend = T.masked_l1(C(a_rend, lf, b["xv"], s), b["y"], mc)
        loss = a.w_self * l_self + l_rend
        l_anc = anchor_loss(b) if Tpl is not None else torch.zeros((), device=dev)
        loss = loss + a.anchor * l_anc
        l_ct = ct_loss(b, ms) if a.ct > 0 else torch.zeros((), device=dev)
        loss = loss + a.ct * l_ct
        l_xz, c_s, c_x = xz_loss(b, s, lf, a_src, yA, ms) if a.xz > 0 else (torch.zeros((), device=dev), 0.0, 0.0)
        loss = loss + a.xz * l_xz
        l_xm, d_x, d_n = xm_loss(b, s, lf, a_src, ms) if a.xm > 0 else (torch.zeros((), device=dev), 0.0, 0.0)
        loss = loss + a.xm * l_xm
        l_cyc, l_xd, l_xg = (torch.zeros((), device=dev),) * 3
        if a.xadv > 0 or a.xcyc > 0:
            yX, l_cyc = xcross(b, st_ref, s, lf, a_src, mc)
            loss = loss + a.xcyc * l_cyc
            if Dx is not None:
                real, a0, zt, mm = xadv_in(b, s, ms, yX)
                l_xd = Dx.d_loss(real, yX.detach(), a0, zt, mm)
                optDx.zero_grad(set_to_none=True)
                l_xd.backward()
                torch.nn.utils.clip_grad_norm_(Dx.parameters(), 10.0)
                optDx.step()
                w_x = a.xadv * min(1.0, max(0.0, (step - a.adv_warm) / max(a.adv_warm, 1)))
                if w_x > 0:
                    l_xg = Dx.g_loss(real, yX, a0, zt, mm)[0]
                    loss = loss + w_x * l_xg
        l_bt =T.masked_l1(back(b, st_ref, s, lf, a_src), b["y"], mc * b["isx"][:, None]) if a.w_bt > 0 else torch.zeros((), device=dev)
        loss = loss + a.w_bt * l_bt
        l_ent, frac, marg = (read_spread(cap[0], s, ms) if a.ent_w > 0 else (torch.zeros((), device=dev), 0.0, 0.0))
        loss = loss + a.ent_w * l_ent
        l_d, l_adv, l_fm = (torch.zeros((), device=dev),) * 3
        if Dc is not None:
            ca, cz = a_src.detach(), s["z"].detach()
            l_d = Dc.d_loss(b["y"], yA.detach(), ca, cz, ms)
            optD.zero_grad(set_to_none=True)
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(Dc.parameters(), 10.0)
            optD.step()
            w_adv = a.adv * min(1.0, max(0.0, (step - a.adv_warm) / max(a.adv_warm, 1)))
            if w_adv > 0:
                l_adv, l_fm = Dc.g_loss(b["y"], yA, ca, cz, ms)
                loss = loss + w_adv * (l_adv + 2.0 * l_fm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"step {step} self {float(l_self):.4f} rend {float(l_rend):.4f} gn {float(gn):.2f} {(time.time() - t0) / step:.3f}s/step" + (f" anc {float(l_anc):.4f}" if Tpl is not None else "") + (f" ct {float(l_ct):.4f}" if a.ct > 0 else "") + (f" xz {float(l_xz):.4f} zs {c_s:.4f} zx {c_x:.4f}" if a.xz > 0 else "") + (f" xm {float(l_xm):.4f} dx {d_x:.4f} dn {d_n:.4f}" if a.xm > 0 else "") + (f" cyc {float(l_cyc):.4f} xd {float(l_xd):.4f} xg {float(l_xg):.4f}" if a.xadv > 0 or a.xcyc > 0 else "") + (f" bt {float(l_bt):.4f}" if a.w_bt > 0 else "") + (f" ent {float(l_ent):.4f} frac {math.exp(frac):.4f} marg {math.exp(marg):.3f}" if a.ent_w > 0 else "") + (f" d {float(l_d):.4f} adv {float(l_adv):.4f} fm {float(l_fm):.4f}" if Dc is not None else ""), flush=True)
        if step % 2000 == 0 or step == steps:
            cap.clear()
            rec = {"step": step, "train_self": float(l_self), "train_rend": float(l_rend), "sec": time.time() - t0} | ({"train_ent": float(l_ent), "read_frac": math.exp(frac), "read_marg": math.exp(marg)} if a.ent_w > 0 else {}) | evaluate()
            cap.clear()
            log["evals"].append(rec)
            print("eval", json.dumps(rec), flush=True)
            ck = ({"side": Sd.state_dict(), "side_mode": a.side_mode} if Sd is not None else {}) | ({"adv": a.adv, "adv_warm": a.adv_warm} if Dc is not None else {}) | {"proj": Pl.proj.state_dict(), "C": C.state_dict(), "cpc": a.cpc, "step": step, "circ": a.circ, "play": "wst", "pca": a.pca, "xdir": a.xdir, "p_x": a.p_x, "ndir": a.ndir, "p_n": a.p_n, "p_nref": a.p_nref, "n_plain": a.n_plain, "lags": list(lags), "shrink": a.shrink, "cb": a.cb, "xc0": a.xc0, "ent": [a.ent_lo, a.ent_hi, a.ent_w, a.marg_lo], "w_bt": a.w_bt, "init": a.init, "cn": a.cn, "no_rend": a.no_rend, "envc": T.ENVC, "sdir": a.sdir, "dly": a.dly, "rnv": a.rnv, "bneck": a.bneck, "p_s": a.p_s, "bins": a.bins, "ct": a.ct, "lr_b": a.lr_b, "w_self": a.w_self, "freeze_c": a.freeze_c, "xz": a.xz, "xm": a.xm, "xadv": a.xadv, "xcyc": a.xcyc}
            if a.joint:
                ck |= Pl.heads() | {"joint": jinfo}
            if a.train_cpc:
                torch.save({"cpc": {k: v.detach().cpu() for k, v in Pl.cpc.state_dict().items()}, "sig": Pl.sig.cpu().numpy(), "step": step, "teacher": a.cpc, "init": a.init, "anchor": a.anchor, "lr_cpc": a.lr_cpc, "bins": a.bins, "ct": a.ct, "lr_b": a.lr_b}, out / "cpc.pt")
                ck |= {"cpc": str((out / "cpc.pt").relative_to(ROOT)), "cpc_teacher": a.cpc, "train_cpc": True}
            torch.save(ck, out / "last.pt")
            if step == steps // 2:
                if a.train_cpc:
                    shutil.copyfile(out / "cpc.pt", out / f"cpc_step{step // 1000}k.pt")
                    ck = ck | {"cpc": str((out / f"cpc_step{step // 1000}k.pt").relative_to(ROOT))}
                torch.save(ck, out / f"step{step // 1000}k.pt")
            (out / "train_log.json").write_text(json.dumps(log, indent=1))
            if Dc is not None and step >= 4000 and rec["val_x_l1"] > 1.25 * 0.0907:
                print(f"TRIPWIRE: 敵対の腕の検証の L1(声を跨ぐ){rec['val_x_l1']:.4f} > 0.113 at {step} → stop", flush=True)
                return 2
            if step == 10000 and rec["val_c_l1"] > 0.8 * rec["trivial_c"]:
                print(f"TRIPWIRE: val L1 {rec['val_c_l1']:.4f} > 0.8 × trivial {rec['trivial_c']:.4f} at 10k → stop", flush=True)
                return 2
            if step == 10000 and a.ent_w > 0 and rec["read_frac"] > 2 * a.ent_hi:
                print(f"TRIPWIRE: 読みの広がり {rec['read_frac']:.4f} > 2 × {a.ent_hi} at 10k(上限が効いていない)→ stop", flush=True)
                return 2
            if step == 10000 and a.l1_10k > 0 and rec["val_c_l1"] > a.l1_10k:
                print(f"TRIPWIRE: val L1 {rec['val_c_l1']:.4f} > {a.l1_10k} at 10k → stop", flush=True)
                return 2
            if step == 2000 and a.marg_lo > 0 and rec["read_marg"] < 0.5 * a.marg_lo:
                print(f"TRIPWIRE: 問いで平均した広がり {rec['read_marg']:.4f} < 0.5 × {a.marg_lo} at 2k(下限が効いていない)→ stop", flush=True)
                return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
