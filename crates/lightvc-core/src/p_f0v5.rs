//! 学習した因果の高さの追跡器(前段 v5・paper_snv 段 P132 / P133・training/snv_f0v5.track = train_snv_p132.PitchNet)のストリーミング版。製品の既定の経路には入っていない追加の部品。
//! 入力 = 門と同じ網の前段(p_gate::NetFront)256 本 + 周期性の曲線 300 本(低域通過した入力の CMNDF = p_front の v4 の raw と同じ計算を、高さの級の遅れで線形に読んで 1 − clamp(·, 0, 2))。
//! 網 = p_gate::MaskNet と同じ形(inp 556 → 8 段 → head 301)。出力 = 有声のロジット 1 本 + 高さの級 300 本(50 Hz から 1 オクターブ 60 級)。
//! 高さ = 級の山の ±3 級の重心(train_snv_p132.decode)・有声 = sigmoid ≥ thr。先読み 0(窓は全て左寄せ)。重みと一致検査 = training/export_snv_f0v5.py。

use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::nvoc::{Tensors, HOP};
use crate::p_front::{PFront, NFFT_X, TMAX, W_YIN_V4};
use crate::p_gate::{sigmoid, MaskNet, NetFront, CH, D_IN};
use crate::prof::prof;

const NFFT: usize = 2048;
const L_SEG: usize = W_YIN_V4 + TMAX;

/// 1 フレームの読み: 高さ f0(Hz・無声は 0)・b = 1 − 有声の確率。
#[derive(Clone, Copy, Debug)]
pub struct F0V5Frame {
    pub f0: f32,
    pub b: f32,
}

/// 倍読みの拒否(snv_f0v5.veto): 追跡器の読み f と製品 v4 の f_voc がどちらも有声で、f が f_voc の +1200 ± 150 セントのフレームだけ f_voc に替える。
pub fn veto(f: f32, f_voc: f32) -> f32 {
    if f > 0.0 && f_voc > 0.0 && (1200.0 * (f as f64 / f_voc as f64).log2() - 1200.0).abs() < 150.0 { f_voc } else { f }
}

#[derive(Clone)]
pub struct F0V5 {
    front: NetFront,
    net: MaskNet,
    lpb: [f64; 5],
    lpa: [f64; 5],
    lpz: [f64; 4],
    lag: Vec<(usize, f64)>,
    nbin: usize,
    fmin: f64,
    bpo: f64,
    thr: f32,
    raw: Vec<f32>,
    lp: Vec<f64>,
    feat: Vec<f32>,
    z: Vec<f32>,
    re: Vec<f64>,
    im: Vec<f64>,
    re2: Vec<f64>,
    im2: Vec<f64>,
}

impl F0V5 {
    pub fn load(dir: &Path) -> Result<Self> {
        let (ts, man) = Tensors::load(dir).context("追跡器 v5 の重み")?;
        Self::new(&ts, "", &man["cfg"], &man["const"]).with_context(|| dir.display().to_string())
    }

    /// K3G の書き出しに同梱した追跡器(manifest の cfg.f0v5_net = { prefix, cfg, const }・テンソルは prefix つき・training/export_snv_k3g.py --f0v5-embed)。同梱が無ければ None。
    pub fn load_bundled(dir: &Path) -> Result<Option<Self>> {
        let man: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).context("模型の manifest")?)?;
        let Some(net) = man.get("cfg").and_then(|c| c.get("f0v5_net")).filter(|n| n.is_object()) else { return Ok(None) };
        let p = net["prefix"].as_str().context("cfg.f0v5_net.prefix")?;
        let ts = Tensors::load_prefix(dir, &format!("{p}.")).context("同梱の追跡器 v5 の重み")?;
        Ok(Some(Self::new(&ts, p, &net["cfg"], &net["const"]).with_context(|| format!("{} の同梱の追跡器", dir.display()))?))
    }

    fn new(ts: &Tensors, p: &str, cfg: &serde_json::Value, c: &serde_json::Value) -> Result<Self> {
        ensure!(cfg["kind"].as_str() == Some("f0v5"), "cfg.kind が f0v5 でない");
        let num = |k: &str| cfg[k].as_f64().with_context(|| format!("cfg {k}"));
        let cn = |k: &str| c[k].as_f64().with_context(|| format!("const {k}"));
        ensure!(cn("SR")? == 48000.0 && cn("H")? as usize == HOP && cn("TMAX")? as usize == TMAX && cn("NFFT_X")? as usize == NFFT_X && num("w_yin")? as usize == W_YIN_V4, "追跡器 v5 の前段の定数");
        ensure!(num("ch")? as usize == CH && num("nfft")? as usize == NFFT && num("d_in")? as usize == D_IN && num("v_row")? as usize == 0, "追跡器 v5 の網の形");
        let nbin = num("nbin")? as usize;
        let (fmin, bpo) = (num("fmin")?, num("bpo")?);
        let dils: Vec<usize> = cfg["dil"].as_array().context("cfg dil")?.iter().map(|d| d.as_u64().map(|d| d as usize).context("dil")).collect::<Result<_>>()?;
        let arr = |k: &str| -> Result<[f64; 5]> {
            let v: Vec<f64> = c[k].as_array().with_context(|| k.to_string())?.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
            v.try_into().map_err(|_| anyhow::anyhow!("{k} は 5 個"))
        };
        let d_all = D_IN + nbin;
        let net = MaskNet::new(ts, p, d_all, &dils, num("ln_eps")?)?;
        ensure!(ts.get(&if p.is_empty() { "head.weight".to_string() } else { format!("{p}.head.weight") })?.1 == [nbin + 1, CH, 1], "追跡器 v5 の head の形");
        let lag = (0..nbin)
            .map(|k| {
                let l = 48000.0 / (fmin * 2f64.powf(k as f64 / bpo));
                let i0 = (l.floor() as usize).min(TMAX - 1);
                (i0, l - i0 as f64)
            })
            .collect();
        Ok(Self {
            front: NetFront::new(ts, p, num("log_eps")?)?, net, lpb: arr("butter_b")?, lpa: arr("butter_a")?, lpz: [0.0; 4], lag, nbin, fmin, bpo, thr: num("thr")? as f32,
            raw: vec![0.0; NFFT], lp: vec![0.0; L_SEG], feat: vec![0.0; d_all.next_multiple_of(8)], z: vec![0.0; nbin + 1],
            re: vec![0.0; NFFT_X], im: vec![0.0; NFFT_X], re2: vec![0.0; NFFT_X], im2: vec![0.0; NFFT_X],
        })
    }

    pub fn thr(&self) -> f32 {
        self.thr
    }

    /// 直前のフレームの網の出力(有声のロジット 1 本 + 高さの級)。
    pub fn logits(&self) -> &[f32] {
        &self.z
    }

    fn lowpass(&mut self, x: f64) -> f64 {
        let (b, a, z) = (&self.lpb, &self.lpa, &mut self.lpz);
        let y = b[0] * x + z[0];
        z[0] = b[1] * x - a[1] * y + z[1];
        z[1] = b[2] * x - a[2] * y + z[2];
        z[2] = b[3] * x - a[3] * y + z[3];
        z[3] = b[4] * x - a[4] * y;
        y
    }

    /// 1 ブロック(HOP サンプル)→ そのフレームの読み(未来の入力を見ない)。低域通過の出力は PyTorch と同じく f32 に丸めてから CMNDF に渡す。
    pub fn step(&mut self, x: &[f32]) -> F0V5Frame {
        assert_eq!(x.len(), HOP, "ブロックは HOP サンプル");
        self.raw.copy_within(HOP.., 0);
        self.raw[NFFT - HOP..].copy_from_slice(x);
        self.lp.copy_within(HOP.., 0);
        for (i, &v) in x.iter().enumerate() {
            self.lp[L_SEG - HOP + i] = self.lowpass(v as f64) as f32 as f64;
        }
        prof!(V5_FEAT, self.front.run(&self.raw, &mut self.feat[..D_IN], &mut self.re, &mut self.im));
        let (dn, _) = prof!(V5_CMNDF, PFront::cmndf_slice(&self.lp, W_YIN_V4, true, &mut self.re, &mut self.im, &mut self.re2, &mut self.im2));
        self.step_with(&dn)
    }

    /// CMNDF dn [TMAX + 1] → 周期性の曲線 → 網 → 復号(網の前段の特徴は step が feat に詰めてある)。
    fn step_with(&mut self, dn: &[f64]) -> F0V5Frame {
        for (o, &(i0, fr)) in self.feat[D_IN..D_IN + self.nbin].iter_mut().zip(&self.lag) {
            *o = (1.0 - (dn[i0] * (1.0 - fr) + dn[i0 + 1] * fr).clamp(0.0, 2.0)) as f32;
        }
        prof!(V5_NET, self.net.step(&self.feat, Some(&mut self.z)));
        self.decode()
    }

    fn decode(&self) -> F0V5Frame {
        let pv = sigmoid(self.z[0]);
        let b = (1.0 - pv) as f32;
        if (pv as f32) < self.thr {
            return F0V5Frame { f0: 0.0, b };
        }
        let zb = &self.z[1..];
        let k = zb.iter().enumerate().fold(0, |m, (i, &v)| if v > zb[m] { i } else { m });
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for o in -3i64..=3 {
            let i = (k as i64 + o).clamp(0, self.nbin as i64 - 1) as usize;
            let w = ((zb[i] - zb[k]) as f64).exp();
            num += w * i as f64;
            den += w;
        }
        F0V5Frame { f0: (self.fmin * 2f64.powf(num / den / self.bpo)) as f32, b }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const NAMES: [&str; 2] = ["uirou_0", "ef000_t03"];

    fn rd(p: &Path) -> Vec<f32> {
        std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    fn export() -> Option<PathBuf> {
        let d = std::env::var("LVC_F0V5").map(PathBuf::from).unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/snv_p138_f0v5_export"));
        if !d.join("fixture/shapes.json").exists() {
            eprintln!("skip: {} が無い(training/export_snv_f0v5.py)", d.display());
            return None;
        }
        Some(d)
    }

    /// フレームごとの一致(有声の判定・有声のフレームの高さ・有声の確率・網のロジット)。
    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "モデルの試験(推論コードか書き出しを替えたときだけ): cargo test --release -p lightvc-core --features model-tests")]
    fn parity_with_python_f0v5() {
        let Some(dir) = export() else { return };
        for name in NAMES {
            let fx = dir.join("fixture").join(name);
            if !fx.exists() {
                continue;
            }
            let (x, f0p, pvp, zp) = (rd(&fx.join("x.f32")), rd(&fx.join("f0.f32")), rd(&fx.join("pv.f32")), rd(&fx.join("logits.f32")));
            let mut tr = F0V5::load(&dir).unwrap();
            let (thr, nz) = (tr.thr(), tr.logits().len());
            let t_n = x.len() / HOP;
            assert_eq!(f0p.len(), t_n);
            let (mut flips, mut f0_rel, mut pv_max, mut z_max, mut z_ref, mut voiced, mut margin) = (Vec::new(), 0f64, 0f64, 0f32, 0f32, 0usize, f64::INFINITY);
            let (mut f0_bad, mut f0_at) = (Vec::new(), 0usize);
            for t in 0..t_n {
                let o = tr.step(&x[t * HOP..(t + 1) * HOP]);
                for (a, b) in tr.logits().iter().zip(&zp[t * nz..(t + 1) * nz]) {
                    z_max = z_max.max((a - b).abs());
                    z_ref = z_ref.max(b.abs());
                }
                pv_max = pv_max.max(((1.0 - o.b as f64) - pvp[t] as f64).abs());
                margin = margin.min((pvp[t] as f64 - thr as f64).abs());
                if (o.f0 > 0.0) != (f0p[t] > 0.0) {
                    flips.push(t);
                } else if o.f0 > 0.0 {
                    voiced += 1;
                    let r = ((o.f0 - f0p[t]).abs() / f0p[t]) as f64;
                    if r > f0_rel {
                        (f0_rel, f0_at) = (r, t);
                    }
                    if r > 1e-4 {
                        f0_bad.push(t);
                    }
                }
            }
            eprintln!("{name}: frames {t_n}(有声 {voiced})・有声の判定が割れたフレーム {} {:?}・高さの相対の最大差 {f0_rel:.2e}(フレーム {f0_at})・1e-4 を超えたフレーム {} {:?}", flips.len(), &flips[..flips.len().min(8)], f0_bad.len(), &f0_bad[..f0_bad.len().min(8)]);
            eprintln!("{name}: 有声の確率の最大差 {pv_max:.2e}(確率と閾 {thr} の最小の隔たり {margin:.2e})・ロジットの最大差 {z_max:.2e}(相対 {:.2e})", z_max / z_ref);
            assert!(flips.is_empty(), "{name}: 有声の判定が {} フレームで割れた", flips.len());
            assert!(f0_bad.is_empty(), "{name}: 高さの相対の差 {f0_rel}");
            assert!(pv_max < 1e-4, "{name}: 有声の確率の差 {pv_max}");
            assert!(z_max / z_ref < 2e-3, "{name}: ロジットの差 {z_max}");
        }
    }

    /// 先読み 0: 途中から別の発話に差し替えた入力で、差し替えの前のフレームの出力が 1 bit 同じ(実音声)。
    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "モデルの試験(推論コードか書き出しを替えたときだけ): cargo test --release -p lightvc-core --features model-tests")]
    fn f0v5_no_lookahead() {
        let Some(dir) = export() else { return };
        let x = rd(&dir.join("fixture").join(NAMES[0]).join("x.f32"));
        let y = rd(&dir.join("fixture").join(NAMES[1]).join("x.f32"));
        let (t_n, t0) = (400usize.min(x.len() / HOP).min(y.len() / HOP), 200usize);
        let (mut a, mut b) = (F0V5::load(&dir).unwrap(), F0V5::load(&dir).unwrap());
        let (mut moved, mut same) = (0usize, 0usize);
        for t in 0..t_n {
            let src = if t < t0 { &x } else { &y };
            let (oa, ob) = (a.step(&x[t * HOP..(t + 1) * HOP]), b.step(&src[t * HOP..(t + 1) * HOP]));
            let eq = oa.f0.to_bits() == ob.f0.to_bits() && a.logits().iter().zip(b.logits()).all(|(p, q)| p.to_bits() == q.to_bits());
            if t < t0 {
                assert!(eq, "フレーム {t}: 後ろの差し替えで前の出力が変わった");
                same += 1;
            } else if !eq {
                moved += 1;
            }
        }
        eprintln!("先読み 0: 差し替えの前 {same} フレームは 1 bit 同じ・後ろ {moved} / {} フレームが動いた", t_n - t0);
        assert!(moved > (t_n - t0) / 2, "差し替えが出力を動かしていない(INCONCLUSIVE)");
    }

    /// 前段 v5(veto = 倍読みの拒否つき)の一致: 追跡器の読みで作った高さ・b・包絡・周期性(training/export_pfront_v5.py の fixture)と、門つき(SNV_GATE_IF0=none)の y・lf・有声。
    fn front_parity(rel: &str) {
        use crate::p_gate::Gate;
        use crate::snv_stream::to_y;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join(rel);
        if !dir.join("fixture/shapes.json").exists() {
            eprintln!("skip: {} が無い(training/export_pfront_v5.py)", dir.display());
            return;
        }
        let js = |p: PathBuf| -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap() };
        let (man, sh) = (js(dir.join("manifest.json")), js(dir.join("fixture/shapes.json")));
        let (tdir, veto) = (root.join(man["cfg"]["f0v5"].as_str().unwrap()), man["cfg"]["veto"].as_bool().unwrap());
        let mut n_veto_all = 0usize;
        for (name, info) in sh["fixtures"].as_object().unwrap() {
            let fx = dir.join("fixture").join(name);
            let (x, f0p, fvp, app, envp, perp) = (rd(&fx.join("x.f32")), rd(&fx.join("f0.f32")), rd(&fx.join("f0_voc.f32")), rd(&fx.join("ap.f32")), rd(&fx.join("env.f32")), rd(&fx.join("per.f32")));
            let (mut fr, mut tr) = (PFront::load(&dir).unwrap(), F0V5::load(&tdir).unwrap());
            let t_n = x.len() / HOP;
            let (mut flips, mut f0_bad, mut f0_rel, mut ap_max, mut env_max, mut per_max, mut n_veto, mut voiced) = (Vec::new(), Vec::new(), 0f64, 0f32, 0f32, 0f32, 0usize, 0usize);
            for t in 0..t_n {
                let blk = &x[t * HOP..(t + 1) * HOP];
                let o = tr.step(blk);
                let p = fr.process_block_v5(blk, None, o.f0, o.b, veto);
                n_veto += usize::from(p.f0.to_bits() != o.f0.to_bits());
                assert_eq!(p.f0.to_bits(), p.f0_voc.to_bits());
                ap_max = ap_max.max((p.ap - app[t]).abs());
                if (p.f0 > 0.0) != (f0p[t] > 0.0) || (f0p[t] > 0.0) != (fvp[t] > 0.0) {
                    flips.push(t);
                    continue;
                }
                if p.f0 > 0.0 {
                    voiced += 1;
                    let r = ((p.f0 - f0p[t]).abs() / f0p[t]).max((p.f0_voc - fvp[t]).abs() / fvp[t]) as f64;
                    f0_rel = f0_rel.max(r);
                    if r > 1e-4 {
                        f0_bad.push(t);
                        continue;
                    }
                }
                for k in 0..25 {
                    env_max = env_max.max((p.env[k] - envp[t * 25 + k]).abs());
                }
                for k in 0..4 {
                    per_max = per_max.max((p.per[k] - perp[t * 4 + k]).abs());
                }
            }
            let want = info["veto_frames"].as_u64().unwrap() as usize;
            n_veto_all += n_veto;
            eprintln!("{rel} {name}: frames {t_n}(有声 {voiced})・有声の割れ {} {:?}・高さの相対の最大差 {f0_rel:.2e}(1e-4 を超えたフレーム {} {:?})・拒否の掛かったフレーム Rust {n_veto} / Python {want}", flips.len(), &flips[..flips.len().min(8)], f0_bad.len(), &f0_bad[..f0_bad.len().min(8)]);
            eprintln!("{rel} {name}: b の最大差 {ap_max:.2e}・包絡の最大差 {env_max:.2e}・周期性の最大差 {per_max:.2e}(高さが一致したフレーム)");
            assert!(flips.is_empty() && f0_bad.is_empty(), "{name}: 高さと有声");
            assert_eq!(n_veto, want, "{name}: 拒否の掛かったフレーム数");
            assert!(ap_max < 1e-4 && env_max < 1e-2 && per_max < 1e-2, "{name}: b {ap_max}・包絡 {env_max}・周期性 {per_max}");
        }
        assert!(!veto || n_veto_all > 0, "拒否の掛かるフレームを含む入力が無い");
        let fx = dir.join("fixture_gate");
        let gdir = root.join(sh["gate"]["gate_export"].as_str().unwrap());
        if !fx.join("x.f32").exists() || !gdir.join("manifest.json").exists() {
            eprintln!("skip: 門つきの fixture か門の書き出しが無い");
            return;
        }
        let (x, yp, lfp, vp, f0p, stp) = (rd(&fx.join("x.f32")), rd(&fx.join("y.f32")), rd(&fx.join("lf.f32")), rd(&fx.join("v.f32")), rd(&fx.join("f0.f32")), rd(&fx.join("state.f32")));
        let (mut gt, mut fr, mut tr) = (Gate::load(&gdir).unwrap().unwrap(), PFront::load(&dir).unwrap(), F0V5::load(&tdir).unwrap());
        let (mut v_bad, mut st_bad, mut f0_rel, mut y_max, mut lf_max, mut masked, mut n_veto, mut voiced_m) = (0usize, 0usize, 0f64, 0f32, 0f32, 0usize, 0usize, 0usize);
        let mut yy = vec![0.0f32; 29];
        for t in 0..x.len() / HOP {
            let blk = &x[t * HOP..(t + 1) * HOP];
            let m = gt.step(blk).map(|m| m.to_vec());
            let o = tr.step(blk);
            let p = fr.process_block_v5(blk, m.as_deref(), o.f0, o.b, veto);
            let (v, lf) = to_y(&p, &mut yy);
            masked += usize::from(m.is_some());
            voiced_m += usize::from(m.is_some() && p.f0 > 0.0);
            n_veto += usize::from(p.f0.to_bits() != o.f0.to_bits());
            st_bad += usize::from(gt.last().1 != (stp[t] > 0.5));
            if v != vp[t] {
                v_bad += 1;
                continue;
            }
            if p.f0 > 0.0 {
                f0_rel = f0_rel.max(((p.f0 - f0p[t]).abs() / f0p[t]) as f64);
            }
            lf_max = lf_max.max((lf - lfp[t]).abs());
            for k in 0..29 {
                y_max = y_max.max((yy[k] - yp[t * 29 + k]).abs());
            }
        }
        let g = &sh["gate"];
        eprintln!("{rel} 門つき: 有声の割れ {v_bad}・門の開閉の割れ {st_bad}・高さの相対の最大差 {f0_rel:.2e}・lf の最大差 {lf_max:.2e}・y の最大差 {y_max:.2e}・重みの掛かったフレーム Rust {masked} / Python {}(うち有声 Rust {voiced_m} / Python {})・拒否 Rust {n_veto} / Python {}",
                  g["mask_frames"], g["voiced_in_mask"], g["veto_frames"]);
        assert!(v_bad == 0 && st_bad == 0 && f0_rel < 1e-4 && lf_max < 1e-4 && y_max < 1e-3, "門つきの一致");
        assert_eq!((masked as u64, voiced_m as u64, n_veto as u64), (g["mask_frames"].as_u64().unwrap(), g["voiced_in_mask"].as_u64().unwrap(), g["veto_frames"].as_u64().unwrap()));
    }

    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "モデルの試験(推論コードか書き出しを替えたときだけ): cargo test --release -p lightvc-core --features model-tests")]
    fn parity_with_python_front_v5() {
        front_parity("results/pfront_export_p138_v5");
    }

    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "モデルの試験(推論コードか書き出しを替えたときだけ): cargo test --release -p lightvc-core --features model-tests")]
    fn parity_with_python_front_v5f() {
        front_parity("results/pfront_export_p138_v5f");
    }

    /// このスレッドが CPU に載っていた時間(ms・横取りされた時間を含まない・Linux だけ)。
    fn cpu_ms() -> f64 {
        #[cfg(target_os = "linux")]
        {
            let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
            ts.tv_sec as f64 * 1e3 + ts.tv_nsec as f64 / 1e6
        }
        #[cfg(not(target_os = "linux"))]
        {
            0.0
        }
    }

    /// 追跡器 1 本の 1 ブロックあたりの時間(1 スレッド・P コアに固定・ブロックごとの分布と段の内訳)。CPU 時間 = 横取りを除いた平均(混んだ機械ではこちらを読む)。同じブロックで製品の門(p_gate::Gate::step = 網の前段の特徴 + 網 2 本・逐次)も交互に測り、機械の混み具合に依らない比を出す。
    /// 時間がかかるので明示して回す: cargo test --release -p lightvc-core profile_f0v5 -- --ignored --nocapture
    #[test]
    #[ignore]
    fn profile_f0v5() {
        use crate::prof as pf;
        let Some(dir) = export() else { return };
        crate::affinity::pin_current_to_perf();
        let gdir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/snv_p126_gate_export");
        let stat = |ms: &mut Vec<f64>| {
            let mean = ms.iter().sum::<f64>() / ms.len() as f64;
            ms.sort_by(|a, b| a.total_cmp(b));
            let q = |p: f64| ms[((ms.len() - 1) as f64 * p) as usize];
            (mean, format!("平均 {mean:.3}・最小 {:.3}・p10 {:.3}・p50 {:.3}・p95 {:.3}・p99 {:.3}・最大 {:.3} ms / ブロック", ms[0], q(0.1), q(0.5), q(0.95), q(0.99), ms[ms.len() - 1]), q(0.1), q(0.5))
        };
        for name in NAMES {
            let x = rd(&dir.join("fixture").join(name).join("x.f32"));
            let t_n = x.len() / HOP;
            let (mut ms, mut mg) = (Vec::with_capacity(5 * t_n), Vec::with_capacity(5 * t_n));
            let (mut cs, mut cg) = (0.0f64, 0.0f64);
            pf::reset();
            pf::enable(true);
            for _ in 0..5 {
                let mut tr = F0V5::load(&dir).unwrap();
                let mut gt = gdir.join("manifest.json").exists().then(|| crate::p_gate::Gate::load(&gdir).unwrap().unwrap());
                for t in 0..t_n {
                    let blk = &x[t * HOP..(t + 1) * HOP];
                    let (tm, c0) = (std::time::Instant::now(), cpu_ms());
                    std::hint::black_box(tr.step(blk));
                    cs += cpu_ms() - c0;
                    ms.push(tm.elapsed().as_secs_f64() * 1e3);
                    if let Some(g) = gt.as_mut() {
                        let (tm, c0) = (std::time::Instant::now(), cpu_ms());
                        std::hint::black_box(g.step(blk).is_some());
                        cg += cpu_ms() - c0;
                        mg.push(tm.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            pf::enable(false);
            let ns = pf::snapshot();
            let n = ms.len() as f64;
            let v = |i: usize| ns[i] as f64 / n / 1e6;
            let (mean, line, p10, p50) = stat(&mut ms);
            eprintln!("追跡器 v5({name}・1 スレッド・{} ブロック): CPU 時間の平均 {:.3} ms / ブロック・壁時計 {line}", ms.len(), cs / n);
            eprintln!("  段の平均 ms / ブロック: 網の前段の特徴 {:.3}・CMNDF {:.3}・網 {:.3}(合計の平均 {mean:.3})", v(pf::V5_FEAT), v(pf::V5_CMNDF), v(pf::V5_NET));
            if !mg.is_empty() {
                let (gm, gl, g10, g50) = stat(&mut mg);
                eprintln!("  製品の門(逐次・同じブロックで交互): CPU 時間の平均 {:.3} ms / ブロック・壁時計 {gl}", cg / n);
                eprintln!("  追跡器 / 門 の比: CPU 時間 {:.2}・壁時計の平均 {:.2}・p10 {:.2}・p50 {:.2}(門の内訳の平均: 特徴 {:.3}・門の網 {:.3}・重みの網 {:.3})", cs / cg, mean / gm, p10 / g10, p50 / g50, v(pf::GATE_FEAT), v(pf::GATE_NET), v(pf::MASK_NET));
            }
        }
    }
}
