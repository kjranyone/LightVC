//! paper_snv の製品経路(段 P・製品の既定は段 P176 の 10 ms 版 = 門の書き出し snv_p126_gate_export + 追跡器を同梱した K3G snv_p176_k3g16kv_f0_export + 出力部 snv_p176_r240y): 48 kHz・240 サンプルのブロック → 前段(p_front・定数と F0_MODE は書き出しから)→ 模型 → 出力部(rvoc・snv_p176_r240y / rvoc3hi)→ 240 サンプル。
//! 模型は書き出しの manifest の cfg.kind で選ぶ: kind なし = 製品の既定 E / C(p_model・P11)・"p30" = 研究の基準の型 snv_p30_c(p30_model)・
//! "k3g" = 研究の候補 K3G(k3g_model = p30 の型の組の平均 + 門が開いたフレームの錨・固定の窓の包絡 p_fixenv を読む組は源と登録の波形からその包絡も作る)。
//! 前段も書き出しの manifest の cfg.kind で選ぶ: kind なし = 前段 v3・"gate" = 門と重みつきの前段(p_gate・研究の形 +mask:<門>)。門は源と操作者の登録だけに掛け、目標の参照は前段 v3(snv_p1_eval.System.prep)。
//! 特徴の変換は training/train_snv_p1.to_y と snv_p1_eval.convert と同じ: Y = [(c0 − C0_SIL)/10, 包絡 1..25 / 10, 周期性 ×有声]・lf = ln(f0 / 200)・C の高さと励起は k 半音上。
//! 登録(操作者・目標の参照)は波形を同じ前段に通した特徴から(発話ごとに新しい前段)。端から端の一致検査の固定の入出力 = training/export_snv_stream.py(p30 は export_snv_p30.py・門は export_snv_gate.py・K3G は export_snv_k3g.py)。
//! アルゴリズム遅延 = ブロック HOP + rvoc の DELAY(前段と模型の先読み 0・10 ms 版は 240 + 240 = 480 サンプル = 10.0 ms)。
//! 描画器の後に出力の番(out_guard・段 P95・既定は入・足す遅延 0・模型に渡す値は変えない)を掛ける: 入力の動きが裏付けない大きさの出力を下げ、尖頭値を 1.0 の内側に収める。
//! 描画器の界面の包絡の平滑(manifest の const.env_smooth): 既定の出力部 snv_p176_r240y は平滑なし(env_smooth = 0.0)。平滑ありの書き出し(snv_p123_s 等・env_smooth = 0.25)を読むときだけ同じ重みの因果の 3 点平滑を掛ける(模型に渡す値は変えない)。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::Arc;

use anyhow::{Context, Result};

use crate::affinity::Team;
use crate::k3g_model::K3gModel;
use crate::nvoc::{DELAY, HOP, N_MEL};
use crate::out_guard::{speech_level, OutGuard, P_NOMINAL};
use crate::p_f0v5::{veto, F0V5Frame, F0V5};
use crate::p_fixenv::{FixEnv, D_ENV};
use crate::p_front::{PFrame, PFront};
use crate::p_gate::Gate;
use crate::p30_model::P30Model;
use crate::p_model::{PModel, D_A, D_Y};
use crate::prof::prof;
use crate::rvoc::{Excite, RVoc, D_COND};

const LN2_12: f32 = std::f32::consts::LN_2 / 12.0;

fn c0_sil() -> f32 {
    (1e-5f32).ln() * (N_MEL as f32).sqrt()
}

/// 前段の 1 フレーム → (Y [D_Y]・有声・lf)。
pub(crate) fn to_y(fr: &PFrame, y: &mut [f32]) -> (f32, f32) {
    let v = if fr.f0 > 0.0 { 1.0 } else { 0.0 };
    y[0] = (fr.env[0] - c0_sil()) / 10.0;
    for k in 1..25 {
        y[k] = fr.env[k] / 10.0;
    }
    for k in 0..4 {
        y[25 + k] = fr.per[k].clamp(0.0, 1.5) * v;
    }
    let lf = if v > 0.0 { (fr.f0.max(1.0) / 200.0).ln() } else { 0.0 };
    (v, lf)
}

/// 固定の窓の包絡 e と前段の y → 符号の特徴 yc [D_Y](包絡 = e を y の尺度に・周期性 = y のまま・snv_p1_eval.System.prep の yc)。
fn to_yc(e: &[f32; D_ENV], y: &[f32], yc: &mut [f32]) {
    yc[0] = (e[0] - c0_sil()) / 10.0;
    for k in 1..D_ENV {
        yc[k] = e[k] / 10.0;
    }
    yc[D_ENV..D_Y].copy_from_slice(&y[D_ENV..D_Y]);
}

/// 登録の発話の特徴(チャンネル優先): Y [D_Y][t]・固定の窓の包絡つきの yc [D_Y][t](その組のある模型だけ)・有声 [t]。
struct Utt {
    y: Vec<f32>,
    yc: Option<Vec<f32>>,
    c0_20: Option<Vec<f32>>,
    v: Vec<f32>,
    t: usize,
}

/// 模型の型(manifest の cfg.kind)。
enum Model {
    P11(Box<PModel>),
    P30(Box<P30Model>),
    K3g(Box<K3gModel>),
}

impl Model {
    fn load(dir: &Path) -> Result<Self> {
        let man: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).context("模型の manifest")?)?;
        match man["cfg"]["kind"].as_str() {
            None => Ok(Self::P11(Box::new(PModel::load(dir)?))),
            Some("p30") => Ok(Self::P30(Box::new(P30Model::load(dir)?))),
            Some("k3g") => Ok(Self::K3g(Box::new(K3gModel::load(dir)?))),
            Some(k) => anyhow::bail!("{}: 未知の模型の型 {k}", dir.display()),
        }
    }

    fn enable_parallel(&mut self, n: usize) {
        match self {
            Self::P11(m) => m.enable_parallel(n),
            Self::P30(m) => m.enable_parallel(n),
            Self::K3g(m) => m.enable_parallel(n),
        }
    }

    fn fixenv(&self) -> Option<FixEnv> {
        match self {
            Self::K3g(m) => m.fixenv(),
            _ => None,
        }
    }

    fn fix20(&self) -> Option<FixEnv> {
        match self {
            Self::K3g(m) => m.fix20(),
            _ => None,
        }
    }

    fn enroll_operator(&mut self, u: &Utt) {
        match self {
            Self::P11(m) => {
                m.enroll_operator(&u.y, &u.v, u.t);
            }
            Self::P30(m) => m.enroll_operator(&u.y, &u.v, u.t),
            Self::K3g(m) => m.enroll_operator(&u.y, u.yc.as_deref(), u.c0_20.as_deref(), &u.v, u.t),
        }
    }

    fn enroll_target(&mut self, u: &Utt) {
        match self {
            Self::P11(m) => {
                m.enroll_target(&u.y, &u.v, u.t);
            }
            Self::P30(m) => {
                m.enroll_target(&u.y, &u.v, u.t);
            }
            Self::K3g(m) => {
                m.enroll_target(&u.y, u.yc.as_deref(), &u.v, u.t);
            }
        }
    }

    /// yc = 固定の窓の包絡つきの符号の特徴・open = 門が開いているフレーム(どちらも K3G だけが読む)。
    #[allow(clippy::too_many_arguments)]
    fn step(&mut self, y: &[f32], yc: Option<&[f32]>, c0_20: Option<f32>, v: f32, lf: f32, open: bool, gate_p: f64, a_out: &mut [f32], y_out: &mut [f32]) {
        match self {
            Self::P11(m) => m.step(y, v, lf, a_out, y_out),
            Self::P30(m) => m.step(y, v, lf, a_out, y_out),
            Self::K3g(m) => m.step(y, yc, c0_20, v, lf, open, gate_p, a_out, y_out),
        }
    }
}

/// 描画器の側(模型の出力 Y → 包絡の平滑 → 励起 → 描画器 → 出力の番)。オフラインの流れ作業では模型と別のスレッドで回す。
struct Render {
    exc: Excite,
    voc: RVoc,
    cond: Vec<f32>,
    e: Vec<f32>,
    noise: Option<(Vec<f32>, usize)>,
    copy: bool,
    guard: Option<OutGuard>,
    esm: f32,
    esm_on: bool,
    eh: Option<[[f32; D_ENV]; 2]>,
    ek: Option<([f32; 4], [[f32; D_ENV]; 3])>,
    ek0: Option<([f32; 4], [f32; 3])>,
    e1e: Option<(f32, f32, Option<f32>)>,
    c0x: Option<(f32, Option<(f32, f32)>)>,
    /// 描画器の時刻規約(段 P177・manifest の const.sync_f0): 平滑した包絡の重心 t−1 に高さ・有声・周期性を揃えて学んだ描画器には、それらをフレーム 1 つ遅らせて渡す。
    sync: Option<Option<(f32, f32, f32, [f32; 4])>>,
    /// 半フレームの規約(段 P176 step d・manifest の const.half): 包絡を t−1 と t の 2 点で平均し、高さ(幾何平均・片方だけ有声ならその値)と周期性(2 点の平均)も t−0.5 に揃えて渡す。
    half: Option<Option<([f32; D_ENV], f32, [f32; 4])>>,
}

impl Render {
    /// 1 ブロック: 入力 x・前段のフレーム fr・源の Y・模型の出力 Y(写しの描画では書き換える)・有声・C に渡した高さ lfk・半音 k → out [HOP]。
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, x: &[f32], fr: &PFrame, y: &[f32], yo: &mut [f32], v: f32, lfk: f32, k: f32, out: &mut [f32]) {
        let (f0_r, v_r, lfk_r) = if self.copy {
            yo[..D_ENV].copy_from_slice(&y[..D_ENV]);
            let vv = if fr.f0_voc > 0.0 { 1.0 } else { 0.0 };
            for j in 0..4 {
                yo[D_ENV + j] = fr.per[j].clamp(0.0, 1.5) * vv;
            }
            let lfv = if vv > 0.0 { (fr.f0_voc.max(1.0) / 200.0).ln() } else { 0.0 };
            (fr.f0_voc, vv, lfv + k * LN2_12 * vv)
        } else {
            (fr.f0, v, lfk)
        };
        self.cond[..D_ENV].copy_from_slice(&yo[..D_ENV]);
        let mut hv: Option<(f32, [f32; 4])> = None;
        if let Some(st) = self.half.as_mut() {
            let cur_e: [f32; D_ENV] = std::array::from_fn(|j| yo[j]);
            let cur_p = [yo[25], yo[26], yo[27], yo[28]];
            let (pe, pf, pp) = st.replace((cur_e, f0_r, cur_p)).unwrap_or((cur_e, f0_r, cur_p));
            for j in 0..D_ENV {
                self.cond[j] = 0.5 * (pe[j] + cur_e[j]);
            }
            let fh = if pf > 0.0 && f0_r > 0.0 { (pf * f0_r).sqrt() } else if f0_r > 0.0 { f0_r } else { pf };
            hv = Some((fh, std::array::from_fn(|j| 0.5 * (pp[j] + cur_p[j]))));
        } else if let Some((w, h)) = self.ek.as_mut() {
            let cur: [f32; D_ENV] = std::array::from_fn(|j| yo[j]);
            for j in 0..D_ENV {
                self.cond[j] = w[0] * cur[j] + w[1] * h[2][j] + w[2] * h[1][j] + w[3] * h[0][j];
            }
            *h = [h[1], h[2], cur];
        } else if self.esm_on && self.esm > 0.0 {
            let cur: [f32; D_ENV] = std::array::from_fn(|j| yo[j]);
            let [e2, e1] = self.eh.unwrap_or([cur; 2]);
            for j in 0..D_ENV {
                self.cond[j] = self.esm * e2[j] + (1.0 - 2.0 * self.esm) * e1[j] + self.esm * cur[j];
            }
            self.eh = Some([e1, cur]);
        }
        if let Some((b, st)) = self.c0x.as_mut() {
            let (lo, ls) = st.unwrap_or((yo[0], y[0]));
            let (lo, ls) = (lo + *b * (yo[0] - lo), ls + *b * (y[0] - ls));
            self.cond[0] = lo + y[0] - ls;
            *st = Some((lo, ls));
        }
        if let Some((a0, th, st)) = self.e1e.as_mut() {
            let cur = yo[0];
            let prev = st.unwrap_or(cur);
            let d = cur - prev;
            let o = prev + (*a0 + d.abs() / *th).min(1.0) * d;
            self.cond[0] = o;
            *st = Some(o);
        }
        if let Some((w, h)) = self.ek0.as_mut() {
            let cur = yo[0];
            self.cond[0] = w[0] * cur + w[1] * h[2] + w[2] * h[1] + w[3] * h[0];
            *h = [h[1], h[2], cur];
        }
        let cur = match hv {
            Some((fh, ph)) => {
                let vh = if fh > 0.0 { 1.0 } else { 0.0 };
                (fh, vh, if fh > 0.0 { (fh.max(1.0) / 200.0).ln() + k * LN2_12 } else { 0.0 }, ph)
            }
            None => (f0_r, v_r, lfk_r, [yo[25], yo[26], yo[27], yo[28]]),
        };
        let (f0_r, v_r, lfk_r, per_r) = match self.sync.as_mut() {
            Some(prev) => prev.replace(cur).unwrap_or(cur),
            None => cur,
        };
        self.cond[25] = lfk_r;
        self.cond[26] = v_r;
        for j in 0..4 {
            self.cond[27 + j] = per_r[j].clamp(0.0, 1.5) * v_r;
        }
        let f0k = if f0_r > 0.0 { f0_r * (k / 12.0).exp2() } else { 0.0 };
        prof!(EXC, self.exc.block(f0k, &mut self.e));
        if let Some((nz, i)) = self.noise.as_mut() {
            self.e[HOP..].copy_from_slice(&nz[*i..*i + HOP]);
            *i += HOP;
        }
        prof!(VOC, self.voc.process_block(&self.cond, &self.e, out));
        if let Some(g) = self.guard.as_mut() {
            g.process(x, out);
        }
    }
}

/// 前段 v5(選んだときだけ・p_f0v5): 追跡器・倍読みの拒否・門と並べる組(rank 0 = 門・1 = 追跡器・2 = 拒否に使う v4 の読み)。
struct V5 {
    fresh: F0V5,
    veto: bool,
    trk: F0V5,
    team: Option<Team>,
}

/// 門・追跡器・v4 の読みを別のスレッドで並べるときの生のポインタ(互いに素な状態と出力・Team::run の前後で同期)。
struct V5Job(*mut Gate, *mut F0V5, *mut PFront, *const f32, *mut F0V5Frame, *mut f32);

unsafe impl Sync for V5Job {}

impl V5Job {
    unsafe fn run(&self, r: usize) {
        unsafe {
            let x = std::slice::from_raw_parts(self.3, HOP);
            match r {
                0 => {
                    (*self.0).step(x);
                }
                1 => *self.4 = (*self.1).step(x),
                _ => {
                    (*self.2).push(x);
                    *self.5 = (*self.2).track_voc();
                }
            }
        }
    }
}

impl V5 {
    fn team(veto: bool, par: usize) -> Option<Team> {
        (par >= 4).then(|| Team::new(2 + usize::from(veto)))
    }

    /// 門と前段の 1 ブロック(門のある前段で組があれば、門・追跡器・v4 の読みを並べる・出力は逐次と 1 bit 同じ)。
    fn block(&mut self, gate: Option<&mut Gate>, front: &mut PFront, x: &[f32]) -> PFrame {
        match (self.team.as_ref(), gate) {
            (Some(team), Some(g)) => {
                let (mut tf, mut fv) = (F0V5Frame { f0: 0.0, b: 1.0 }, 0.0f32);
                let job = V5Job(g, &mut self.trk, front, x.as_ptr(), &mut tf, &mut fv);
                prof!(GATE, team.run(&|r| unsafe { job.run(r) }));
                prof!(FRONT, {
                    let f = if self.veto {
                        veto(tf.f0, fv)
                    } else {
                        front.push(x);
                        tf.f0
                    };
                    front.close(f, tf.b, g.mask())
                })
            }
            (_, gate) => {
                let m = prof!(GATE, gate.and_then(|g| g.step(x)));
                prof!(FRONT, {
                    let tf = self.trk.step(x);
                    front.process_block_v5(x, m, tf.f0, tf.b, self.veto)
                })
            }
        }
    }
}

/// 登録の発話を前段に通す道具(前段の書き出し・固定の窓の包絡の初めの状態)。スレッドをまたいで共有する。
#[derive(Clone, Copy)]
struct Prep<'a> {
    front_dir: &'a Path,
    target_v4: bool,
    v5: Option<(&'a F0V5, bool)>,
    fix: Option<&'a FixEnv>,
    fix20: Option<&'a FixEnv>,
}

/// 流れ作業で 1 度に渡すフレームの数。
const CHUNK: usize = 32;
/// 流れ作業の段のあいだに貯める束の数。
const DEPTH: usize = 8;
/// 前段の窓だけで決まる部分を並べるスレッドの数(門ありの登録の解析・それ以外 = 目標の参照の解析とファイル変換の前段)。
const FRONT_WORKERS_GATED: usize = 4;
const FRONT_WORKERS: usize = 2;

impl Prep<'_> {
    /// 発話の波形(48 kHz)を新しい前段(gated = 門も新しく通す)に通した特徴。固定の窓の包絡は門に依らず元の波形から(発話ごとに新しい流し)。
    /// 門は別のスレッドで先に回し、重みを束で前段へ渡す(どちらも同じ順に同じ計算 = 1 スレッドと 1 bit 同じ)。done に通したフレーム数を足す。
    fn analyze(self, pcm: &[f32], gated: bool, done: Option<&AtomicUsize>) -> Result<Utt> {
        let mut fr = if gated || self.target_v4 || self.v5.is_some() { PFront::load(self.front_dir)? } else { PFront::load_plain(self.front_dir)? };
        let gt = if gated { Gate::load(self.front_dir)? } else { None };
        let mut fx = self.fix.map(FixEnv::fresh);
        let mut fx20 = if gated { self.fix20.map(FixEnv::fresh) } else { None };
        let t = pcm.len() / HOP;
        let (mut y, mut v) = (vec![0.0f32; D_Y * t], vec![0.0f32; t]);
        let mut yc = fx.as_ref().map(|_| vec![0.0f32; D_Y * t]);
        let mut c0_20 = fx20.as_ref().map(|_| vec![0.0f32; t]);
        let (mut yy, mut yk) = (vec![0.0f32; D_Y], vec![0.0f32; D_Y]);
        let cs = c0_sil();
        let blk = |tt: usize| &pcm[tt * HOP..(tt + 1) * HOP];
        std::thread::scope(|sc| {
            let (tx, rx) = sync_channel::<Vec<(Option<Vec<f64>>, Option<Vec<f64>>)>>(DEPTH);
            let has_gate = gt.is_some();
            if let Some(mut g) = gt {
                sc.spawn(move || {
                    crate::affinity::pin_current_for_batch();
                    for c0 in (0..t).step_by(CHUNK) {
                        let ms = (c0..(c0 + CHUNK).min(t)).map(|tt| (g.step(blk(tt)).map(<[f64]>::to_vec), g.cmask().map(<[f64]>::to_vec))).collect();
                        if tx.send(ms).is_err() {
                            return;
                        }
                    }
                });
            } else {
                drop(tx);
            }
            let (ttx, trx) = sync_channel::<Vec<F0V5Frame>>(DEPTH);
            if let Some((t5, _)) = self.v5 {
                let mut tr = t5.clone();
                sc.spawn(move || {
                    crate::affinity::pin_current_for_batch();
                    for c0 in (0..t).step_by(CHUNK) {
                        let fs = (c0..(c0 + CHUNK).min(t)).map(|tt| tr.step(blk(tt))).collect();
                        if ttx.send(fs).is_err() {
                            return;
                        }
                    }
                });
            } else {
                drop(ttx);
            }
            let (mut masks, mut trks) = (rx.into_iter(), trx.into_iter());
            let workers = if gated { FRONT_WORKERS_GATED } else { FRONT_WORKERS };
            for c0 in (0..t).step_by(CHUNK) {
                let end = (c0 + CHUNK).min(t);
                let ms = if has_gate { masks.next().expect("門の重み") } else { vec![(None, None); end - c0] };
                let mr: Vec<Option<&[f64]>> = ms.iter().map(|m| m.0.as_deref()).collect();
                let x = &pcm[c0 * HOP..end * HOP];
                let frs = match self.v5 {
                    Some((_, veto)) => fr.process_chunk_v5(x, &mr, &trks.next().expect("追跡器の読み"), veto, workers),
                    None => fr.process_chunk(x, &mr, workers),
                };
                for (tt, f) in (c0..end).zip(&frs) {
                    let b = blk(tt);
                    v[tt] = to_y(f, &mut yy).0;
                    for c in 0..D_Y {
                        y[c * t + tt] = yy[c];
                    }
                    if let (Some(fx), Some(yc)) = (fx.as_mut(), yc.as_mut()) {
                        to_yc(&fx.step_g(b, ms[tt - c0].1.as_deref()), &yy, &mut yk);
                        for c in 0..D_Y {
                            yc[c * t + tt] = yk[c];
                        }
                    }
                    if let (Some(fx20), Some(c20)) = (fx20.as_mut(), c0_20.as_mut()) {
                        c20[tt] = (fx20.step(b)[0] - cs) / 10.0;
                    }
                }
                if let Some(d) = done {
                    d.fetch_add(end - c0, Ordering::Relaxed);
                }
            }
        });
        Ok(Utt { y, yc, c0_20, v, t })
    }

    /// 操作者(門あり)と目標の参照(門なし)の全ての発話を並べて前段に通す(発話ごとに 1 スレッド・結果は発話の順)。
    fn analyze_all(self, operator: &[&[f32]], target: &[&[f32]], done: Option<&AtomicUsize>) -> Result<(Vec<Utt>, Vec<Utt>)> {
        std::thread::scope(|sc| {
            let run = move |u: &'_ [f32], gated: bool| {
                crate::affinity::pin_current_for_batch();
                self.analyze(u, gated, done)
            };
            let ho: Vec<_> = operator.iter().map(|u| sc.spawn(move || run(u, true))).collect();
            let ht: Vec<_> = target.iter().map(|u| sc.spawn(move || run(u, false))).collect();
            let join = |hs: Vec<std::thread::ScopedJoinHandle<'_, Result<Utt>>>| hs.into_iter().map(|h| h.join().expect("前段の解析")).collect::<Result<Vec<_>>>();
            Ok((join(ho)?, join(ht)?))
        })
    }
}

/// オフラインの流れ作業で前段から模型と描画器へ渡す 1 フレーム。
struct Feat {
    fr: PFrame,
    y: [f32; D_Y],
    yc: [f32; D_Y],
    c0_20: Option<f32>,
    v: f32,
    lfk: f32,
    open: bool,
    gate_p: f64,
}

pub struct SnvStream {
    front_dir: PathBuf,
    v5: Option<V5>,
    model_f0: Option<String>,
    par: usize,
    target_v4: bool,
    front: PFront,
    gate: Option<Gate>,
    fix: Option<FixEnv>,
    fix20: Option<FixEnv>,
    model: Model,
    r: Render,
    voc_delay: usize,
    k: f32,
    y: Vec<f32>,
    yc: Vec<f32>,
    a: Vec<f32>,
    yo: Vec<f32>,
    prog: [f32; 2],
}

impl SnvStream {
    pub const BLOCK: usize = HOP;
    pub const LATENCY_SAMPLES: usize = HOP + HOP;
    /// 選べる固定の半音の範囲。
    pub const SEMITONES_MIN: f32 = -12.0;
    pub const SEMITONES_MAX: f32 = 12.0;

    pub fn load(front: &Path, model: &Path, voc: &Path) -> Result<Self> {
        let man: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(voc.join("manifest.json")).context("rvoc の manifest")?)?;
        let c = &man["const"];
        let num = |k: &str| c[k].as_f64().with_context(|| format!("const {k}"));
        let esm = c["env_smooth"].as_f64().unwrap_or(0.0) as f32;
        let sync = c.get("sync_f0").and_then(|v| v.as_bool()).unwrap_or(false);
        let half = c.get("half").and_then(|v| v.as_bool()).unwrap_or(false);
        anyhow::ensure!(!(half && esm > 0.0), "半フレームの規約の描画器は 3 点の平滑と組まない");
        let voc_delay = c.get("DELAY").and_then(|v| v.as_u64()).unwrap_or(DELAY as u64) as usize;
        let exc = Excite::new(num("H_MAX")? as f32, num("H_ROLL")? as f32, num("K_MAX")? as usize, 1);
        let m_man: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(model.join("manifest.json")).context("model の manifest")?)?;
        let target_v4 = m_man.get("cfg").and_then(|g| g.get("target_v4")).and_then(|v| v.as_bool()).unwrap_or(false);
        let model_f0 = m_man.get("cfg").and_then(|g| g.get("f0")).and_then(|v| v.as_str()).map(str::to_string);
        let front_p = PFront::load(front)?;
        let v5 = match (model_f0.as_deref(), F0V5::load_bundled(model)?) {
            (Some(k @ ("v5" | "v5_veto")), Some(t)) => {
                anyhow::ensure!(k == "v5" || front_p.is_v4(), "倍読みの拒否は v4_dual の前段が要る");
                Some(V5 { fresh: t.clone(), veto: k == "v5_veto", trk: t, team: None })
            }
            _ => None,
        };
        let model = Model::load(model)?;
        let gate = Gate::load(front)?;
        let (mut fix, fix20) = (model.fixenv(), model.fix20());
        if let (Some(f), true) = (fix.as_mut(), gate.as_ref().is_some_and(|g| g.cmask().is_some())) {
            f.enable_gain()?;
        }
        let r = Render {
            exc, voc: RVoc::load(voc)?, cond: vec![0.0; D_COND], e: vec![0.0; 2 * HOP], noise: None, copy: false, guard: Some(OutGuard::default()), esm, esm_on: true, eh: None, ek: None, ek0: None, e1e: None, c0x: None,
            sync: if sync { Some(None) } else { None },
            half: if half { Some(None) } else { None },
        };
        Ok(Self {
            front_dir: front.to_path_buf(), v5, model_f0, par: 0, target_v4, front: front_p, gate, fix, fix20, model, r, voc_delay, k: 0.0,
            y: vec![0.0; D_Y], yc: vec![0.0; D_Y], a: vec![0.0; D_A], yo: vec![0.0; D_Y], prog: [P_NOMINAL; 2],
        })
    }

    pub fn latency_samples(&self) -> usize {
        HOP + self.voc_delay
    }

    /// 模型の網(P11 = E / C・p30 = C)を n スレッドに分け(n = 1・2・4・K3G は組を min(n, 組の数) スレッドに分ける)、描画器の最も重い残差ブロックをワーカーへ移す。
    pub fn enable_parallel(&mut self, n: usize) {
        self.par = n;
        if let Some(v) = self.v5.as_mut() {
            v.team = V5::team(v.veto, n);
        }
        self.model.enable_parallel(n);
        self.r.voc.enable_parallel();
        if let (true, Some(g)) = (n >= 2, self.gate.as_mut()) {
            g.enable_parallel();
        }
    }

    /// 模型が学んだ高さの追跡(manifest の cfg.f0・無ければ書き出しの前段のまま = None)。Some("v5") / Some("v5_veto") の模型は、追跡器の同梱(cfg.f0v5_net)が無ければ enable_f0v5 を選ばないと登録を断る。
    pub fn model_f0(&self) -> Option<&str> {
        self.model_f0.as_deref()
    }

    /// 前段 v5 を別の書き出しから選ぶ(模型の書き出しに追跡器が同梱されていれば load が manifest の cfg.f0 どおりに自動で選ぶので呼ばなくてよい・呼べば差し替える):
    /// dir = 追跡器の書き出し(training/export_snv_f0v5.py)・veto = 倍読みの拒否(v4_dual の前段が要る)。
    /// 源・操作者の登録・目標の参照の全ての高さと有声が追跡器の読みになり、門が開いても myin に替えない。登録の前に呼ぶ。4 並列以上では追跡器(と拒否の v4 の読み)を門と並べる。
    pub fn enable_f0v5(&mut self, dir: &Path, veto: bool) -> Result<()> {
        anyhow::ensure!(!veto || self.front.is_v4(), "倍読みの拒否は v4_dual の前段が要る");
        let t = F0V5::load(dir)?;
        self.v5 = Some(V5 { fresh: t.clone(), veto, trk: t, team: V5::team(veto, self.par) });
        Ok(())
    }

    /// 高さの追跡("front" = 書き出しの前段のまま・"v5" = 追跡器・"v5_veto" = 追跡器 + 倍読みの拒否)。
    pub fn f0_kind(&self) -> &'static str {
        match &self.v5 {
            None => "front",
            Some(v) if v.veto => "v5_veto",
            Some(_) => "v5",
        }
    }

    /// 模型の型("p11" = 製品の既定・"p30" = snv_p30_c・"k3g" = K3G)。
    pub fn model_kind(&self) -> &'static str {
        match self.model {
            Model::P11(_) => "p11",
            Model::P30(_) => "p30",
            Model::K3g(_) => "k3g",
        }
    }

    /// 前段の型("v3" = 製品の既定・"gate" = 門と重みつき)。
    pub fn front_kind(&self) -> &'static str {
        if self.gate.is_some() { "gate" } else { "v3" }
    }

    /// 直前のブロックで門が開いていたか(門の無い前段は false)。
    pub fn gate_open(&self) -> bool {
        self.gate.as_ref().is_some_and(|g| g.last().1)
    }

    /// 固定の半音(利用者が決める・SEMITONES_MIN〜SEMITONES_MAX に収める)。
    pub fn set_semitones(&mut self, k: f32) {
        self.k = k.clamp(Self::SEMITONES_MIN, Self::SEMITONES_MAX);
    }

    fn prep(&self) -> Result<Prep<'_>> {
        if let Some(k) = &self.model_f0 {
            anyhow::ensure!(self.f0_kind() == k, "模型は前段 {k} の読みで学んだ(manifest の cfg.f0): 登録の前に enable_f0v5 で選ぶ(今は {})", self.f0_kind());
        }
        Ok(Prep { front_dir: &self.front_dir, target_v4: self.target_v4, v5: self.v5.as_ref().map(|v| (&v.fresh, v.veto)), fix: self.fix.as_ref(), fix20: self.fix20.as_ref() })
    }

    fn concat(parts: &[Utt]) -> Utt {
        let t: usize = parts.iter().map(|p| p.t).sum();
        let cat = |f: &dyn Fn(&Utt) -> &[f32]| {
            let mut y = vec![0.0f32; D_Y * t];
            let mut o = 0;
            for p in parts {
                for c in 0..D_Y {
                    y[c * t + o..c * t + o + p.t].copy_from_slice(&f(p)[c * p.t..(c + 1) * p.t]);
                }
                o += p.t;
            }
            y
        };
        let yc = parts.iter().all(|p| p.yc.is_some()).then(|| cat(&|p| p.yc.as_deref().unwrap_or(&[])));
        let c0_20 = parts.iter().all(|p| p.c0_20.is_some()).then(|| parts.iter().flat_map(|p| p.c0_20.as_deref().unwrap_or(&[]).iter().copied()).collect());
        Utt { y: cat(&|p| &p.y), yc, c0_20, v: parts.iter().flat_map(|p| p.v.iter().copied()).collect(), t }
    }

    fn set_operator(&mut self, parts: &[Utt], utts: &[&[f32]]) {
        self.model.enroll_operator(&Self::concat(parts));
        self.prog[0] = speech_level(utts, HOP);
        self.reset_guard();
    }

    fn set_target(&mut self, parts: &[Utt], utts: &[&[f32]]) {
        self.model.enroll_target(&Self::concat(parts));
        self.prog[1] = speech_level(utts, HOP);
        self.reset_guard();
    }

    /// 操作者の登録(発話の波形の組・48 kHz・門のある前段なら門も通す)。
    pub fn enroll_operator(&mut self, utts: &[&[f32]]) -> Result<()> {
        let (parts, _) = self.prep()?.analyze_all(utts, &[], None)?;
        self.set_operator(&parts, utts);
        Ok(())
    }

    /// 目標の参照(発話の波形の組・48 kHz・前段 v3 のまま)。
    pub fn enroll_target(&mut self, utts: &[&[f32]]) -> Result<()> {
        let (_, parts) = self.prep()?.analyze_all(&[], utts, None)?;
        self.set_target(&parts, utts);
        Ok(())
    }

    /// 操作者の登録と目標の参照をまとめて(全ての発話の前段を並べて通す・enroll_operator → enroll_target と 1 bit 同じ)。
    /// done に前段を通したフレーム数を足す(全体 = enroll_frames)。
    pub fn enroll(&mut self, operator: &[&[f32]], target: &[&[f32]], done: Option<&AtomicUsize>) -> Result<()> {
        let (ops, tgs) = self.prep()?.analyze_all(operator, target, done)?;
        self.set_operator(&ops, operator);
        self.set_target(&tgs, target);
        Ok(())
    }

    /// enroll の done が数えるフレームの全体。
    pub fn enroll_frames(operator: &[&[f32]], target: &[&[f32]]) -> usize {
        operator.iter().chain(target).map(|u| u.len() / HOP).sum()
    }

    /// 出力の番(out_guard・既定は入)。切ると出力は描画器の波形そのまま(PyTorch との一致検査はこちら)。
    pub fn set_guard(&mut self, on: bool) {
        self.r.guard = on.then(|| OutGuard::new(self.prog[0], self.prog[1]));
    }

    /// 描画器の界面の包絡の平滑(既定は入・描画器の manifest の const.env_smooth = w・包絡の 25 行にフレーム t−2・t−1・t の重み w・1 − 2w・w = snv_p1_eval.smooth_env)を入れる・切る。切るのは、平滑なしで書いた古い fixture との一致検査だけ。
    pub fn set_env_smooth(&mut self, on: bool) {
        self.r.esm_on = on;
        self.r.eh = None;
    }

    /// 描画器の時刻規約(段 P177): 高さ・有声・周期性をフレーム 1 つ遅らせて渡すか(既定 = 描画器の manifest の const.sync_f0)。
    pub fn set_f0_sync(&mut self, on: bool) {
        self.r.sync = on.then_some(None);
    }

    pub fn f0_sync(&self) -> bool {
        self.r.sync.is_some()
    }

    /// 描画器の manifest の包絡の平滑の重み w(0 = 平滑なしで学習した描画器)。
    /// 診断(段 P96): 界面の平滑をフレーム t・t−1・t−2・t−3 の重みで差し替える。製品の経路は使わない。
    pub fn set_env_kernel(&mut self, w: Option<[f32; 4]>) {
        self.r.ek = w.map(|w| (w, [[0.0; D_ENV]; 3]));
    }

    /// 診断(段 P97 step d): 包絡の 0 行目(音量 c0)だけ、界面の平滑を別の重み(t・t−1・t−2・t−3)に差し替える。製品の経路は使わない。
    pub fn set_env_kernel0(&mut self, w: Option<[f32; 4]>) {
        self.r.ek0 = w.map(|w| (w, [0.0; 3]));
    }

    /// 診断(段 P97 step e): 包絡の 0 行目(音量 c0)だけ、動きの大きさに応じる 1 次の平滑(係数 = min(1, a0 + |差| / θ))に差し替える。製品の経路は使わない。
    pub fn set_env_adaptive0(&mut self, p: Option<(f32, f32)>) {
        self.r.e1e = p.map(|(a0, th)| (a0, th, None));
    }

    /// 診断(段 P97 step f): 描画器へ渡す音量 c0 = 模型の出力の c0 の遅い成分(時定数 tau フレームの 1 次の走行平均)+ 源の c0 の速い成分(源の c0 − その走行平均)。製品の経路は使わない。
    pub fn set_c0_from_source(&mut self, tau: Option<f32>) {
        self.r.c0x = tau.map(|t| (1.0 - (-1.0 / t).exp(), None));
    }

    pub fn env_smooth(&self) -> f32 {
        self.r.esm
    }

    fn reset_guard(&mut self) {
        if let Some(g) = self.r.guard.as_mut() {
            g.set_program(self.prog[0], self.prog[1]);
        }
    }

    /// 直前のブロックの出力の番の値(OutGuard::last・番が切なら None)。
    pub fn last_guard(&self) -> Option<[f32; 5]> {
        self.r.guard.as_ref().map(OutGuard::last)
    }

    /// 励起の雑音を外から与える(一致検査だけ・[n] を順に使う)。
    pub fn set_noise_fixture(&mut self, v: Vec<f32>) {
        self.r.noise = Some((v, 0));
    }

    /// 入力 [HOP] → 出力 [HOP](未来の入力を見ない)。出力 RVoc の時間 = 入力 − DELAY。
    pub fn process_block(&mut self, x: &[f32], out: &mut [f32]) {
        prof!(TOTAL, self.block(x, out))
    }

    fn block(&mut self, x: &[f32], out: &mut [f32]) {
        let fr = match self.v5.as_mut() {
            None => {
                let m = prof!(GATE, self.gate.as_mut().and_then(|g| g.step(x)));
                prof!(FRONT, self.front.process_block_masked(x, m))
            }
            Some(v) => v.block(self.gate.as_mut(), &mut self.front, x),
        };
        let open = self.gate_open();
        let gate_p = self.gate.as_ref().map_or(0.0, Gate::last_prob);
        let (v, lf) = to_y(&fr, &mut self.y);
        let lfk = lf + self.k * LN2_12 * v;
        if let Some(f) = self.fix.as_mut() {
            let mc = self.gate.as_ref().and_then(Gate::cmask);
            prof!(FIXENV, to_yc(&f.step_g(x, mc), &self.y, &mut self.yc));
        }
        let c0_20 = self.fix20.as_mut().map(|f| (f.step(x)[0] - c0_sil()) / 10.0);
        let yc = self.fix.is_some().then_some(self.yc.as_slice());
        prof!(MODEL, self.model.step(&self.y, yc, c0_20, v, lfk, open, gate_p, &mut self.a, &mut self.yo));
        self.r.run(x, &fr, &self.y, &mut self.yo, v, lfk, self.k, out);
    }

    /// offline の done が数えるフレーム(ブロック)の全体(入力 len サンプル + 経路の遅れ)。
    pub fn offline_frames(&self, len: usize) -> usize {
        (len + self.latency_samples()).div_ceil(HOP)
    }

    /// ファイル変換: 入力の全体 → 入力と時刻を揃えた出力(長さ = x.len()・経路の遅れの分は後ろに無音を足して流し、頭を落とす)。
    /// process_block を順に回すのと 1 bit 同じ。K3G は 門 → 前段 → 組(組ごとに 1 スレッド)→ 平均と描画器 を別々のスレッドで流れ作業にする
    /// (段が互いに未来を見ないので、1 ブロックの時間 = 段の和ではなく最も重い段)。done に出したフレーム数を入れ(全体 = offline_frames)、cancel が立てば None。
    pub fn offline(&mut self, x: &[f32], done: &AtomicUsize, cancel: &AtomicBool) -> Option<Vec<f32>> {
        let lat = self.latency_samples();
        let n = self.offline_frames(x.len());
        let mut xin = x.to_vec();
        xin.resize(n * HOP, 0.0);
        let mut y = vec![0f32; n * HOP];
        let ok = if matches!(self.model, Model::K3g(_)) {
            self.pipeline(&xin, &mut y, done, cancel)
        } else {
            let mut ok = true;
            for (t, (xi, yi)) in xin.as_chunks::<HOP>().0.iter().zip(y.as_chunks_mut::<HOP>().0.iter_mut()).enumerate() {
                if t % CHUNK == 0 {
                    if cancel.load(Ordering::Relaxed) {
                        ok = false;
                        break;
                    }
                    done.store(t, Ordering::Relaxed);
                }
                self.process_block(xi, yi);
            }
            ok
        };
        if !ok {
            return None;
        }
        done.store(n, Ordering::Relaxed);
        y.drain(..lat);
        y.truncate(x.len());
        Some(y)
    }

    fn pipeline(&mut self, xin: &[f32], out: &mut [f32], done: &AtomicUsize, cancel: &AtomicBool) -> bool {
        let n = xin.len() / HOP;
        let k = self.k;
        let Self { gate, front, fix, fix20, model, r, v5, .. } = self;
        let Model::K3g(km) = model else { unreachable!("流れ作業は K3G だけ") };
        let has_fix = fix.is_some();
        let (members, mut mixer) = km.split();
        let blk = |t: usize| &xin[t * HOP..(t + 1) * HOP];
        crate::affinity::pin_current_for_batch();
        std::thread::scope(|sc| {
            let (gtx, grx) = sync_channel::<Vec<(Option<Vec<f64>>, bool, f64, Option<Vec<f64>>)>>(DEPTH);
            let mut gate = gate.as_mut();
            sc.spawn(move || {
                crate::affinity::pin_current_for_batch();
                for c0 in (0..n).step_by(CHUNK) {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let gs = (c0..(c0 + CHUNK).min(n))
                        .map(|t| match gate.as_deref_mut() {
                            Some(g) => {
                                let m = g.step(blk(t)).map(<[f64]>::to_vec);
                                (m, g.last().1, g.last_prob(), g.cmask().map(<[f64]>::to_vec))
                            }
                            None => (None, false, 0.0, None),
                        })
                        .collect();
                    if gtx.send(gs).is_err() {
                        return;
                    }
                }
            });
            let (ttx, trx) = sync_channel::<Vec<F0V5Frame>>(DEPTH);
            let veto = v5.as_ref().map(|v| v.veto);
            match v5.as_mut() {
                Some(v) => {
                    let tr = &mut v.trk;
                    sc.spawn(move || {
                        crate::affinity::pin_current_for_batch();
                        for c0 in (0..n).step_by(CHUNK) {
                            if cancel.load(Ordering::Relaxed) {
                                return;
                            }
                            let fs = (c0..(c0 + CHUNK).min(n)).map(|t| tr.step(blk(t))).collect();
                            if ttx.send(fs).is_err() {
                                return;
                            }
                        }
                    });
                }
                None => drop(ttx),
            }
            let (ftxs, mut frxs): (Vec<_>, Vec<_>) = (0..=members.len()).map(|_| sync_channel::<Arc<Vec<Feat>>>(DEPTH)).unzip();
            sc.spawn(move || {
                crate::affinity::pin_current_for_batch();
                let mut t = 0;
                let mut trks = trx.into_iter();
                for gs in grx {
                    let mr: Vec<Option<&[f64]>> = gs.iter().map(|g| g.0.as_deref()).collect();
                    let x = &xin[t * HOP..(t + gs.len()) * HOP];
                    let frs = match veto {
                        Some(veto) => {
                            let Some(tf) = trks.next() else { return };
                            front.process_chunk_v5(x, &mr, &tf, veto, FRONT_WORKERS)
                        }
                        None => front.process_chunk(x, &mr, FRONT_WORKERS),
                    };
                    let fs: Vec<Feat> = gs
                        .iter()
                        .zip(frs)
                        .map(|((_, open, gate_p, wc), fr)| {
                            let (open, gate_p) = (*open, *gate_p);
                            let x = blk(t);
                            t += 1;
                            let mut y = [0.0f32; D_Y];
                            let (v, lf) = to_y(&fr, &mut y);
                            let mut yc = [0.0f32; D_Y];
                            if let Some(f) = fix.as_mut() {
                                to_yc(&f.step_g(x, wc.as_deref()), &y, &mut yc);
                            }
                            let c0_20 = fix20.as_mut().map(|f| (f.step(x)[0] - c0_sil()) / 10.0);
                            Feat { fr, y, yc, c0_20, v, lfk: lf + k * LN2_12 * v, open, gate_p }
                        })
                        .collect();
                    let fs = Arc::new(fs);
                    if ftxs.iter().any(|tx| tx.send(fs.clone()).is_err()) {
                        return;
                    }
                }
            });
            let rrx = frxs.remove(0);
            let mrxs: Vec<_> = members
                .iter_mut()
                .zip(frxs)
                .map(|(mb, rx)| {
                    let (otx, orx) = sync_channel::<(Vec<f32>, Vec<f32>)>(DEPTH);
                    sc.spawn(move || {
                        crate::affinity::pin_current_for_batch();
                        let envc = mb.envc();
                        assert!(!envc || has_fix, "固定の窓の包絡の組には yc が要る");
                        for fs in rx {
                            let f = fs.len();
                            let mut ys = Vec::with_capacity(f * D_Y);
                            for ft in fs.iter() {
                                ys.extend_from_slice(if envc { &ft.yc } else { &ft.y });
                            }
                            let (vs, lfs): (Vec<f32>, Vec<f32>) = fs.iter().map(|ft| (ft.v, ft.lfk)).unzip();
                            let (mut a, mut yo) = (vec![0.0f32; f * D_A], vec![0.0f32; f * D_Y]);
                            mb.step_chunk(&ys, &vs, &lfs, &mut a, &mut yo);
                            if otx.send((yo, a)).is_err() {
                                return;
                            }
                        }
                    });
                    orx
                })
                .collect();
            let (mut a, mut yo) = (vec![0.0f32; D_A], vec![0.0f32; D_Y]);
            let mut t = 0;
            for fs in rrx {
                let Ok(os) = mrxs.iter().map(|rx| rx.recv()).collect::<Result<Vec<_>, _>>() else { break };
                for (j, f) in fs.iter().enumerate() {
                    mixer.mix(&|i| &os[i].0[j * D_Y..(j + 1) * D_Y], &os[0].1[j * D_A..(j + 1) * D_A], &f.y, f.c0_20, f.v, f.open, f.gate_p, &mut a, &mut yo);
                    r.run(blk(t), &f.fr, &f.y, &mut yo, f.v, f.lfk, k, &mut out[t * HOP..(t + 1) * HOP]);
                    t += 1;
                }
                done.store(t, Ordering::Relaxed);
            }
            t == n
        })
    }

    /// 診断: 模型の出力の代わりに源の Y を描画器へ渡す(写しの描画)。
    pub fn set_copy(&mut self, on: bool) {
        self.r.copy = on;
    }

    /// 直前のブロックの C の出力 Y [D_Y]。
    pub fn last_y(&self) -> &[f32] {
        &self.yo
    }

    /// 直前のブロックの描画器の条件 [D_COND](包絡 25・lf・有声・周期性 4)。
    pub fn last_cond(&self) -> &[f32] {
        &self.r.cond
    }

    /// 直前のブロックの源の Y [D_Y]。
    pub fn last_src_y(&self) -> &[f32] {
        &self.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 製品(段 P176 10 ms 版・2026-12-10 採用)の変換網の書き出し: K3G = snv_p144{a,b,e}_c(符号の次元 64)に追跡器 t5(前段 v5 + 倍読みの拒否)を同梱し、出力部 snv_p176_r240y(平滑なし・DELAY 240)の fixture を持つ。
    /// fixture_stream = 音楽なし・fixture_stream_music = 音楽つき(門が開く)。前段・K3G・描画器の 3 つのディレクトリだけで前段 v5_veto が選ばれる。
    const PROD: &str = "results/snv_p176_k3g16kv_f0_export";

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn rd(p: &Path) -> Vec<f32> {
        std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    fn open(fx: &Path) -> Option<serde_json::Value> {
        if !fx.join("shapes.json").exists() {
            eprintln!("skip: {} が無い(training/export_snv_k3g.py)", fx.display());
            return None;
        }
        Some(serde_json::from_str(&std::fs::read_to_string(fx.join("shapes.json")).unwrap()).unwrap())
    }

    /// shapes.json の前段(front を与えればその前段)・模型・描画器で組み、fixture の操作者の登録と目標の参照を通す。
    fn build(fx: &Path, sh: &serde_json::Value, front: Option<&Path>) -> SnvStream {
        let r = root();
        let p = |k: &str| r.join(sh[k].as_str().unwrap());
        let mut s = SnvStream::load(&front.map_or_else(|| p("front"), Path::to_path_buf), &p("model"), &p("voc")).unwrap();
        if let Some(d) = sh.get("f0v5").and_then(|v| v.as_str()) {
            s.enable_f0v5(&r.join(d), sh["f0_veto"].as_bool().unwrap()).unwrap();
        }
        s.set_guard(false);
        s.set_env_smooth(sh["env_smooth"].as_f64().unwrap_or(0.0) > 0.0);
        s.set_semitones(sh["k"].as_f64().unwrap() as f32);
        s.enroll_operator(&[&rd(&fx.join("op_x.f32"))]).unwrap();
        let refs: Vec<Vec<f32>> = (0..sh["refs"].as_u64().unwrap()).map(|j| rd(&fx.join(format!("ref{j}_x.f32")))).collect();
        s.enroll_target(&refs.iter().map(|r| r.as_slice()).collect::<Vec<_>>()).unwrap();
        s
    }

    /// (出力・ブロックあたり ms・門が開いていたブロック)。rank 0(呼び出しのスレッド)は製品の音声スレッドと同じ専用の P コアに置く(affinity の確認済み: 置かないと E コアに載る)。
    fn run(s: &mut SnvStream, x: &[f32], ys: Option<&mut Vec<f32>>) -> (Vec<f32>, Vec<f64>, Vec<bool>) {
        crate::affinity::pin_audio_driver();
        let t = x.len() / HOP;
        let mut out = vec![0.0f32; t * HOP];
        let (mut ms, mut op) = (Vec::with_capacity(t), Vec::with_capacity(t));
        let mut yv = Vec::new();
        for i in 0..t {
            let t0 = std::time::Instant::now();
            s.process_block(&x[i * HOP..(i + 1) * HOP], &mut out[i * HOP..(i + 1) * HOP]);
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            op.push(s.gate_open());
            yv.extend_from_slice(s.last_y());
        }
        if let Some(y) = ys {
            *y = yv;
        }
        (out, ms, op)
    }

    fn quant(ms: &[f64]) -> (f64, f64, f64, f64) {
        let mut v = ms.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        (v.iter().sum::<f64>() / (v.len() as f64 * 5.0), q(0.5), q(0.95), v[v.len() - 1])
    }

    /// 振幅のスペクトログラムの相対の差 ‖|A| − |B|‖ / ‖|B|‖(STFT: Hann 1024・hop 240・位相に依らない比べ)。
    fn spec_conv(a: &[f32], b: &[f32]) -> f64 {
        let n = 1024;
        let win: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()).collect();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        let (mut ra, mut ia, mut rb, mut ib) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut st = 0;
        while st + n <= a.len().min(b.len()) {
            for i in 0..n {
                (ra[i], ia[i], rb[i], ib[i]) = (a[st + i] as f64 * win[i], 0.0, b[st + i] as f64 * win[i], 0.0);
            }
            crate::fft::fft(&mut ra, &mut ia);
            crate::fft::fft(&mut rb, &mut ib);
            for k in 0..=n / 2 {
                let (ma, mb) = ((ra[k] * ra[k] + ia[k] * ia[k]).sqrt(), (rb[k] * rb[k] + ib[k] * ib[k]).sqrt());
                num += (ma - mb) * (ma - mb);
                den += mb * mb;
            }
            st += HOP;
        }
        (num / den.max(1e-30)).sqrt()
    }

    /// 端から端の一致(Python の前段 → 模型 → 出力部と同じ波形)。strict = 波形を標本ごとの線で比べる範囲の終わり(None = 全部)。
    /// 門つきは最初に門が開くまでを標本ごとの線で、開いた後を Y の線と振幅のスペクトログラムの相対の差 < 1e-3 で比べる:
    /// 開いた後は重みの網の f32 の丸めで myin の高さが相対で最大 5.5e-6 ずれ、励起の位相に積もって波形が違う(RMS の 1.1 %・振幅のスペクトログラムは 2.0e-4)= 標本ごとの線は掛けない。
    fn parity(fx: &Path, kind: &str, front: &str, strict: Option<usize>) -> Option<(f64, f32)> {
        let sh = open(fx)?;
        let mut s = build(fx, &sh, None);
        assert_eq!((s.model_kind(), s.front_kind()), (kind, front));
        s.set_noise_fixture(rd(&fx.join("noise.f32")));
        let x = rd(&fx.join("src_x.f32"));
        let mut ys = Vec::new();
        let (out, _, op) = run(&mut s, &x, Some(&mut ys));
        let (w, yo) = (rd(&fx.join("w.f32")), rd(&fx.join("yo.f32")));
        let (ymx_i, ymx_v) = ys.iter().zip(&yo).enumerate().map(|(i, (a, b))| (i, (a - b).abs())).max_by(|p, q| p.1.partial_cmp(&q.1).unwrap()).unwrap_or((0, 0.0));
        let ry = ymx_v / yo.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let n = strict.unwrap_or(out.len()).min(out.len());
        let (wmx_i, md) = out[..n].iter().zip(&w).enumerate().map(|(i, (a, b))| (i, (a - b).abs())).max_by(|p, q| p.1.partial_cmp(&q.1).unwrap()).unwrap_or((0, 0.0));
        let rms = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
        eprintln!("端から端({kind}・前段 {front}): C の出力 Y の相対の最大差 {ry:.2e}(t={} c={} rust={} py={})・波形 max|Rust − Python| {md:.3e}(sample={wmx_i} 先頭 {n} 標本・RMS {rms:.3e})・{} フレーム(門が開いたフレーム {})", ymx_i / D_Y, ymx_i % D_Y, ys[ymx_i], yo[ymx_i], x.len() / HOP, op.iter().filter(|&&o| o).count());
        let sc = (n < out.len()).then(|| {
            let ma = out[n..].iter().zip(&w[n..]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let sc = spec_conv(&out[n..], &w[n..]);
            eprintln!("端から端({kind}・前段 {front}): 門が開いた後({n} 標本〜)の振幅のスペクトログラムの相対の差 {sc:.2e}(線 1e-3)・波形 max 差 {ma:.3e}(RMS の {:.2} %・位相のずれ = 標本ごとの線は掛けない)", 100.0 * ma / rms);
            (sc, ma / rms)
        });
        assert!(ry < 2e-3, "Y の差 {ry}");
        assert!(md < 1e-3 * rms + 1e-5, "波形の差 {md}");
        assert!(sc.is_none_or(|(sc, _)| sc < 1e-3), "門が開いた後の振幅のスペクトログラムの差 {sc:?}");
        sc
    }

    /// 出荷の関門: 未来不変性(実音声・入力の n 以降を別の実音声に差し替えて n より前の出力が 1 bit も動かない・n 以降が動く)・静的な遅延の台帳・RTF。
    fn gate(fx: &Path, kind: &str, front: &str, extra: &[usize]) {
        let Some(sh) = open(fx) else { return };
        let (x, alt) = (rd(&fx.join("src_x.f32")), rd(&fx.join("alt_x.f32")));
        let t = (x.len() / HOP).min(alt.len() / HOP);
        let mut s0 = build(fx, &sh, None);
        let v_del = s0.voc_delay;
        let lat_ms = s0.latency_samples() as f64 / 48.0;
        let (o1, _, op) = run(&mut s0, &x[..t * HOP], None);
        let mut worst = 0usize;
        for &cut in [t / 4, t / 2, 3 * t / 4].iter().chain(extra) {
            let n = cut * HOP;
            let mut xe = x[..t * HOP].to_vec();
            xe[n..].copy_from_slice(&alt[n..t * HOP]);
            let (o2, _, _) = run(&mut build(fx, &sh, None), &xe, None);
            let first = o1.iter().zip(&o2).position(|(a, b)| a.to_bits() != b.to_bits());
            let Some(first) = first else { panic!("INCONCLUSIVE: 差し替えで出力が動かない(n = {n})") };
            let la = n.saturating_sub(first);
            worst = worst.max(la);
            eprintln!("未来不変性({kind}・前段 {front}): 差し替え {n} サンプル目(門 {})→ 最初に動く出力 {first}(先読み {la} サンプル)", if op[cut.saturating_sub(1)] { "開" } else { "閉" });
        }
        assert_eq!(worst, 0, "先読み {worst} サンプル");
        let ledger = lat_ms + 10.0;
        eprintln!("静的な遅延の台帳({kind}・前段 {front}): ブロック {HOP} + rvoc の DELAY {v_del} = {lat_ms:.1} ms + 内容の符号器の予備 10 ms = {ledger:.1} ms(< 30 ms)");
        assert!(ledger < 30.0);
    }

    fn k3g_gate(d: &Path) {
        let fm = d.join("fixture_stream_music");
        let Some(sm) = open(&fm) else { return };
        let tr: Vec<(usize, bool)> = sm["transitions"].as_array().unwrap().iter().map(|v| (v[0].as_u64().unwrap() as usize, v[1].as_u64().unwrap() == 1)).collect();
        let on = tr.iter().find(|v| v.1).map(|v| v.0).expect("開く遷移");
        let off = tr.iter().find(|v| !v.1 && v.0 > on).map(|v| v.0).expect("閉じる遷移");
        gate(&fm, "k3g", "gate", &[(on + off) / 2, on + 1, off + 1]);
    }

    /// 3 つのディレクトリで組むと前段 v5_veto が選ばれ、アルゴリズム遅延が 480 サンプルである事。fixture が無ければ None。
    fn prod(name: &str) -> Option<(PathBuf, serde_json::Value)> {
        let fx = root().join(PROD).join(name);
        let sh = open(&fx)?;
        assert!(sh.get("f0v5").is_none(), "製品の fixture に別ディレクトリの追跡器の指定が在る");
        let p = |k: &str| root().join(sh[k].as_str().unwrap());
        let s = SnvStream::load(&p("front"), &p("model"), &p("voc")).unwrap();
        assert_eq!((s.f0_kind(), s.model_f0(), s.latency_samples(), SnvStream::LATENCY_SAMPLES), ("v5_veto", Some("v5_veto"), 480, 480));
        Some((fx, sh))
    }

    /// 端から端の一致。C の出力 Y の相対の差 < 2e-3・振幅のスペクトログラムの相対の差 < 1e-3 を、音楽なしと音楽つきの全体に掛ける。
    /// 標本ごとの線(1e-3 × RMS + 1e-5)は掛けない: 高さが f32 の網(追跡器)の読みなので最初のフレームから相対で 1e-6 ほど PyTorch とずれ、励起の位相に積もる(門が開いた後の myin と同じ事情)。
    /// 実測は音楽なしの最初の区間で波形の最大差 1.42e-4 = RMS の 0.12 %。粗い番として波形の最大差 < RMS の 1 % を置く。
    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "モデルの試験(推論コードか書き出しを替えたときだけ): cargo test --release -p lightvc-core --features model-tests")]
    fn parity_end_to_end() {
        for name in ["fixture_stream", "fixture_stream_music"] {
            if prod(name).is_none() {
                return;
            }
            let Some((sc, rel)) = parity(&root().join(PROD).join(name), "k3g", "gate", Some(0)) else { return };
            eprintln!("製品({name}): 全体の振幅のスペクトログラムの相対の差 {sc:.2e}・波形の最大差 RMS の {:.3} %", 100.0 * rel);
            assert!(rel < 1e-2, "{name}: 波形の最大差 RMS の {} %", 100.0 * rel);
        }
    }

    /// 候補の書き出し(LVC_K3G_CAND)の端から端の一致と出荷の関門(parity_end_to_end・ship_gate と同じ線)。製品を替える前の確かめ:
    /// LVC_K3G_CAND=results/<書き出し> cargo test --release -p lightvc-core --features model-tests cand_end_to_end -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn cand_end_to_end() {
        let Some(d) = std::env::var_os("LVC_K3G_CAND").map(PathBuf::from) else { return };
        for name in ["fixture_stream", "fixture_stream_music"] {
            let fx = root().join(&d).join(name);
            let Some(sh) = open(&fx) else { return };
            let p = |k: &str| root().join(sh[k].as_str().unwrap());
            let s = SnvStream::load(&p("front"), &p("model"), &p("voc")).unwrap();
            assert_eq!((s.f0_kind(), s.latency_samples()), ("v5_veto", HOP + s.voc_delay));
            eprintln!("候補({} {name}): アルゴリズム遅延 {} サンプル = {:.1} ms", d.display(), s.latency_samples(), s.latency_samples() as f64 / 48.0);
            let Some((sc, rel)) = parity(&fx, "k3g", "gate", Some(0)) else { return };
            eprintln!("候補({} {name}): 全体の振幅のスペクトログラムの相対の差 {sc:.2e}・波形の最大差 RMS の {:.3} %", d.display(), 100.0 * rel);
            assert!(rel < 1e-2, "{name}: 波形の最大差 RMS の {} %", 100.0 * rel);
        }
        k3g_gate(&root().join(&d));
    }

    /// 出荷の関門(未来不変性と遅延の台帳)。
    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "モデルの試験(推論コードか書き出しを替えたときだけ): cargo test --release -p lightvc-core --features model-tests")]
    fn ship_gate() {
        if prod("fixture_stream_music").is_some() {
            k3g_gate(&root().join(PROD));
        }
    }

    /// 並べた経路(模型の組・描画器のワーカー・門の網と重みの網・追跡器と v4 の読み)の出力が、逐次と 1 bit 同じ(音楽つきと音楽なし)。
    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "モデルの試験(推論コードか書き出しを替えたときだけ): cargo test --release -p lightvc-core --features model-tests")]
    fn parallel_bit_identical() {
        for name in ["fixture_stream", "fixture_stream_music"] {
            let Some((fx, sh)) = prod(name) else { continue };
            let x = rd(&fx.join("src_x.f32"));
            let mut outs = Vec::new();
            for par in [0usize, 2, 4] {
                let mut s = build(&fx, &sh, None);
                if par > 0 {
                    s.enable_parallel(par);
                }
                s.set_noise_fixture(rd(&fx.join("noise.f32")));
                let mut ys = Vec::new();
                let (out, _, _) = run(&mut s, &x, Some(&mut ys));
                outs.push((par, out, ys));
            }
            for (par, out, ys) in &outs[1..] {
                let same = out.iter().zip(&outs[0].1).all(|(a, b)| a.to_bits() == b.to_bits()) && ys.iter().zip(&outs[0].2).all(|(a, b)| a.to_bits() == b.to_bits());
                eprintln!("並べた経路({}・並列 {par}): 逐次と 1 bit 同じ {same}", fx.display());
                assert!(same && out.len() == outs[0].1.len(), "{}: 並列 {par} が逐次と違う", fx.display());
            }
        }
    }

    /// ファイル変換の流れ作業(SnvStream::offline)とまとめた登録(enroll)が、process_block を順に回す・別々の登録と 1 bit 同じ(逐次・4 並列 × 音楽つき・音楽なし)。中止すると None。
    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "モデルの試験(推論コードか書き出しを替えたときだけ): cargo test --release -p lightvc-core --features model-tests")]
    fn offline_bit_identical() {
        for fx in ["fixture_stream", "fixture_stream_music"].map(|n| root().join(PROD).join(n)) {
            let Some(sh) = open(&fx) else { continue };
            let x = rd(&fx.join("src_x.f32"));
            for par in [0usize, 4] {
                let mut s = build(&fx, &sh, None);
                if par > 0 {
                    s.enable_parallel(par);
                }
                let lat = s.latency_samples();
                let n = s.offline_frames(x.len());
                let mut xin = x.clone();
                xin.resize(n * HOP, 0.0);
                let (mut want, _, _) = run(&mut s, &xin, None);
                want.drain(..lat);
                want.truncate(x.len());

                let r = root();
                let p = |k: &str| r.join(sh[k].as_str().unwrap());
                let mut s2 = SnvStream::load(&p("front"), &p("model"), &p("voc")).unwrap();
                s2.set_guard(false);
                s2.set_env_smooth(sh["env_smooth"].as_f64().unwrap_or(0.0) > 0.0);
                s2.set_semitones(sh["k"].as_f64().unwrap() as f32);
                if par > 0 {
                    s2.enable_parallel(par);
                }
                let op = rd(&fx.join("op_x.f32"));
                let refs: Vec<Vec<f32>> = (0..sh["refs"].as_u64().unwrap()).map(|j| rd(&fx.join(format!("ref{j}_x.f32")))).collect();
                let refs: Vec<&[f32]> = refs.iter().map(|r| r.as_slice()).collect();
                let counted = AtomicUsize::new(0);
                let t0 = std::time::Instant::now();
                s2.enroll(&[&op], &refs, Some(&counted)).unwrap();
                let te = t0.elapsed().as_secs_f64();
                assert_eq!(counted.load(Ordering::Relaxed), SnvStream::enroll_frames(&[&op], &refs));
                let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
                let t0 = std::time::Instant::now();
                let got = s2.offline(&x, &done, &cancel).expect("中止していない");
                let tc = t0.elapsed().as_secs_f64();
                assert_eq!(done.load(Ordering::Relaxed), n);
                let same = got.len() == want.len() && got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
                eprintln!("流れ作業({}・並列 {par}): 1 bit 同じ {same}・登録 {te:.2} s・変換 {tc:.2} s(音声 {:.1} s・RTF {:.3})", fx.display(), x.len() as f64 / 48_000.0, tc / (x.len() as f64 / 48_000.0));
                assert!(same, "{}: 並列 {par} の流れ作業が逐次と違う", fx.display());
            }
            let mut s3 = build(&fx, &sh, None);
            let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(true));
            assert!(s3.offline(&x, &done, &cancel).is_none(), "中止しても結果が出る");
        }
    }

    /// ファイル変換の速さ(まとめた登録と流れ作業・4 並列・音楽つき)。時間だけを見る:
    /// cargo test --release -p lightvc-core bench_offline -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_offline() {
        let fx = root().join(PROD).join("fixture_stream_music");
        let Some(sh) = open(&fx) else { return };
        let x = rd(&fx.join("src_x.f32"));
        let r = root();
        let p = |k: &str| r.join(sh[k].as_str().unwrap());
        let op = rd(&fx.join("op_x.f32"));
        let refs: Vec<Vec<f32>> = (0..sh["refs"].as_u64().unwrap()).map(|j| rd(&fx.join(format!("ref{j}_x.f32")))).collect();
        let refs: Vec<&[f32]> = refs.iter().map(|r| r.as_slice()).collect();
        for _ in 0..2 {
            let mut s = SnvStream::load(&p("front"), &p("model"), &p("voc")).unwrap();
            s.enable_parallel(4);
            let t0 = std::time::Instant::now();
            s.enroll(&[&op], &refs, None).unwrap();
            let te = t0.elapsed().as_secs_f64();
            let t0 = std::time::Instant::now();
            s.offline(&x, &AtomicUsize::new(0), &AtomicBool::new(false)).unwrap();
            let tc = t0.elapsed().as_secs_f64();
            let tr: f64 = refs.iter().map(|r| r.len() as f64).sum::<f64>() / 48_000.0;
            eprintln!("登録 {te:.2} s(操作者 {:.1} s・目標 {tr:.1} s)・変換 {tc:.2} s(音声 {:.1} s・RTF {:.3})", op.len() as f64 / 48_000.0, x.len() as f64 / 48_000.0, tc / (x.len() as f64 / 48_000.0));
        }
    }

    /// 関門 S(1 ブロックの p99 < 5 ms・4 並列)を、音楽つきと音楽なしで交互に LVC_S_N 回(既定 6)測る(段 P94)。LVC_K3G で別の書き出しを測る。
    /// cargo test --release -p lightvc-core --features model-tests gate_s_k3g16 -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn gate_s_k3g16() {
        gate_s(&std::env::var("LVC_K3G").unwrap_or_else(|_| PROD.to_string()));
    }

    fn gate_s(k3g: &str) {
        let n: usize = std::env::var("LVC_S_N").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        let fxs = [(format!("{k3g} 音楽つき"), root().join(k3g).join("fixture_stream_music")), (format!("{k3g} 音楽なし"), root().join(k3g).join("fixture_stream"))];
        let mut worst: Vec<(f64, f64)> = vec![(0.0, 0.0); fxs.len()];
        for rep in 0..n {
            for (i, (name, fx)) in fxs.iter().enumerate() {
                let Some(sh) = open(fx) else { continue };
                let x = rd(&fx.join("src_x.f32"));
                let mut s = build(fx, &sh, None);
                s.enable_parallel(4);
                let (_, ms, _) = run(&mut s, &x, None);
                let mut v = ms.clone();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
                let rtf = v.iter().sum::<f64>() / (v.len() as f64 * 5.0);
                eprintln!("関門 S({name}・回 {rep}・並列 4・高さ {}): RTF {rtf:.3}・p50 {:.2} p95 {:.2} p99 {:.2} 最大 {:.2} ms", s.f0_kind(), q(0.5), q(0.95), q(0.99), v[v.len() - 1]);
                worst[i] = (worst[i].0.max(q(0.99)), worst[i].1.max(rtf));
            }
        }
        for ((name, _), (p99, rtf)) in fxs.iter().zip(&worst) {
            eprintln!("関門 S の最悪({name}・{n} 回): p99 {p99:.2} ms(線 < 5 ms)・RTF {rtf:.3}");
        }
    }

    /// 全ての fixture の Rust の出力(波形と Y・逐次と 4 並列)を LVC_DUMP のフォルダへ書く(最適化の前後で 1 bit 同じかを cmp で確かめる):
    /// LVC_DUMP=<dir> cargo test --release -p lightvc-core dump_outputs -- --ignored
    #[test]
    #[ignore]
    fn dump_outputs() {
        let Some(dir) = std::env::var_os("LVC_DUMP").map(PathBuf::from) else { return };
        std::fs::create_dir_all(&dir).unwrap();
        for (name, fx) in [("prod", "fixture_stream"), ("prod_music", "fixture_stream_music")].map(|(n, f)| (n, root().join(PROD).join(f))) {
            let Some(sh) = open(&fx) else { continue };
            let x = rd(&fx.join("src_x.f32"));
            for par in [0usize, 4] {
                let mut s = build(&fx, &sh, None);
                if par > 0 {
                    s.enable_parallel(par);
                }
                s.set_noise_fixture(rd(&fx.join("noise.f32")));
                let mut ys = Vec::new();
                let (out, _, _) = run(&mut s, &x, Some(&mut ys));
                let bytes = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
                std::fs::write(dir.join(format!("{name}_par{par}_w.f32")), bytes(&out)).unwrap();
                std::fs::write(dir.join(format!("{name}_par{par}_y.f32")), bytes(&ys)).unwrap();
            }
        }
    }

    /// K3G の段ごとの時間の内訳(逐次・2・4 並列 × 音楽つき・音楽なし・ブロックあたりの平均 ms。組の中の段はスレッドごとの時間の和)。時間がかかるので明示して回す:
    /// cargo test --release -p lightvc-core profile_k3g -- --ignored --nocapture
    #[test]
    #[ignore]
    fn profile_k3g() {
        use crate::prof as pf;
        let k3g = std::env::var("LVC_K3G").unwrap_or_else(|_| PROD.to_string());
        for name in ["fixture_stream_music", "fixture_stream"] {
            let fx = root().join(&k3g).join(name);
            let Some(sh) = open(&fx) else { return };
            let x = rd(&fx.join("src_x.f32"));
            let t = (x.len() / HOP) as f64;
            for par in [0usize, 2, 4] {
                let mut s = build(&fx, &sh, None);
                if par > 0 {
                    s.enable_parallel(par);
                }
                pf::reset();
                pf::enable(true);
                let (_, ms, _) = run(&mut s, &x, None);
                pf::enable(false);
                let ns = pf::snapshot();
                let v = |i: usize| ns[i] as f64 / t / 1e6;
                let (rtf, p50, p95, mx) = quant(&ms);
                eprintln!("内訳({name}・並列 {par}): RTF {rtf:.3}・p50 {p50:.2} p95 {p95:.2} 最大 {mx:.2} ms・段の平均 ms / ブロック:");
                eprintln!("  全体 {:.3} = 門 {:.3}(特徴 {:.3}・門の網 {:.3}・重みの網 {:.3}・重み {:.3})+ 前段 {:.3}(詰め替え {:.3}・CMNDF {:.3}・低域 {:.3}・候補と DP {:.3}・パワー {:.3}・包絡 {:.3}・周期性 {:.3})+ 固定の窓 {:.3}",
                          v(pf::TOTAL), v(pf::GATE), v(pf::GATE_FEAT), v(pf::GATE_NET), v(pf::MASK_NET), v(pf::MASK_HEAD), v(pf::FRONT), v(pf::F_BUF), v(pf::F_CMNDF), v(pf::F_LOWBAND), v(pf::F_DP), v(pf::F_POWER), v(pf::F_ENV), v(pf::F_PER), v(pf::FIXENV));
                eprintln!("  + 模型 {:.3}(平均と錨 {:.3})+ 励起 {:.3} + 描画器 {:.3}(前 {:.3}・補間と励起の畳み込み {:.3}・残差 {:.3}・ワーカー待ち {:.3}・後 {:.3})",
                          v(pf::MODEL), v(pf::MIX), v(pf::EXC), v(pf::VOC), v(pf::VOC_PRE), v(pf::VOC_UP), v(pf::VOC_RB), v(pf::VOC_WAIT), v(pf::VOC_POST));
                for i in 0..3 {
                    let m = |k: usize| v(pf::MEMBER + i * pf::PER_MEMBER + k);
                    eprintln!("  組 {i}: {:.3} = CPC {:.3} + 演奏の読み {:.3} + 回路の畳み込み {:.3} + 回路の表の読み {:.3}", m(pf::M_ALL), m(pf::M_CPC), m(pf::M_PLAY), m(pf::M_CONV), m(pf::M_ATTN));
                }
            }
        }
    }
}
