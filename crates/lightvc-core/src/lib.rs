//! LightVC core inference library.
//!
//! paper_snv の製品経路(段 P176 の 10 ms 版・2026-12-10 採用): 48 kHz・240 サンプルのブロック → 門と瞬時重みつきの前段(p_gate・p_front)・高さと有声は学習した因果の追跡器 t5 に製品の v4 の読みでの倍読みの拒否を重ねた v5_veto(p_f0v5・重みは K3G の書き出しに同梱)→ 符号と回路の 3 組 snv_p144{a,b,e}_c(符号の次元 64)の平均と錨(k3g_model・p30_model・p_fixenv)→ 出力部 snv_p176_r240y(rvoc・DELAY 240・平滑なし・アルゴリズム遅延 480 サンプル = 10.0 ms)→ 出力の番(out_guard)。
//! 入口は `snv_stream::SnvStream`。他のモジュールはその依存。

pub mod affinity;
pub mod cheaptrick;
pub mod fft;
pub mod k3g_model;
pub mod nvoc;
pub mod out_guard;
pub mod p_f0v5;
pub mod p_fixenv;
pub mod p_front;
pub mod p_gate;
pub mod p_model;
pub(crate) mod prof;
pub mod p30_model;
pub mod rvoc;
pub mod snv_stream;
