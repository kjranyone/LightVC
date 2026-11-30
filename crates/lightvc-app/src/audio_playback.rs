//! Simple WAV playback via rodio-free approach.
//! Uses a background thread with cpal output (WASAPI on Windows so it never collides with ASIO).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Result;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// モノラルを 1 回鳴らす(WASAPI の既定の出力)。位置を読め、途中へ飛べる。
/// 装置の標本化周波数と同じ音はそのまま鳴らし、違うときだけ帯域制限つきの変換([`resample`])を 1 回掛ける。
pub struct AudioPlayer {
    playing: Arc<AtomicBool>,
    /// 今の位置と全体の長さ(出力の標本化周波数のサンプル数)。
    pos: Arc<AtomicUsize>,
    total: Arc<AtomicUsize>,
    /// 飛び先の割合 ×1e6(NO_SEEK = なし)。コールバックが拾う。
    seek: Arc<AtomicUsize>,
    _thread: Option<std::thread::JoinHandle<()>>,
}

const NO_SEEK: usize = usize::MAX;
const SEEK_SCALE: f32 = 1e6;

impl AudioPlayer {
    /// `samples` = 標本化周波数 `sr` のモノラル。
    pub fn play(samples: Arc<Vec<f32>>, sr: u32) -> Result<Self> {
        Self::play_from(samples, sr, 0.0)
    }

    /// `start` = 鳴らし始める位置(全体に対する割合 0〜1)。
    pub fn play_from(samples: Arc<Vec<f32>>, sr: u32, start: f32) -> Result<Self> {
        let playing = Arc::new(AtomicBool::new(true));
        let pos = Arc::new(AtomicUsize::new(0));
        let total = Arc::new(AtomicUsize::new(0));
        let seek = Arc::new(AtomicUsize::new((start.clamp(0.0, 1.0) * SEEK_SCALE) as usize));
        let (playing_t, pos_t, total_t, seek_t) = (playing.clone(), pos.clone(), total.clone(), seek.clone());

        let thread = std::thread::spawn(move || {
            let host = match lightvc_audio::host::pick(lightvc_audio::HostPref::Wasapi) {
                Ok(h) => h,
                Err(_) => {
                    playing_t.store(false, Ordering::Relaxed);
                    return;
                }
            };
            let Some(device) = host.default_output_device() else {
                playing_t.store(false, Ordering::Relaxed);
                return;
            };
            let def = device.default_output_config().ok();
            let target_sr = def.as_ref().map_or(sr, |c| c.sample_rate());
            let ch = def.as_ref().map_or(1, |c| c.channels().max(1));
            let resampled = if target_sr == sr {
                samples
            } else {
                match resample(&samples, sr, target_sr) {
                    Ok(v) => Arc::new(v),
                    Err(_) => {
                        playing_t.store(false, Ordering::Relaxed);
                        return;
                    }
                }
            };
            let len = resampled.len();
            total_t.store(len, Ordering::Relaxed);
            let config = cpal::StreamConfig {
                channels: ch,
                sample_rate: target_sr,
                buffer_size: cpal::BufferSize::Default,
            };
            let n_ch = ch as usize;
            let (pos_cb, seek_cb) = (pos_t.clone(), seek_t.clone());

            let stream = device.build_output_stream(
                config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let req = seek_cb.swap(NO_SEEK, Ordering::Relaxed);
                    let mut i = if req == NO_SEEK { pos_cb.load(Ordering::Relaxed) } else { ((req as f64 / SEEK_SCALE as f64) * len as f64) as usize };
                    for frame in data.chunks_mut(n_ch) {
                        let s = if i < len {
                            i += 1;
                            resampled[i - 1]
                        } else {
                            0.0
                        };
                        for slot in frame.iter_mut() {
                            *slot = s;
                        }
                    }
                    pos_cb.store(i, Ordering::Relaxed);
                },
                |err| eprintln!("Playback error: {err}"),
                None,
            );

            if let Ok(s) = stream {
                let _ = s.play();
                while playing_t.load(Ordering::Relaxed) {
                    if pos_t.load(Ordering::Relaxed) >= len && seek_t.load(Ordering::Relaxed) == NO_SEEK {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            }
            playing_t.store(false, Ordering::Relaxed);
        });

        Ok(Self { playing, pos, total, seek, _thread: Some(thread) })
    }

    pub fn stop(&self) {
        self.playing.store(false, Ordering::Relaxed);
    }

    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Relaxed)
    }

    /// 今の位置(全体に対する割合 0〜1・飛んでいる途中なら飛び先)。
    pub fn progress(&self) -> f32 {
        let req = self.seek.load(Ordering::Relaxed);
        if req != NO_SEEK {
            return req as f32 / SEEK_SCALE;
        }
        let t = self.total.load(Ordering::Relaxed);
        if t == 0 { 0.0 } else { (self.pos.load(Ordering::Relaxed) as f32 / t as f32).min(1.0) }
    }

    /// 位置(全体に対する割合 0〜1)へ飛ぶ。
    pub fn seek(&self, frac: f32) {
        self.seek.store((frac.clamp(0.0, 1.0) * SEEK_SCALE) as usize, Ordering::Relaxed);
    }
}

/// Load a WAV or FLAC file as mono f32 at its native sample rate.
/// 読める音声の拡張子(ファイルの選択の絞り込みにも使う)。
pub const AUDIO_EXTENSIONS: [&str; 4] = ["wav", "flac", "mp3", "mp2"];

/// MP3 / MP2 を読む(nanomp3・タグと符号器の遅延・詰め物を除く)。インターリーブのまま返す。
fn load_mpeg(path: &std::path::Path) -> Result<(Vec<f32>, u32, usize)> {
    let bytes = std::fs::read(path)?;
    let mut r = nanomp3::SliceReader::<f32>::new(&bytes);
    let mut v = Vec::new();
    let mut buf = vec![0f32; 4608];
    loop {
        let n = r.read(&mut buf).map_err(|e| anyhow::anyhow!("{}: MP3 を復号できません({e:?})", path.display()))?;
        if n == 0 {
            break;
        }
        v.extend_from_slice(&buf[..n]);
    }
    let channels = r.channels().map(|c| c.num() as usize).unwrap_or(0);
    anyhow::ensure!(!v.is_empty() && channels > 0, "{}: MP3 の音声が見つかりません", path.display());
    Ok((v, r.sample_rate(), channels))
}

pub fn load_audio_mono(path: &std::path::Path) -> Result<(Vec<f32>, u32)> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    anyhow::ensure!(
        AUDIO_EXTENSIONS.contains(&ext.as_str()),
        "{}: 読めない形式です(読めるのは WAV / FLAC / MP3)",
        path.display()
    );
    let is_flac = ext == "flac";
    let (samples, sr, channels, scale) = if ext == "mp3" || ext == "mp2" {
        let (v, sr, ch) = load_mpeg(path)?;
        (v, sr, ch, 1.0)
    } else if is_flac {
        let mut reader = claxon::FlacReader::open(path)?;
        let info = reader.streaminfo();
        let mut v = Vec::with_capacity(info.samples.unwrap_or(0).saturating_mul(info.channels as u64) as usize);
        for s in reader.samples() {
            v.push(s? as f32);
        }
        (v, info.sample_rate, info.channels as usize, 2f32.powi(info.bits_per_sample as i32 - 1))
    } else {
        let reader = hound::WavReader::open(path)?;
        let spec = reader.spec();
        // 整数の WAV は hound が f32 として読めない(i32 で読んで尺度で割る)
        let v: Vec<f32> = if spec.sample_format == hound::SampleFormat::Float {
            reader.into_samples::<f32>().filter_map(|s| s.ok()).collect()
        } else {
            let max_val: f32 = match spec.bits_per_sample {
                24 => 8388608.0,
                32 => 2147483648.0,
                _ => 32768.0,
            };
            reader.into_samples::<i32>().filter_map(|s| s.ok()).map(|s| s as f32 / max_val).collect()
        };
        (v, spec.sample_rate, spec.channels as usize, 1.0)
    };
    anyhow::ensure!(channels >= 1 && sr > 0, "{}: 声道か標本化レートが不正です", path.display());

    let mono: Vec<f32> = if channels > 1 {
        samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    } else {
        samples
    };
    let mono = if scale == 1.0 { mono } else { mono.iter().map(|s| s / scale).collect() };
    Ok((mono, sr))
}

/// Save mono f32 as 32-bit float WAV.
pub fn save_wav_mono(path: &std::path::Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        writer.write_sample(s.clamp(-1.0, 1.0))?;
    }
    writer.finalize()?;
    Ok(())
}

/// 既定の出力装置(WASAPI)の標本化周波数(読めなければ 48 kHz)。試聴の音は前もってこの周波数にしておく。
pub fn output_rate() -> u32 {
    lightvc_audio::host::pick(lightvc_audio::HostPref::Wasapi)
        .ok()
        .and_then(|h| h.default_output_device())
        .and_then(|d| d.default_output_config().ok())
        .map_or(48_000, |c| c.sample_rate())
}

/// 帯域制限つきのレート変換(rubato の sinc・変換器の遅れを詰め、長さを from → to の比に合わせる)。
pub fn resample(input: &[f32], from_sr: u32, to_sr: u32) -> Result<Vec<f32>> {
    if from_sr == to_sr || input.is_empty() {
        return Ok(input.to_vec());
    }
    let mut conv = lightvc_audio::RateConv::new(from_sr as usize, to_sr as usize, 1024)?;
    let want = (input.len() as f64 * to_sr as f64 / from_sr as f64).round() as usize;
    let delay = conv.output_delay();
    let mut out = Vec::with_capacity(want + delay + 2048);
    let mut chunk = Vec::new();
    let mut pos = 0;
    while out.len() < want + delay {
        let k = conv.input_frames_next();
        chunk.clear();
        chunk.resize(k, 0.0);
        let n = input.len().saturating_sub(pos).min(k);
        chunk[..n].copy_from_slice(&input[pos..pos + n]);
        out.extend_from_slice(conv.process(&chunk)?);
        pos += k;
    }
    out.drain(..delay);
    out.truncate(want);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_wav(name: &str, sr: u32) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("lightvc-audio-{name}-{}.wav", std::process::id()));
        let spec = hound::WavSpec { channels: 1, sample_rate: sr, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(&path, spec).unwrap();
        for s in [0i16, 16384, -16384, 8192] {
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
        path
    }

    /// 整数の WAV は標本化レートを保ち、-1..1 に尺度を合わせて読む(操作者の登録・自分で追加した声)。
    #[test]
    fn wav_keeps_its_rate_and_scales_integers() {
        let path = tmp_wav("int16", 24_000);
        let (x, sr) = load_audio_mono(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 24_000);
        assert_eq!(x, vec![0.0, 0.5, -0.5, 0.25]);
    }

    /// 区間の正弦波(周波数 f)を最小二乗で当て、(振幅・位相・当てた残りの SNR dB)。
    fn fit(y: &[f32], f: f64, sr: u32, a: usize, b: usize) -> (f64, f64, f64) {
        let w = |i: usize| 2.0 * std::f64::consts::PI * f * i as f64 / sr as f64;
        let (mut c, mut s) = (0.0f64, 0.0f64);
        for (i, &v) in y.iter().enumerate().take(b).skip(a) {
            c += v as f64 * w(i).cos();
            s += v as f64 * w(i).sin();
        }
        let n = (b - a) as f64 / 2.0;
        let (c, s) = (c / n, s / n);
        let (mut sig, mut err) = (0.0f64, 0.0f64);
        for (i, &v) in y.iter().enumerate().take(b).skip(a) {
            let m = c * w(i).cos() + s * w(i).sin();
            sig += m * m;
            err += (v as f64 - m).powi(2);
        }
        ((c * c + s * s).sqrt(), c.atan2(s), 10.0 * (sig / err).log10())
    }

    /// 48 kHz → 44.1 kHz と 44.1 kHz → 48 kHz の変換が高域(10 kHz)の正弦波を落とさず歪ませず、後半でずれない(線形補間だと数 dB 落ちて歪み、f32 の位置は長いほど狂う)。
    /// 変換器の遅れは整数に丸めて詰めるので、1 標本未満の一定の遅れは残る(当てた位相の差で、前半と後半で動かないことだけを見る)。
    #[test]
    fn resample_keeps_high_frequencies() {
        let f = 10_000.0f64;
        for (from, to) in [(48_000u32, 44_100u32), (44_100, 48_000)] {
            let x: Vec<f32> = (0..from as usize * 4).map(|i| (0.5 * (2.0 * std::f64::consts::PI * f * i as f64 / from as f64).sin()) as f32).collect();
            let y = resample(&x, from, to).unwrap();
            assert_eq!(y.len(), to as usize * 4);
            let h = y.len() / 2;
            let (a1, p1, s1) = fit(&y, f, to, 4096, h);
            let (a2, p2, s2) = fit(&y, f, to, h, y.len() - 4096);
            eprintln!("{from} → {to}: 振幅 {a1:.4} / {a2:.4}・当てた残りの SNR {s1:.1} / {s2:.1} dB・位相の差 {:.2e} rad", p2 - p1);
            assert!((a1 / 0.5 - 1.0).abs() < 0.01 && (a2 / 0.5 - 1.0).abs() < 0.01, "振幅 {a1} {a2}");
            assert!(s1 > 60.0 && s2 > 60.0, "SNR {s1} {s2}");
            assert!((p2 - p1).abs() < 1e-3, "位相が動く {}", p2 - p1);
        }
    }

    /// 同梱のプリセット(FLAC・48 kHz)が読める(`voices/` が無い環境では読み飛ばす)。
    #[test]
    fn flac_decodes_to_the_stream_length() {
        let Some(dir) = crate::voices::voices_dir() else {
            eprintln!("skip: voices/ が無い");
            return;
        };
        let path = dir.join("imouto.flac");
        let info = claxon::FlacReader::open(&path).unwrap().streaminfo();
        assert_eq!((info.sample_rate, info.channels), (48_000, 1));
        let (x, sr) = load_audio_mono(&path).unwrap();
        assert_eq!((sr, x.len() as u64), (48_000, info.samples.unwrap()));
        assert!(x.iter().all(|s| s.abs() <= 1.0) && x.iter().any(|s| s.abs() > 0.1));
    }
}
