# 引き継ぎ(2026-12-05 — 段 P144 C5F-K64 の製品採用・アプリ担当と Windows 向け)

- **オーナー(2026-12-05)**: 盲検の聴き比べ `results/snv_p144/ear` で「k64のほうが良さそう」、レイテンシが同じと答えた上で「差し替える」。記録は `results/snv_p144/verdict.yaml`。
- **変わった書き出しは K3G の 1 つだけ**: `results/snv_p144_k3g16kv_f0_export`(`models/k3g/`・`weights.bin` `145,815,928 B`・sha256 `49098c22a101329484e754048163239269c7d761f1d52ccf551fa3052a75fc5c`・`manifest.json` `39,535 B`・sha256 `4f154f6db9278d75c5e026ad30b9931e02bda975d2865d1d3987f5acb9aae4b1`)。前段の追跡器は同梱で、`SnvStream::load` の呼び出しは同じ。遅延は 720 標本のまま。
- **Rust の推論コードの変更**: `crates/lightvc-core/src/p30_model.rs` の符号の次元を書き出しから読む形に替えた(次元 32 の書き出しでは出力が 1 bit 同じ)。ファイル変換の流れ作業(`SnvStream::offline`)とまとめた登録(`enroll`)も追跡器の前段を通す(`process_chunk_v5`・逐次と 1 bit 同じ)。Windows でもモデルの試験を回す。
- **アプリ担当が直す所**(作業ツリーから起動したときの既定名・配布物の `models/k3g` は package で新しくなる): `crates/lightvc-app/src/state.rs:76` と `crates/lightvc-clap/src/lib.rs:153` の `snv_p126_k3g16kv_export` → `snv_p144_k3g16kv_f0_export`。`crates/lightvc-app/src/cli.rs:64` の説明の文も同じ。GUI のクレジット(`ui.rs` の `render_credits`)は `NOTICE` の `models/k3g` の段落(回路 `snv_p144{a,b,e}_c`・追跡器 `snv_p133_t5`)に合わせる。
- **Windows で取る物**: `scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p144_k3g16kv_f0_export results/`

---

# 引き継ぎ(2026-12-03 — 段 P138 C5F の製品採用・Windows 実機とアプリ担当向け)

## 2026-12-03 の差し替え(先に読む)

- **オーナーの耳の関門(2026-12-03)**: 聴き比べ `results/snv_p138/ear`(製品 対 C5F・14 項目)に対し **「聞いた。かなり良くなったね」**、高さの追跡の物差しの外れを示した上で **「採用する」**。記録は `results/snv_p138/verdict.yaml`。
- **変わった書き出しは K3G の 1 つだけ**(門と描画器は段 P126 のまま):
  - 変換網 + 追跡器: `results/snv_p138_k3g16kv_f0_export`(`models/k3g/`・`weights.bin` `145,643,896 B`・sha256 `1628a8b5bca63c29542ed9eebc14b6757bedf9ec7e8d175fa8ca52cc013f644d`・`manifest.json` `39,546 B`・sha256 `45dfe1b7f75e3add327b3e41bcdff4d6bc150e5768d22d8dc32a68b69f37d996`)。`manifest.json` の `cfg.f0 = "v5_veto"` と同梱の `f0v5.*` を見て、`SnvStream::load(front_gate, k3g, voc)` が前段 v5_veto を自動で組む(呼び出し側の変更は不要・アルゴリズム遅延は 720 標本のまま)。
- **Linux 側で直した所**: `crates/lightvc-xtask/src/main.rs`(配布物の `models/k3g` の写す元)・`crates/lightvc-core`(製品の試験を新しい書き出しへ・`examples/snv_trace.rs` の既定・追跡器 `p_f0v5.rs`)・`NOTICE`・`AGENTS.md`・`current/README.md`・`current/windows_handoff.md`。
- **アプリ担当が直す所**(作業ツリーの `results/` から起動したときの既定名・配布物の `models/k3g` は package で新しくなる):
  - `crates/lightvc-app/src/state.rs:76` — `("k3g", "snv_p126_k3g16kv_export")` → `"snv_p138_k3g16kv_f0_export"`
  - `crates/lightvc-clap/src/lib.rs:153` — `"k3g" => "snv_p126_k3g16kv_export"` → `"snv_p138_k3g16kv_f0_export"`
  - `crates/lightvc-app/src/ui.rs` の `render_credits`(1229 行付近の「変換モデル K3G-v4 (models/k3g)」)— `NOTICE` の `models/k3g` の段落(回路 `snv_p133{a,b,e}_c` と追跡器 `snv_p133_t5` の学習データ)と同じ内容に。`ui.rs:423`・`cli.rs:3, 21, 64` の説明文の `K3G-v4`・`P126` も。
- **Windows で取る物**: `scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p138_k3g16kv_f0_export results/`(モデルの試験も回すなら `results/pfront_export_p138_v5f` と `results/snv_p138_f0v5_export` も)。
- **実時間の手当て(2026-12-04)**: 倍読みの拒否が使う v4 の読みを写し側の高さだけに絞り、そのスレッドの仕事をブロックあたり約 0.2 ms 減らした(出力は 1 bit 同じ)。
- **Windows で確かめる事**: 関門 S(`cargo test --release -p lightvc-core gate_s_k3g16 -- --ignored --nocapture --test-threads=1`・既定で新しい書き出しを測る)。門の段のスレッドが 2 本増えたので、P コアの少ない機械での p99 を必ず見る。

---

# 引き継ぎ(2026-11-28T10:26Z — Windows 実機向け)

最初に `AGENTS.md`・`current/README.md`・`current/windows_handoff.md`・`current/windows_app_integration.md`・`current/paper_snv.md`(rev247)を読むこと。

## 現在の状態(段 P126 製品採用・Linux 側完了 → Windows 実機へ引き継ぎ)

- **オーナーの耳の関門(2026-11-28)**: 試聴パッケージ `results/snv_p126/ear/index.html` に対し **「うーん、ええんちゃう」** の判定で **ADOPTED 昇格完了**。
- **製品の既定書き出し(GUI・CLI・CLAP/VST3・配布物 `xtask package`)を段 P126 構成へ切り替え済み**:
  - 前段 + 瞬時マスク門(`v4_dual` + `inst_mask = true`): `results/snv_p126_gate_export` (`models/front_gate/`・`weights.bin` `20,888,584 B`・sha256 先頭 `4efdc07af3a2391a`)
  - 変換網 `K3G-v4` (`snv_p125{a,b,e}_c`・f16 kv・`target_v4 = true`・`fb = anch`): `results/snv_p126_k3g16kv_export` (`models/k3g/`・`weights.bin` `135,379,140 B`・sha256 先頭 `5afd51c2fdc5a487`)
  - 描画器 `snv_p123_s` (`delay = 480`・`env_smooth = 0.25`・アルゴリズム遅延 720 標本 = `15.0 ms`): `results/snv_p123_s/export_20k` (`models/rvoc3hi/`・`weights.bin` `13,020,228 B`・sha256 先頭 `7984a4226b8af238`)

## Windows 実機で行う手順

1. **リポジトリ同期と書き出しの取得**(`results/` は `.gitignore` 対象のため Linux 開発機 `ch160` から取得する):
   ```powershell
   git pull
   mkdir -Force results\snv_p123_s
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p126_gate_export results/
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p126_k3g16kv_export results/
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p123_s/export_20k results/snv_p123_s/
   # cargo test --release -p lightvc-core の全一致試験を通すための更新・追加 fixture:
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/pfront_export_p100 results/
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/pfront_export_p124 results/
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p45_gate_t80_export results/
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p45_gate_t80_export_v3 results/
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_k3g_export results/
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_k3g16_export results/
   scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_k3g16kv_export results/
   ```
2. **ビルド・一致試験・関門 S・配布パッケージ生成**:
   - GPUI アプリのビルド(`fxc.exe` が PATH に必要・`.\dev.ps1 -BuildOnly` が自動で PATH に追加・標準ビルドでネイティブ COM ASIO 対応):
     ```powershell
     .\dev.ps1 -BuildOnly -Release
     ```
   - Rust 全一致・未来不変性・遅延台帳試験:
     ```powershell
     cargo test --workspace --release -- --test-threads=1
     ```
   - 4 スレッド実時間関門 S(既定で `results/snv_p126_k3g16kv_export` を計測):
     ```powershell
     cargo test --release -p lightvc-core gate_s_k3g16 -- --ignored --nocapture --test-threads=1
     ```
   - CLAP / VST3 バンドルと Windows 配布 zip(`target/LightVC-0.1.0-windows.zip`)の生成:
     ```powershell
     cargo run -p lightvc-xtask -- package
     cargo run -p lightvc-xtask -- install
     ```
3. **実機リアルタイム・GUI・DAW 確認**(`current/windows_handoff.md` §3・`current/windows_app_integration.md` 参照):
   - `lightvc-app realtime-snv --operator <自分の声.wav> --target <目標の声.wav> --threads 4 --seconds 300` および `lightvc-app gui` でのリアルタイム変換・耳での確認。
   - DAW(Studio One 等)での VST3 / CLAP 読み込みと PDC(`SnvStream::LATENCY_SAMPLES = 720` = 15.0 ms + バッファ)整合確認。

## ここまでの研究結論(2026-11-27〜28)

| 段 | 問い | 結果 |
| --- | --- | --- |
| P120〜P121 | 「原音→T」劣化と K 上乗せ雑音の分解 | オーナー判定「1-> たぶんL。Tにもある」「原音→Tで大幅劣化してるから、耳に出す意味なしｗ」。① P97/P114 の破損 `f0` 学習・② 前段 v3.1 高さ誤り・③ 因果平滑の 1 フレームずれを特定 |
| P122〜P123 | 教師 `harvest` `f0` + `(t-1)·HOP` 時刻同期での描画器回復 | **`snv_p123_s` 採択**: 教師写し錨 PESQ `3.6499`・36 声 `3.2494`・Rust `rvoc` 一致 `2.04e-5` |
| P124 | 因果高さ追跡 `f0_net`/`f0_voc` 分離(`v4_dual`) + 既存 `K3G` 検証 | Step a(因果写し PESQ `3.5404`・`am_db +0.34 dB`・P108 耳 6 地点 `[0.02,0..0]`)PASS。Step b `R3` は `k=12` の `M`(`−0.0658`)のみ `K3G` の有声分布依存で外れ → P125 へ |
| P125 | 前段 `v4` 全コーパス特徴での `K3G` 3 系(`snv_p125{a,b,e}`)一からの学び直し | `P125_anch` が `devA` `k=0,7`(CER `−0.0040`・`M +0.0373`)・**`k=12`(CER `−0.0025`・`M +0.0219`[`0.4143`])**・`P120`(`K 2.3037`・`Kc0 3.1020`・`d2 1.217`)・`zz95`・`ff216 0.1041` を全通過。伴奏単体 `pad_db` のみ `hyst=[40,100]` 待ち未マスクで外れ → P126 へ |
| P126 | 門の持続ヒステリシス待ち中および単発手拍子(`gate_p ≥ 0.8`)への瞬時 STFT マスク適用 | **`ADOPTED`(全客観関門 + Rust + 耳「うーん、ええんちゃう」PASS)**: `lead0 pad_db = −24.61 dB`・`claplead15 = −33.41 dB`、`devA` `k=0,7`(CER `−0.0050`・`M +0.0351`)・`k=12`(CER `−0.0057`・`M +0.0307`[`0.4238`])・`P120`・`zz95`・`ff216`・Rust 一致・並列 1 bit 一致・4 スレッド関門 S(`p99 = 4.89 / 4.67 ms < 5.0 ms`)全て通過し製品の既定へ昇格 |
