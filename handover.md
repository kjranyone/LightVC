# 引き継ぎ(2026-12-10 — 段 P176 10 ms 版への差し替え完了・Windows 実機検証向け)

- **差し替え完了(Linux 側・2026-12-10)**: オーナーの承認を受け、core(`crates/lightvc-core/src/{snv_stream.rs,rvoc.rs,p_fixenv.rs,k3g_model.rs,lib.rs}`・`examples/snv_trace.rs`)・xtask(`crates/lightvc-xtask/src/main.rs`)・アプリ(`crates/lightvc-app/src/{state.rs,cli.rs,ui.rs}`)・CLAP(`crates/lightvc-clap/src/lib.rs`)・資料(`AGENTS.md`・`README.md`・`NOTICE`・`current/{README,RESEARCH,renderer,paper_snv,windows_handoff}.md`・`results/snv_p176/verdict.yaml`)をすべて 10 ms 版(`snv_p176_k3g16kv_f0_export` + `snv_p176_r240y/export_20k`・`LATENCY_SAMPLES = 480` = `10.0 ms`)へ同時に差し替え済み。
- **検証済み(Linux 開発機)**:
  - `cargo check --workspace --all-targets` / `cargo clippy --workspace --all-targets` / `cargo test --workspace --exclude lightvc-app --release` 通過。
  - `cargo test --release -p lightvc-core --features model-tests -- --nocapture --test-threads=1`: 20 本全通過(`parity_end_to_end` スペクトログラム相対差 `3.23e-5 / 2.85e-5`・波形 RMS `0.184 / 0.236 %`、`ship_gate` 未来不変性 0 標本・静的台帳 `20.0 ms < 30.0 ms`、`offline_bit_identical` / `parallel_bit_identical` 1 bit 一致)。
  - `cargo test --release -p lightvc-core --features model-tests gate_s_k3g16 -- --ignored --nocapture --test-threads=1`: 4 並列 6 回最悪 `p99 = 3.98 / 4.60 ms < 5.0 ms`(RTF `0.760 / 0.758`)。
- **Windows 実機で残る確認**:
  ```powershell
  mkdir -Force results\snv_p176_r240y
  scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p176_r240y/export_20k results/snv_p176_r240y/
  scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p176_k3g16kv_f0_export results/
  ```
  詳細は `current/windows_handoff.md` §3 を参照(`.\dev.ps1 -BuildOnly -Release`、`cargo test --workspace --release`、`gate_s_k3g16`、`cargo run -p lightvc-xtask -- package`、Studio One 等での PDC `480` サンプル整合確認)。

---

# 引き継ぎ(2026-12-10T08:52Z — 10 ms 版(段 P176)の製品の差し替えの途中)

## 状態(先に読む)

- **オーナーの答え(2026-12-10)**:
  1. 「3+低レイテンシ化」= 識別と質感の研究の線(段 P161〜P175・論文の系 5f・5g)を止め、製品の磨きと遅延の短縮へ。
  2. 聴き比べ `results/snv_p176/ear`(製品 15 ms 対 10 ms 版)に「**10ms版、いいじゃん**」。
  3. 差し替えの進め方を訊いた所で「Usage が切れそうなので一旦ここで終了し、handover」= **差し替えは未実施**。アプリ・CLAP の行を誰が直すか(私が直すか・アプリ担当に引き継ぐか)はまだ決まっていない。次の会話で最初に訊く。
- **10 ms 版の中身**: 変換網・前段・門は製品(C5F-K64)のまま。描画器だけを `snv_p176_r240y` に替え、描画器に渡す包絡の因果 3 点平滑(群遅延 240 標本 = 5 ms)を外した。アルゴリズム遅延 **720 → 480 サンプル(15.0 → 10.0 ms)**。
  - 学習: 平滑なし・時刻 t 揃え・DELAY 240 の描画器 `snv_p176_r240`(rvoc3hi から 20k 歩)を、今の製品の変換網の出力 `data/snv_p176_y`(版 x16 → 元の声・10221 本)の条件(確率 0.5)で 20k 歩学び足した。
  - 数値: devA 147 人 × k ∈ {0,7,12} で製品に対し UTMOS `−0.070`(線 `−0.03` を外す・オーナーは知った上で耳で採った)・目標への着地 M `+0.068`(k = 12 で `+0.090`)・CER 差なし。
- **確かめ済み(Linux 開発機)**:
  - 端から端の一致(`LVC_K3G_CAND=results/snv_p176_k3g16kv_f0_export cargo test --release -p lightvc-core --features model-tests cand_end_to_end -- --ignored --nocapture --test-threads=1`): スペクトログラムの相対の差 `3.2e−5` / `2.9e−5`・波形の最大差 RMS の `0.18` / `0.24 %`・先読み 0・台帳 `10.0 + 10 = 20.0 ms`。
  - 関門 S(`LVC_K3G=results/snv_p176_k3g16kv_f0_export ... gate_s_k3g16 -- --ignored`): 4 並列 p99 音楽つき `4.59`・音楽なし `4.39 ms`(同じ時の製品 `4.23 / 4.33`・計算量は同じ)。
- **新しい書き出し(消さない)**:
  - 描画器: `results/snv_p176_r240y/export_20k`(`weights.bin` `13,020,228 B`・sha256 `e4b0c4ee6957b9afbbd8ae1dd589257b256acff5b3e7a77de758098227a549c2`・manifest の const: `DELAY 240`・`env_smooth 0`・`sync_f0 false`・`half false`)。元の重み `results/snv_p176_r240y/snap/ema_20k.pt`・`last.pt`。
  - 製品の候補の書き出し: `results/snv_p176_k3g16kv_f0_export`(変換網の重みは `snv_p144_k3g16kv_f0_export` と同じ・端から端の fixture だけ新しい描画器で作り直した)。

## 差し替えで直す所(全て同時に。ずれると DAW の dry/wet でコムフィルタ)

1. core(私の担当): `crates/lightvc-core/src/snv_stream.rs` の `const PROD` → `"results/snv_p176_k3g16kv_f0_export"`・`LATENCY_SAMPLES` → `HOP + HOP`・`prod()` の `(720, 720)` → `(480, 480)`。`rvoc.rs` の試験の既定 `snv_p123_s/export_20k` → `snv_p176_r240y/export_20k`。`examples/snv_trace.rs` の `LVC_VOC` の既定。
2. xtask: `crates/lightvc-xtask/src/main.rs:98-99` の写す元 `results/snv_p123_s/export_20k` → `results/snv_p176_r240y/export_20k`(配布物の名前 `models/rvoc3hi` はそのまま)。
3. アプリ・CLAP(アプリ担当の持ち物・オーナーの許しが無ければ触らない): `crates/lightvc-app/src/state.rs:77` の `("rvoc3hi", "snv_p123_s/export_20k")`・`crates/lightvc-clap/src/lib.rs:154` の `_ => "snv_p123_s/export_20k"` → `snv_p176_r240y/export_20k`。`crates/lightvc-app/src/cli.rs:67` の説明文。GUI のクレジット(`ui.rs` の `render_credits`)の出力部の記述。
4. 資料: `AGENTS.md` の製品の経路(出力部・遅延 10.0 ms・関門 S の値)と「消してはならない書き出し」(新しい 2 つを足し、`snv_p123_s/export_20k` を旧製品へ)・`current/README.md` §1・`NOTICE`(描画器の系譜 rvoc3hi → snv_p123_s → r240 → r240y・学習データの出所は同じ)・`current/paper_snv.md` の採用の記録。
5. Windows: `scp -r ch160:/home/kojirotanaka/kjranyone/LightVC/results/snv_p176_r240y/export_20k results/snv_p176_r240y/` と `results/snv_p176_k3g16kv_f0_export`。関門 S と DAW の遅延の報告(480)を実機で確かめる。

## 今日の研究の結論(段 P171〜P178・論文 rev363〜377)

- 系 5f: 自己の対で測る物差し(対の隔たり・fd12)は写しを当たりと採点する。声を跨ぐ分布の物差し xfd12 は写しと潰れを拒むが、質感に盲目で耳が聞き分けた差を分けない(悪化の拒否にだけ使う)。
- 系 5g: 規則の内では、質感と漏れの釣り合いは符号が運ぶ量で決まり、製品はその上に在る(級の入れ替え・声を跨ぐ分布の敵対・2 次の包絡の項・表に音素の無い発声は全て外れ)。
- 段 P177: 描画器への高さの時刻合わせ(写しで PESQ +0.12)は変換で UTMOS −0.019 → 入れない(Python の `SNV_F0SYNC`・Rust の manifest `sync_f0` は既定で切のまま残した)。
- 段 P176 step d(12.5 ms = 2 点の平滑・`--half 1`)と段 P178(15 ms の描画器を今の製品の出力で学び足す)は、10 ms 版の耳の答えで不要になり、学習の途中で止めた。Rust の `half` の規約(manifest `const.half`)は実装済み・未使用。

## 作業ツリー

- 未コミットの変更が多い(core の `snv_stream.rs` に `sync_f0`・`half` の規約と候補の試験の遅延の読み方・`training/` の各道具・論文と RESEARCH)。コミットは頼まれたときだけ。
- 走っている物: 聴き比べのページの配信 `ear_serve.py`(PID 643955)と cloudflared(PID 916681・`https://violations-are-quantities-deposits.trycloudflare.com/<token>/p176/`・token は `results/snv_p104/ear_site.token`)。学習と評価は全て止めた。
- 一時の置き場(scratchpad)に在った道具はリポジトリへ写した: `training/snv_diag/ear_serve.py`(聴き比べのページの配信)・`p177_sync_probe.py`(段 P177 の発見の写し合成)・`p176_lag_probe.py`(段 P176 の相互相関の遅れ)・`p175_ownonly_probe.py`・`p175_ownonly_harvest_probe.py`(前段の誤った有声と跳びの探り)・`results/snv_p173/xm_smoke_floors.txt`(段 P173 の `--xm` の煙の値)。prereg に「scratchpad の …」と在るのはこれらの元。

## 次のエージェントへ(2026-12-10 時点・ゴールはオーナーが止めた)

- **最初に読む**: `AGENTS.md` → `current/README.md` → この節 → `current/RESEARCH.md` の先頭の追記(段 P170〜P177)→ `current/paper_snv.md` の段 P171〜P178 と末尾の版の記録(rev363〜378)。
- **最初にする事**: オーナーに「10 ms 版への差し替えで、アプリと CLAP の既定の描画器の行(`state.rs:77`・clap `lib.rs:154`)を私が直してよいか、アプリ担当に回すか」を訊き、上の「差し替えで直す所」1〜5 を同時に行う。採用を論文(README §1・paper の採用の記録)に書くのは差し替えの後。
- **オーナーの方向(12-10)**: 識別と質感の研究の腕(声を跨ぐ項・新しい符号・生成器)は新しく立てない。製品の磨き(測れる欠陥)と遅延の短縮。ゴール「最高品質まで進めて」は 12-10 にオーナーが止めた。
- **使える道具(今日のもの)**:
  - devA の変換の行と対差: `cd training && bash snv_diag/p177_deva.sh <腕>`(腕 = base・sync・r240・r240y・h360y・p178y・1 本 約 1 時間 45 分・GPU に 2 本まで並べられる)→ `uv run --no-sync python snv_diag/p177_pool.py`(`results/snv_p177/pool.json`)。腕を足すときは sh の case に描画器の ckpt を書く。
  - 描画器の学び足し: `train_snv_p128.py --smooth --sync_f0 --delay --ycond --ydir --init --half`(`--half 1` は 12.5 ms 形・`--smooth 0 --sync_f0 0 --delay 360` と組む)。手元の RTX 3080 で 1 本 約 2 時間・2 本並べると 約 4 時間。変換網の出力の条件は `snv_p128_ycond.py 0 1 out=… xf=… mem=…`(600 声で 約 4 分)。
  - 描画器の書き出し: `export_rvoc.py --ckpt … --out …`(manifest の const に `env_smooth`・`sync_f0`・`half` が入る・Rust の `SnvStream::load` がそれを読む)。
  - 聴き比べ: `snv_diag/p176_ear.py`(make と `arm=page`)。配信が止まっていたら `python3 training/snv_diag/ear_serve.py results/snv_p104/ear_site 8765` と `~/.local/bin/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8765`(URL は起動ごとに変わる)。
  - 声を跨ぐ分布の物差し: `snv_diag/p171_xdist.py`(悪化の拒否にだけ使う・系 5f)。
- **守る事(今日踏んだもの)**:
  - GPU: 変換網の学習は 3 本まで(6 本で記憶が尽きる)・`--xadv` の腕は 1 本 約 8 GB で 2 本まで。NVML が使えないので空きは `torch.cuda.mem_get_info()` で見る。
  - 背景で `cmd &` の後の行は作業ディレクトリが戻る事がある: PID やログの書き先は絶対の道で書く。
  - 登録の前に、同じ問いを測った段が論文に無いか問いの言葉で grep する(段 P175 で段 P111 を見落とした)。
  - 物差しの線を絶対の値で置く前に、製品にも同じ偏りが無いかを確かめる(段 P176 の align_best の線の誤り)。

---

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
