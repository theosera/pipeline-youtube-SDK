# CLI リファレンス

`pipeline-youtube` コマンドの全フラグ一覧と挙動です。

## `--help` 出力

```
Usage: python -m pipeline_youtube.main [OPTIONS] [URL]

  Process a YouTube playlist or single-video URL end-to-end.

Options:
  --dry-run                       Do not write to vault; print to stdout only.
  --handson                       Build a step-by-step hands-on tutorial from
                                  ONE long-form talk video URL (slide-based
                                  presentation). Writes per-step notes + MOC
                                  under 'Permanent Note/09_YouTube学習
                                  _Session_only'. Reads config.handson.json by
                                  default. See docs/handson-mode.md.
  --concurrency INTEGER RANGE     Videos in parallel (1-8). Higher is faster
                                  but raises API-rate/CPU load.  [default: 3;
                                  1<=x<=8]
  --transcript-concurrency INTEGER RANGE
                                  Fan-out for the upfront caption-transcript
                                  cache warm-up (1-16). Default 8 (or
                                  config.json transcript_concurrency).
  --llm-concurrency INTEGER RANGE
                                  Cap concurrent LLM provider calls (1-32),
                                  independent of --concurrency. Default
                                  unbounded (or config.json llm_concurrency).
  --download-concurrency INTEGER RANGE
                                  Cap concurrent video downloads (1-32),
                                  independent of --concurrency. Default
                                  unbounded (or config.json download_concurrency).
  --cache-dir PATH                Persistent cache root for transcripts/videos/
                                  code/LLM output. Default
                                  ~/.cache/pipeline-youtube (or config.json
                                  cache_dir / $PIPELINE_YOUTUBE_CACHE).
  --no-cache                      Disable the persistent cache entirely
                                  (recompute everything).
  --cache-llm-synthesis           Also cache Stage 05 synthesis LLM output (off
                                  by default). Stage 02/04/router output is
                                  cached either way.
  --skip-synthesis                Skip stage 05 after 01-04 finish.
  --synthesis-only                Skip stages 01-04 and re-run only stage 05
                                  against existing 04 md files for today's
                                  date.
  --force-video TEXT              Force reprocess specific video IDs even if
                                  checkpoint shows complete. Repeatable.
  --capture-format [auto|webp|gif]
                                  Capture output format. Default auto
                                  picks WebP when possible.
  --model TEXT                    Claude model alias for stages 02/04/05
                                  (sonnet, haiku, opus, or full ID).
  --min-playlist-size INTEGER RANGE
                                  Skip stage 05 when fewer than N videos
                                  succeed (default 3).  [default: 3;
                                  1<=x<=100]
  --max-chapters INTEGER RANGE    Cap β's chapter count via prompt constraint.
                                  Unset = let β decide.  [1<=x<=30]
  --config PATH                   Override config.json path.
  --help                          Show this message and exit.
```

## フラグ詳細

### 入力関連

- **`URL`** (引数): YouTube プレイリスト URL (`.../playlist?list=...`) または単一動画 URL (`.../watch?v=...`)。省略時は usage を表示して exit 2。

### 実行モード

- **`--dry-run`**: Vault への書き込みを一切行わず、stdout に生成内容を出力。`config.json` の `vault_root` 存在チェックは依然必要 (実際の書き込みはしない)。
- **`--skip-synthesis`**: 動画単位の 01〜04 のみ実行。プレイリスト単位の Stage 05 はバイパス。
- **`--synthesis-only`**: 今日の日付のプレイリストフォルダ配下にある既存 `04_Learning_Material/*.md` を読み込み、Stage 05 のみ再実行。α/β/leader の章立てを作り直したいときに使う。当日の 04 フォルダが無いと `click.UsageError` で exit。
- **`--stop-after-capture`**: Phase 1 実行。Stage 01〜03 を動画単位で完了させて停止する。続けてユーザーが Obsidian 上で 02_Summary.md を校閲し `reviewed: true` に書き換える運用向け。
- **`--resume-reviewed`**: Phase 3 実行。Stage 01〜03 をスキップし、02_Summary.md の frontmatter `reviewed: true` が付いた動画だけを対象に Stage 04〜05 を走らせる。`--synthesis-only` とは異なり Stage 04 を含めて再実行する。探索は Phase 1 のプレイリストフォルダを「`--run-timestamp` の canonical フォルダ → 残りの当日 (新しい順) → それ以前の日 (新しい順)」でたどるため、**校閲が翌日になっても `--run-timestamp` を渡し直す必要はない**。別日のフォルダを採用したときは `[resume] <video_id>: reviewed on YYYY-MM-DD` を表示する。判定はあくまで `reviewed: true` が先で、日付は同順位のときの並び順である — つまり**当日のフォルダがあっても、そこが未承認なら前日の承認済みが選ばれる** (同日に Phase 1 を流し直した直後がこれに当たる)。未来日付のフォルダは対象外。当日より前のフォルダは、日付を除いたタイトルが完全一致するものだけを見る (当日は従来どおり部分一致)。
- **`--handson`**: 単一長編動画 (スライド提示の講演) からハンズオン教材を生成する専用モード。通常の 01〜05 を置き換え、転写 → LECTURE/QA/TIPS 区間分類 → ステップ計画 (Q&A/Tips 知見の無損失割当) → ステップ毎の窓クリップ → ステップノート + MOC + 巻末 Q&A/Tips まとめを `Permanent Note/09_YouTube学習_Session_only` 配下 (08 と同一ユニット構造) へ書く。既定 config は `config.handson.json` (`--config` で上書き可)。単一動画 URL 必須 (playlist は UsageError)。`--sub-agents`/`--video-range`/`--synthesis-only`/`--resume-reviewed`/`--stop-after-capture`/`--skip-synthesis`/`--local-media` とは排他。詳細は `docs/handson-mode.md`。

### 並列処理

- **`--concurrency N`** (1〜8, default 3): 動画単位を `asyncio.Semaphore(N)` で並列に回す。Whisper (tier 3 文字起こし) は内部の bounded semaphore (既定 1、`config.json` の `whisper_concurrency` で変更可) で同時数を絞り、他段は並列。
- **`--transcript-concurrency N`** (1〜16, default 8, `config.json` の `transcript_concurrency` でも指定可): メイン処理に先立ち、対象動画の字幕 (official/auto tier) を高並列でプリフェッチして transcript キャッシュを温める。字幕取得は軽い network I/O なので `--concurrency` より高く回せる。各動画の Stage 01 はキャッシュヒットになり、重い後段に律速されず取得が重なる。Whisper は重く専用セマフォ管理のため対象外。`--no-cache` 時・`--resume-reviewed` 時はスキップ。

#### 資源別の同時実行上限 (ステージ・パイプライン化)

`--concurrency`（動画数）とは独立に、ステージ種別ごとの資源を別枠で上限管理する。動画数を上げても特定資源を過剰subscribeせず、各資源を独立に使い切れる。既定はいずれも無制限（=従来挙動）。

- **`--llm-concurrency N`** (1〜32, `config.json` の `llm_concurrency`): 同時 LLM 呼び出し数の上限。`--concurrency` を上げても API レート/接続を超過させない。Stage 02/04/router/synthesis すべての invoke を対象。キャッシュヒットは枠を消費しない。
- **`--download-concurrency N`** (1〜32, `config.json` の `download_concurrency`): 同時動画ダウンロード (yt-dlp) 数の上限。Stage 03 本体と並列プリフェッチの両方を対象。
- Whisper は別枠 `whisper_concurrency`（既定 1）で従来どおり管理。

### キャッシュ

content-addressed な永続キャッシュ (`pipeline_youtube/cache.py`) をリポジトリ外・Vault 外 (既定 `~/.cache/pipeline-youtube/`) に保存し、再実行・`--synthesis-only` をほぼ即時化する。動画由来物は git 追跡しない。

- **`--cache-dir PATH`**: 保存先を上書き。優先順位は `--cache-dir` > `config.json` の `cache_dir` > 環境変数 `$PIPELINE_YOUTUBE_CACHE` > 既定 (`$XDG_CACHE_HOME`/pipeline-youtube または `~/.cache/pipeline-youtube`)。
- **`--no-cache`**: キャッシュを完全に無効化し、毎回再計算する。
- **`--cache-llm-synthesis`**: Stage 05 (α/β/leader/reviewer) の LLM 出力もキャッシュする。既定では合成は毎回 fresh に再生成し、決定論的な transcript/動画/code と Stage 02/04/router の LLM 出力のみキャッシュする。
- 名前空間: `transcript/{video_id}/{tier}/{lang}`、`video/{video_id}/{fmt}` (`cache_max_video_bytes` で LRU 退避)、`code_fetch/{sha256(url)}`、`llm/{sha256(provider+model+system+prompt)}`。

### Stage 03 (Capture)

- **`--capture-format {auto,webp,gif}`** (default `auto`):
  - `auto`: ffmpeg に libwebp があれば `direct` WebP、なければ `gif2webp` 経由 WebP、両方無ければ native GIF にフォールバック。
  - `webp`: WebP を強制。エンコーダが無ければ `format_unavailable` で 03 は失敗。
  - `gif`: 2-pass palette の GIF を必ず出力。
  - どの形式でも、窓の中で絵の変化が 2 回以下の場面 (止まったスライド、字幕が出るだけ、スライドが 1 回替わるだけ) は、いちばん長く映っている絵の静止画 1 コマになる。3 回以上なら今までどおり動く画像。

### AI モデル

- **`--model`** (default `sonnet`): Stage 02 (要約) / 04 (学習材料) / 05 (synthesis) が使う LLM モデル。`sonnet` / `haiku` / `opus` のエイリアス、または full ID (`claude-sonnet-4-6` 等)。

### Stage 05 (Synthesis) チューニング

- **`--min-playlist-size N`** (default 3, 1〜100): Stage 05 を起動する最低動画成功数。`--synthesis-only` でも適用。
- **`--max-chapters N`** (1〜30, default 未指定): β (ChapterArchitect) に章数上限をプロンプトで指示。未指定なら β が内容量に応じて自動決定 (3 章以上)。

### リトライ / 再実行

- **`--force-video VIDEO_ID`** (繰り返し可): checkpoint で完了扱いになっている video_id を無視して再処理。例: `--force-video abc123 --force-video xyz789`

### 設定

- **`--config PATH`**: デフォルトは repo root の `config.json`。別環境用 JSON を渡したいときに使う。

## よく使うパターン

```bash
# プレイリストを通常実行 (01〜05)
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx"

# 動作確認 (API 課金なし・書き込みなし)
uv run python -m pipeline_youtube.main "<URL>" --dry-run

# CI / 試運転用に軽く
uv run python -m pipeline_youtube.main "<URL>" --model haiku --capture-format gif --skip-synthesis

# 5 本同時処理
uv run python -m pipeline_youtube.main "<URL>" --concurrency 5

# 04 を作り直さずに 05 だけ作り直す (同日)
uv run python -m pipeline_youtube.main "<URL>" --synthesis-only --max-chapters 6

# 単一動画 (Stage 05 は 3 本未満なので自動スキップ)
uv run python -m pipeline_youtube.main "https://www.youtube.com/watch?v=VIDEO_ID"
```

## Exit コード

- `0`: 正常完了
- `1`: プレイリストに動画が 1 本も無かった / フェッチ失敗
- `2`: URL 未指定 (usage 表示)
- その他: Python 例外 — traceback が stderr に出力される
