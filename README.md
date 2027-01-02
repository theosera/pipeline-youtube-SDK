# pipeline-youtube-SDK

> **[pipeline-youtube](https://github.com/theosera/pipeline-youtube) のマルチ LLM SDK バージョン**

YouTube プレイリスト → Obsidian Vault 自学自習用学習レポート生成パイプライン。

元リポジトリの `claude -p` CLI サブプロセス依存を排除し、**Ollama / LM Studio / Anthropic / OpenAI / Gemini** の各 LLM バックエンドを直接 SDK 経由で呼び出す設計に変更。

## 元リポジトリとの主な違い

| 項目 | pipeline-youtube (CLI版) | pipeline-youtube-SDK |
|---|---|---|
| AI 呼び出し | `claude -p` subprocess (OAuth) | SDK 直接呼び出し (API キー / ローカル) |
| 認証 | `claude login` (OAuth セッション) | API キー or ローカル (認証不要) |
| 対応 LLM | Claude のみ | Ollama, LM Studio, Anthropic, OpenAI, Gemini |
| ステージ別モデル | モデル名のみ切替 | プロバイダー + モデルを個別指定可 |
| CI/サーバー実行 | 不可 (OAuth 依存) | 可能 (API キー設定のみ) |
| コスト | Claude Pro/Max 定額 | ローカル LLM: 無料 / クラウド API: 従量課金 |

## アーキテクチャ

```mermaid
graph TD
    subgraph "Pipeline Stages"
        R["Stage 00.5 Router"]
        S01["Stage 01 Scripts"]
        S02["Stage 02 Summary"]
        S03["Stage 03 Capture"]
        S04["Stage 04 Learning"]
        S05["Stage 05 Synthesis"]
    end

    subgraph "Provider Layer"
        BASE["LLMProvider ABC"]
        OAI["OpenAICompatibleProvider"]
        ANT["AnthropicProvider"]
    end

    subgraph "Backends"
        OLLAMA["Ollama<br/>Qwen, Kimi, ..."]
        LMSTUDIO["LM Studio"]
        OPENAI["OpenAI API"]
        ANTHROPIC["Anthropic API"]
        GEMINI["Gemini API"]
    end

    R & S02 & S04 & S05 --> BASE
    S01 --> |"YouTube字幕 / Whisper"| S01
    S03 --> |"yt-dlp / ffmpeg"| S03
    BASE --> OAI & ANT
    OAI --> OLLAMA & LMSTUDIO & OPENAI & GEMINI
    ANT --> ANTHROPIC

    style BASE fill:#4a9eff,color:#fff
    style OAI fill:#10b981,color:#fff
    style ANT fill:#d97706,color:#fff
    style OLLAMA fill:#6366f1,color:#fff
    style LMSTUDIO fill:#6366f1,color:#fff
    style OPENAI fill:#6366f1,color:#fff
    style ANTHROPIC fill:#6366f1,color:#fff
    style GEMINI fill:#6366f1,color:#fff
```

> **ポイント**: Ollama / LM Studio / OpenAI / Gemini はすべて OpenAI 互換 API (`/v1/chat/completions`) を提供するため、`OpenAICompatibleProvider` 一つで統一的に扱えます。Anthropic のみ独自 API のため専用プロバイダーを使用します。

## セットアップ

```bash
# 前提: Python 3.13 以上, uv, yt-dlp, ffmpeg が PATH にあること
git clone https://github.com/theosera/pipeline-youtube-SDK.git
cd pipeline-youtube-SDK
uv sync

# commit の前の検査 (ruff など・gitleaks による秘密情報スキャン) を手元で回す — 任意。
#   uv run python -m pre_commit run              # staged の変更だけ
#   uv run python -m pre_commit run --all-files  # ruff などはリポ全体を見る
# ⚠️ gitleaks は --all-files でも staged の変更しか見ない (`gitleaks git --staged`)。
#   リポの履歴の秘密スキャンは CI の Secret scan (gitleaks) ジョブが必ず走らせる。
#   手元で同じものを回すなら: uv run python -m pre_commit run gitleaks-ci --hook-stage manual
# git hook としては入れない: リポで追跡しているディレクトリを hook の置き場にすると、
#   checkout・pull した枝に入っているスクリプトがそのまま実行されるため。

# Whisper フォールバック (3次) を使う場合は別途インストール:
#   uv sync --extra whisper
# ★重要: Whisper は optional extra なので、素の `uv run ...` は実行時に環境をロックへ
#   同期し直して Whisper を毎回アンインストールする。Whisper を効かせる実行は必ず
#   `uv run --extra whisper ...` を使うこと。字幕が IP ブロックされた動画は、この
#   Whisper フォールバック (音声から文字起こし) だけが命綱になる。
# ⚠️ extras (whisper / mlx) が引く torch は、ロック (uv.lock) では 2.13.0
#   (GHSA-rrmf-rvhw-rf47 が直った最初の版)。これには次の 2 つの制約がある:
#   - free-threaded の Python 3.13 (3.13t) 用の wheel が無い (torch 2.12.1 以降)。
#     3.13t では extras を入れられないので、通常の 3.13 を使う。free-threaded
#     が要るときに 3.14t へ移れるのは whisper の extra だけ: mlx の extra は、
#     ロックの mlx (0.31.2) に free-threaded 用の wheel が無いので、3.13 / 3.14
#     とも通常の interpreter が要る。
#   - macOS 用の wheel は macOS 14 以上の Apple Silicon 向けだけ
#     (前の 2.11.0 は macOS 11 以上だった)。

# 編集可能インストール
uv pip install -e .

# 設定ファイルを作成
cp config.example.json config.json
# config.json で vault_root と providers/models を設定
```

### Ollama を使う場合 (推奨: 無料)

```bash
# Ollama をインストール: https://ollama.com
# モデルをダウンロード
ollama pull qwen3:8b

# config.json はデフォルトで Ollama を使用するので、
# vault_root を設定するだけで動作します
```

### Anthropic API を使う場合

```bash
export ANTHROPIC_API_KEY=sk-ant-api03-xxxxx

# config.json の models セクションを変更:
# "stage_02": {"provider": "anthropic", "model": "sonnet"}
```

### LM Studio を使う場合

```bash
# LM Studio を起動し、モデルをロード
# デフォルトで http://localhost:1234/v1 でサーバーが起動

# config.json:
# "models": {"stage_02": {"provider": "lmstudio", "model": "loaded-model-name"}}
```

## config.json の構成

```json
{
  "vault_root": "/path/to/your/Obsidian Vault",
  "providers": {
    "ollama":    {"base_url": "http://localhost:11434/v1"},
    "lmstudio":  {"base_url": "http://localhost:1234/v1"},
    "anthropic": {"api_key": "${ANTHROPIC_API_KEY}"},
    "openai":    {"api_key": "${OPENAI_API_KEY}"},
    "gemini":    {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                  "api_key": "${GEMINI_API_KEY}"}
  },
  "models": {
    "router":   {"provider": "ollama", "model": "qwen3:8b"},
    "stage_02": {"provider": "ollama", "model": "qwen3:8b"},
    "stage_04": {"provider": "anthropic", "model": "sonnet"},
    "alpha":    {"provider": "ollama", "model": "qwen3:8b"},
    "beta":     {"provider": "ollama", "model": "qwen3:8b"},
    "leader":   {"provider": "anthropic", "model": "sonnet"},
    "reviewer": {"provider": "anthropic", "model": "haiku"}
  }
}
```

> **混合構成の例**: Router は Ollama のローカルモデル (高速・無料)、Leader は Anthropic Claude (高品質) のように、ステージごとに異なるプロバイダーを使い分けられます。

### ランタイムのモデル選択 (`--provider` / `--hybrid`)

config.json を編集せずに、**その実行だけ**バックエンドを切り替えられます。**config.json が真実**で、フラグはその上に乗る粗い上書きです。

- **無指定**: config.json の `models`（工程別指定）をそのまま使用。**Anthropic を既定にしたいなら `models` を Anthropic で書く**（下の例）。
- **`--provider {anthropic|ollama|lmstudio}`**: 全工程をそのプロバイダの既定モデルに上書き（= 単一モデル実行）。`providers.<名前>.default_model` があればそれを、無ければ内蔵フォールバック（anthropic→`sonnet` 等）を使用。ただし字幕の誤変換の訂正（`stage_01_correct`）は、`transcript_correction` が `true` なら、いつも Anthropic を呼ぶ。
- **`--hybrid`**: 重い工程（`stage_04` / `leader`。`--handson` では `handson_step` / `handson_moc` も）を Anthropic に引き上げ（要 `providers.anthropic`）。`--provider ollama --hybrid` で「軽い工程はローカル・重い工程は Anthropic」。
- 重い工程がオープン/ローカル backend になる場合、起動時に**品質低下の警告**を表示（自動では再ルートしない）。
- これらのフラグは **`--sub-agents` の各ワーカーへ自動的に引き継がれます**。

```bash
# config をいじらず、この実行だけ全工程 Anthropic
uv run python -m pipeline_youtube.main "URL" --provider anthropic

# 軽い工程はローカル Ollama、重い工程 (04/Leader) だけ Anthropic
uv run python -m pipeline_youtube.main "URL" --provider ollama --hybrid
```

> **Anthropic を既定にする (config が真実)**: `models` の各工程を `{"provider": "anthropic", "model": "sonnet"}` 等にしておけば、フラグ無しで Anthropic。ローカルで回したい時だけ `--provider ollama` を付けます。

### 固有名詞の正規化 (任意)

`glossary_path` に固有名詞辞書 (JSON) を指定すると、Stage 02 が出力本文・ONE_LINER の
**既知の誤変換を決定論的に正規化**します (例: `ビブコーディング` → `Vibe Coding`)。文脈推論
ではなく辞書照合なので幻覚は起きず、辞書に無い語はそのまま残ります。未指定 (`null`) の場合は
正規化を行いません。相対パスは config.json のあるディレクトリ基準で解決されます。

```json
{ "glossary_path": "glossary.json" }
```

辞書フォーマット:

```json
{
  "version": 1,
  "entries": [
    {"canonical": "Vibe Coding", "aliases": ["ビブコーディング", "バイブコーディング"],
     "reading": "ヴァイブコーディング", "category": "concept"}
  ]
}
```

## 使い方

```bash
# 通常実行: プレイリスト全体を 01〜05 まで処理
uv run python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx"

# Whisper フォールバックを効かせて実行 (字幕が無い/IP ブロックされた動画を音声から
# 文字起こし)。★`--extra whisper` を付けないと uv が Whisper を毎回剥がす点に注意。
uv run --extra whisper python -m pipeline_youtube.main "https://www.youtube.com/playlist?list=PLxxx"

# dry-run (Vault 書き込みなし。LLM は呼ぶ。Stage 03 から先は確かめられない)
uv run python -m pipeline_youtube.main "URL" --dry-run

# Stage 05 をスキップ
uv run python -m pipeline_youtube.main "URL" --skip-synthesis

# 要約を自分で確かめてから続ける: 01〜03 で止め、02 のノートの reviewed を true に替えてから再開
uv run python -m pipeline_youtube.main "URL" --stop-after-capture
uv run python -m pipeline_youtube.main "URL" --resume-reviewed

# Stage 05 だけ再実行 (同じ日の 04 を読む)
# ★前の回の 05 のノートに上書きする。同じ日のうちなら、通常の実行をもう 1 度打つほうがよい (下の注意)
uv run python -m pipeline_youtube.main "URL" --synthesis-only

# 単一動画
uv run python -m pipeline_youtube.main "https://www.youtube.com/watch?v=VIDEO_ID"

# ランタイムでバックエンドを上書き (config はいじらない)
uv run python -m pipeline_youtube.main "URL" --provider anthropic        # 全工程 Anthropic
uv run python -m pipeline_youtube.main "URL" --provider ollama --hybrid  # 軽=ローカル / 重=Anthropic

# ハンズオンモード: 単一長編動画 (スライド講演) → ステップ分割ハンズオン教材。
# 転写を LECTURE / Q&A / Tips に区間分類し、Q&A/Tips の知見をステップへ織り込み +
# 巻末まとめへ集約して Permanent Note/09_YouTube学習_Session_only 配下に出力。
# 専用 config (品質重視) を既定で読む: cp config.handson.example.json config.handson.json
uv run python -m pipeline_youtube.main "https://www.youtube.com/watch?v=VIDEO_ID" --handson
```

> ⚠️ **2 回目の書き直しに注意**: `--synthesis-only` と `--resume-reviewed` は、前の回と同じフォルダに書く。
> そのフォルダに Stage 05 のノートが既に在ると、`00_MOC.md` と、番号と名が同じ章のノートは、手で直した字ごと
> 上書きされる。章の番号か名が替わると、前の回の章のノートも横に残る。`--resume-reviewed` の 2 回目は、
> `04_Learning_Material` のノートも上書きする。残したいノートは、先に別の場所へ写しておく。
> 初めて処理するプレイリストなら、`--stop-after-capture` の後の 1 回目の `--resume-reviewed` では、
> 上書きする物がまだ無い。
>
> **同じ日のうちに Stage 05 だけをやり直すなら、通常の実行をもう 1 度打つ** (`--synthesis-only`・
> `--resume-reviewed`・`--sub-agents` は付けない): Stage 04 まで済んだ動画は飛ばし、Stage 05 を新しいフォルダに
> 書くので、前の回のノートは替わらない。まだ 04 が無い動画 (校閲していない動画など) は 01 から実行する。
> 「同じ日」は、04 のフォルダの名の日付が、打つ日と同じという意味。日付が違えば、全部の動画が 01 からになる。
> `--sub-agents` を 2 以上にして打つと、05 が前の回のフォルダに上書きされる事がある。
> フォルダの名の時刻は分までなので、前の回と同じ分のうちに打つか、`--run-timestamp` で同じ時刻を渡すと、
> 前の回のノートに上書きする。
> 済んだ動画を探すのは、その日のいちばん新しい 04 のフォルダ 1 つだけ。2 回目に一部の動画だけを処理すると、
> 3 回目は、残りの動画も 01 からになる。

CLI オプションは元リポジトリと共通の物に、キャッシュ (`--cache-dir` など)・同時実行の上限 (`--llm-concurrency` など)・
プロバイダの切り替え (`--provider` / `--hybrid`) を足しています。`--concurrency` の既定は 3 です。詳細は [docs/cli.md](docs/cli.md) を参照。
Stage 05 が `[error] synthesis: beta_no_chapters` か `leader_no_chapters` で止まった時は、返ってきた章立てか章が 0 で、
ノートは替わっていません。同じ日のうちに通常の実行 (`--synthesis-only`・`--resume-reviewed`・`--sub-agents` は
付けない) をもう 1 度打つと、04 を使い回して 05 だけをやり直します (`--cache-llm-synthesis` を付けた時は、外して打ちます)。
ハンズオンモードの詳細は [docs/handson-mode.md](docs/handson-mode.md) を参照。

## パイプライン概要

1. **Stage 00.5 Router**: プレイリストのジャンル分類 (coding/humanities/business/...)
2. **Stage 01 Scripts**: タイムスタンプ付き文字起こし (YouTube字幕 → 自動生成 → Whisper フォールバック)
3. **Stage 02 Summary**: 意味単位タイムスタンプ範囲付き要約
4. **Stage 03 Capture**: 要点タイムスタンプの動画フレーム抽出 (WebP。動きの無い場面は静止画、動きの在る場面だけアニメーション)
5. **Stage 04 Learning**: 上記を「時系列→キャプチャ→要点」3点セットでテーマ単位に再構成
6. **Stage 05 Synthesis**: Agent Teams (α→β→Leader) で全動画を横断統合

## セキュリティ層

元リポジトリと同じ多層防御を踏襲しています (パストラバーサル防御 / `sanitize.py` の
`wrap_untrusted` によるプロンプトインジェクション緩和 / Stage 03 の Docker 隔離
(オプション、既定は host 実行で `capture_backend: "docker"` により opt-in)。
詳細は元リポジトリの [README セキュリティ層](https://github.com/theosera/pipeline-youtube#%E3%82%BB%E3%82%AD%E3%83%A5%E3%83%AA%E3%83%86%E3%82%A3%E5%B1%A4) を参照)。

- **隠蔽 (homoglyph / 不可視・bidi) 防御** — `services/confusables` (上流と同一実装)。(1) fetch 境界 (`playlist` の `fetch_metadata` → `analyze_filename_text`) が**唯一の alert 記録点**で、取得タイトルの不可視/双方向/ゼロ幅文字および Latin×Cyrillic/Greek の混在スクリプト (古典的 homoglyph 偽装) を**検出**して alert に記録する (**検出のみ** — emit する `VideoMeta` は生タイトルのままで、ここでは除去しない)。不可視文字の**実際の除去**は下流のファイル名・frontmatter チョークポイント (`sanitize_title_for_filename` / `build_frontmatter` → `strip_invisibles`) が担い、そこでは混在スクリプト検出も再 alert もしない。(2) LLM 出力 (`providers/registry.py` 経由の OpenAI/Claude が稀に吐く Cyrillic/Greek lookalike) を vault へ書き出す**直前**に、混在スクリプトの letter-run 語について、マップ済みの Cyrillic/Greek lookalike を**すべて** Latin へ **fold** する (`fold_mixed_script_confusables`) — Stage 02 summary と Stage 05 synthesis (chapter / MOC) の LLM 出力経路**のみ** (Stage 01 の字幕本文は fold 対象外)、`validate_chapter_body` の HTML 無害化の**前段**に配置。fold は決定論・冪等・混在 letter-run 語限定で、「無変更」の保証は**純スクリプト run** (日本語・純キリル/ギリシャ語、および URL/markdown 内の正当な非ラテンは letter-run 分割で純スクリプト語として生存) に対して成立する。詳細は上流 README のセキュリティ層を参照。
- **security-guidance プラグイン (in-session コードレビュー)** — `.claude/settings.json` の `enabledPlugins` で有効化した公式プラグイン。Claude Code が書くコードを編集時パターンマッチ / ターン終了時 diff レビュー / commit 時 agentic レビューの 3 層で自動チェックし、`.claude/claude-security-guidance.md` が本リポの脅威モデル (`wrap_untrusted` 境界 / Stage 03 Docker 隔離 (opt-in) / `providers/registry.py` 経由のキー払い出し / CODEOWNERS 保護パス) をレビュー観点に注入する。助言のみでブロックはしないため、egress hook や gitleaks 等の機械的 deny 層の代替ではない (正典: obsidian-ai-pipeline の `docs/security/security-guidance-plugin.md`)
- **gitleaks (秘密情報スキャン)** — CI の `Secret scan (gitleaks)` ジョブが git 履歴全体を走査する (`.pre-commit-config.yaml` の `gitleaks-ci`。版は同ファイルの `rev` で固定、既知の非秘密は `.gitleaksignore` に指紋で登録)。ローカルの pre-commit hook は **opt-in** で、`uv sync` だけでは有効にならない — 有効にしていない環境では commit 時には走らず、CI で初めて検出される

## 権利・利用上の注意

元リポジトリと同様、動画由来の生成物は **利用者自身のローカル環境における個人学習目的** でのみ扱うことを想定しています。詳細は元リポジトリの [README](https://github.com/theosera/pipeline-youtube#%E6%A8%A9%E5%88%A9%E5%88%A9%E7%94%A8%E4%B8%8A%E3%81%AE%E6%B3%A8%E6%84%8F) を参照してください。

## ライセンス

本リポジトリのコードは AS-IS で提供されます。
