# Stage 01 文字起こし — 高速取得＋LLM校正（誤変換訂正）

Stage 01 は2段構成:

1. **01a 高速文字起こし（LLM 非介在）**: YouTube は auto-captions、`--local-media` は Whisper。
   速度優先で、誤変換はこの段では直さない。
2. **01b 誤変換訂正（任意・LLM＋web search）**: チャンク化したトランスクリプトを LLM（既定 Opus）に渡し、
   固有名詞・専門用語の誤変換を **web 検索で事実確認**して訂正する。**要約はしない**。

01b は **タイムスタンプを保持**し、訂正済みテキストを `TranscriptResult.snippets` に畳み戻すので、
Stage 02/03/04 が訂正済みトランスクリプトを消費する（02/03 の `[MM:SS ~ MM:SS]` 契約は不変）。

## 01a の取得階層（YouTube 経由）

YouTube モード（`--local-media` でないとき）の字幕取得はフォールバック式:

| 階層 | 方式 | 役割 |
|---|---|---|
| **tier0** | **InnerTube（iOS クライアント方式）** | `youtubei/v1/player` を iOS クライアントとして叩き、字幕トラックURLを取得→XMLを取得・パース。**PO token / bot ブロックを回避**して既存字幕を高速取得（`transcript/innertube.py`） |
| tier1 | youtube-transcript-api 手動字幕 | tier0 失敗時のフォールバック |
| tier2 | youtube-transcript-api 自動字幕 | 同上 |
| tier3 | Whisper（任意・重い） | 字幕が本当に無い動画のみ |

- **なぜ tier0 か**: `youtube-transcript-api` は bot/PO token で弾かれやすく、失敗すると重い
  Whisper に落ちて全体が遅くなる（`docs/parallelization-effectiveness.md`）。InnerTube iOS
  方式なら字幕がある動画を Whisper に落とさず数秒で取れる。
- **キャッシュ・ウォームアップにも適用**: `warm_transcript_cache`（並列字幕プリフェッチ）の
  第0階層にも入るため、高ファンアウトのウォームアップが bot ブロックされにくくなる。
- **ベストエフォート**: tier0 が失敗（到達不可・bot ブロック・字幕無し・パース不能）したら
  例外で次階層へ。タイムスタンプ契約も `TranscriptResult` 契約も不変。
- **無効化**: `config.json` に `"use_innertube": false` を設定すると tier0 を外せる
  （ウォームアップと各動画 Stage 01 の両方に適用。データセンターIP で 403 が出る環境向け）。
- **脆さ・適用範囲**: InnerTube は非公開で YouTube 変更に脆い。API キー/クライアントバージョンは
  公開 iOS 値（`transcript/innertube.py` 上部、必要時に更新）。**住宅IP・低頻度**前提で、
  データセンターIPや大量アクセスでは 403/bot 判定が出るため、必ずフォールバックの裏に置く。
- **効かせ方**: bot ブロックを避けるために `--local-media`（オフライン）へ逃げていた場合、
  対象動画が YouTube 上に字幕を持つなら **local-media をやめて YouTube モードで回す**と
  tier0 で字幕が取れ、Whisper（全体の85〜90%）を回避できる。
- **player ホスト**: `youtubei.googleapis.com`（正準APIホスト・bot 干渉が少ない）を優先、
  `www.youtube.com` をフォールバック。字幕XML(`baseUrl`)は YouTube が返す通り
  `www.youtube.com/api/timedtext` 固定。
- **実地検証**: 取得を行うマシン（住宅IP）で
  `uv run python scripts/verify_innertube.py <video_id|URL> [lang ...]` を実行すると、
  player→トラック選択→XML取得→パースを通しで確認できる（成功で先頭数行を表示）。

## 有効化（オプトイン）

01b は**有料・低速**なので既定で OFF。`config.json` で有効化する:

```jsonc
{
  "transcript_correction": true,
  "models": {
    "stage_01_correct": {"provider": "anthropic", "model": "opus"}
  }
}
```

- `transcript_correction: true` で 01b を実行。`false`（既定）なら 01a の生トランスクリプトをそのまま出力。
- 校正は **Anthropic プロバイダに固定**（web search は Anthropic 専用）。`--provider` / `--hybrid` を付けても
  `stage_01_correct` は常に Anthropic に保たれる（`selection.apply_selection`）。
- Anthropic の **server-side web_search ツール**＋**拡張思考（thinking）**が自動で有効化される。

## 挙動・安全性

- **ベストエフォート**: LLM エラー・不正 JSON・件数不一致は**その場の生テキストにフォールバック**し、
  Stage 01 を止めない／タイムスタンプをずらさない。
- **バッチ処理**: 長尺は一定チャンク数ごとに分割して校正（既定 40 チャンク/回）。
- **コスト/レイテンシ**: 長尺 × Opus × web search は高コスト。費用が気になる場合は
  `stage_01_correct` の model を下げる、または `transcript_correction: false` のままにする。
- `--dry-run` では 01b はスキップ（課金回避）。
- **コスト表記**: 01b は Stage 01 唯一の課金処理。実行時は `[01]` 行に `cost=$...` を表示し、
  実行末尾の「Cost breakdown」表にも `stage_01` として集計する（02/04 と同様）。

## キャッシュ（モデル変更で再実行される）

- 校正のLLM出力は `(provider, model, system, prompt)` キーの LLM キャッシュに載るため、
  `stage_01_correct` のモデルを変えれば**別キー**になり再校正される（古い結果のサイレント再利用なし）。
- 01a の whisper 生トランスクリプトのキャッシュ tier 名も **backend+model で修飾**したので
  （`whisper_cache_tag()`）、`whisper_backend`/`whisper_model` を変えれば再文字起こしされる
  （Codex 指摘のキャッシュキー問題を解消）。

## 仕組み（タイムスタンプ保持）

LLM には `[idx] (MM:SS) text` 形式で番号付きチャンクを渡し、
`{"corrections": [{"idx": ..., "text": ...}], "terms": [...]}` の **JSON で 1:1 訂正**を返させる。
行の統合・分割・並べ替え・時刻改変は禁止。idx で元チャンクへ写し戻し、`start` を再付与する。
`terms` は 01b が確定した固有名詞リスト（次節の辞書に書き込む）。

## 固有名詞辞書（プレイリスト単位の TSV）

検索コスト削減と人手訂正のため、01b は確定した固有名詞をプレイリスト単位の TSV に蓄積する。
`transcript_correction: true` のときのみ動作する。

- **置き場所**: `01_Scripts_Processing_Unit/<プレイリストフォルダ>/__proper_nouns.tsv`。
- **形式**: 動画ごとに `## [video_id] タイトル` の見出しセクション。各行は
  `<システム確定語><TAB><ユーザー訂正>`。**右列が空ならシステム確定語を採用**、書けばユーザー訂正を正とする。
- **システム確定語**: 1 行の字で 80 文字まで（`#` で始まる語と、目に見えない字を含む語は入れない）。右列に書くのはユーザーだけ。
- **次回実行でコスト削減**: 既知語は 01b の system prompt に「確定済み辞書（再検索不要）」として渡され、
  web 検索を省いて確定表記をそのまま使う。
- **Stage 05 へ反映**: ユーザーが右列に書いた訂正は、Stage 05 の MOC・各章へ
  決定論的に書き換え適用される（variant→canonical、`glossary.normalize_text`）。02 の小まとめは訂正せず許容。
- **glossary.json への昇格**: ユーザーが訂正した行のみ、`config.json` の `glossary_path` が指す
  `glossary.json` に取り込む（訂正語=canonical / システム語=alias）。マージは非破壊・競合耐性あり。

> 編集タイミング: 同一 run 内では 01→05 が連続実行されるため、訂正を反映させたい場合は
> 一度 run して `__proper_nouns.tsv` を編集 → `--synthesis-only` で 05 を再実行するか、次回 run で反映する。
