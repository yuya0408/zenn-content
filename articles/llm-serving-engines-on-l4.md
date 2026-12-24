---
title: "vLLM・SGLang・TensorRT-LLMをEC2で動かしたら、それぞれの個性が見えてきた"
emoji: "⚙️"
type: "tech"
topics: ["vllm", "sglang", "tensorrtllm", "llm", "gpu"]
published: true
---

## この記事で分かること

LLMを自分のGPUで動かしてAPIとして使うには、「推論エンジン」と呼ばれるサーバーソフトを使う。代表的なのがvLLM・SGLang・TensorRT-LLMの3つである。

この3つに同じモデル（Qwen3-8B）を載せ、同じGPU（NVIDIA L4 24GB 1台）で、同じリクエストを送って比べてみた。ところが、条件を揃えたつもりでも、次の5か所が揃っていなかった。

| | 揃っていなかったこと | ひとことで言うと |
| --- | --- | --- |
| 1 | 入力 | SGLangだけ、モデルに届く入力が100トークン長い |
| 2 | 量子化 | 同じ「FP8」でも、計算の中身が違う |
| 3 | メモリの容量 | 同じGPUでも、同時にさばける量が違う |
| 4 | 混んだとき | 処理中のものを中断するか、新しいものを待たせるかが違う |
| 5 | 観測 | 指標が出ない・消えることがあり、読み間違えやすい |

どれもベンチマークの数字に影響する。知らずに比べると、エンジンの差ではなく条件の差を見てしまう。

この記事は、LLMをAPIで呼んだことはあるが、推論エンジンの中身には詳しくない人でも読めるように書いた。細かい数値やソースコードの話は折りたたんであるので、最初は飛ばしてよい。

- **エンジンを選びたいだけなら**、最後の「私の使い分け」へ。
- **速さの順位は載せない。** 速さは条件次第で変わるので、自分の条件で測ってほしい。
- 内容はすべて、今回使った版とL4での話である。

## 先に知っておきたいこと

### LLMサーバーの中で起きていること

リクエストが届くと、サーバーは2段階で処理する。

```mermaid
flowchart LR
    R[リクエスト] --> P["① 入力をまとめて読む<br/>（プリフィル）"]
    P --> D["② 答えを1トークンずつ作る<br/>（デコード）"]
    D --> A[回答]
    P -. 計算結果を保存 .-> K[("KVキャッシュ<br/>（GPUメモリ）")]
    K -. 使い回す .-> D
    D -. 作った分も保存 .-> K
```

トークンは、モデルが文章を扱うときの単位で、単語や文字のかけらのようなものである。

この記事で一番大事なのは**KVキャッシュ**である。②で1トークン作るたびに文章を最初から計算し直すと遅いので、途中の計算結果をGPUメモリに置いておく。いわば、リクエストごとに必要な「作業机」である。文章が長いほど大きな机が要り、GPUメモリに机をいくつ置けるかで、同時に処理できる本数が決まる。

### 用語

| 用語 | 意味 |
| --- | --- |
| 並行数 | 同時に処理させるリクエストの本数 |
| TTFT | Time To First Token。送ってから最初の1トークンが返るまでの時間 |
| 量子化 | モデルの数値を少ないビット数で表し、メモリを節約すること。元のモデルは16bit（bf16）、AWQは4bit、FP8は8bitである |
| プレフィックスキャッシュ | 先頭が同じリクエストが来たとき、前に作ったKVキャッシュを使い回す仕組み |
| チェックポイント | 配布されているモデルのファイル一式 |
| ツール定義 | 「こういう関数を呼んでよい」とモデルに伝える説明。入力の一部としてモデルに渡る |

## 比べた条件

| 項目 | 値 |
| --- | --- |
| モデル | Qwen3-8B（元のbf16、AWQ 4bit、FP8の3種類） |
| GPU | NVIDIA L4 24GB 1台（AWS `g6.xlarge`） |
| エンジン | vLLM 0.31.0 / SGLang 0.5.21 / TensorRT-LLM 1.2.1 |
| リクエスト | ツール定義10個＋日本語の質問。入力は1件あたり約2,300トークン |
| 出力の上限（`max_tokens`） | 512トークン |
| 並行数 | AWQ・FP8は1と16、bf16は1 |

:::details 条件の詳細（再現したい人向け）

| 項目 | 値 |
| --- | --- |
| GPUの世代・ドライバ | Ada（sm_89）。ドライバ 595.112.07、CUDA 13.2 |
| TensorRT-LLMの動かし方 | `trtllm-serve`、PyTorchの経路 |
| リクエスト | `/v1/chat/completions`。ツール定義はケースごとに40個から10個選ぶ。システムプロンプトなし、thinkingオフ、質問の末尾にリクエストごとの識別子 |
| 最大の文脈長 | 8,192 |
| 並行数の補足 | bf16の16は載らない（3節）。SGLang bf16は容量の確かめで8も測った |
| 送ったケース | 200ケースのうち20ケースを繰り返し送った（並行数1で80件） |
| プレフィックスキャッシュ | 3エンジンとも既定で有効。区切り（エンジン×チェックポイント×並行数×測定の種類）ごとにサーバーを起動し直す |

| エンジン別 | vLLM | SGLang | TensorRT-LLM |
| --- | --- | --- | --- |
| 入力長 最大／中央値（200ケース） | 2,591／2,310 | 2,691／2,410 | 2,591／2,310 |
| ツールパーサー（出力からツール呼び出しを読み取る部品） | `hermes` | `qwen`（`Qwen25Detector`） | `qwen3` |
| バッチの上限 | `max_num_seqs` 256・`max_num_batched_tokens` 2048 | `max_running_requests` 2048 | `max_batch_size` 2048・`max_num_tokens` 8192 |
| チャンク化プリフィル（長い入力を分割して読む） | 有効 | 有効（4096） | 無効 |
| CUDA graph（GPUへの命令をまとめて記録し、再利用する） | `FULL_AND_PIECEWISE` | 有効 | バッチ1〜32・64・128 |

同時に処理する本数の上限は、どれも並行数16より大きい。

:::

---

## 1. 入力：SGLangだけ100トークン長かった

同じリクエストを送っても、SGLangだけ入力のトークン数（`usage.prompt_tokens`）が全ケースで**100多かった**。

原因はツール定義の扱いにある。SGLangは、受け取ったツール定義を内部の形式に変換するとき、送っていない項目を書き足す。

```json
// 送ったもの（{…}は省略）
{"type": "function", "function": {"name": "search_master", "description": "…", "parameters": {…}}}
// モデルに渡るもの（strict と defer_loading が増え、順番も変わっている）
{"type": "function", "function": {"description": "…", "name": "search_master", "parameters": {…}, "strict": false}, "defer_loading": null}
```

Qwen3では、このJSONがそのまま入力の文章に埋め込まれる。そのためツール1つにつき10トークン、10個で100トークン増えた。vLLMとTensorRT-LLMでは増えなかった。

**なぜ困るのか**

- 入力が長くなるので、読み込みの計算が増える。
- 必要なKVキャッシュも増える（3節で実際に効いてくる）。
- モデルが読む文章が変わるので、回答の精度にも影響しうる。

ツールが多いほど差は広がる。この動きを切り替えるオプションは無い。揃えるなら、最初から項目を足した形で全エンジンに送る方法があるが、今回はそのまま測った。

:::details 書き足しが起きる場所と、確かめ方

SGLangは、ツール定義をPydanticの型に読み込み（`protocol.py`）、`model_dump()`で書き出す（`serving_chat.py`）。このとき`strict: false`と`defer_loading: null`が加わり、キーの順も変わる。

| エンジン | toolsの扱い | `prompt_tokens` |
| --- | --- | --- |
| vLLM | 型に通すが、テンプレートに渡す長さは変わらない | 送ったまま手元でテンプレートに通した長さと一致 |
| SGLang | `model_dump()`で項目を足し、キーの順が変わる | +100 |
| TensorRT-LLM | — | vLLMと一致 |

書き換えを再現する関数を書き、1,200件でSGLang自身の`model_dump()`と突き合わせて、違いは0件だった。自分で確かめるなら、テンプレート適用後の文字列（vLLMなら`/tokenize`）の差分を取る。

なお、ツールパーサーも3つとも別の実装で、読み損ねは精度の差として出る。

:::

---

## 2. 量子化：同じ「FP8」でも中身が違う

FP8は「8bitの小数で表す」という意味だが、**何を**8bitにするかは2通りある。

| 呼び方 | モデルの重み | 計算するときの値 |
| --- | --- | --- |
| W8A16 | 8bit | 16bit |
| W8A8 | 8bit | 8bit |

Wは重み（Weight）、Aは計算時の値（Activation）である。今回の3つは、次のように分かれた。

```mermaid
flowchart TD
    C["公開されているFP8モデル<br/>Qwen/Qwen3-8B-FP8"] --> V["vLLM<br/>W8A16（重みだけ8bit）"]
    C --> S["SGLang<br/>W8A8（計算も8bit）"]
    C -. L4では読めない .-> T[TensorRT-LLM]
    B[元のbf16モデル] -->|自分で量子化し直す| T2["TensorRT-LLM<br/>W8A8（計算も8bit）"]
```

同じファイルを読ませても、vLLMとSGLangでは計算の仕方が違う。「FP8で比べた」という表を見たら、この2つが混ざっていないか疑ったほうがよい。**どちらで動いているかは、起動ログで確かめられる。**

| エンジン | 起動時の警告 |
| --- | --- |
| vLLM | `Weight-only FP8 compression will be used leveraging the Marlin kernel.`（重みだけFP8） |
| SGLang | `Using default W8A8 Block FP8 kernel config. Performance might be sub-optimal!`（計算もFP8だが、L4向けに調整した設定が無く既定値） |

### TensorRT-LLMは公開モデルをそのまま読めなかった

L4では、公開されている`Qwen/Qwen3-8B-AWQ`と`Qwen/Qwen3-8B-FP8`のどちらも読めなかった。そこで、NVIDIAの量子化ツールModelOptで元のモデルから作り直した。2つで約56分かかった。

つまりTensorRT-LLMだけ、使ったモデルのファイルが別物である。そのため量子化した構成はエンジン間で比べず、各エンジンの中でbf16との精度差だけを確かめた。

:::details vLLMがL4でW8A16になる理由

vLLMは、計算を担当する部品（カーネル）の候補を順に試し、最初に使えるものを選ぶ（`vllm/model_executor/kernels/linear/__init__.py`の`init_fp8_linear_kernel`）。

1. FlashInfer・DeepGEMM・CUTLASS・B12xのブロックFP8：sm_90（H100の世代）以降向けで、L4（sm_89）は対象外
2. Marlin W8A16：sm_75以上で動くので、L4ではこれが選ばれる
3. Triton W8A8：L4でも動くはずだが、Marlinより後ろなので選ばれない

CUTLASSのブロックFP8のカーネルは、sm_90・sm_100・sm_120向けしか無い（`csrc/.../c3x/scaled_mm_blockwise_sm*_fp8.cu`）。`--linear-backend`で変えられるはずだが、試していない。

:::

:::details TensorRT-LLMが読めない理由と、作り直し方

| チェックポイント | 読めない理由 | 代わり（ModelOpt 0.37.0） |
| --- | --- | --- |
| `Qwen/Qwen3-8B-AWQ`（AutoAWQ形式） | `load_hf_quant_config`に`awq`の分岐が無い | `--qformat int4_awq` |
| `Qwen/Qwen3-8B-FP8`（ブロック単位） | 対応表で、ブロック単位FP8はAda（sm_89）が対応外（HopperとBlackwell sm100/103は対応）。モデル側の表でもQwen3は対応外なので、H100でも使えない | `--qformat fp8 --kv_cache_qformat none` |

公開のFP8は重みをブロック単位で区切って8bitにしているが、ModelOptで作ったものはテンソル単位である。`nvidia/Qwen3-8B-FP8`はKVキャッシュまでFP8になるため使わなかった（KVの型の上書きは試していない）。

:::

---

## 3. 容量：同じGPUでも、同時にさばける量が違う

GPUメモリには、モデルの重み、KVキャッシュ、計算中の作業領域が同居する。L4の約22.5GiBのうち、bf16の重みだけで15.27GiBを使う。残りをKVキャッシュにどれだけ回せるかで、同時にさばける量が決まる。

3つとも「メモリの何割を使うか」という設定を持つが、**何に対する割合かが違う**。

```text
          |    weights    |      KV      |   act   | rest |
GPU       |===============|==============|=========|======|
vLLM      |<---------------- 0.92 ---------------->|
SGLang    |<----------- 0.87 ----------->|
TRT-LLM                   |<-------- 0.9 x free --------->|
```

weightsは重み、actは計算中の作業領域、restはエンジンの外で使われる分の余白である（模式図で、長さは比率どおりではない）。

| エンジン | 割合の意味 | 値 | KVキャッシュの容量 |
| --- | --- | --- | --- |
| vLLM | GPU全体のうち、重み・KV・作業領域に使う割合 | 0.92（既定） | 30,240トークン |
| SGLang | GPU全体のうち、重み・KVに使う割合 | 0.87（手で決めた） | 26,813トークン |
| TensorRT-LLM | 重みと作業領域を取った**残り**のうち、KVに使う割合 | 0.9（既定） | 約32,800トークン |

同じ0.9でも意味が違うので、割合を揃えても容量は揃わない。揃えたいなら、トークン数やバイト数で直接指定する。今回は既定に近い状態を測りたかったので、揃えていない。

### 何本まで同時に載るか

リクエスト1本が使うKVキャッシュは、最大で「入力＋出力の上限」である。一番長い入力で数えるとこうなる。

```text
1本の最大 = 入力2,691（SGLang） + 出力512 + 余裕1 = 3,204トークン
 8本      = 3,204 ×  8 = 25,632トークン → SGLangの26,813に収まる
16本      = 3,204 × 16 ≒ 51,300トークン → 3エンジンとも収まらない
```

bf16で並行数16を測っていないのは、このためである。

### SGLangは自動の設定では起動しなかった

SGLangは割合を自動で決めてくれるが、L4とbf16の組み合わせでは0.684になった。これでは重みを置いただけでKVキャッシュの場所が残らず、次のエラーで止まった。

```text
ValueError: Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.684.
```

そこで`--mem-fraction-static`を手で変え、8本が載る値を探した。

| 割合 | KVキャッシュの容量 | 8本（25,632トークン）が |
| --- | --- | --- |
| 0.684（自動） | — | 起動しない |
| 0.84 | 22,047 | 載らない |
| 0.86 | 25,224 | 載らない（408トークン不足） |
| 0.87 | 26,813 | 載る |

1節の「+100トークン」が無ければ、8本は24,832トークンなので0.86で足りていた。小さく見えるずれが、設定値を変えることもある。

:::details 容量の計算と、自動値が低くなる理由

KVキャッシュ1トークンぶんの大きさは、モデルの形から決まる。

```text
36層 × KVヘッド8 × 128次元 × K/V 2 × 2バイト = 144KiB
```

容量を直接指定するオプションは次のとおり（名前は版で変わりやすい）。

| エンジン | オプション |
| --- | --- |
| vLLM | `--kv-cache-memory-bytes`（指定すると0.92は無視される） |
| SGLang | `--max-total-tokens` |
| TensorRT-LLM | `kv_cache_config.max_tokens`（割合と両方なら小さいほう） |

SGLangの自動値は、（GPUの容量−作業領域の見積もり）÷GPUの容量で決まる（`srt/arg_groups/memory_hook.py`）。L4では作業領域を大きく見積もるため、値が低くなる。

| 作業領域の見積もり（L4） | 大きさ |
| --- | --- |
| 固定の分 | 512MiB |
| プリフィル | `chunked_prefill_size` 4,096トークン×1.5MiB＝6GiB（係数1.5はソースで「経験的な値」） |
| 並列化の分 | 128MiB（1GPU） |
| CUDA graph | デコードの最大バッチ48×2MiB＋プリフィルの分 |
| **合計** | **約7.1GiB（23,034MiB×(1−0.684)）** |

割合は0.01刻みで探した（0.01あたり約1,590トークン）。KV以外に残ったメモリは、0.84で1.82GB、0.86で1.40GB、0.87で1.11GB。0.87では4節で説明する追い出しは0回だった。0.88以上は試していない。

:::

---

## 4. 混んだとき：中断するか、待たせるか

KVキャッシュが足りなくなったときの動きは、大きく2つに分かれる。レストランにたとえると、次のようになる。

- **vLLM・SGLang**：席が空いていれば、まず客を入れる。途中で席が足りなくなったら、食事中の客にいったん外へ出てもらい、後でやり直す（**追い出し**）。
- **TensorRT-LLM**：最後まで食べ切れる席を確保できるまで、客を入れない。入った客は途中で追い出されない（**待たせる**）。

```mermaid
flowchart TD
    N[新しいリクエスト] --> Q{エンジン}
    Q -->|vLLM・SGLang| O[早めに受け入れる]
    O --> P["途中で足りなくなれば<br/>処理中のものを外し、後でやり直す"]
    Q -->|TensorRT-LLM| G{"入力＋出力の上限ぶんを<br/>先に確保できる？"}
    G -->|はい| RUN[受け入れて最後まで処理]
    G -->|いいえ| W["空くまで列で待つ<br/>（エラーは出ない）"]
```

利用者から見ると、遅れ方が違う。

| 方式 | エンジン | 混んだときの見え方 | 気づく方法 |
| --- | --- | --- | --- |
| 追い出す | vLLM・SGLang | 回答の表示が途中で止まる | 追い出し回数の指標がある |
| 待たせる | TensorRT-LLM | 最初の1文字がなかなか出ない（TTFTが伸びる） | 専用の指標が無い。同時に処理中の本数を見る |

TensorRT-LLMで気をつけたいのは`max_tokens`である。実際の回答が短くても上限ぶんの場所を先に確保するので、大きくするほど同時に受け入れる本数が減る。16本送ったつもりでも、中では8本しか動いていないことがありうる。

今回は同時に処理中の本数を2秒ごとに読み、送った本数に届いていることを確かめた。容量から溢れる組み合わせは測っていないので、この節の「混んだとき」の動きは実測ではなく、仕組みの説明である。

:::details 指標の名前と、受け入れ方の詳細

| エンジン | 受け入れ方 | 見る指標 |
| --- | --- | --- |
| vLLM | 今の空きで受け入れる。足りなくなれば走行中を外し、後で再計算する | `vllm:num_preemptions` |
| SGLang | `max_tokens`×係数（`new_token_ratio`）ぶんの生成を見込んで受け入れる。見込みが外れれば走行中を待ち列に戻す | `sglang:num_retracted_requests_total` |
| TensorRT-LLM | 入力長＋`max_tokens`ぶんのブロックを先に確保する（`GUARANTEED_NO_EVICT`） | `/metrics`の`numActiveRequests` |

TensorRT-LLMには、空きに合わせて詰め込む`MAX_UTILIZATION`もある（処理中のリクエストが一時停止しうる。試していない）。

:::

---

## 5. 観測：指標をそのまま読むと間違える

測定では、サーバーが出す指標を読んで「キャッシュが効いたか」「追い出しが起きたか」を判断する。ここにもエンジンごとの癖があった。

- **SGLangは、0回のときに項目ごと消える。** キャッシュが当たらなかったときや、追い出しが一度も起きていないときは、「0」ではなく項目そのものが無い。
- **TensorRT-LLMは、最初は空で、読むと消える。** 1件処理するまで値が入らず、統計は一度読むと消える。

「項目が無い」のが、0だからなのか、読み方を間違えたからなのかは区別が要る。今回は「読めなければ0とみなす」ではなく「**読めなければ止める**」作りにしていたので、誤った結論を出す前に気づけた。

:::details 癖と対処の一覧

| エンジン | 癖 | 対処 |
| --- | --- | --- |
| SGLang | キャッシュヒットが0だと`prompt_tokens_details`ごと出ない | 無ければ0 |
| SGLang | `num_retracted_requests_total`は初回の追い出しまで出ない | ゲージ`num_retracted_reqs`があれば0回 |
| TensorRT-LLM | `kvCacheStats`は`enable_iter_perf_stats`が要り、1件処理するまで空 | 短いリクエストを1件送ってから読む |
| TensorRT-LLM | その1件で、測定の最初のリクエストが`cached_tokens`=1になった（`<\|im_start\|>`を共有。partial reuseが既定で有効なので、32トークンのブロックの一部でも当たる） | 書式を通さない`/v1/completions`で送る |
| TensorRT-LLM | 反復ごとの統計は読むたびに消える | 測定中に2秒ごとに読む |

測定の間にキャッシュを消す方法も違う。

| エンジン | キャッシュの消し方 |
| --- | --- |
| vLLM | `POST /reset_prefix_cache`（`VLLM_SERVER_DEV_MODE=1`） |
| SGLang | `POST /flush_cache` |
| TensorRT-LLM | APIなし。再起動 |

:::

### 量子化すると、キャッシュも当たりやすくなる

もう1つ、見落としやすいことがあった。今回は20種類のリクエスト（入力の合計45,957トークン）を繰り返し送った。2周目からは前の計算結果を使い回せるはずだが、結果はモデルの種類で大きく分かれた。

| モデル | KVキャッシュの容量 | 20種類ぶんが | 入力のうち使い回せた割合 |
| --- | --- | --- | --- |
| bf16 | 26,813〜32,800トークン | 収まらない。一周する前に消える | 3.6〜4.7% |
| AWQ・FP8 | 76,096〜99,552トークン | 収まる | 並行数1で約75%、16で約82% |

量子化で重みが小さくなると、空いたメモリがKVキャッシュに回る。その結果、前の計算結果が残りやすくなる。

つまり、量子化したモデルが速く見えても、**計算が軽くなった分と、キャッシュに当たった分が混ざっている**かもしれない。ベンチマークを見るときは、何種類のリクエストをどう繰り返したかと、KVキャッシュの容量も確かめたい。

:::details 補足

使い回せた割合は`cached_tokens`／入力で、3エンジンとも同程度だった。bf16で当たっていたのは、先頭の書式 約50トークンだけである。AWQ・FP8では2周目からツール定義ごと当たる。

200ケースすべてを送った本番の測定では、どの構成も4.7〜9.0%だった。

:::

---

## 6. 動かすまでにつまずいたこと

3つのエンジンは、必要とするPyTorchやtransformersの版が違う。同じ環境に入れるとぶつかるので、**仮想環境をエンジンごとに分け**、測定用のプログラムからはHTTPだけで話すようにした。

:::details 使った版と、起きた問題

| エンジン | torch | transformers |
| --- | --- | --- |
| vLLM | 2.13.0+cu132 | 5.17.0 |
| SGLang | 2.13.0 | 5.12.1 |
| TensorRT-LLM | 2.9.1+cu130 | 4.57.3 |

| 問題 | 対処 |
| --- | --- |
| TensorRT-LLM環境でModelOptが動かない（NumPy<2固定と最新pyarrowが衝突） | `pyarrow<22` |
| TensorRT-LLM FP8が起動中にsegfault（異常終了。原因不明） | 再実行で通過 |
| そのとき親プロセスが残り、20分待ち続けた | ログに`Segfault encountered`等が出たら即失敗にして1回だけ再起動 |

:::

---

## まとめ：比較を作る・読むときのチェックリスト

| 確かめること | 確かめ方 |
| --- | --- |
| モデルに届く入力は同じか（1） | `usage.prompt_tokens`を並べる |
| ツール呼び出しの読み取り方は何か（1） | 起動オプションのツールパーサーを書く |
| 量子化の計算は何か（2） | 起動ログのカーネル名・警告を見る |
| 量子化したモデルのファイルは同じか（2） | 使うGPUで読める形式か、対応表で確かめる |
| KVキャッシュの容量はいくつか（3） | 割合ではなくトークン数で見る |
| 混んだら何が起きるか（4） | 追い出し回数と同時に処理中の本数を見る。`max_tokens`も書く |
| 指標が読めないときどうするか（5） | 0とみなさず、止める |
| キャッシュはどれだけ当たったか（5） | `cached_tokens`を見る。リクエストの種類の数・繰り返し方と、測定ごとに消したかも書く |

## 私の使い分け（推奨案）

速さではなく、導入の手間・設定の素直さ・観測しやすさで決めた。当てはまるのは、24GBクラスのGPU1台・8B級のモデル・同時8本程度までである。大きいGPUや70B級では、メモリ（3節）と量子化の対応（2節）が変わる。

**迷ったら、まずvLLMでよい。** 公開モデルをそのまま読め、既定の設定で起動し、混んだときの様子も指標で見えるからである。vLLMで基準を作り、チェックリストで条件を揃えてから他と比べる。

```mermaid
flowchart TD
    S[24GBクラスのGPUで<br/>8B級を動かす] --> Q1{公開されているモデルを<br/>そのまま使いたい？}
    Q1 -->|はい| Q2{同じ長い前置き<br/>（ツール定義・システムプロンプト）<br/>を多数のリクエストで使う？}
    Q2 -->|はい| SG[SGLang]
    Q2 -->|いいえ| V[vLLM]
    Q1 -->|いいえ・量子化も<br/>自分で管理できる| Q3{混んだときは<br/>途中で中断するより<br/>新しいものを待たせたい？}
    Q3 -->|はい| T[TensorRT-LLM]
    Q3 -->|いいえ| V
```

| 推奨 | 向いている場面 | 決め手 |
| --- | --- | --- |
| **vLLM** | 社内チャットやRAGの試作。モデルを差し替えながら評価する | 公開モデル（量子化版を含む）をそのまま読める。追い出しが指標で見える |
| **SGLang** | 同じツール定義やシステムプロンプトを付けるエージェント、バッチ処理 | 先頭が同じ部分を細かく使い回せる（RadixAttention）。L4でもFP8の計算が8bitになる |
| **TensorRT-LLM** | モデルを固定して長く運用する本番API | 処理中のリクエストが途中でやり直しにならない。量子化の手間は最初の1回で済む |

選ぶ前に知っておきたい注意点もある。

- **vLLM**：L4のFP8は、重みだけが8bitになる（2節）。
- **SGLang**
  - ツール定義を使うと入力が増える（1節）。
  - メモリの割合を手で決める必要があった（3節）。
  - 指標が0のとき、項目ごと出ない（5節）。
  - 使い回しの強みは仕組みから判断したもので、実測ではない。今回は共有部分が短かった。
- **TensorRT-LLM**
  - 量子化モデルを自分で作り直す必要があった（2節）。
  - 混むと最初の1トークンが遅れる。TTFTに目標があるなら自分で測る（4節）。
  - キャッシュを消すAPIが無い（5節）。

:::details SGLangについての補足

RadixAttentionはSGLangのプレフィックスキャッシュで、木構造を使い、任意のトークン位置まで一致を使い回す。vLLMは決まった長さのブロック単位である。共有部分の長い順に処理する`lpm`は既定ではない（既定は`fcfs`）。

別に行った本番の測定では、SGLangは精度の足切りで3構成とも非劣化（基準に劣らないこと）を示せなかった。劣るとまでは言えない。入力の+100が原因と見ているが、切り分けていない。

:::

## 付録：起動コマンド

```bash
# vLLM 0.31.0（bf16。AWQ・FP8はモデル名だけ替える。VLLM_SERVER_DEV_MODE=1 を付けて起動）
vllm serve Qwen/Qwen3-8B --served-model-name Qwen/Qwen3-8B \
  --host 127.0.0.1 --port 8000 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-prompt-tokens-details --max-model-len 8192

# SGLang 0.5.21
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --served-model-name Qwen/Qwen3-8B \
  --host 127.0.0.1 --port 30000 \
  --tool-call-parser qwen --enable-metrics --enable-cache-report \
  --mem-fraction-static 0.87 --context-length 8192

# TensorRT-LLM 1.2.1（ModelOptで作ったAWQ。bf16はQwen/Qwen3-8B）
echo "enable_iter_perf_stats: true" > trtllm-serve.yaml
trtllm-serve ~/models/Qwen3-8B-int4-awq-modelopt \
  --host 127.0.0.1 --port 8001 --backend pytorch \
  --tool_parser qwen3 --config trtllm-serve.yaml --max_seq_len 8192
```

## 出典

- SGLang v0.5.21：https://github.com/sgl-project/sglang/tree/v0.5.21 （`srt/entrypoints/openai/serving_chat.py`・`protocol.py`・`usage_processor.py`、`srt/observability/metrics_collector.py`、`srt/function_call/function_call_parser.py`、`srt/arg_groups/memory_hook.py`）
- TensorRT-LLM v1.2.1：https://github.com/NVIDIA/TensorRT-LLM/tree/v1.2.1 （`tensorrt_llm/commands/serve.py`、`llmapi/llm_args.py`、`_torch/model_config.py`、`_torch/modules/linear.py`、`cpp/tensorrt_llm/executor/jsonSerialization.cpp`、`docs/source/features/quantization.md`）
- ModelOpt 0.37.0：https://github.com/NVIDIA/Model-Optimizer/tree/0.37.0 （`examples/llm_ptq/hf_ptq.py`）
- vLLM v0.31.0：https://github.com/vllm-project/vllm/tree/v0.31.0 （`vllm/config/cache.py`、`vllm/v1/worker/gpu_worker.py`・`utils.py`、`vllm/utils/mem_utils.py`、`vllm/engine/arg_utils.py`、`vllm/model_executor/layers/quantization/fp8.py`、`vllm/model_executor/kernels/linear/__init__.py`・`scaled_mm/marlin.py`・`cutlass.py`・`flashinfer.py`・`deep_gemm.py`・`b12x.py`、`vllm/utils/flashinfer.py`、`vllm/platforms/cuda.py`、`vllm/model_executor/layers/quantization/utils/w8a8_utils.py`、`csrc/libtorch_stable/quantization/w8a8/cutlass/c3x/`、`vllm/entrypoints/openai/chat_completion/protocol.py`、`vllm/v1/metrics/loggers.py`）、起動ログ
- vLLM プレフィックスキャッシュの設計：https://docs.vllm.ai/en/latest/design/prefix_caching.html
- TensorRT-LLM スケジューラの方針（`GUARANTEED_NO_EVICT`／`MAX_UTILIZATION`）：https://nvidia.github.io/TensorRT-LLM/latest/legacy/performance/performance-tuning-guide/useful-runtime-flags.html
- SGLang サーバー引数：https://docs.sglang.io/advanced_features/server_arguments.html 、`new_token_ratio`は`srt/managers/schedule_policy.py`
- `nvidia/Qwen3-8B-FP8`：https://huggingface.co/nvidia/Qwen3-8B-FP8
- PagedAttention：Kwon et al., SOSP 2023。RadixAttention：Zheng et al., NeurIPS 2024
