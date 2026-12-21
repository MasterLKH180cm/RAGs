# RAGs 技術規格清單

本清單對應 `rags-platform 0.9.0` 的實作，更新於 **2026-12-02**。
模型名稱是此版本提供的預設值或選擇項目；不代表最新模型推薦、模型均已下載，
或所有供應商都已完成真實推論測試。執行時以已安裝依賴、操作員設定、租戶權限、
索引相容性及 `/capabilities`、`/strategies` 回應為準。

RAGs 負責知識資料與檢索；獨立執行平面的規格見
[agentic-system 技術清單](https://github.com/MasterLKH180cm/agentic-system/blob/master/docs/TECHNICAL_INVENTORY.md)。
選模操作詳見 [Model selection](MODEL_SELECTION.md)，完整設定見
[Configuration reference](README_REFERENCE.md#feature-and-operational-configuration)。

## 1. 平台與介面總覽

| 項目 | 已實作規格 | 主要來源 |
| --- | --- | --- |
| 執行環境 | Python ≥3.11；FastAPI、Pydantic 2、HTTPX；uv lockfile、Hatchling 套件 | [pyproject.toml](../pyproject.toml)、[uv.lock](../uv.lock) |
| HTTP API | 文件、Collections、檢索、圖片、原生代理、能力與健康檢查；OpenAPI | [api.py](../rags/api.py)、[API reference](README_REFERENCE.md#mcp-and-api-reference) |
| Python SDK | `PersistentClient` 本機呼叫、`HttpClient` HTTP 呼叫；Collections 資料操作 | [client.py](../rags/client.py)、[Collections](COLLECTIONS.md) |
| CLI | `rags init/doctor/serve`、模型與 tokenizer 選擇、Collections 操作、原生代理與工作流 | [cli.py](../rags/cli.py) |
| 管理介面 | Overview、Documents、Explorer、Agents、Observability、Settings 六個視圖 | [Admin guide](README_REFERENCE.md#admin-dashboard-and-opentelemetry-v07) |
| 生成模型 | 4 個 provider：`extractive`、`openai`、`anthropic`、`router` | [config.py](../rags/config.py)、[providers.py](../rags/providers.py) |
| Embedding | 6 個 provider、22 個預設選項；也接受相容的自訂模型 ID | [model_catalog.py](../rags/model_catalog.py) |
| Tokenizer | 5 個 backend、8 個選項；來源切塊、生成上下文、embedding 輸入可分別設定 | [tokenization.py](../rags/tokenization.py)、[model_catalog.py](../rags/model_catalog.py) |
| 檢索與切塊 | 27 個策略 ID：18 個原生、9 個選用整合；6 個 chunker | [registry.py](../rags/registry.py)、[chunking.py](../rags/chunking.py) |
| MCP | stdio server，2 個受驗證 HTTP API 支援的知識工具 | [mcp_server.py](../rags/mcp_server.py) |
| MCP 連線管理 | 由 companion Agentic 的 API/UI 管理核准 target、subject/tool grants 與版本；RAGs 作為知識來源 | [Managed MCP](MCP_MANAGEMENT.md) |
| 儲存 | SQLite 本機開發；PostgreSQL 17 + pgvector 0.8.7 部署；精確向量搜尋 | [Architecture](ARCHITECTURE.md)、[compose.yaml](../compose.yaml) |
| 功能權限 | 68 個 feature permission；啟用權限不等於依賴、模型或索引已就緒 | [features.py](../rags/features.py) |

## 2. 生成模型與協定

| Provider | 模型／路由 | 實際行為與條件 |
| --- | --- | --- |
| `extractive`（預設） | 本機證據摘錄 | 不呼叫生成模型，適合離線執行與資料流程驗證 |
| `openai` | 預設 `gpt-4.1-mini`；可明確設定相容端點與模型 | `/chat/completions`；generation 的端點與憑證獨立於 embedding |
| `anthropic` | 預設 `claude-sonnet-4-5` | 原生 `/messages`；需要對應憑證 |
| `router` | 操作員核准的模型 alias | 一個 OpenAI-compatible Gateway transport；上游模型支援由 Gateway 與該模型決定 |

`RAGS_GENERATION_PROTOCOL` 支援 `auto`、`openai`、`tinker`。
`auto` 只對精確模型名 `thinkingmachines/Inkling-2-Mini` 選取 Tinker contract；
一般 OpenAI profile 使用 `max_tokens`，Tinker 使用 `max_completion_tokens` 與 reasoning effort。
內建 `ChatProfile` 沒有宣告原生嚴格 JSON Schema 輸出支援；需要結構的流程仍在本機解析與驗證。
一般文字生成路徑會拒絕未預期的 tool calls；原生代理另有專用 function-calling loop。
目前沒有 LLM token streaming API。

初始化提供 `offline`、`postgres`、`openai`、`ollama`、`anthropic`、`inkling`、
`inkling-local`、`litellm` 共 8 個 profile。`ollama` 的 embedding 使用原生
`/api/embed`，generation 使用 `/v1/chat/completions`；操作員仍須先啟動 Ollama 並拉取模型。
這 8 個部署起始設定與下面的 22 個 embedding 選項用途不同。

選用 LiteLLM／Inkling／Qwen 部署是獨立模型服務與固定 alias 的整合，
不代表本專案逐一實作或實測 Gateway 的全部上游 API，也不會改變預設離線行為。

來源：[model_profiles.py](../rags/model_profiles.py)、[providers.py](../rags/providers.py)、
[Router](../rags/agents/router.py)、[templates](../rags/templates)、
[LiteLLM](LITELLM.md)、[self-hosted Inkling](INKLING_LOCAL.md)、
[Qwen deployment contract](SELF_HOSTED_QWEN_SPEC.md)。

## 3. Embedding models：完整 22 項

維度欄列出已知預設輸出維度；`offline` 的 384 來自本機實作，`gateway` 依上游而定。
模型或 API 不一定支援任意降維。
`offline` 是固定雜湊示範，`gateway` 是路由選項，因此本表不代表 22 個不同的已訓練模型。

| CLI preset | Provider | 模型 ID | 預設維度 | 語言／用途 |
| --- | --- | --- | ---: | --- |
| `offline` | `local` | `offline-hash-v1` | 384 | 離線測試，非語意模型 |
| `bge-small-en` | `fastembed` | `BAAI/bge-small-en-v1.5` | 384 | 英文 |
| `bge-base-en` | `fastembed` | `BAAI/bge-base-en-v1.5` | 768 | 英文 |
| `bge-small-zh` | `fastembed` | `BAAI/bge-small-zh-v1.5` | 512 | 中文 |
| `multilingual-minilm` | `fastembed` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | 多語句子相似度 |
| `multilingual-e5-large` | `fastembed` | `intfloat/multilingual-e5-large` | 1024 | 多語檢索 |
| `jina-code` | `fastembed` | `jinaai/jina-embeddings-v2-base-code` | 768 | 程式碼與英文 |
| `nomic-v1.5` | `fastembed` | `nomic-ai/nomic-embed-text-v1.5` | 768 | 英文檢索 |
| `qwen3-0.6b` | `fastembed` | `Qwen/Qwen3-Embedding-0.6B` | 1024 | 多語檢索 |
| `st-minilm` | `sentence_transformers` | `sentence-transformers/all-MiniLM-L6-v2` | 384 | 英文 |
| `st-mpnet` | `sentence_transformers` | `sentence-transformers/all-mpnet-base-v2` | 768 | 英文 |
| `st-multilingual-e5-base` | `sentence_transformers` | `intfloat/multilingual-e5-base` | 768 | 多語檢索 |
| `st-multilingual-e5-small` | `sentence_transformers` | `intfloat/multilingual-e5-small` | 384 | 多語檢索 |
| `st-bge-m3` | `sentence_transformers` | `BAAI/bge-m3` | 1024 | 多語；此選項只使用 dense output |
| `openai-small` | `openai` | `text-embedding-3-small` | 1536 | 遠端多語 embedding |
| `openai-large` | `openai` | `text-embedding-3-large` | 3072 | 遠端多語 embedding |
| `openai-ada` | `openai` | `text-embedding-ada-002` | 1536 | 既有 ada 部署 |
| `ollama-nomic` | `ollama` | `nomic-embed-text` | 768 | 本機英文檢索 |
| `ollama-mxbai` | `ollama` | `mxbai-embed-large` | 1024 | 本機英文檢索 |
| `ollama-bge-m3` | `ollama` | `bge-m3` | 1024 | 本機多語檢索 |
| `ollama-embeddinggemma` | `ollama` | `embeddinggemma` | 768 | 本機多語檢索 |
| `gateway` | `router` | `embeddings`（核准 alias） | 依模型 | 自訂 Gateway embedding |

### Provider 執行契約

| Provider | 執行方式 | 輸入長度／額外條件 |
| --- | --- | --- |
| `local` | 確定性雜湊，無下載 | 不能當作已訓練語意檢索效果的證據 |
| `fastembed` | 選用 CPU ONNX runtime | 經支援性檢查的 runtime/tokenizer，使用原生未截斷計數與 query/passages 分工；需要 `encoders` extra 與權重 |
| `sentence_transformers` | 選用 CPU 標準文字 Transformer runtime | 使用已支援的原生 preprocessing 與 query/document prompts；safetensors、`trust_remote_code=False`；自訂或不支援架構回報 `requires_provider` |
| `openai` | OpenAI 或明確設定的相容端點 | 內建三個 OpenAI embedding ID 使用 `cl100k_base`、8,191 tokens 可用輸入預算；其他 ID 須明確宣告 tokenizer 與預算 |
| `ollama` | 原生 `/api/embed` | 一律 `truncate:false`，由伺服器拒絕超出模型窗口的輸入；本機另有 100,000 UTF-8 bytes 上限，這不是模型 token window |
| `router` | 核准 alias → `/embeddings` | 自訂模型須設定完整輸入計數／預算；向量與單筆回應 index 驗證後才接受 |

E5 presets 使用 `query: `／`passage: `；Nomic 使用
`search_query: `／`search_document: `；Qwen3 embedding 加入查詢指令；
mxbai 加入搜尋句子指令；EmbeddingGemma 使用 query/document task prefixes。
完整字串由 [catalog](../rags/model_catalog.py) 管理，避免與部署手動設定分歧。
ST 模型在沒有顯式 prefix 覆寫時會保留原生 query/document prompts。

所有訓練／遠端路徑都應在推論與資料提交前檢查完整輸入，拒絕默默截斷；
回應必須符合批次筆數、有限數值、穩定維度與要求的維度。
自訂 embedding 可用精確 tokenizer，或明確標示並保留開銷的保守 UTF-8 byte 預算；
Unicode code points 不能冒充模型 embedding token counter。

| 維度契約 | 上限 | 適用位置 |
| --- | ---: | --- |
| Provider／Router | 16,384 | 可設定維度的 provider、Router request 與 typed reply；模型仍須實際支援 |
| PostgreSQL 文件向量 | 16,000 | pgvector 儲存序列化，另外要求可表示的有限 float32 |
| Collections records | 4,096 | SDK／API 的 record dense vector，適用所有儲存後端 |

較高的 provider 上限不會放寬資料庫或 Collections 的限制。
模型、revision、endpoint、維度、prefix、input type、tokenizer 或 embedding-space ID
改變會影響索引身分；文件需明確 reindex，既有 Collections 的 embedding 綁定不可直接改寫。
`embedding_revision` 僅支援 Sentence Transformers。
`auth_mode=none` 必須明確設定且僅允許 literal loopback；不傳送 ambient hosted key，
不使用 ambient proxy；若仍設定 dedicated embedding API key／key file，會拒絕啟動。

來源：[providers.py](../rags/providers.py)、[embedding_runtime.py](../rags/embeddings/runtime.py)、
[config.py](../rags/config.py)、[Router](../rags/agents/router.py)、
[postgres.py](../rags/postgres.py)、[collection_models.py](../rags/collections/models.py)、
[runtime notes](EMBEDDING_RUNTIME_NOTES.md)。

## 4. Tokenizers：5 個 backend、8 個選項

| CLI choice | Backend | 計數／資產 |
| --- | --- | --- |
| `unicode` | `unicode` | Unicode code points；離線 fallback 單位，非模型 tokens |
| `utf8-bytes` | `utf8_bytes` | UTF-8 bytes；保守預算，非任意模型的精確 tokenizer |
| `cl100k-base` | `tiktoken` | `cl100k_base` encoding |
| `o200k-base` | `tiktoken` | `o200k_base` encoding |
| `p50k-base` | `tiktoken` | `p50k_base` encoding |
| `r50k-base` | `tiktoken` | `r50k_base` encoding |
| `huggingface` | `huggingface` | 操作員指定的本機 `tokenizer.json` |
| `sentencepiece` | `sentencepiece` | 操作員指定的本機 `.model` |

| 角色 | 設定 | 用途 |
| --- | --- | --- |
| 來源文件 | `RAGS_TOKENIZER_JSON` | 切塊、overlap、來源 span 與索引 fingerprint |
| 生成模型 | `RAGS_GENERATION_TOKENIZER_JSON` | 完整 prompt/context packing，保留輸出與 framing 預算 |
| 自訂 embedding | `RAGS_EMBEDDING_TOKENIZER_JSON` + `RAGS_EMBEDDING_MAX_TOKENS` | 成對設定可用完整輸入預算，不能只選其中一項 |

Hugging Face／SentencePiece 需要 `tokenizers` extra；只讀取最多 64 MiB 的
本機 regular file，不下載 tokenizer、不執行 remote code。公開 profile 使用載入內容的
SHA-256，不公開檔案路徑。自動 padding、truncation 與額外 BOS/EOS 不可讓輸入計數失真；
切塊保留原始 Unicode 來源位置，不以 decode 後字串取代來源。
HTTP 輸入不能任意指定伺服器檔案；須匹配操作員已核准的資產設定。
替換資產後應重新啟動並依新 fingerprint reindex；tiktoken 首次使用也可能需要快取 encoding 資產。

2026-12-02 的來源 window 最佳化只縮小 Unicode、UTF-8 bytes 與 tiktoken
每次截取時驗證的候選範圍，仍在產生第一個 window 前驗證完整來源。
固定 synthetic chunking 工作負載的 median 分別為 **80.66 → 8.39 ms**、
**16.76 → 3.87 ms**、**980.55 → 972.76 ms**；tiktoken 沒有可主張的實質加速，
三者 peak Python allocation 均未減少。完整 `ChunkPlan`、來源座標、tokenizer／index
fingerprint，以及實際 ingestion／reindex／query 的 revision 與租戶隔離契約維持相同。
工作負載大小、精確 baseline、來源 hashes、重跑指令與限制見
[最佳化報告](OPTIMIZATION_20261202.md) 及 [完整量測 JSON](tokenization-optimization-20261202.json)；
這些數字不代表 embedding、資料庫、模型推論或整體檢索吞吐量。

來源：[tokenization.py](../rags/tokenization.py)、[tokenizer_backends.py](../rags/tokenizer_backends.py)、
[MODEL_SELECTION.md](MODEL_SELECTION.md)。

## 5. 使用者選擇流程

```bash
rags models list
rags models list --language multilingual
rags models show bge-small-zh
rags tokenizers list
rags configure
```

CLI 支援互動選單與可重現參數，例如
`rags configure --embedding bge-small-zh --tokenizer unicode --output rags.models.env`。
這裡的 `--tokenizer` 設定來源切塊，embedding runtime 仍使用它自己的完整輸入檢查。
也可使用 `--provider`／`--model` 選擇 catalog 外的相容模型。

列出模型不會載入權重、建立資料庫或向 provider 發出推論。
`doctor` 檢查設定與可用依賴，不保證模型權重已下載或遠端帳號具有模型權限。
設定檔採 owner-only `0600`、拒絕覆蓋，僅輸出允許的模型設定，不複製既有憑證。
優先順序為 process environment → model overlay → base env file。

```bash
rags doctor --env-file .env --model-config rags.models.env --no-db
rags serve --env-file .env --model-config rags.models.env
```

需要先安裝選用 extra，並檢查原始 profile 的 feature permission，例如離線起始設定
可能停用 `embedding.fastembed`。Admin Settings 會顯示選項並產生可複製 CLI 指令；
它不會直接改寫執行中的伺服器設定。CLI overlay 使用 shell quoting，應透過
`--model-config` 讀取；不可直接視為 Docker Compose `--env-file` 的等價檔案。

來源：[model_selection.py](../rags/model_selection.py)、[MODEL_SELECTION.md](MODEL_SELECTION.md)。

## 6. 檢索策略與研究整合

### 18 個原生策略 ID

| ID | 實作機制 |
| --- | --- |
| `naive` | 單次 dense retrieval 與證據組裝 |
| `sparse` | 儲存後端原生全文排名 |
| `dense` | 宣告 encoder 的精確 cosine ranking |
| `hybrid` | sparse + dense reciprocal rank fusion（RRF） |
| `fusion` | 最多 5 個已驗證生成查詢與 RRF |
| `hyde` | 最多 3 個假設文件的 embedding centroid；假設內容不成為來源引用 |
| `contextual` | 建索引時生成 context，保留來源與生成內容的區別 |
| `parent_child` | leaf 搜尋後展開已儲存 parent |
| `hierarchical` | 遞迴向量分群、摘要與來源 lineage |
| `graph` | entity relations、有限跳數圖遍歷與 label-propagation communities |
| `corrective` | 有界證據評估與補充檢索 |
| `adaptive` | 模型在已可用策略中選擇路徑 |
| `agentic` | 有界搜尋計畫與 evidence-gap loop |
| `self_reflective` | 有界答案 critique 與證據修正 |
| `structured` | typed row/metadata predicates；count、sum、mean、min、max 聚合 |
| `federated` | 固定 source IDs、分租戶 credentials、有限平行查詢與 RRF |
| `temporal` | revision validity、`as_of` 選取與 recency ranking |
| `caption` | 對模型產生的圖片文字描述進行檢索 |

原生 `hierarchical`／`graph`／`corrective`／`self_reflective` 的名稱描述機制，
並不代表執行完整論文系統。模型修正迭代最多 3 輪。
Federation 不接受使用者任意 URL，任一分支失敗不偽裝成完整成功。
Temporal 是版本與有效時間查詢，沒有自動 CDC／持續來源同步。

### 9 個選用策略 ID

| ID | 執行路徑與範圍 |
| --- | --- |
| `multivector`、`colbert` | 本機已訓練 token-matrix late interaction；預設 `answerdotai/answerai-colbert-small-v1`，normalized sum-MaxSim |
| `raptor` | 固定官方 source commit 的 RAPTOR、UMAP/GMM tree 與 TreeRetriever，獨立研究 runtime |
| `full_graphrag` | Microsoft GraphRAG 3.3.0 的 standard indexing、Leiden／community reports 與 local retrieval；不宣稱 global／DRIFT／fast graph 全覆蓋 |
| `lightrag` | 固定 LightRAG 1.5.7 上游 runtime |
| `hipporag` | HippoRAG 2.0.0a5 的 OpenIE、fact selection 與 personalized PageRank |
| `self_rag` | 官方 Self-RAG 7B 的固定量化 CPU 路徑與 reflection tokens；有界 short-form、always-retrieve contract |
| `crag` | 官方 T5 evaluator 與三分支流程；外部網頁取得預設關閉，須顯式設定 Serper 與 host/tenant allowlists |
| `multimodal_native` | 文字 query 策略中的外部 backend contract；原生 CLIP 圖片搜尋使用獨立 assets API |

研究整合由 request-local process/index、來源 ID 驗證、deadline 與 cleanup 限制，
證據最多 64 passages／200,000 chars。實際執行上游演算法不等於論文 benchmark parity、
真實付費生成品質或所有部署模式都已驗證。

來源：[registry.py](../rags/registry.py)、[retrieval.py](../rags/retrieval.py)、
[backends.py](../rags/backends.py)、[RESEARCH_ENGINES.md](RESEARCH_ENGINES.md)、
[RESEARCH_COMPLETION.md](RESEARCH_COMPLETION.md)。

## 7. Chunking、上下文、reranker 與證據

| Chunker | 行為 |
| --- | --- |
| `fixed` | 依選定單位分窗並重疊 |
| `recursive` | 段落、換行、句子、單字與有界 fallback |
| `structure` | Markdown 結構與原始文字 spans |
| `parent_child` | leaf/parent 層級與來源 lineage |
| `semantic` | 訓練 embedding 的句子差異分界與硬上限 |
| `contextual` | 生成補充 context，與原始來源文字分開儲存 |

服務預設 `structure`、850 單位／120 overlap；獨立 `ChunkConfig` 的預設則是
256／32，不能混用兩者。預設來源單位為 Unicode code points。
切塊計畫有 1,024 個 records、8 MiB retained text 的 materialization 上限，
semantic 分段另有有界候選數。

Context packing 會計入 system instructions、問題、headers、分隔符與證據，
預留輸出及 framing；報告 dropped/truncated IDs 並保留來源位置。
沒有獨立 learned context compressor／LLMLingua pipeline。

`BAAI/bge-reranker-v2-m3-int8` 在此用於 **evidence admission**：
依 scorer/profile 判斷接受或拒絕，保留候選集合與順序，並非通用排序器開關。
Admission 支援 compatibility 與明確設定的 required profile、relevance／answerability
與精確 structured evidence。拒絕結果清除可用 citations；來源 revision／offset
可追溯，不等於模型敘述已被語意證明。Qwen admission 的歷史驗證未通過所有提升門檻，
相關預設不會因執行測試成功而自動啟用。

來源：[chunking.py](../rags/chunking.py)、[tokenization.py](../rags/tokenization.py)、
[admission.py](../rags/admission.py)、[answerability.py](../rags/answerability.py)、
[admission reference](README_REFERENCE.md#evidence-admission-and-refusal)。

目前 vision 使用 Pillow 13.0.0。CPU 推論使用 Transformers 5.15.1、Tokenizers 0.22.2 與 Hugging Face Hub 1.33.0。Qwen3-1.7B 每份校準檔皆固定權重、提問方式、tokenizer、版本與門檻。第一次移植至 Transformers 5 的 profile 在歷史評量正確拒答 9/16。[各版留存與拒答實測、研究鎖檔與重跑方式](RESEARCH_REMEDIATION_RESULTS.md)

Qwen 草稿搭配 XLM-R 原文片段評分的研究版本，在開發集保留 11/12 題可回答問題，正確拒答 10/12 題資料不足問題。單一來源最慢 151.82 秒，超過事前訂定的 150 秒門檻。另一次改用 `pread` 載入權重的程序在首題前收到 SIGKILL，兩種實作均維持研究用途。[模型版本、逐筆數據與重現方式](QWEN_XLM_CORROBORATION_SPEC.md)

## 8. 文件、Collections 與多模態資料

| 資料路徑 | 實作與限制 |
| --- | --- |
| Documents | CRUD、revision history、CAS reindex、metadata/source/validity、`as_of`；來源及 derived indexes 原子提交 |
| 刪除文件 | 移除目前／歷史來源與其 derived evidence；不是只隱藏目前版本 |
| Collections | create/list/get/modify/delete、count、indexing status、fork、add/update/upsert/get/delete records、search、ask |
| Record 模型 | 一筆 record 對應一個 dense vector，可附 sparse vector；不自動切塊，也不加入 Document store |
| Collection 搜尋 | 精確 cosine、共享 BM25 實作、明確 sparse space 的 dot product、正權重 RRF |
| Collection filters | typed 比較、membership、metadata arrays、substring／有時限 regex、AND/OR、projection、pagination、grouping |
| Collection 交易 | 有界 atomic batch、generation CAS、不可改寫的 embedding 綁定；fork 共用 immutable payload，但複製 O(records) mappings |
| 上傳文件 | TXT、Markdown、CSV、JSON、PDF；CSV/JSON 以 UTF-8 文字匯入，typed rows 由 API `rows` 欄位提供 |
| PDF | pypdf 文字抽取，最多 150 頁；無 OCR 或版面模型 |
| `/images` | OpenAI／Anthropic vision caption 轉成文字文件；Router caption 不支援 |
| `/assets/images` | JPEG/PNG/WebP 原圖保存、下載、刪除、reindex；配對 CLIP text/vision encoder，文字找圖與圖片找圖 |

圖片 encoder 使用 `Qdrant/clip-ViT-B-32-text` 與 `Qdrant/clip-ViT-B-32-vision`；
CLIP query 最多 77 tokens（含 special tokens）。圖片最多 2,000,000 bytes、
25 megapixels，原圖 assets 拒絕動畫。此路徑沒有圖片答案生成、audio/video ingestion。
未提供 DOCX/XLSX parser 或通用網站爬蟲；Collections SDK 也不宣稱 Chroma wire compatibility。

來源：[api.py](../rags/api.py)、[Collections guide](COLLECTIONS.md)、
[collection_models.py](../rags/collections/models.py)、[collection_service.py](../rags/collections/service.py)、
[vision.py](../rags/vision.py)、[multimodal.py](../rags/multimodal.py)。

## 9. MCP、tool calling 與代理工作流

### MCP transport 與工具

RAG server 名稱為 `rags`，以 `python -m rags.mcp_server` 啟動，transport 為 **stdio**。
它是已啟動 HTTP API 的 authenticated bridge，啟動與呼叫時皆檢查 capability。
沒有實作 MCP HTTP/SSE transport 或任意外部 MCP server 探索／連線管理中心。

| RAG MCP 工具 | HTTP 路徑 | 能力 |
| --- | --- | --- |
| `search_knowledge(question, mode, top_k, generate)` | `/query` | 租戶範圍搜尋，可在權限允許時產生答案 |
| `list_knowledge_documents()` | `/documents` | 列出該租戶可存取文件 |

這兩個 MCP 工具不提供寫入或刪除文件。Companion Agentic 的 stdio MCP 另有
`start_research_workflow`、`get_workflow_status`、`get_workflow_events` 三個工具；
其工作流 SSE events 不是 MCP transport，也不是 LLM token streaming。

### 由 Agentic 管理 RAG MCP 連線

外部 MCP 連線與工具權限由 Agentic 執行平面集中管理：操作員設定固定 target、
上游憑證引用及工具信任上限，具 `mcp:manage` 的管理者透過 UI/API 建立連線、
探索工具並設定 connection/tool subject allowlists。執行者仍需 `mcp:use` 與明確 grants。
Agentic 的 `mcp.call` 將核准 revision、schema 與 target contract 存入 workflow，
每次 dispatch 重新檢查現行權限。DB 中的 grants、停用與刪除可直接生效；
重新探索或切換 target 會清除工具 grants。操作員 target／認證／角色／feature 設定
仍需一致重啟 Agentic API 與 worker；上游帳戶或憑證權限變更應提高 target `config_version`。

RAG MCP 的 bearer 固定上游 tenant：每個租戶來源應使用獨立 target 與匹配的
`allowed_tenants`／RAG 憑證，不能以呼叫參數改選租戶。stdio executable、RAGs 套件
與 MCP 依賴須同時存在於 Agentic API／worker 的環境；只有 RAG 容器內安裝並不足夠。
此整合沒有新增 RAG HTTP/SSE MCP transport，也不會把外部工具自動匯入 RAG
native agent。完整設定與實際雙服務驗證範圍見 [Managed MCP](MCP_MANAGEMENT.md)。

### RAG 原生 function calling

`ToolRegistry` 將 Pydantic schema 轉成 OpenAI `type:function` declarations。
Router 傳送 `tools`／`tool_choice:auto`，驗證 assistant tool calls 的名稱、ID、
嚴格 JSON 與大小；engine 再驗證 schema、scope 與 approval，將帶有
`tool_call_id` 的 tool results 放回對話繼續執行。

| 內建工具 | 權限與效果 |
| --- | --- |
| `knowledge_search` | `rags:query`；只讀 sparse/dense/hybrid、最多 5 hits |
| `remember_observation` | `rags:memory`；寫入 observation 前強制人工核准 |

操作員可註冊最多 12 個受信任 Python tools；終端使用者不能上傳工具程式碼或任意 URL。
預設最多 6 steps、12 tool calls、60 秒；硬上限分別為 8、16、90 秒，
每個模型回應最多 8 calls。截斷或無效的模型回應不能啟動工具副作用。
只讀工具等待逾時後可有最多 8 個 background workers 收尾且結果丟棄；
有副作用的受信任 callback 必須合作處理 timeout／idempotency，並非可強制終止任意程式的 sandbox。

Companion Agentic 使用「驗證 JSON 計畫 → typed workflow tools」；
它的文字模型 adapter 拒絕原生 `tool_calls`／`function_call` 回應。
兩種執行契約應分別評估。

### 本機代理工作流與記憶

RAG `Workflow.then/branch/parallel` 是操作員定義的 Python DSL：最多 32 nodes、
parallel 2–4 branches、versioned graph fingerprint、durable checkpoints、CAS、
人工暫停／恢復與取消。外部副作用不宣稱 exactly-once。
內建 `evidence_review` 可在沒有 Gateway 時執行；UI 顯示流程圖，不是拖拉式 workflow editor。

對話／observation 以 tenant + 已驗證 subject + session 隔離。
上下文預設讀取最近 12 則訊息（最多 20），並受字元預算限制；user 與 assistant
分別佔一則，這不是歷史保留筆數。歷史持續保存在應用資料庫中，observation
另外有 dedup、provenance、confidence 與預設 30 天 TTL。這不是向量式語意記憶。

來源：[mcp_server.py](../rags/mcp_server.py)、[agents package](../rags/agents)、
[engine.py](../rags/agents/engine.py)、[workflow.py](../rags/agents/workflow.py)、
[Agent Platform reference](README_REFERENCE.md#agent-platform-model-routing-workflows-and-memory-v08)。

## 10. 儲存、授權、管理與觀測

| 項目 | 現行契約 |
| --- | --- |
| SQLite | 明確本機／開發設定；WAL、foreign keys、bounded busy wait；文件全文搜尋使用 FTS5/BM25 |
| PostgreSQL | Compose 的 PostgreSQL 17 + pgvector 0.8.7；tenant/version/filter scope 後做 exact `<=>`；文件全文排名使用 `ts_rank_cd` |
| 資料庫選擇 | 設定 PostgreSQL 後，失敗不會回退到 SQLite；Agentic 與 RAG 使用獨立 database／application role |
| 索引邊界 | 沒有 ANN/HNSW 或分散式 vector index 的效能承諾；Collections lexical BM25 在兩個 backend 共用公式 |
| Migration | 操作員執行 SQLite → 空 PostgreSQL importer；一個交易複製來源／衍生資料、Collections 與代理狀態；不自動遷移 |
| API roles | `reader`、`mcp_reader`、`editor`、`agent_runner`、`admin` 五角色，11 個 scopes；`mcp_reader` 僅有 `rags:read`／`rags:query`／`rags:mcp`，不授予寫入、管理或模型生成；租戶與授權在檢索前套用 |
| API key | Bearer；legacy 未設定 role mapping 的 key 有管理等級權限；production Admin 要求完整明確 role map |
| OAuth | RFC 7662 HTTPS token introspection 的 resource server；不是自行實作 JWT validator 或 IdP 登入服務 |
| Admin sessions | 預設停用；HTTPS、HttpOnly cookie、CSRF、same-origin、CSP；30 分鐘、每程序最多 256 sessions，重啟失效 |
| Feature flags | 68 個 permissions 預設 true，特定 profile 可關閉；router/agent/memory 設定預設 true，但呼叫仍須授權與設定 |
| Telemetry | 選用有界非同步 OTLP/HTTP JSON exporter；process-local metrics、p50/p95、5xx；不輸出原始 query/document/credential |
| Audit | 應用資料庫中的操作記錄；不是獨立防竄改 audit ledger |

來源：[ARCHITECTURE.md](ARCHITECTURE.md)、[storage.py](../rags/storage.py)、
[postgres.py](../rags/postgres.py)、[migrate.py](../rags/migrate.py)、
[auth.py](../rags/auth.py)、[features.py](../rags/features.py)、
[Admin and telemetry reference](README_REFERENCE.md#admin-dashboard-and-opentelemetry-v07)。

## 11. 主要硬限制

以下是各層的預設／上限，不能用模型 catalog 的維度或 context window 取代。

| 項目 | 限制 | 來源 |
| --- | --- | --- |
| 文件文字／上傳 | 200,000 chars／2,000,000 bytes | [api.py](../rags/api.py) |
| 文件 query | 2–2,000 chars；`top_k` 1–20 | [api.py](../rags/api.py) |
| Structured rows | 每文件最多 1,000 rows；query 最多 20 row predicates | [api.py](../rags/api.py) |
| Generation packing | 預設 context 16,000、output reserve 1,024、envelope reserve 256 個所選計數單位 | [config.py](../rags/config.py) |
| Collection 大小 | 預設 10,000 records；mutation batch 100；search batch 16；操作員可調低 | [collection_models.py](../rags/collections/models.py) |
| Collection 向量 | dense 4,096 dimensions；sparse 2,048 entries | [collection_models.py](../rags/collections/models.py) |
| Collection text／metadata | 文件 20,000 chars；query 2,000 chars；metadata 64 keys、16 KiB | [collection_models.py](../rags/collections/models.py) |
| Collection 檢索 | candidates/results 最多 100；scan 16 MiB；request/response 2 MiB；filter 1 秒 | [collection_models.py](../rags/collections/models.py) |
| 模型 HTTP | direct JSON request/response 有界；embedding 輸入與 vector 維度另行驗證 | [provider_transport.py](../rags/provider_transport.py) |
| 本機 tokenizer 資產 | 64 MiB、regular file、載入內容 SHA-256 | [tokenizer_backends.py](../rags/tokenizer_backends.py) |

## 12. 安裝、驗證與維護

| Extra／驗證範圍 | 用途 |
| --- | --- |
| `encoders` | FastEmbed 0.9.x；dense、ColBERT 與 CLIP 選用執行路徑 |
| `sentence-transformers` | Sentence Transformers 5.x；獨立 CPU runtime 安裝與驗證配方 |
| `tokenizers` | Hugging Face tokenizers 0.22.x 與 SentencePiece 0.2.x |
| `mcp`、`postgres`、`pdf`、`vision` | 對應介面／資料庫／格式依賴 |
| `answerability` | 固定版本的獨立 scorer runtime；不是所有部署都必須安裝 |
| `dev`、`e2e` | pytest／coverage／ruff；Playwright 瀏覽器驗證 |
| Core tests | 無 provider credentials 的 unit 與 integration、no-skip gate、完整 production package coverage |
| 分開執行的整合 | 實際 PostgreSQL、trained encoders、研究 engines、雙服務、MCP、瀏覽器、容器與選用模型驗證 |

安裝版本範圍以 [pyproject.toml](../pyproject.toml) 為準；可重現版本由
[uv.lock](../uv.lock) 及 [requirements](../requirements) 的固定 runtime requirements 管理。
不要將「mock／loopback HTTP contract 通過」寫成「已對所有 catalog 模型完成推論」。
實際 trained encoder／研究執行的證據與模型品質結論也應分開記錄。

先前 provider 修正依 [provider compatibility spec](PROVIDER_INVENTORY_FIX_SPEC.md) 處理
Ollama 初始化、Router 維度與回應 index 契約。驗證入口為
[CI workflow](../.github/workflows/ci.yml)、[November 21 歷史測試報告](TEST_REVIEW.md)、
[model selection tests](../tests/test_model_selection.py)、
[embedding integration tests](../tests/test_embedding_selection_integration.py)。

本輪依 [2026-12-02 最佳化規格](OPTIMIZATION_20261202_SPEC.md) 執行；
[本機來源快照報告](OPTIMIZATION_20261202.md) 記錄 **1,915 unit + 904 integration =
2,819 passed**，選取案例零 skip／失敗，另有 **88 案例未選取**（85 external、3 額外 E2E）。
完整 68 個 production Python 檔案的 coverage 為 **85.421934% lines / 78.934117% branches**，
原有 **80% / 72%** 門檻與 exclusions 規則維持不變。外部模型、PostgreSQL／pgvector、
browser、部署及跨專案 MCP／workflow 的結果，須查看對應 PR 精確 commit 的 CI artifacts；
不能由這組 core 數量推定通過，也不構成 frozen model-quality benchmark 或模型品質升級證據。

每次新增 provider、preset、tokenizer、tool 或硬限制時，應同步更新本清單、
CLI／API catalog 與對應操作指南；歷史測試報告保留原本的 source snapshot，不覆寫成新的推論證據。
