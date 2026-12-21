# 研究環境與證據判定複驗

## 安裝與套件公告

2026-12-04，以 Linux x86-64、CPython 3.12 複驗六份獨立研究環境鎖檔。CI 會讀取每一個固定版本，對直接指定的 wheel 讀出套件名稱及版本，並向 OSV 查詢 PyPI 公開版本。報告逐份列出套件數、鎖檔 SHA-256 和命中的公告。509 筆是六個環境的合計，相同套件可出現在多個環境。另以 `uv audit --locked` 複驗兩個應用程式的 Linux 鎖檔，RAGs 115 個、Agentic 71 個 Python 套件均無已知公告命中。主機、原生二進位檔、容器基底映像及企業部署權限需分別驗證。[六份鎖檔的 OSV 原始結果](../reports/research-runtime-osv-20261204.json) · [CI 使用的掃描程式](../scripts/audit_research_locks.py)

| 環境 | 鎖定套件 | OSV 命中 | 修復與實際執行 |
| --- | ---: | ---: | --- |
| RAPTOR | 80 | 0 | Transformers 4.38.1 升至 5.15.1，Sentence Transformers 5.7.0。以原始演算法、BGE 權重建立摘要樹，9 項 HTTP 檢核通過。[驗收](RESEARCH_RETRIEVAL_RUNTIME_ACCEPTANCE.md) |
| HippoRAG | 102 | 0 | Transformers 4.45.2 升至 5.15.1。以原始演算法、BGE 權重建圖並執行 personalized PageRank，10 項 HTTP 檢核通過。[驗收](RESEARCH_RETRIEVAL_RUNTIME_ACCEPTANCE.md) |
| CRAG | 53 | 0 | 移除未使用的 Accelerate 1.12.0，pytest 9.0.2 升至 9.2.0。以既有環境升級時確認已移除 Accelerate。原始權重的 2 項測試與 10 項 HTTP 檢核通過。[模型結果](../reports/crag-dependency-repair-direct.json) · [HTTP 結果](../reports/crag-dependency-repair-http.json) |
| Microsoft GraphRAG | 150 | 0 | 原套件要求會安裝有公告的 NLTK 與 LiteLLM。從原發布的 wheel 產生可重現的相容版本，改用 NLTK 3.10.4 與 LiteLLM 1.110.2，347 份 Python 原始檔與 Microsoft 來源一致。專用環境也安裝 SOCKS 支援，已在保留主機代理設定的情況下複驗。實際標準索引、社群報告、本機搜尋和 HTTP 生命週期 10 項檢核均通過。[套件建置與驗收](GRAPHRAG_DEPENDENCY_BUILD.md) |
| LightRAG | 84 | 0 | 以雜湊核對原始發行 wheel 與其餘固定版本；專用 worker 再次安裝時會移除多餘套件。BGE 建圖與檢索通過，與 Agent 相連的 10 項 HTTP 檢核通過。[實際執行與升級數據](../reports/lightrag-hash-lock-acceptance.json) |
| Self-RAG 離線轉檔 | 40 | 0 | Transformers 4.57.6 升至 5.15.1。逐項比對實際環境與鎖檔，小型差異測試核對 16,781,312 個數值和 32,016 個詞彙。[轉換器驗收](SELF_RAG_CONVERTER_ACCEPTANCE.md) |

Self-RAG 在 GitHub 的 Linux runner 從兩個已核對的原始權重分片冷啟動重建，共 13,477,719,307 位元組。修正後的 F16 為 13,478,368,000 位元組，SHA-256 為 `e7ad486ae418d03fda1e0258863ad66ec3c19266b4773c8e206cc1750c2ce583`。Q4 為 4,081,095,936 位元組，SHA-256 為 `e6bcabadccb962ddda7f1899f1a684cb3f84dd98c07778f034d6b43d0f245e85`。兩者都與原始部署紀錄一致。修補後的原生推論和 11 項 HTTP 生命週期檢核通過。[完整建置與摘要核對](https://github.com/MasterLKH180cm/RAGs/actions/runs/47317375488/job/144987749522) · [核對實際安裝清單後重新冷啟動建置](https://github.com/MasterLKH180cm/RAGs/actions/runs/47319318487/job/144994388982)

選用 `answerability` 的 Compose 映像使用 Linux x86-64、Python 3.12 與雜湊鎖定的 CPU Torch 相依套件。其 10 個上游版本均納入完整應用程式鎖檔，另行查詢 OSV 也有零筆命中。GitHub runner 實際建置映像，以 UID 10001 準備權重，關閉容器外部網路後成功透過 HTTP 取回指定 profile 的判定。[部署及預載指令](QWEN_EVIDENCE_SPEC.md#docker-compose-deployment) · [映像建置與離線 HTTP 驗證](https://github.com/MasterLKH180cm/RAGs/actions/runs/47321803893/job/145002900956)

### 重跑套件比對

在 RAGs 根目錄執行以下指令。掃描需要連至 OSV。各研究 worker 的專用環境請依上表的安裝指南建立。

```bash
uv sync --locked --extra dev
uv run --no-sync python scripts/audit_research_locks.py --output reports/testing/research-osv.json
```


## 證據判定與跨服務驗收

`admission-qwen-t5` 與 `admission-qwen-grounded-v1` 使用同一固定 Qwen3-1.7B 權重。grounded-v1 先讀來源再判斷能否回答，從 48 題校準資料取得 13.5 的門檻。另以 12 題開發樣本檢查泛化。服務只共用公開系統提示的模型狀態，每筆請求各自處理問題和來源。原本的 profile 可透過原有識別繼續使用。[候選規格與重跑路徑](QWEN_EVIDENCE_SPEC.md) · [grounded-v1 校準檔](../profiles/admission-qwen-grounded-v1.json)

在原來的 32 題保留集與 164 次檢索工作流中，grounded-v1 通過 21/21 項正確性檢查及 6/11 項品質檢查。16 題應拒答題均正確拒答，語意改寫保留 7/8。兩種生成設定下的 hybrid admitted Recall@3 均為 0.70，未達 0.85；時間查詢在兩種設定下均為 0/4，舊版為 4/4。此版未通過發布門檻。[grounded-v1 完整驗證](../reports/admission-verification-qwen-grounded-v1.json) · [原 Transformers 5 profile](../reports/admission-verification-qwen-t5.json)

在較晚揭露的 32 題中英業務集，兩版均使用相同輸入。grounded-v1 的可答保留為 15/16，正確拒答由 7/16 提升到 14/16。語意改寫由 8/8 降為 7/8，未通過須全部保留的門檻。這組樣本在 grounded-v1 候選確定前已登記內容摘要。[事前登記](RESEARCH_REMEDIATION_SPEC.md) · [舊版逐題評量](../reports/admission-business-legacy-t5.json) · [grounded-v1 逐題評量](../reports/admission-business-grounded-v1.json)

grounded-v1 另經 RAG API、獨立 Agent worker、REST、SSE 及兩個 stdio MCP 端點，驗證一個有依據案例、一個缺少必要欄位案例。前者得分 27.625，後者 −11.5；後者未呼叫合成模型。這項驗證使用本機固定合成服務，兩個真實推論結果與 Agent 記錄相符。[兩服務驗收](https://github.com/MasterLKH180cm/agentic-system/blob/master/reports/admission-grounded-v1-http.json)

例如以凍結的第一個候選重跑中英文業務評量。若任一保留或拒答門檻失敗，程式會保存逐題報告並以狀態碼 2 結束。模型快取路徑應指向事先準備的固定權重。

```bash
.venv-admission/bin/python -m rags.admission_eval evaluate \
  --dataset examples/admission_business_holdout_v1.json \
  --profile profiles/admission-qwen-grounded-v1.json \
  --cache-dir /path/to/model-cache \
  --report reports/testing/business-grounded-v1.json --enforce-quality
```


獨立的多語抽取式問答試驗採用 `deepset/xlm-roberta-base-squad2` 的固定權重，以來源中的最佳回答片段與無答案分數比較。依既定校準目標取得門檻後，24 題開發集保留 12/12 個可答案例，僅拒絕 1/12 個不可答案例。該模型未進入部署清單或最終盲測。[事前規格、權重摘要及分項結果](../reports/admission-extractive-qa-feasibility.json)


## 證據長度與歷史版本

生成時若啟用校準評分，服務會先按模型長度限制組好輸入，再評分實際保留的正文。若唯一支持答案的句子被截掉，系統回傳證據不足並跳過最終模型呼叫。傳給模型與送回使用者的引用使用相同片段；原始候選的識別仍可從檢索診斷查看。[評分與生成實作](../rags/retrieval.py) · [長度、引用位置與拒答的回歸測試](../tests/test_admission.py)

指定歷史查詢時，傳入有時區的 `as_of`。例如在 `POST /query` 或 MCP `search_knowledge` 指定 `2026-04-01T09:00:00+08:00`，服務會查詢該租戶在 `2026-04-01T01:00:00Z` 可見的版本。回應包含實際採用的時間及本機文件的有效區間，結束時間為開區間。遠端服務須確認相同時點。現有校準 profile 仍只按正文判斷能否回答；有效日期供選取版本與引用查證使用。[MCP 搜尋範例](MCP_MANAGEMENT.md#search-an-explicit-document-snapshot) · [服務與授權邊界](ARCHITECTURE.md)

雙模型共同判讀使用事前固定的門檻選擇規則。在 24 題開發集中，12 題可答案例保留 11 題，12 題資料不足案例拒答 10 題。單一 CPU worker 的冷啟動含首次判讀為 32.12 秒，記憶體峰值 3.63 GiB。單一來源的中位時間為 12.58 秒，最慢 151.82 秒，超過 150 秒上限。這個版本沒有取得進入獨立盲測的資格。[完整數據與重現指令](QWEN_XLM_CORROBORATION_SPEC.md)

另用四組未參與校準的合成案例比對公開提示詞快取。四組的生成詞元和分數均一致，整輪測試前後的快取指紋相同。耗時兩組縮短、兩組增加。使用相同權重改以 `pread` 載入的完整模型程序，在首題前收到 SIGKILL，現有紀錄無法確認原因。兩種方法均未取得獨立盲測資格。[執行環境、逐案耗時與程序結束紀錄](QWEN_PREFIX_RUNTIME_CHECK.md)
