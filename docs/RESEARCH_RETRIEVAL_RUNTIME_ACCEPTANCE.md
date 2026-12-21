# RAPTOR 與 HippoRAG 執行環境驗收

2026-12-04，以未修改的 RAPTOR `7da1d48` 和 HippoRAG `d5c8329`，分別從專用安裝程式建立 CPython 3.12.16、Linux x86-64 CPU 執行環境。兩個來源仍使用逐檔 SHA-256 驗證。RAGs 在請求中注入 embedding 與生成服務；兩套上游程式在匯入時也載入選用的模型類別，所以此安裝組合包含與上游匯入相容的 Transformers。新鎖檔在實際安裝時驗證套件雜湊。[RAPTOR 輸入與版本](../requirements/research-raptor.in) · [HippoRAG 輸入與版本](../requirements/research-hipporag.in) · [實測 JSON](../reports/research-retrieval-runtime-acceptance.json)

| 項目 | RAPTOR | HippoRAG |
| --- | --- | --- |
| Transformers 舊版 → 實測版本 | 4.38.1 → 5.15.1 | 4.45.2 → 5.15.1 |
| 其他主要依賴 | Sentence Transformers 5.7.0、UMAP 0.5.12、scikit-learn 1.9.1 | igraph 0.11.8、LiteLLM 1.110.2 |
| 各自鎖定的第三方 Python 套件 | 80 個，逐一核對安裝版本 | 102 個，逐一核對安裝版本 |
| OSV 查詢 | 80 個套件，0 筆公告 | 102 個套件，0 筆公告 |
| 上游演算法實測 | 1/1，含 UMAP／GMM、摘要樹與葉節點出處 | 6/6，含關係抽取、PageRank、重複來源與供應者錯誤處理 |
| 實際 HTTP 驗收 | 9/9 | 10/10 |

兩套均使用 Torch 2.15.0+cpu。原作者要求的舊 Transformers 版本各對應 26 組公告。新版查詢涵蓋所有鎖定的第三方 Python 套件，以套件名稱及 PyPI 公開版本比對當日 OSV，`+cpu` 為輪件的本地建置標記。這兩組結果各有獨立的套件母數。公告快照與安裝檢查的時間、來源及 lock digest 收錄於 JSON。作業系統、模型內容及未公告的問題超出這項套件比對範圍。[舊版公告及去重方式](../reports/research-transformers-advisories-20261204.json) · [OSV API](https://google.github.io/osv.dev/post-v1-querybatch/)

演算法測試實際載入已驗證的 BGE-small-en-v1.5 量化 ONNX 權重，對 16 份合成來源建立索引並查詢。RAPTOR 建立多層摘要樹，回傳葉節點的來源。HippoRAG 建立 32 個圖節點與 48 條邊，抽取 16 筆三元組，再執行 personalized PageRank。HTTP 測試透過獨立 RAG API、研究 worker、SQLite 及本機生成服務，核對未授權存取、來源更新與歷史版本、刪除、不同租戶與逾時清理。生成內容固定，便於驗證演算法的輸入與輸出。這次驗收不評估生成品質或論文排名。

## 從既有環境升級

每個安裝指令的第二個參數是該 worker 專用的虛擬環境。安裝程式會同步其中的依賴，移除未列在當前 lock 的舊套件，再裝回本地 RAGs。可繼續指定先前乾淨的固定版上游來源目錄。安裝結束後重啟對應 worker，使新的程序載入更新後的套件。使用與其他應用共用的 Python 環境時，請為每個 worker 選擇獨立目錄。

```bash
bash scripts/install_research.sh raptor .venv-raptor
bash scripts/install_research.sh hipporag .venv-hipporag
```

## 重跑功能驗收

以下指令使用本機暫存目錄和合成資料。第一次準備 BGE checkpoint 及 tiktoken 資料時需可下載模型；測量階段可使用已完成的快取。CI 以相同的兩個入口分別執行。

```bash
mkdir -p reports/testing
export RAGS_ENV=test ORT_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export RAGS_MODEL_CACHE=/tmp/rags-research-models
export TIKTOKEN_CACHE_DIR=/tmp/rags-research-tokenizers

for engine in raptor hipporag; do
  research_python=".venv-$engine/bin/python"
  export RAGS_TEST_RESEARCH_UPSTREAMS="$engine"
  export RAGS_RESEARCH_REPORT_PATH="reports/testing/$engine-direct.json"
  if [ "$engine" = raptor ]; then
    suite=tests/test_research_upstreams.py
  else
    suite=tests/test_hipporag_upstream.py
  fi
  "$research_python" -m pytest -q "$suite" -m "research_$engine" --require-no-skips
  "$research_python" scripts/e2e_research_v03.py --engine "$engine" \
    --model-cache "$RAGS_MODEL_CACHE" --report "reports/testing/$engine-http.json"
done
```
