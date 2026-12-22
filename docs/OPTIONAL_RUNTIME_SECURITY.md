# 影像與模型執行環境安全驗證

2026-12-04 以 uv 0.13.9 和 OSV 比對 Linux x86-64、Python 3.12 的應用程式鎖檔。預設容器安裝 `postgres,pdf,mcp,vision`，會載入 Pillow。Torch 與 Transformers 隨選用的模型功能安裝。下表的命中數為掃描當時已公開的相依套件公告。

| 安裝範圍 | 修補前掃描套件 | 修補前公告 | 修補後掃描套件 | 修補後公告 |
| --- | ---: | ---: | ---: | ---: |
| 完整應用程式鎖檔 | 110 | 49 | 115 | 0 |
| 預設容器的 Python 依賴 | 43 | 43 | 43 | 0 |

影像執行環境使用 Pillow 13.0.0，修補前的 43 筆 Pillow 公告均列此版為修補版。Transformers 4.57.6 的 6 筆公告在 5.15.1 的查詢結果均已消失。此版能同時使用目前的 Tokenizers 0.22.2、Sentence Transformers 5.7.0 和 FastEmbed 0.9.1，CPU 推論使用 PyTorch 2.15.0+cpu 和 Hugging Face Hub 1.33.0。[Pillow 發行說明](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html) · [OSV 公告資料庫](https://osv.dev/)

應用程式鎖檔的掃描範圍為 Python 套件。研究策略安裝程式使用 `requirements/research-*.txt` 的獨立環境。第一次比對時 RAPTOR 與 HippoRAG 各命中 26 組 Transformers 公告、Self-RAG 轉檔命中 6 組。後續已將這三條路徑升級至 5.15.1，並逐一檢查六份研究鎖檔。[初次比對](RESEARCH_TRANSFORMERS_SECURITY.md) · [修補與六份鎖檔複驗](RESEARCH_REMEDIATION_RESULTS.md)

作業系統映像、原生執行檔、模型權重與外部服務需要分別驗證。[逐套件公告編號與鎖檔摘要](../reports/optional-runtime-audit-20261204.json)

## 重現

```bash
uv audit --locked --python-version 3.12 --python-platform x86_64-unknown-linux-gnu
uv audit --locked --python-version 3.12 --python-platform x86_64-unknown-linux-gnu \
  --no-extra dev --no-extra encoders --no-extra tokenizers --no-extra e2e \
  --no-extra sentence-transformers --no-extra answerability
bash scripts/install-answerability.sh ../.venv-admission
```

模型分數與部署時實際使用的權重、tokenizer 及 runtime 版本綁定。初次更新至 5.15.1 時使用校準檔 `profiles/admission-qwen-t5.json`。Transformer 5 的 chat template 預設回傳具名欄位，評分器顯式要求 token ID 序列，避免欄位數被誤算成 prompt 長度。[校準檔](../profiles/admission-qwen-t5.json) · [實際使用的評分器](../rags/answerability.py)

## 第一版 Transformers 5 校準結果

- 鎖定核心環境的單元與整合等非外部測試共 2,822 項通過。CPU 套件通過雜湊驗證後，執行影像解析、大小限制、vision provider、合成 tokenizer 與有實際權重的 MiniLM 推論驗證，83 項通過。此次本機試跑的外部 CLIP 測試因 ONNX 遙測連線遭攔截，獨立列為未驗證。CI 的 `real-encoders` 作業涵蓋成對 CLIP 權重與文字、影像檢索。
- Qwen3-1.7B 使用固定權重在 CPU 執行 48 筆校準。評分門檻為 10.75；在門檻凍結後的 32 題驗證中，16 題可回答題保留 15 題，16 題無答案題拒絕 9 題，8 題語意組保留 7 題。後兩項的要求分別為 13 題及 8 題，因此此 profile 未達提升門檻。兩個預選正反例另外經由實際 admission 入口驗證通過。[校準資料與分數](../reports/admission-calibration-qwen-t5.json) · [32 題評量結果](../reports/admission-holdout-qwen-t5.json)
- 另一次完整離線驗證涵蓋 32 題獨立評量及 164 筆檢索回歸，分別在啟用和停用生成下執行 hybrid、structured、temporal 模式。21 項正確性檢查全部通過，11 項品質檢查通過 7 項。除上述兩項外，兩種生成模式的 hybrid admitted Recall@3 均為 0.70，低於 0.85 門檻。`--enforce-quality` 回傳 2，測試保留了未達標的結果。[完整驗證、各題觀察與驗收門檻](../reports/admission-verification-qwen-t5.json)

## 2026-12-22 相依套件更新驗收

一般安裝、向量模型與研究環境須升級至已修補的 Transformers。
凍結的 Qwen 驗證環境必須保留已校準的推論套件版本、原始 profile 與評測紀錄，
專用安裝程序與容器須移除受影響的 Transformers HTTP 服務入口，並驗證無法載入該服務。
RAGs 仍由自己的 FastAPI 提供查詢。不得將舊的校準分數套用到新版推論環境。

Pillow 13.0.0 受 [GHSA-rr9w-vmjp-9cg9](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9) 影響。PyPI 尚無 13.1.0 正式版時，vision、encoders 和四個研究鎖檔採用[上游修補提交](https://github.com/python-pillow/Pillow/commit/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08)的同一份原始碼與 SHA-256。上游版本為 `13.1.0.dev0`。OSV 以該版查詢，測試另外核對提交網址與雜湊。正式版可用後應改回 PyPI 的穩定版本，重新產生鎖檔並驗證影像功能。

[GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6) 影響 Transformers 的模型服務。一般模型與研究安裝升級到 5.27.1。已校準的 Qwen 僅能使用專用的 `scripts/install-answerability.sh` 或 Docker 的 `answerability` 建置選項。兩者保留 5.15.1 的套件版本，掃描這個獨立環境仍會看見舊版本。安裝時移除 serve、server、transcription 三個模組。不應直接安裝舊鎖檔，或在該環境重裝 Transformers。待新版本完成獨立校準與驗收後再汰換舊版。
