# 部署清單：把 `uiagent_with_newwidget` 更新到其他設備

給負責更新設備的人看的。分支 `uiagent_with_newwidget` 包含整套醫療監測系統；`main` 只有原始 GroundingDINO，**不要用 main 部署**。

整體架構見 Whiteboard「NICU 醫療監測系統架構圖」。

---

## 1. 先查設備目前的版本

在設備上：

```bash
cd /etc/GroundDino/GroundingDINO/GroundingDINO     # 或設備上的 repo 路徑
git rev-parse --short HEAD          # 設備所在的 commit
git status -s                       # 設備上有沒有自己改過、沒 commit 的檔案
```

拿到 commit 後，在任一台有最新 repo 的機器上算出要補的內容：

```bash
git fetch origin
git log --oneline <設備commit>..origin/uiagent_with_newwidget       # 缺哪些 commit
git diff --stat  <設備commit>  origin/uiagent_with_newwidget        # 動到哪些檔案
```

對照第 2 節，找出這些 commit 屬於哪些子系統，就知道要重啟哪些服務、要不要裝新依賴。

**設備沒有 git**（直接複製檔案部署）：在設備上 `sha256sum web_app.py mongo_manager.py templates/*.html`，和本 repo 各 commit 的版本比對，找出它最接近的 commit；或直接改成 `git clone` 部署（見第 4 節）。

**設備上有未 commit 的修改**：先 `git diff > ~/device-local.patch` 備份再更新，避免被覆蓋。

---

## 2. 新功能總覽（依子系統，新的在上）

### medical-webapp（Flask :3001，`web_app.py`、`mongo_manager.py`、`templates/`）→ 重啟 `medical-webapp`
- **12 月（本次新推送）**
  - 詳情頁：品質標記從 2 項擴成 6 項（反光、遮擋、模糊、無畫面、未知儀器、其他）＋自由文字註記；標準答案（GT）的品質標記會帶到同一影片的其他 session
  - 詳情頁：顯示資料名稱、資料集；數字分頁＋整個 session 的校正統計
  - 上傳頁：資料集只跑勾選的影片、影片改名
  - 資料庫頁：依資料集篩選、多選批次刪除
  - 重新分析結果可存回資料庫（`POST /api/mongodb/save_reanalysis/`）
  - 資料集評估：多偵測到的畫面也拿人工校正值來計分
  - GPU 推論失敗時 GroundingDINO 自動改用 CPU，網頁上會顯示提示
  - `run.sh`：`/usr/local/cuda/lib64` 必須排在 conda lib 前面（修正 cuBLAS 初始化失敗）
- **11 月**：依儀器類型選 OCR 模板（程式邏輯；模板檔案本身不隨部署更新，見第 4 節）；校正過的 session 可指定為標準答案
- **10 月**：資料集標準答案評估、Gemini OCR 資料集匯出；畫面去重、儀器名稱正規化；串流卡片修正
- **9 月**：以病人為單位延續串流、Camera 時間範圍複合索引、資料集批次分析、API key 設定集中、詳情頁無限捲動、新增模型 ID
- **7–8 月**：串流全域分析間隔＋排程開始時間、上傳影片分析後自動清理、CSV 檔名改用任務名稱

### OCR 本機模型（`on_device_models/`）→ systemd `ondevice-ocr`（:18765）
- 10 月新增 provider `ondevice`（GLM-4.6V-Flash、PaddleOCR-VL LoRA）。模型權重不在 git（見第 3 節）。環境注意事項見 `on_device_models/README.md`。

### MCP 串流監測服務（`mcp_stream_monitor.py`）→ systemd `medical-stream-mcp`（:8765）
- 9 月新增，只轉發 web_app 的 API，讓 AI 代理查詢或控制串流。

### Helper Dashboard（`helper-dashboard/`）→ 重啟 `medical-helper-dashboard`
- 8–9 月：使用者／開發者介面分流、Grafana 風格的拖拉格狀版面、門檻引擎、新 widget（bar gauge、heatmap、table 背景色等）、時間範圍 pan/zoom、命令面板、異常偵測、系統告警規則、devfix（Big Guy）執行紀錄頁。
- 前端有改動就要重新 build（第 4 節）。

### 查詢引擎（`query_engine/`）→ 尚未在任何設備部署
- 9 月新增。部署方式見 `query_engine/RUNBOOK.md`、`query_engine/deploy/`。
- 12 月修正：`nicu_qe/data/*.json` 之前被 `.gitignore` 排除，現在已納入版控。

### 指標與監控
- `medical_mongodb_exporter.py`（:8000）→ 重啟 `medical-mongodb-exporter`
- `alerts/medical_alerts.yml`、`grafana/` 的 provisioning 設定

---

## 3. 不在 git 裡、要另外搬的東西

**`device_templates/`（儀器型號模板）不隨部署更新**：每台設備保留自己的模板。repo 裡的模板只是本機的參考版本，更新時依第 4 節先備份、再還原。

| 項目 | 位置 | 怎麼處理 |
|---|---|---|
| GroundingDINO 權重 | `groundingdino_swint_ogc.pth` | 從現有設備複製 |
| OCR 本機模型 | `on_device_models/base_models/`（基礎模型目錄）、`glm46v-flash-screen-ocr-r9/`、`screen-ocr-models-2026-10-12/`（LoRA，各附 `.zip` 和 `.sha256`） | 基礎模型目錄直接複製；LoRA 複製 zip 後用 `sha256sum -c` 驗證再解壓 |
| Helper Dashboard 設定 | `helper-dashboard/.env` | 從現有設備複製（含 `OPENROUTER_API_KEY`、`HELPER_DASHBOARD_DEV_TOKEN`、`ANOMALY_TEST_WEBHOOK_URL`），**不要放進 git** |
| 根目錄設定 | `.env`（QNAP 上傳設定） | 需要 QNAP 上傳的設備才要 |
| OCR 雲端金鑰 | 瀏覽器 localStorage `openrouter_api_key` | 在設備的網頁上重新輸入一次 |
| conda 環境 | `webapp_mongo_gpu`（web_app）、`ondevice_ocr`（OCR 伺服器） | 依 `requirements.txt` 和 `on_device_models/README.md` 建立；Jetson 要用 Jetson 版 torch |
| MCP venv | `.venv-mcp-stream/` | 執行 `./run_mcp_stream_monitor.sh` 自動建立 |
| Helper Dashboard 依賴 | `helper-dashboard/frontend/node_modules`、`.next/`；後端 `backend/requirements.txt` | 見第 4 節 |
| Helper Dashboard 執行資料 | `helper-dashboard/backend/app/storage/`（已存的儀表板、稽核紀錄） | 要保留舊儀表板才複製 |
| systemd 單元 | repo 內：`systemd/medical-stream-mcp.service`、`systemd/ondevice-ocr.service`；**只在 `/etc/systemd/system/`**：`medical-webapp`、`medical-helper-dashboard`、`medical-mongodb-exporter`、`medical-monitoring-base` | 從現有設備複製 `/etc/systemd/system/medical-*.service`，路徑不同時要修改 |
| 資料庫 | MongoDB（Docker `medical-mongodb`）、Grafana（Docker `medical-grafana`）、Prometheus | 由 `start_medical_monitoring.sh`／`medical-monitoring-base` 啟動；資料本身不跟程式一起搬 |

依賴變動（相對於 main）：`requirements.txt` 加了 `openai`、`flask`、`pymongo`、`prometheus_client>=0.16.0`、`schedule>=1.2.0`，並固定 `transformers==4.33.2`、`tokenizers==0.13.3`、`huggingface_hub==0.17.3`。另外新增 `requirements-mcp-stream.txt`、`query_engine/requirements.txt`、`helper-dashboard/backend/requirements.txt`。

---

## 4. 更新步驟（有 git 的設備）

**建議用腳本 `scripts/update_device.sh`**。它會依序：
1. 列出要更新的內容，問過你才動手
2. 備份 `device_templates/` 和本機修改
3. 更新程式
4. 把 `device_templates/` 還原成設備自己的版本；中途失敗也會自動還原
5. 列出要裝的依賴、各服務的狀態，以及要重啟的服務

它不會安裝套件，也不會重啟服務。

第一次使用時，設備的 repo 裡還沒有這支腳本，請先這樣抓：

```bash
cd <repo> && git fetch origin \
  && git show origin/uiagent_with_newwidget:scripts/update_device.sh > /tmp/update_device.sh \
  && bash /tmp/update_device.sh
```

之後更新直接執行 `scripts/update_device.sh`。

想手動操作的話，步驟如下：

```bash
cd <repo>
cp -a device_templates ~/device_templates.bak   # 儀器型號模板不隨部署更新：先備份設備自己的模板
git stash            # 只有設備上有本機修改時才需要
git fetch origin
git checkout uiagent_with_newwidget
git pull --ff-only origin uiagent_with_newwidget
rsync -a --delete ~/device_templates.bak/ device_templates/   # 還原設備自己的模板

# 依賴（只有第 1 節的 diff 動到對應檔案時才需要）
conda activate webapp_mongo_gpu && pip install -r requirements.txt
(cd helper-dashboard/backend && pip install -r requirements.txt)
(cd helper-dashboard/frontend && npm install && rm -rf .next)   # 刪除 .next，dev.sh 啟動時會重新 build

# 重啟受影響的服務
sudo systemctl restart medical-webapp
sudo systemctl restart medical-helper-dashboard   # helper-dashboard 有改動才需要
sudo systemctl restart medical-mongodb-exporter   # exporter 有改動才需要
sudo systemctl restart medical-stream-mcp ondevice-ocr   # 有改動才需要
```

全新設備：`git clone -b uiagent_with_newwidget git@github.com:andy371643/GroundingDINO.git`，再依第 3 節補齊檔案，並安裝 systemd 單元。

## 5. 更新後檢查

- `systemctl status medical-webapp`，並開啟 `http://<設備>:3001`，上傳一段短影片，確認能偵測到螢幕並讀出數值
- 網頁上**沒有**出現「GPU 推論失敗，已切換為 CPU」的提示；如果出現，檢查 `run.sh` 的 `LD_LIBRARY_PATH` 順序
- `curl -s localhost:8000/metrics | head`（exporter）、`curl -s localhost:18765/v1/models`（ondevice OCR）
- Helper Dashboard：開啟 `http://<設備>:3050`
