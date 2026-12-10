#!/usr/bin/env bash
# 把這台設備的程式更新到 GitHub 上的 uiagent_with_newwidget，
# 但保留設備自己的 device_templates/（儀器提示詞）不被覆蓋。
#
# 用法：
#   scripts/update_device.sh [--yes] [REPO_DIR]
#     --yes      不詢問，直接更新
#     REPO_DIR   repo 路徑，預設 /etc/GroundDino/GroundingDINO/GroundingDINO
#
# 第一次（設備的 repo 還沒有這支腳本）：
#   cd <repo> && git fetch origin \
#     && git show origin/uiagent_with_newwidget:scripts/update_device.sh > /tmp/update_device.sh \
#     && bash /tmp/update_device.sh
#
# 這支腳本不會：動 .env、模型權重、helper-dashboard storage；安裝套件；重啟服務（只印出指令）。

set -euo pipefail

BRANCH="uiagent_with_newwidget"
REMOTE="origin"
TEMPLATES="device_templates"
ASSUME_YES=0
REPO_DIR="/etc/GroundDino/GroundingDINO/GroundingDINO"

for arg in "$@"; do
  case "$arg" in
    --yes|-y) ASSUME_YES=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    -*) echo "未知參數：$arg" >&2; exit 2 ;;
    *) REPO_DIR="$arg" ;;
  esac
done

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m⚠ %s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] && warn "正以 root 執行；建議用平常跑服務的帳號（例如 cluster），避免檔案擁有者被改成 root。"
cd "$REPO_DIR" 2>/dev/null || die "找不到 repo：$REPO_DIR"
git rev-parse --git-dir >/dev/null 2>&1 || die "$REPO_DIR 不是 git repo"
command -v rsync >/dev/null || die "需要 rsync（sudo apt install rsync）"

TS="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR="$HOME/${TEMPLATES}.bak.$TS"
PATCH_FILE="$HOME/device-local.$TS.patch"
HAD_TEMPLATES=0
TEMPLATES_RESET=0
TEMPLATES_RESTORED=0

restore_templates() {
  if [ "$TEMPLATES_RESET" = 1 ] && [ "$TEMPLATES_RESTORED" = 0 ]; then
    mkdir -p "$TEMPLATES"
    rsync -a --delete "$BACKUP_DIR"/ "$TEMPLATES"/
    TEMPLATES_RESTORED=1
  fi
}
on_exit() {
  local rc=$?
  if [ "$TEMPLATES_RESET" = 1 ] && [ "$TEMPLATES_RESTORED" = 0 ]; then
    warn "更新中途失敗，正在把 $TEMPLATES 還原成備份…"
    restore_templates && echo "已還原（備份仍保留在 $BACKUP_DIR）"
  fi
  if [ "$rc" != 0 ] && [ "${STASHED:-0}" = 1 ]; then
    warn "本機修改已放在 git stash（備份 $PATCH_FILE），處理好問題後可用 git stash pop 套回。"
  fi
  exit $rc
}
trap on_exit EXIT

# ---------------------------------------------------------------- 1. 盤點
say "1. 目前狀態（$REPO_DIR）"
OLD_HEAD="$(git rev-parse HEAD)"
echo "分支：$(git rev-parse --abbrev-ref HEAD)   commit：$(git log -1 --format='%h %ci %s')"
echo "本機修改："
git -c core.quotePath=false status -s | sed 's/^/  /' || true

git fetch "$REMOTE" "$BRANCH" --quiet || die "git fetch 失敗（網路或 GitHub 權限）"
TARGET="$REMOTE/$BRANCH"
NEW_HEAD="$(git rev-parse "$TARGET")"

if [ "$OLD_HEAD" = "$NEW_HEAD" ]; then
  echo; echo "已經是最新（$(git log -1 --format=%h "$NEW_HEAD")），沒有要更新的程式。"
  NOTHING_TO_DO=1
else
  NOTHING_TO_DO=0
  if ! git merge-base --is-ancestor "$OLD_HEAD" "$NEW_HEAD"; then
    warn "這台的 commit 不在 $TARGET 的歷史上（分支不同或有本機 commit）。"
    warn "會切到 $BRANCH 並快轉；若本地 $BRANCH 有自己的 commit，pull --ff-only 會停下來，不會覆蓋。"
  fi
  echo; echo "將會套用的 commit（$(git rev-list --count "$OLD_HEAD..$NEW_HEAD" 2>/dev/null || echo ?) 個）："
  git log --format='  %h %cd %s' --date=short "$OLD_HEAD..$NEW_HEAD" | head -80
  echo; echo "變動檔案（不含 $TEMPLATES，它會被還原）："
  git -c core.quotePath=false diff --stat=120 "$OLD_HEAD" "$NEW_HEAD" -- . ":(exclude)$TEMPLATES" | tail -40
fi

# ---------------------------------------------------------------- 2. 確認
if [ "$NOTHING_TO_DO" = 0 ] && [ "$ASSUME_YES" = 0 ]; then
  printf '\n要更新嗎？[y/N] '
  read -r ans </dev/tty || ans=""
  case "$ans" in y|Y|yes|YES) ;; *) echo "已取消，沒有做任何改動。"; exit 0 ;; esac
fi

if [ "$NOTHING_TO_DO" = 0 ]; then
  # -------------------------------------------------------------- 3. 備份
  say "3. 備份"
  if [ -d "$TEMPLATES" ]; then
    HAD_TEMPLATES=1
    cp -a "$TEMPLATES" "$BACKUP_DIR"
    diff -r "$TEMPLATES" "$BACKUP_DIR" >/dev/null || die "$TEMPLATES 備份驗證失敗"
    echo "儀器提示詞已備份到 $BACKUP_DIR"
  else
    warn "這台沒有 $TEMPLATES/，更新後會使用 repo 內的版本。"
  fi

  if ! git diff --quiet HEAD -- . ":(exclude)$TEMPLATES"; then
    git diff HEAD -- . ":(exclude)$TEMPLATES" > "$PATCH_FILE"
    git stash push --quiet -m "update_device $TS（本機修改，不含 $TEMPLATES）" -- . ":(exclude)$TEMPLATES"
    echo "本機修改（$TEMPLATES 以外）已存成 $PATCH_FILE，並放進 git stash："
    git stash show --name-only 'stash@{0}' | sed 's/^/  /'
    STASHED=1
  else
    STASHED=0
  fi

  # 先讓 device_templates 回到 git 的狀態，pull 才不會因為設備自己的模板而卡住；
  # 失敗時 trap 會自動還原。
  if [ "$HAD_TEMPLATES" = 1 ]; then
    TEMPLATES_RESET=1
    git checkout --quiet HEAD -- "$TEMPLATES" 2>/dev/null || true
    git clean -fdq -- "$TEMPLATES"
  fi

  # -------------------------------------------------------------- 4. 更新
  say "4. 更新到 $TARGET"
  git checkout --quiet "$BRANCH" 2>/dev/null || git checkout --quiet -b "$BRANCH" --track "$TARGET"
  git pull --ff-only --quiet "$REMOTE" "$BRANCH" || die "pull --ff-only 失敗：本地 $BRANCH 有 GitHub 沒有的 commit，請人工處理。"
  echo "現在是：$(git log -1 --format='%h %ci %s')"

  # -------------------------------------------------------------- 5. 還原模板
  if [ "$HAD_TEMPLATES" = 1 ]; then
    say "5. 還原設備自己的 $TEMPLATES"
    restore_templates
    diff -r "$BACKUP_DIR" "$TEMPLATES" >/dev/null || die "$TEMPLATES 還原後與備份不一致！備份在 $BACKUP_DIR"
    echo "已還原，和備份完全一致（git status 會顯示這些模板為已修改，這是正常的）。"
  fi

  CHANGED="$(git -c core.quotePath=false diff --name-only "$OLD_HEAD" HEAD -- . ":(exclude)$TEMPLATES" 2>/dev/null || true)"
else
  CHANGED=""
fi

changed() { printf '%s\n' "$CHANGED" | grep -qE "$1"; }

# ---------------------------------------------------------------- 6. 依賴
say "6. 需要手動安裝的依賴"
DEP=0
if changed '^requirements\.txt$'; then
  echo "  web_app：conda activate <webapp 的環境，例如 webapp_mongo_gpu> && pip install -r requirements.txt"; DEP=1
fi
if changed '^helper-dashboard/backend/requirements\.txt$'; then
  echo "  Helper Dashboard 後端：pip install -r helper-dashboard/backend/requirements.txt"; DEP=1
fi
if changed '^helper-dashboard/frontend/package(-lock)?\.json$'; then
  echo "  Helper Dashboard 前端：(cd helper-dashboard/frontend && npm install)"; DEP=1
fi
if changed '^requirements-mcp-stream\.txt$'; then
  echo "  MCP 串流服務：刪掉 .venv-mcp-stream 後執行 ./run_mcp_stream_monitor.sh 重建"; DEP=1
fi
if changed '^helper-dashboard/frontend/'; then
  echo "  Helper Dashboard 前端程式有改：rm -rf helper-dashboard/frontend/.next（重啟服務時會重新 build；不刪的話會繼續跑舊畫面）"; DEP=1
fi
[ "$DEP" = 0 ] && echo "  無"

# ---------------------------------------------------------------- 7. 周邊檢查
say "7. 服務檢查（只讀）"
http() { curl -s -m 4 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null || true; }
check_http() {  # 名稱 URL 缺少時的說明
  local code; code="$(http "$2")"
  if [ "$code" = "200" ]; then printf '  ✓ %-34s %s\n' "$1" "$2"
  else printf '  ✗ %-34s %s（HTTP %s）→ %s\n' "$1" "$2" "${code:-無回應}" "$3"; fi
}
check_http "螢幕數字抓取 web_app"        "http://127.0.0.1:3001/"         "檢查 medical-webapp"
check_http "MongoDB exporter"           "http://127.0.0.1:8000/metrics"  "需要安裝 exporter：DEPLOY_CHECKLIST.md 第 3 節（systemd 單元）"
check_http "Prometheus"                 "http://127.0.0.1:9090/-/ready"  "需要安裝 Prometheus，設定用 repo 的 prometheus.yml"
check_http "Helper Dashboard 前端"       "http://127.0.0.1:3050/"         "需要部署 Helper Dashboard：DEPLOY_CHECKLIST.md 第 3、4 節"
check_http "Helper Dashboard 後端"       "http://127.0.0.1:8010/api/health" "同上"
[ -f helper-dashboard/.env ] && echo "  ✓ helper-dashboard/.env 存在" \
  || echo "  ✗ helper-dashboard/.env 不存在 → 從原本的設備複製（含 OPENROUTER_API_KEY）"
if command -v systemctl >/dev/null; then
  for s in medical-webapp medical-mongodb-exporter medical-helper-dashboard; do
    printf '  systemd %-28s %s\n' "$s" "$(systemctl is-active "$s" 2>/dev/null || true)"
  done
fi

# ---------------------------------------------------------------- 8. 重啟提示
if [ -n "$CHANGED" ]; then
  say "8. 請自行重啟受影響的服務"
  RESTART=()
  changed '^(web_app\.py|mongo_manager\.py|video_screen_digit_extractor\.py|inference_screen_crop\.py|dataset_evaluation\.py|run\.sh|templates/|static/|groundingdino_source/)' && RESTART+=(medical-webapp)
  changed '^medical_mongodb_exporter\.py$' && RESTART+=(medical-mongodb-exporter)
  changed '^helper-dashboard/' && RESTART+=(medical-helper-dashboard)
  changed '^mcp_stream_monitor\.py$' && RESTART+=(medical-stream-mcp)
  changed '^on_device_models/ocr_server\.py$' && RESTART+=(ondevice-ocr)
  if [ "${#RESTART[@]}" -gt 0 ]; then
    echo "  sudo systemctl restart ${RESTART[*]}"
    echo "  （這台沒有的服務請略過）"
  else
    echo "  沒有需要重啟的服務。"
  fi
fi

if [ "${STASHED:-0}" = 1 ]; then
  say "注意：這台原本的本機修改"
  echo "  已放在 git stash 和 $PATCH_FILE。確認還需要的話："
  echo "    git stash pop        # 套回去（可能需要處理衝突）"
  echo "  不需要的話可以保留不管。"
fi
echo; echo "完成。"
