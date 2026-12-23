#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  echo "[1/2] 建立 Python 虛擬環境並安裝套件（只需首次執行）..."
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi
echo "[2/2] 啟動 Light 上色 V6 本機伺服器..."
python3 server.py
