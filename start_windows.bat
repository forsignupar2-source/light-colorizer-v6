@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv" (
  echo [1/2] 建立 Python 虛擬環境並安裝套件（只需首次執行）...
  python -m venv .venv
  call .venv\Scripts\activate.bat
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
echo [2/2] 啟動 Light 上色 V6 本機伺服器...
python server.py
pause
