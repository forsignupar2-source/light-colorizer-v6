# Light 上色 V6 批量版

一般用途漫畫線稿上色工具，支援 **JPG / PNG / WEBP / ZIP / CBZ / EPUB / PDF** 批量上載、色彩增強預設（「鮮明通透」專治偏暗偏淡）及打包下載 `.ZIP`。

- **模型來源**：[Manga Light Colorizer V6 by sharky172](https://huggingface.co/sharky172/manga-light-colorizer)（CC BY-NC-SA 4.0，非商用）
- **私隱**：所有圖片與模型推論均只於你自己部電腦／瀏覽器本地執行，不會上傳圖片到任何外部伺服器。

---

## 方式 A（推薦手機用戶）：電腦做後端 + iPhone 瀏覽器操作
**手機 0MB 模型下載、唔會閃退、唔使次次重下 300MB！** 仲支援完整 PDF 轉圖（PyMuPDF）。

1. **電腦先裝 Python 3.10–3.12**（Windows 安裝時記得剔選 `Add Python to PATH`）。
2. **下載本倉庫**（去 GitHub 右上角綠色 **Code → Download ZIP** 再解壓）。
3. **啟動伺服器**：
   - **Windows**：雙擊 `start_windows.bat`
   - **Mac / Linux**：喺資料夾入面行 `chmod +x start_mac_linux.sh && ./start_mac_linux.sh`
   - *(首次啟動會自動安裝套件；第一次上色時會自動下載兩個 `.onnx` 模型到 `./models/` 永久儲存，之後再唔使重下。)*
   - *(如有 NVIDIA 獨立顯示卡，可另行安裝 `pip install onnxruntime-gpu` 加速。)*
4. **iPhone 打開**：
   - 終端機視窗會顯示一行 `iPhone開啟：http://192.168.x.x:8000`
   - 確保 iPhone 同電腦連**同一個 Wi-Fi**，用 Safari / Chrome 開呢條網址就用得！
   - *(想出街都連到屋企電腦？電腦同 iPhone 都裝免費 **Tailscale**，用 Tailscale IP 開 `:8000` 就安全連返屋企。)*
   - *(如果 Windows 連唔到，首次彈出防火牆提示時請剔選「私人網路」允許 Python 連線。)*

---

## 方式 B：電腦 Chrome 直接開純網頁版（免裝 Python）
- 網址：https://forsignupar2-source.github.io/light-colorizer-v6/
- 建議電腦取消勾選「省記憶體分段模式」以獲得更快速度。
- *(註：iPhone 瀏覽器直接開純網頁版會受 iOS WebKit 記憶體限制而容易閃退，手機請改用方式 A。)*
