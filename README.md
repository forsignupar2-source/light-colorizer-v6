# Light 上色 V6 批量版

純瀏覽器端運行嘅一般用途漫畫線稿上色工具（支援 **JPG / PNG / WEBP / ZIP / CBZ / EPUB / 掃描式 PDF** 批量上載與打包下載 `.ZIP`）。

- **模型來源**：[Manga Light Colorizer V6 by sharky172](https://huggingface.co/sharky172/manga-light-colorizer)（CC BY-NC-SA 4.0，非商用）
- **私隱**：所有圖片與模型推論均只於使用者瀏覽器本地執行，不會上傳圖片到任何伺服器。
- **線上使用**：開啟本倉庫之 GitHub Pages 網址後，點選「由 Hugging Face 下載」（約 300MB，會自動快取於瀏覽器 IndexedDB）。
- **主要升級**：
  - 支援 `.ZIP` / `.CBZ`、`.EPUB`（依 OPF spine 閱讀順序抽圖）、掃描式 `.PDF` 批量匯入與單一 `.ZIP` 打包匯出
  - 內建「色彩增強」預設（鮮明通透／柔美粉彩／電影濃彩／原味 V6），免重跑 AI 模型即可即時調色並套用到全部已完成頁
  - 保留嘴唇藍/黑修正與對白框還原黑白後處理
  - 自動釋放 ONNX Tensor 記憶體、可選 WebGPU / WASM 後端、前後拖曳對比滑桿與停止按鈕
- **裝置建議**：建議優先使用桌面 Chrome；iOS 手機受 WebKit 分頁記憶體限制，載入 ~300MB 模型時建議關閉其他分頁並選擇 `512` 解像度、每次分批處理 5–10 頁。
