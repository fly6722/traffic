# 即時影像辨識

此本機網頁有兩個可切換頁籤。第 1 頁讀取台1乙線 18K+390 的 MJPEG 影像，使用 YOLO11n ONNX 偵測 COCO `car`、`motorcycle`、`person` 類別，分別以綠、藍、紅框即時標示，並可調整辨識開關、信心度門檻、類別篩選與標註顏色。第 2 頁讀取 T14A 31K+500 的 MJPEG 影像，以對比、飽和度、暗通道、邊緣密度和清晰度估算起霧指數。

## 啟動方式

在 Windows PowerShell 執行 `run.ps1`，第一次啟動會建立虛擬環境、安裝 `requirements.txt` 中的套件，並從 Ultralytics 發布頁下載 YOLO11n ONNX 模型及驗證 SHA-256。服務只綁定本機 `127.0.0.1:8765`。啟動後開啟 <http://127.0.0.1:8765>。要停止服務時執行 `stop.ps1`，或在啟動服務的視窗按 Ctrl+C。

## 檔案

- `server.py` 連線兩支 MJPEG 來源、執行辨識和起霧估算，提供本機影像頁面。
- `index.html` 提供頁籤切換、標註影像和即時統計。
- `models/yolo11n.onnx` 為啟動時下載並驗證的 YOLO11n COCO 模型，模型不存放在此 Git 儲存庫。

程式只在記憶體中處理畫面，不保存影像。相機來源離線時，頁面會顯示連線狀態並自動重試。物件模型對遠景小車、遮擋和夜間畫面可能漏偵測或誤判。起霧指數是影像估算，受雨、水霧、夜間和逆光影響，不能取代能見度儀器。

模型檔取自 [Ultralytics assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。部署或商業使用前，請確認 YOLO 模型的授權條款。即時影像由交通部公路局提供，本專案僅在本機處理畫面。

