# Multiwalker Feudal RLIR 🤖📦

本專案實作了一個基於 **Feudal Networks (長官-員工 架構)** 的 **多智能體分層強化學習 (Hierarchical MARL)** 演算法，專門用來解決 PettingZoo 框架中具備高度挑戰性的連續控制環境 `Multiwalker`。

## 🌟 專案簡介

在 `Multiwalker` 環境中，多個雙足機器人必須學會協調它們腿部關節的連續動作，共同將一個大型包裹搬運越過崎嶇地形，且過程中絕對不能讓包裹掉落。

為了克服這個高度複雜的協同合作難題，本專案採用了 **Feudal RLIR (結合內在獎勵的強化學習)** 方法：
* **Manager Agent (長官):** 負責觀察「全局狀態 (Global State)」，並每隔 `c_steps` 為員工設定高階抽象的 `goals` (目標)。長官的決策純粹依賴環境給予的外在獎勵來進行優化。
* **Worker Agents (員工):** 負責觀察自身的「局部狀態 (Local State)」以及長官指派的 `goal`。它們透過常態分配 (Normal distribution) 輸出連續動作來控制關節力矩。員工的學習動力不僅來自外在環境獎勵，還包含了 **內在獎勵 (Intrinsic Rewards)**（即自身狀態變化量與指派目標之間的餘弦相似度）。

## 🚀 核心特色
* **純 PyTorch 客製化實作:** 具備完整架構的 Actor-Critic 神經網路，並整合 LSTM 來處理環境的時序依賴 (Temporal Dependencies)。
* **On-Policy 學習機制:** 採用高記憶體效率的 on-policy 更新邏輯，利用動態的 segment buffer (長度限制為 `c_steps`) 取代傳統龐大且笨重的 replay buffer。
* **支援連續動作空間:** 透過重參數化技巧 (Reparameterization Trick) 與常態分配處理決策，並精準限制 (Clamp) 動作輸出範圍以符合底層 Box2D 物理引擎的規範。
* **無縫整合 TensorBoard:** 訓練過程可即時視覺化，輕鬆監控回合獎勵、存活步數以及 Manager/Worker 的 Loss 收斂狀況。

## 🛠️ 安裝教學

1. 複製本專案到本地端：
```bash
git clone [https://github.com/andrewchiu0316-hub/Multiwalker-Feudal-RLIR.git](https://github.com/andrewchiu0316-hub/Multiwalker-Feudal-RLIR.git)
cd Multiwalker-Feudal-RLIR
```

2. 安裝必要的依賴套件 (請確保環境中已安裝 SWIG 以利編譯物理引擎)：
```bash
pip install torch numpy pyyaml tensorboard
pip install swig
pip install "pettingzoo[sisl]"
```

## 🎮 如何執行

**從零開始訓練智能體：**
```bash
python main.py
```

**即時監控訓練進度 (開啟 TensorBoard)：**
請開啟另一個終端機並輸入以下指令，接著在瀏覽器打開 `http://localhost:6006/`：
```bash
tensorboard --logdir=log
```

## 📁 檔案結構說明
* `main.py`: 專案進入點，包含主要的訓練迴圈與環境互動邏輯 (對接 PettingZoo Parallel API)。
* `Algorithm.py`: Feudal RLIR 演算法核心，負責處理 GAE 優勢函數計算、內在/外在獎勵整合與神經網路權重更新。
* `model.py`: 定義 `RLIR_ManagerAgent` 與 `RLIR_WorkerAgent` 的 PyTorch 網路架構。
* `config.yaml`: 集中管理所有強化學習超參數 (包含學習率、折扣因子、Loss 權重係數等)，方便快速調參。