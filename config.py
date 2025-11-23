import os

# 系統設定
SYMBOL = 'BTC/USDT'
TIMEFRAME = '15m'
CSV_PATH = 'data/BTCUSDT_15m.csv'

# 模型路徑 (Phase 2)
MODEL_PATH = 'lgbm_model_v1.txt'
FEATURE_PATH = 'model_features.pkl'

# API 設定 (Phase 0)
VLLM_API_URL = "http://localhost:8000/v1"
VLLM_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct-AWQ" # 或依據你的 vLLM 實際加載名稱

# 交易策略參數
ML_THRESHOLD = 0.7       # ML 信心門檻
RISK_REWARD_RATIO = 1.5   # 預設盈虧比
SL_ATR_MULTIPLIER = 2.0   # 止損 ATR 倍數