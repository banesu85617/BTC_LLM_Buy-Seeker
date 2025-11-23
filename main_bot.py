import time
import logging
import json
import pandas as pd
import ccxt
import os
import sys
from datetime import datetime
from dotenv import load_dotenv
from data_loader import update_market_data
import warnings
warnings.filterwarnings('ignore')

# 載入設定
import config

# --- 模組整合 ---
# 1. 引入 Phase 2 的 ML 推論核心
# 確保 Python 能找到 model_core
sys.path.append(os.path.join(os.path.dirname(__file__), 'model_core'))
from model_core.inference import ModelPredictor

# 2. 引入 Phase 1 的數據加載器 (假設 data_loader 有一個 update_data 函數)
# 如果你的 data_loader 是純腳本，建議簡單封裝一個函數，如下所示：
from data_loader import update_market_data  # 需確認 data_loader.py 內有此函數，若無請參照下方備註

# 3. 引入 Phase 3 的 LLM Agent (假設你有 llm_agent.py)
# 如果沒有，這裡直接內嵌一個簡單的 LLM Client 類別以確保完整性
from openai import OpenAI

# --- Log 設定 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [Phase4] - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/system.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- 全域狀態 (State Machine) ---
current_position = {
    "status": False,
    "entry_price": 0.0,
    "tp": 0.0,
    "sl": 0.0
}

class LLMClient:
    """Phase 3: LLM 決策層客戶端"""
    def __init__(self):
        self.client = OpenAI(base_url=config.VLLM_API_URL, api_key="EMPTY")
        self.model = config.VLLM_MODEL_NAME

    def analyze(self, market_data):
        """發送 Prompt 給 vLLM 並獲取 JSON 決策"""
        prompt = f"""
        你是一個加密貨幣高頻交易員。根據以下 ML 模型數據與市場狀態進行決策。
        
        【市場數據】
        - 標的: {config.SYMBOL}
        - 現價: {market_data['current_price']}
        - ML預測上漲機率: {market_data['probability_up']:.4f} (高於 0.7 視為強烈買入訊號)
        - 技術特徵: {market_data['features']}
        
        【任務】
        1. 分析當前數據。
        2. 判斷是否開倉 (BUY) 或觀望 (HOLD)。
        3. 若 BUY，請給出止盈 (TP) 和止損 (SL) 價格。
        
        【輸出格式】
        請僅回傳純 JSON 格式，不要有 markdown 標記：
        {{
            "action": "BUY" or "HOLD",
            "reason": "簡短理由",
            "tp": 價格(float),
            "sl": 價格(float)
        }}
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": "You are a strict JSON-speaking trading assistant."},
                          {"role": "user", "content": prompt}],
                temperature=0.1, # 低溫以保證格式穩定
                max_tokens=200
            )
            content = response.choices[0].message.content
            # 清理可能的 Markdown ```json ... ```
            content = content.replace("```json", "").replace("```", "").strip()
            return json.loads(content)
        except Exception as e:
            logger.error(f"LLM 分析失敗: {e}")
            return None

def save_trade_log(action, price, reason, pnl=0):
    """寫入 CSV 日誌"""
    file_path = 'logs/trade_history.csv'
    exists = os.path.isfile(file_path)
    with open(file_path, 'a') as f:
        if not exists:
            f.write("Time,Action,Price,Reason,PnL\n")
        f.write(f"{datetime.now()},{action},{price},{reason},{pnl}\n")

def main():
    logger.info("🚀 System Launch: Quant-Node Phase 4 (Main Loop)")
    
    # 1. 初始化交易所 (僅用於獲取實時價格進行風控，數據更新交給 data_loader)
    exchange = ccxt.binance()
    
    # 2. 初始化 ML 預測器 (Phase 2)
    try:
        predictor = ModelPredictor(
            model_path=config.MODEL_PATH,
            feature_path=config.FEATURE_PATH
        )
        logger.info(f"✅ ML Model Loaded: AUC 0.70+ Model Ready")
    except Exception as e:
        logger.critical(f"❌ ML 模型載入失敗: {e}")
        return

    # 3. 初始化 LLM (Phase 3)
    llm_bot = LLMClient()

    current_position = {
        "status": False,
        "entry_price": 0.0,
        "tp": 0.0,
        "sl": 0.0
    }
    
    logger.info("✅ 系統初始化完成，開始監聽市場...")
    
    last_check_time = 0
    
    while True:
        try:
            # =================================
            # 風控層 (每 10 秒檢查一次)
            # =================================
            try:
                ticker = exchange.fetch_ticker(config.SYMBOL)
                current_price = ticker['last']
            except Exception:
                time.sleep(5)
                continue

            # 檢查持倉
            if current_position['status']:
                if current_price >= current_position['tp']:
                    pnl = (current_price - current_position['entry_price'])
                    logger.info(f"💰 Take Profit! Price: {current_price}, PnL: {pnl:.2f}")
                    save_trade_log("SELL", current_price, "TP Hit", pnl)
                    current_position['status'] = False
                
                elif current_price <= current_position['sl']:
                    pnl = (current_price - current_position['entry_price'])
                    logger.info(f"🛑 Stop Loss! Price: {current_price}, PnL: {pnl:.2f}")
                    save_trade_log("SELL", current_price, "SL Hit", pnl)
                    current_position['status'] = False
            
            # =================================
            # 策略層 (每 15 分鐘檢查一次 K 線)
            # =================================
            # 簡單邏輯：檢查當前時間是否為 15m 的倍數，或者直接檢查數據更新
            # 這裡我們簡化：每 60 秒嘗試更新一次數據並預測
            
            now = time.time()
            if now - last_check_time > 60: # 每分鐘檢查是否有新 K 線
                logger.info("🔍 執行市場掃描...")
                
                # Step A: 更新數據 (Phase 1)
                # 呼叫 data_loader 更新 CSV
                try:
                    logger.info("⏳ 正在更新市場數據...")
                    # 呼叫 data_loader 的接口函數
                    update_market_data(config.SYMBOL, config.TIMEFRAME)
                except Exception as e:
                    logger.error(f"數據更新失敗: {e}")

                # Step B: ML 推論 (Phase 2)
                if not current_position['status']:
                    result = predictor.predict_latest(csv_path=config.CSV_PATH)
                    
                    if result:
                        prob = result['probability_up']
                        
                        logger.info(f"📊 ML Signal: {prob:.4f} (Features: RSI={result['features'].get('RSI', 'N/A')})")

                        # Step C: 決策邏輯 (Phase 3)
                        if prob > config.ML_THRESHOLD:
                            logger.info("⚡ ML High Confidence Detected! Asking LLM...")
                            
                            decision = llm_bot.analyze(result)
                            
                            if decision and decision.get('action') == 'BUY':
                                logger.info(f"🧠 LLM Decision: BUY | Reason: {decision.get('reason')}")
                                
                                # Step D: 執行 (Paper Trading)
                                current_position = {
                                    "status": True,
                                    "entry_price": current_price,
                                    "tp": decision.get('tp', current_price * 1.01),
                                    "sl": decision.get('sl', current_price * 0.99)
                                }
                                save_trade_log("BUY", current_price, f"ML:{prob:.2f}, LLM:BUY")
                                logger.info(f"🚀 Position Opened: {current_position}")
                            else:
                                logger.info(f"📉 LLM Rejected: {decision.get('reason') if decision else 'No Response'}")
                        else:
                            logger.info(f"💤 ML Confidence Low ({prob:.2f} < {config.ML_THRESHOLD}). Waiting.")
                    
                last_check_time = now

            time.sleep(10) # 風控循環間隔

        except KeyboardInterrupt:
            logger.info("系統關閉中...")
            break
        except Exception as e:
            logger.error(f"Main Loop Error: {e}")
            time.sleep(10)

if __name__ == "__main__":
    main()