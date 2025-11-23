import time
import pandas as pd
from llm_analyst import LLMAnalyst

# 假設我們引用 Phase 2 的 ML 模組
# 如果尚未完全準備好 Phase 2 的環境，這裡會用 Mock 類別模擬 ML 輸出，方便你先測試流程
try:
    from model_core.inference import ModelPredictor
    USING_REAL_ML = True
    print("✅ Loaded Real ML Model Core")
except ImportError:
    USING_REAL_ML = False
    print("⚠️ ML Core not found, running in Simulation Mode (Mocking ML data)")
    
    # 模擬 ML 預測器 (僅供測試流程用)
    class ModelPredictor:
        def __init__(self, model_path, feature_path): pass
        def predict_latest(self, csv_path):
            # 模擬一個高機率訊號
            return {
                'timestamp': time.time() * 1000,
                'current_price': 98500.0,
                'probability_up': 0.82,  # 高機率
                'signal': 'BUY',
                'features': {
                    'RSI': 55.4,          # 健康
                    'MACD': 120.3,        # 金叉
                    'Dist_HULL': 0.02
                }
            }

def run_titan_cycle():
    print("\n⚙️ Initializing Titan-Quant Agent...")
    
    # 1. 初始化組件
    llm = LLMAnalyst(model_name="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ml_predictor = ModelPredictor(
        model_path='model_core/lgbm_model_v1.txt', 
        feature_path='model_core/model_features.pkl'
    )
    
    # 假設數據路徑 (Phase 1 產出的數據)
    data_path = 'data/BTCUSDT_15m.csv'
    
    print("🔄 Cycle Start: Fetching Market Data & ML Signals...")
    
    # 2. 獲取 ML 訊號
    # 在真實環境中，這裡會讀取最新的 CSV
    ml_result = ml_predictor.predict_latest(csv_path=data_path)
    
    print(f"📊 ML Signal Received:")
    print(f"   - Price: {ml_result['current_price']}")
    print(f"   - Uptrend Prob: {ml_result['probability_up']:.4f}")
    print(f"   - Key Indicators: RSI={ml_result['features']['RSI']}, MACD={ml_result['features']['MACD']}")
    
    # 3. 構建 LLM 輸入數據
    # 我們這裡加入一個簡單的情緒 (未來可接 News API)
    market_context = {
        "symbol": "BTC/USDT",
        "current_price": ml_result['current_price'],
        "ml_predicted_prob": ml_result['probability_up'],
        "rsi": ml_result['features']['RSI'],
        "macd": ml_result['features']['MACD'],
        "sentiment": "Institutional inflow increasing, market sentiment is neutral-bullish."
    }
    
    print("🤔 Sending to AI Analyst for Verification...")
    start_time = time.time()
    
    # 4. LLM 決策
    decision = llm.analyze_market(market_context)
    
    elapsed = time.time() - start_time
    
    # 5. 輸出結果
    print("\n" + "="*50)
    print(f"📢 FINAL DECISION (Time taken: {elapsed:.2f}s)")
    print("="*50)
    print(f"🎯 ACTION: {decision['action']}")
    print(f"🛡️ Confidence: {decision['confidence']}")
    print(f"📝 Reason: {decision['reason']}")
    
    if decision['action'] == 'BUY':
        print(f"💰 Order Details:")
        print(f"   Entry: Market")
        print(f"   TP: {decision['suggested_tp']}")
        print(f"   SL: {decision['suggested_sl']}")
    
    print("="*50)

if __name__ == "__main__":
    run_titan_cycle()