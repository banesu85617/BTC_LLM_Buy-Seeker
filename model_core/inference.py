import pandas as pd
import lightgbm as lgb
import joblib
import os
from feature_eng import FeatureEngineer

class ModelPredictor:
    def __init__(self, model_path='lgbm_model_v1.txt', feature_path='model_features.pkl'):
        # 獲取絕對路徑，避免在不同目錄呼叫時找不到檔案
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(base_dir, model_path)
        self.feature_path = os.path.join(base_dir, feature_path)
        
        print(f"🔄 Loading model from {self.model_path}...")
        self.model = lgb.Booster(model_file=self.model_path)
        
        print(f"🔄 Loading feature list from {self.feature_path}...")
        self.features = joblib.load(self.feature_path)

    def predict_latest(self, csv_path):
        """
        讀取最新的數據，計算特徵，並返回最新的預測結果
        """
        # 1. 載入並計算特徵 (這會復用我們強大的 FeatureEngineer)
        fe = FeatureEngineer(csv_path)
        fe.load_data()
        df = fe.add_features() # 計算所有指標 (SMC, Hull, etc.)
        
        # 2. 取最後一筆數據 (Latest Candle)
        latest_data = df.iloc[[-1]][self.features]
        latest_timestamp = df.iloc[-1]['timestamp']
        latest_close = df.iloc[-1]['close']
        
        # 3. 推論
        # LightGBM Booster predict returns raw probabilities
        prob = self.model.predict(latest_data)[0]
        
        # 4. 提取關鍵特徵解釋 (讓 LLM 知道為什麼)
        # 這裡我們簡單取幾個關鍵值
        reasoning = {
            'RSI': df.iloc[-1]['RSI_14'],
            'ATR_Pct': df.iloc[-1]['ATR_Pct'],
            'Dist_HULL': df.iloc[-1].get('Dist_HULL', 0), # 使用 get 防止舊數據報錯
            'Boom_Gap': df.iloc[-1].get('Boom_Gap', 0)
        }
        
        return {
            'timestamp': latest_timestamp,
            'current_price': latest_close,
            'probability_up': prob,
            'signal': 'BUY' if prob > 0.65 else 'NEUTRAL', # 設定一個保守的門檻
            'features': reasoning
        }

# 測試用
if __name__ == "__main__":
    predictor = ModelPredictor()
    # 假設我們用同一份數據做測試
    result = predictor.predict_latest('../data/BTCUSDT_15m.csv')
    print("\n🔮 Prediction Result:")
    print(result)