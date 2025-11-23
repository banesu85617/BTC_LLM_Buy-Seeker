import pandas as pd
import pandas_ta as ta
import numpy as np

# --- 輔助函數：計算 Andean Oscillator ---
def calculate_andean(open_arr, close_arr, length=16, sig_length=9):
    n = len(close_arr)
    alpha = 2 / (length + 1)
    
    # 初始化數組
    up1 = np.zeros(n)
    up2 = np.zeros(n)
    dn1 = np.zeros(n)
    dn2 = np.zeros(n)
    
    # 第一個值初始化
    up1[0] = close_arr[0]
    up2[0] = close_arr[0]**2
    dn1[0] = close_arr[0]
    dn2[0] = close_arr[0]**2
    
    # 使用 Numba 風格的循環計算 (Python 原生迴圈在 5萬筆數據下也很快)
    for i in range(1, n):
        C = close_arr[i]
        O = open_arr[i]
        
        # Pine: up1 := nz(math.max(C, O, up1[1] - (up1[1] - C) * alpha), C)
        # 邏輯: 上一期的值做 EMA 衰減，然後跟 C, O 取最大值
        prev_ema_up1 = up1[i-1] + (C - up1[i-1]) * alpha # 這裡簡化了公式，數學上等價
        up1[i] = max(C, O, prev_ema_up1)
        
        prev_ema_up2 = up2[i-1] + (C*C - up2[i-1]) * alpha
        up2[i] = max(C*C, O*O, prev_ema_up2)
        
        prev_ema_dn1 = dn1[i-1] + (C - dn1[i-1]) * alpha
        dn1[i] = min(C, O, prev_ema_dn1)
        
        prev_ema_dn2 = dn2[i-1] + (C*C - dn2[i-1]) * alpha
        dn2[i] = min(C*C, O*O, prev_ema_dn2)
        
    # 計算 Bull / Bear
    # Pine: bull = math.sqrt(dn2 - dn1 * dn1)
    # 這裡要注意負數根號保護
    bull = np.sqrt(np.maximum(0, dn2 - dn1 * dn1))
    bear = np.sqrt(np.maximum(0, up2 - up1 * up1))
    
    return bull, bear



class FeatureEngineer:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None

    def load_data(self):
        """讀取原始數據"""
        print(f"📂 Loading data from {self.csv_path}...")
        self.df = pd.read_csv(self.csv_path)
        # 確保時間排序，這對 TimeSeries Split 至關重要
        self.df.sort_values('timestamp', inplace=True)
        self.df.reset_index(drop=True, inplace=True)
        return self.df

    def add_lag_features(self, lags=[1, 2, 3, 5]):
        """
        加入歷史特徵 (Lag Features)
        讓模型知道 15分鐘前、30分鐘前發生了什麼
        """
        if self.df is None: return
        
        # 我們只對部分關鍵特徵做 Lag，避免特徵爆炸
        cols_to_lag = ['RSI_14', 'Vol_Rel', 'BB_Width', 'ATR_Pct']
        
        for col in cols_to_lag:
            if col in self.df.columns:
                for lag in lags:
                    # 例如: RSI_14_lag_1 代表上一根 K 線的 RSI
                    self.df[f'{col}_lag_{lag}'] = self.df[col].shift(lag)
                    
                    # 進階：計算變化量 (Slope)
                    # 例如: 現在 RSI - 上一根 RSI (正數代表變強，負數代表變弱)
                    if lag == 1:
                        self.df[f'{col}_slope'] = self.df[col] - self.df[col].shift(1)

        self.df.dropna(inplace=True)
        return self.df
    
    def add_pine_script_features(self):
        """
        整合 TradingView: SMC OrderBlock + Andean Oscillator
        """
        if self.df is None: return
        df = self.df.copy()
        
        # ==========================================
        # 1. SMC Pivot Logic (尋找支撐/壓力)
        # ==========================================
        fractal_lookback = 6
        
        # 尋找 Pivot High/Low
        # 注意：Pivot 在 bar_index 時，其實是確認了 bar_index - lookback 的高點
        # 為了不包含未來數據，我們必須小心 shift
        
        # 這裡用 rolling max 來模擬 pivot
        # 當前K線是過去 2*N+1 根裡的最高點 -> 它是 Pivot
        window = 2 * fractal_lookback + 1
        
        # shift(fractal_lookback) 是因為在實時交易中，Pivot High 確定成立是在 6 根K線之後
        # 所以 Pivot 訊號必須延遲 6 根
        is_pivot_high = (df['high'].rolling(window, center=True).max() == df['high']).shift(fractal_lookback).fillna(False)
        is_pivot_low = (df['low'].rolling(window, center=True).min() == df['low']).shift(fractal_lookback).fillna(False)
        
        # 記錄最近的 Pivot 價格 (Forward Fill)
        # 這代表：「目前市場上最近的一個有效壓力/支撐位在哪裡」
        df['Last_Resist_Level'] = df['high'].where(is_pivot_high).ffill()
        df['Last_Support_Level'] = df['low'].where(is_pivot_low).ffill()
        
        # 計算距離 (Distance to Level) - 這是給 ML 最好的特徵
        # 如果接近 0，代表在壓力/支撐附近
        df['Dist_to_Resist'] = (df['close'] - df['Last_Resist_Level']) / df['close']
        df['Dist_to_Support'] = (df['close'] - df['Last_Support_Level']) / df['close']
        
        # SMC Zone Boolean (是否在 1% 範圍內)
        sr_margin = 0.01
        df['In_Resist_Zone'] = (df['Dist_to_Resist'].abs() < sr_margin).astype(int)
        df['In_Support_Zone'] = (df['Dist_to_Support'].abs() < sr_margin).astype(int)

        # ==========================================
        # 2. Andean Oscillator
        # ==========================================
        # 呼叫上面的輔助函數
        bull, bear = calculate_andean(df['open'].values, df['close'].values, length=16)
        
        df['Andean_Bull'] = bull
        df['Andean_Bear'] = bear
        
        # 計算 Signal 線 (EMA of Max(Bull, Bear))
        max_bull_bear = pd.Series(np.maximum(bull, bear))
        df['Andean_Signal'] = max_bull_bear.ewm(span=9, adjust=False).mean()
        
        # 計算特徵：Bull/Bear 差值 (Gap)
        df['Andean_Gap'] = df['Andean_Bull'] - df['Andean_Bear']
        
        # ==========================================
        # 3. Andean Market Regimes (市場狀態分類)
        # ==========================================
        # Iron Bull: Bull > Signal > Bear
        df['Regime_IronBull'] = ((df['Andean_Bull'] > df['Andean_Signal']) & 
                                 (df['Andean_Signal'] > df['Andean_Bear'])).astype(int)
        
        # Iron Bear: Bear > Signal > Bull
        df['Regime_IronBear'] = ((df['Andean_Bear'] > df['Andean_Signal']) & 
                                 (df['Andean_Signal'] > df['Andean_Bull'])).astype(int)
        
        # 危險訊號：Bull Cross (黃金交叉) 但要在支撐區才算數
        # 這是模仿腳本裡的 logic
        bull_cross = (df['Andean_Bull'] > df['Andean_Signal']) & (df['Andean_Bull'].shift(1) <= df['Andean_Signal'].shift(1))
        df['Signal_Andean_Buy'] = (bull_cross & (df['In_Support_Zone'] == 1)).astype(int)
        
        self.df = df
        # 同樣處理 NaN
        self.df.dropna(inplace=True)
        return self.df

    
    def add_features(self):
        """計算技術指標 (Features)"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        df = self.df.copy()

        # 1. 動能指標 (Momentum)
        # RSI: 判斷超買超賣，機器學習常用特徵
        df['RSI_14'] = df.ta.rsi(length=14)
        
        # MACD: 趨勢確認
        macd = df.ta.macd(fast=12, slow=26, signal=9)
        df = pd.concat([df, macd], axis=1) # 會產生 MACD_12_26_9, MACDh..., MACDs...

        # 2. 波動率指標 (Volatility)
        # ATR: 絕對值對模型不友善，我們轉為 ATR% (ATR / Close)
        df['ATR_14'] = df.ta.atr(length=14)
        df['ATR_Pct'] = df['ATR_14'] / df['close']

        # Bollinger Bands Width (布林帶寬度): 預測爆發前的盤整
        bb = df.ta.bbands(length=20, std=2)
        
        # --- FIX START: 動態獲取欄位名稱，防止 pandas_ta 版本差異導致 KeyError ---
        # 自動從 bb.columns 中找到包含 'BBU', 'BBL', 'BBM' 的欄位名稱
        bbu_col = [c for c in bb.columns if c.startswith('BBU')][0]
        bbl_col = [c for c in bb.columns if c.startswith('BBL')][0]
        bbm_col = [c for c in bb.columns if c.startswith('BBM')][0]
        # -------------------------------------------------------------------

        # (上軌 - 下軌) / 中軌
        df['BB_Width'] = (bb[bbu_col] - bb[bbl_col]) / bb[bbm_col]
        # 價格在布林帶的位置 (0=下軌, 1=上軌)
        df['BB_Pos'] = (df['close'] - bb[bbl_col]) / (bb[bbu_col] - bb[bbl_col])
        
        # 3. 趨勢指標 (Trend) - 使用乖離率 (Bias) 代替原始 SMA
        for period in [20, 50, 200]:
            sma = df.ta.sma(length=period)
            # 計算價格距離均線的百分比差異
            df[f'Dist_SMA_{period}'] = (df['close'] - sma) / sma

        # 4. 成交量特徵 (Volume)
        # 成交量變化率
        df['Vol_Change'] = df['volume'].pct_change()
        # 相對成交量 (當前量 / 20日均量)
        df['Vol_Rel'] = df['volume'] / df['volume'].rolling(window=20).mean()

        # 將 df 存回 self.df 以便後續方法使用
        self.df = df

        # 加入 TradingView 特徵
        self.add_pine_script_features() # <--- 新增這一行
        
        # 最後再加 Lag Features 
        self.add_lag_features() 

        
        return self.df

    def create_target(self, look_ahead=4, threshold=0.005):
        """
        建立標籤 (Labeling)
        目標: 未來 look_ahead 根 K 線後的價格，相比現在漲幅是否超過 threshold (1%)
        """
        # shift(-N) 是將未來的數據拉到現在這一行 (用作標籤，訓練時要小心不能放入特徵)
        future_close = self.df['close'].shift(-look_ahead)
        
        # 計算未來回報率
        future_return = (future_close - self.df['close']) / self.df['close']
        
        # 標記: 1 (Buy), 0 (Hold/Sell)
        self.df['Target'] = (future_return > threshold).astype(int)
        
        # 移除因為 shift 產生的空值 (最後 4 行沒有未來數據)
        # 同時移除因為計算 SMA/MACD 前期產生的 NaN
        original_len = len(self.df)
        self.df.dropna(inplace=True)
        print(f"🧹 Dropped {original_len - len(self.df)} rows due to NaN/Shift.")
        
        # 檢查正樣本比例 (Class Balance)
        pos_count = self.df['Target'].sum()
        total_count = len(self.df)
        print(f"🎯 Target Distribution: Positive samples: {pos_count} ({pos_count/total_count:.2%})")
        
        self.add_lag_features() 
        
        return self.df