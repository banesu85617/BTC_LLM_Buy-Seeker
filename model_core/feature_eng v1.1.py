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
    
    # 使用 Numba 風格的循環計算
    for i in range(1, n):
        C = close_arr[i]
        O = open_arr[i]
        
        # 邏輯: 上一期的值做 EMA 衰減，然後跟 C, O 取最大值
        prev_ema_up1 = up1[i-1] + (C - up1[i-1]) * alpha 
        up1[i] = max(C, O, prev_ema_up1)
        
        prev_ema_up2 = up2[i-1] + (C*C - up2[i-1]) * alpha
        up2[i] = max(C*C, O*O, prev_ema_up2)
        
        prev_ema_dn1 = dn1[i-1] + (C - dn1[i-1]) * alpha
        dn1[i] = min(C, O, prev_ema_dn1)
        
        prev_ema_dn2 = dn2[i-1] + (C*C - dn2[i-1]) * alpha
        dn2[i] = min(C*C, O*O, prev_ema_dn2)
        
    # 計算 Bull / Bear (注意負數根號保護)
    bull = np.sqrt(np.maximum(0, dn2 - dn1 * dn1))
    bear = np.sqrt(np.maximum(0, up2 - up1 * up1))
    
    return bull, bear

# --- 輔助函數：Boom Hunter Pro (Ehlers 濾波器邏輯) ---
def calculate_boom_hunter(close_arr, lp_period=6, k1=0.0):
    n = len(close_arr)
    pi = np.pi
    
    # 初始化數組
    hp = np.zeros(n)   # HighPass
    filt = np.zeros(n) # SuperSmoother
    peak = np.zeros(n)
    quotient = np.zeros(n)
    
    # 計算 Alpha
    arg = 0.707 * 2 * pi / 100
    alpha1 = (np.cos(arg) + np.sin(arg) - 1) / np.cos(arg)
    
    # SuperSmoother coefficients
    a1 = np.exp(-1.414 * pi / lp_period)
    b1 = 2 * a1 * np.cos(1.414 * pi / lp_period)
    c2 = b1
    c3 = -a1 * a1
    c1 = 1 - c2 - c3
    
    # 迴圈計算
    for i in range(2, n):
        # 1. Highpass Filter
        term1 = (1 - alpha1 / 2)**2 * (close_arr[i] - 2*close_arr[i-1] + close_arr[i-2])
        term2 = 2 * (1 - alpha1) * hp[i-1]
        term3 = (1 - alpha1)**2 * hp[i-2]
        hp[i] = term1 + term2 - term3
        
        # 2. SuperSmoother Filter
        filt[i] = c1 * (hp[i] + hp[i-1]) / 2 + c2 * filt[i-1] + c3 * filt[i-2]
        
        # 3. Fast Attack - Slow Decay (Peak)
        peak[i] = 0.991 * peak[i-1]
        if abs(filt[i]) > peak[i]:
            peak[i] = abs(filt[i])
            
        # 4. Normalized Roofing Filter (Quotient)
        x = 0.0
        if peak[i] != 0:
            x = filt[i] / peak[i]
        
        quotient[i] = (x + k1) / (k1 * x + 1)
        
    return quotient

class FeatureEngineer:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None

    def load_data(self):
        """讀取原始數據"""
        print(f"📂 Loading data from {self.csv_path}...")
        self.df = pd.read_csv(self.csv_path)
        self.df.sort_values('timestamp', inplace=True)
        self.df.reset_index(drop=True, inplace=True)
        return self.df

    def add_lag_features(self, lags=[1, 2, 3, 5]):
        """
        加入歷史特徵 (Lag Features)
        """
        if self.df is None: return
        
        # 關鍵特徵列表 (增加新指標)
        cols_to_lag = ['RSI_14', 'Vol_Rel', 'BB_Width', 'ATR_Pct', 'BuySell_Rate', 'Boom_Gap']
        
        # ✅ FIX: 在生成 Lag 之前，先移除 DataFrame 中可能存在的重複欄位
        self.df = self.df.loc[:, ~self.df.columns.duplicated()]
        
        for col in cols_to_lag:
            if col in self.df.columns:
                for lag in lags:
                    self.df[f'{col}_lag_{lag}'] = self.df[col].shift(lag)
                    
                    if lag == 1:
                        self.df[f'{col}_slope'] = self.df[col] - self.df[col].shift(1)

        self.df.dropna(inplace=True)
        return self.df
    
    def add_pine_script_features(self):
        """SMC OrderBlock + Andean Oscillator"""
        if self.df is None: return
        df = self.df.copy()
        
        # 1. SMC Pivot Logic
        fractal_lookback = 6
        window = 2 * fractal_lookback + 1
        
        is_pivot_high = (df['high'].rolling(window, center=True).max() == df['high']).shift(fractal_lookback).fillna(False)
        is_pivot_low = (df['low'].rolling(window, center=True).min() == df['low']).shift(fractal_lookback).fillna(False)
        
        df['Last_Resist_Level'] = df['high'].where(is_pivot_high).ffill()
        df['Last_Support_Level'] = df['low'].where(is_pivot_low).ffill()
        
        df['Dist_to_Resist'] = (df['close'] - df['Last_Resist_Level']) / df['close']
        df['Dist_to_Support'] = (df['close'] - df['Last_Support_Level']) / df['close']
        
        sr_margin = 0.01
        df['In_Resist_Zone'] = (df['Dist_to_Resist'].abs() < sr_margin).astype(int)
        df['In_Support_Zone'] = (df['Dist_to_Support'].abs() < sr_margin).astype(int)

        # 2. Andean Oscillator
        bull, bear = calculate_andean(df['open'].values, df['close'].values, length=16)
        
        df['Andean_Bull'] = bull
        df['Andean_Bear'] = bear
        
        max_bull_bear = pd.Series(np.maximum(bull, bear))
        df['Andean_Signal'] = max_bull_bear.ewm(span=9, adjust=False).mean()
        df['Andean_Gap'] = df['Andean_Bull'] - df['Andean_Bear']
        
        df['Regime_IronBull'] = ((df['Andean_Bull'] > df['Andean_Signal']) & 
                                 (df['Andean_Signal'] > df['Andean_Bear'])).astype(int)
        
        df['Regime_IronBear'] = ((df['Andean_Bear'] > df['Andean_Signal']) & 
                                 (df['Andean_Signal'] > df['Andean_Bull'])).astype(int)
        
        bull_cross = (df['Andean_Bull'] > df['Andean_Signal']) & (df['Andean_Bull'].shift(1) <= df['Andean_Signal'].shift(1))
        df['Signal_Andean_Buy'] = (bull_cross & (df['In_Support_Zone'] == 1)).astype(int)
        
        self.df = df
        return self.df

    def add_buysell_rate(self, period=34):
        """Sell / Buy Rates"""
        if self.df is None: return
        df = self.df.copy()
        
        tw = df['high'] - df[['open', 'close']].max(axis=1)
        bw = df[['open', 'close']].min(axis=1) - df['low']
        body = (df['close'] - df['open']).abs()
        cond = df['open'] <= df['close']
        
        numerator = tw + bw + np.where(cond, 2 * body, 0)
        denominator = tw + bw + body
        rate_coef = 0.5 * numerator / denominator.replace(0, 1)
        
        df['Vol_Up'] = df['volume'] * np.where(cond, rate_coef, 0)
        df['Vol_Down'] = df['volume'] * np.where(~cond, rate_coef, 0)
        
        vol_diff = df['Vol_Up'] - df['Vol_Down']
        df['BuySell_Rate'] = ta.linreg(vol_diff, length=period, offset=0)
        df['BuySell_Rate_Slope'] = df['BuySell_Rate'].diff()
        
        self.df = df
        return self.df

    def add_boom_hull_strategy(self):
        """Boom Hunter + Hull + Volatility"""
        if self.df is None: return
        df = self.df.copy()
        
        # Boom Hunter
        q1 = calculate_boom_hunter(df['close'].values, lp_period=6)
        q2 = calculate_boom_hunter(df['close'].values, lp_period=28, k1=0.3)
        
        df['Boom_Q1'] = q1 * 60 + 50
        df['Boom_Q2'] = q2 * 60 + 50
        
        # ✅ FIX: 使用 pandas rolling 避免 sma(length=1) 錯誤
        df['Boom_Trigger'] = df['Boom_Q1'].rolling(window=1).mean()
        df['Boom_Gap'] = df['Boom_Q1'] - df['Boom_Q2']
        
        # Hull Suite
        length = 200
        mult = 2.4
        df['HULL_MA'] = df.ta.hma(length=int(length * mult))
        df['Dist_HULL'] = (df['close'] - df['HULL_MA']) / df['HULL_MA']
        
        # Volatility Oscillator
        vol_len = 80
        spike = df['close'] - df['open']
        std_spike = spike.rolling(vol_len).std()
        
        df['Vol_Osc_State'] = 0
        df.loc[spike > std_spike, 'Vol_Osc_State'] = 1
        df.loc[spike < -std_spike, 'Vol_Osc_State'] = -1
        
        self.df = df
        return self.df

    def add_more_classic_indicators(self):
        """ADX & Patterns (如果沒有 TA-Lib 會自動跳過 patterns)"""
        if self.df is None: return
        df = self.df.copy()
        
        # ADX
        adx = df.ta.adx(length=14)
        if adx is not None:
            df = pd.concat([df, adx], axis=1)
        
        # Patterns (需 TA-Lib)
        try:
            patterns = df.ta.cdl_pattern(name=['engulfing', 'hammer', 'morningstar', 'eveningstar'])
            if patterns is not None:
                df = pd.concat([df, patterns], axis=1)
        except Exception as e:
            print("⚠️ TA-Lib not installed or error in patterns, skipping candlestick patterns.")
            
        self.df = df
        return self.df
    
    def add_features(self):
        """主流程：計算所有技術指標"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        df = self.df.copy()

        # 基礎指標
        df['RSI_14'] = df.ta.rsi(length=14)
        macd = df.ta.macd(fast=12, slow=26, signal=9)
        df = pd.concat([df, macd], axis=1)
        
        df['ATR_14'] = df.ta.atr(length=14)
        df['ATR_Pct'] = df['ATR_14'] / df['close']

        bb = df.ta.bbands(length=20, std=2)
        # 動態獲取 BB 欄位
        bbu_col = [c for c in bb.columns if c.startswith('BBU')][0]
        bbl_col = [c for c in bb.columns if c.startswith('BBL')][0]
        bbm_col = [c for c in bb.columns if c.startswith('BBM')][0]
        df['BB_Width'] = (bb[bbu_col] - bb[bbl_col]) / bb[bbm_col]
        df['BB_Pos'] = (df['close'] - bb[bbl_col]) / (bb[bbu_col] - bb[bbl_col])
        
        for period in [20, 50, 200]:
            sma = df.ta.sma(length=period)
            df[f'Dist_SMA_{period}'] = (df['close'] - sma) / sma

        df['Vol_Change'] = df['volume'].pct_change()
        df['Vol_Rel'] = df['volume'] / df['volume'].rolling(window=20).mean()

        self.df = df

        # 加入進階特徵
        print("🛠️ Adding SMC & Andean...")
        self.add_pine_script_features() 
        
        print("🛠️ Adding Buy/Sell Rates...")
        self.add_buysell_rate()
        
        print("🛠️ Adding Boom Hunter & Hull...")
        self.add_boom_hull_strategy()
        
        print("🛠️ Adding ADX & Patterns...")
        self.add_more_classic_indicators()
        
        print("🛠️ Generating Lag features...")
        # ✅ FIX: Lag 前會先清理重複欄位
        self.add_lag_features(lags=[1, 2, 3, 5]) 
        
        return self.df

    def create_target(self, look_ahead=4, threshold=0.005):
        """建立標籤"""
        future_close = self.df['close'].shift(-look_ahead)
        future_return = (future_close - self.df['close']) / self.df['close']
        
        self.df['Target'] = (future_return > threshold).astype(int)
        
        original_len = len(self.df)
        self.df.dropna(inplace=True)
        print(f"🧹 Dropped {original_len - len(self.df)} rows due to NaN/Shift.")
        
        pos_count = self.df['Target'].sum()
        total_count = len(self.df)
        print(f"🎯 Target Distribution: Positive samples: {pos_count} ({pos_count/total_count:.2%})")
        
        # ✅ FIX: 這裡不可以再呼叫 add_lag_features，避免重複運算
        
        return self.df