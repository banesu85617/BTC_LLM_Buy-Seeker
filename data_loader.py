# -*- coding: utf-8 -*-
"""
Titan-Quant Phase 1: Data Loader
Description: 下載 Binance 歷史 OHLCV 數據，支持斷點續傳與增量更新。
Author: Senior Data Engineer
Date: 2025-11-23
"""

import ccxt
import pandas as pd
import time
import os
from datetime import datetime, timedelta
import logging

# 配置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class BinanceDataLoader:
    def __init__(self, data_dir='./data'):
        """
        初始化數據加載器
        :param data_dir: 數據儲存目錄
        """
        self.data_dir = data_dir
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        
        # 初始化 Binance 交換所 (不需要 API Key 即可讀取公開數據)
        self.exchange = ccxt.binance({
            'enableRateLimit': True,  # ccxt 內建的速率限制保護
            'options': {
                'defaultType': 'spot' # 預設下載現貨數據
            }
        })
        logger.info("Binance Exchange initialized successfully.")

    def _get_since_timestamp(self, timeframe_str, years=2):
        """計算預設的起始時間戳 (當前時間往回推 N 年)"""
        start_date = datetime.now() - timedelta(days=365 * years)
        return int(start_date.timestamp() * 1000)

    def _load_existing_data(self, filepath):
        """讀取現有的 CSV 並返回最後的時間戳"""
        if os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath)
                if not df.empty:
                    last_ts = df['timestamp'].iloc[-1]
                    logger.info(f"Found existing data. Last timestamp: {last_ts} ({pd.to_datetime(last_ts, unit='ms')})")
                    return df, last_ts
            except Exception as e:
                logger.error(f"Error reading existing file {filepath}: {e}")
        return None, None

    def fetch_ohlcv(self, symbol, timeframe='1h', lookback_years=2):
        """
        下載或更新 OHLCV 數據
        :param symbol: 交易對 (e.g., 'BTC/USDT')
        :param timeframe: 時間週期 ('1h', '15m')
        :param lookback_years: 若無歷史數據，預設回溯幾年
        """
        safe_symbol = symbol.replace('/', '')
        filename = f"{safe_symbol}_{timeframe}.csv"
        filepath = os.path.join(self.data_dir, filename)

        # 1. 檢查是否有舊數據 (增量更新邏輯)
        existing_df, last_ts = self._load_existing_data(filepath)
        
        if last_ts:
            # 如果有舊數據，從最後一筆數據的下一刻開始下載
            # 加上 timeframe 的毫秒數，避免重複包含最後一根 K 線
            since = last_ts + 1 
            mode = "UPDATE"
        else:
            # 如果沒有，計算兩年前的時間戳
            since = self._get_since_timestamp(timeframe, years=lookback_years)
            mode = "FRESH_DOWNLOAD"

        logger.info(f"Starting {mode} for {symbol} ({timeframe})...")

        all_ohlcv = []
        limit = 1000  # Binance 單次最大限制
        
        while True:
            try:
                # 獲取數據
                ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
                
                if not ohlcv:
                    logger.info(f"No more data to fetch for {symbol}.")
                    break

                # 更新 since 為最後一筆數據的時間戳 + 1ms
                last_fetch_ts = ohlcv[-1][0]
                since = last_fetch_ts + 1
                
                all_ohlcv.extend(ohlcv)
                
                logger.info(f"Fetched {len(ohlcv)} candles. Last date: {pd.to_datetime(last_fetch_ts, unit='ms')}")

                # 如果獲取的數量少於 limit，代表已經到了最新數據
                if len(ohlcv) < limit:
                    break

                # 額外的速率限制保護 (雖然 ccxt 有處理，但大量下載時手動 sleep 更安全)
                time.sleep(self.exchange.rateLimit / 1000)

            except Exception as e:
                logger.error(f"Network/API Error: {e}. Retrying in 5 seconds...")
                time.sleep(5)

        # 2. 數據處理與儲存
        if not all_ohlcv:
            logger.info("No new data found.")
            return

        columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        new_df = pd.DataFrame(all_ohlcv, columns=columns)

        if mode == "UPDATE" and existing_df is not None:
            # 合併舊數據與新數據
            final_df = pd.concat([existing_df, new_df])
            # 去除重複 (以 timestamp 為準)，保持數據純淨
            final_df = final_df.drop_duplicates(subset=['timestamp'], keep='last')
        else:
            final_df = new_df

        # 增加可讀日期欄位 (Optional: 方便人工檢查，訓練時可 drop)
        # final_df['date'] = pd.to_datetime(final_df['timestamp'], unit='ms')

        # 儲存
        final_df.to_csv(filepath, index=False)
        logger.info(f"Successfully saved {len(final_df)} rows to {filepath}")

# ==========================================
# 新增：對外接口函數 (給 main_bot.py 呼叫用)
# ==========================================
def update_market_data(symbol='BTC/USDT', timeframe='15m'):
    """
    這是一個 Wrapper 函數，讓外部程式 (如 main_bot.py) 可以直接呼叫來更新數據。
    它會自動初始化 Loader 並執行增量更新。
    """
    try:
        # 每次呼叫都初始化一個新的 Loader 實例
        # 雖然會重新連接 CCXT，但對於 15 分鐘一次的頻率來說，這樣最穩定且無狀態殘留
        loader = BinanceDataLoader()
        
        # 執行更新
        loader.fetch_ohlcv(symbol, timeframe=timeframe)
        
        return True
    except Exception as e:
        logger.error(f"Critical Error in update_market_data: {e}")
        return False

# ==========================================
# 腳本入口點 (原本的測試/批次執行邏輯)
# ==========================================
if __name__ == "__main__":
    # 專案 Phase 1 配置
    TARGET_SYMBOLS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT']
    TIMEFRAMES = ['1h', '15m']
    
    print("=== Titan-Quant Phase 1 Data Fetching Started ===")
    
    # 這裡改用我們新寫的函數，確保邏輯一致
    for symbol in TARGET_SYMBOLS:
        for tf in TIMEFRAMES:
            update_market_data(symbol, tf)
            
    print("=== All tasks completed. Data stored in ./data/ ===")