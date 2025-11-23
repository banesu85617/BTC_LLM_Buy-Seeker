# -*- coding: utf-8 -*-
"""
Titan-Quant Phase 1: Data Validator
Description: 自動檢測 OHLCV 數據的連續性、完整性與邏輯錯誤。
"""

import pandas as pd
import os
import glob

def verify_csv(filepath):
    print(f"🔍 Verifying: {filepath}")
    
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"   ❌ Critical: Cannot open file. {e}")
        return

    if df.empty:
        print("   ❌ Critical: File is empty.")
        return

    # 1. 基礎資訊
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
    start_date = df['date'].iloc[0]
    end_date = df['date'].iloc[-1]
    total_rows = len(df)
    
    print(f"   ✅ Time Range: {start_date} -> {end_date}")
    print(f"   ✅ Total Rows: {total_rows}")

    # 2. 檢查重複值
    if df['timestamp'].duplicated().any():
        dup_count = df['timestamp'].duplicated().sum()
        print(f"   ❌ Error: Found {dup_count} duplicate timestamps!")
    else:
        print("   ✅ No duplicates found.")

    # 3. 檢查時間連續性 (Gap Detection)
    # 計算相鄰兩筆數據的時間差
    df['delta'] = df['timestamp'].diff()
    
    # 找出最常見的時間差 (Mode)，作為該檔案的標準週期 (1h=3600000, 15m=900000)
    mode_delta = df['delta'].mode()[0]
    
    # 找出不符合標準週期的行 (第一行 diff 為 NaN，需排除)
    gaps = df[(df['delta'] != mode_delta) & (df['delta'].notna())]
    
    if not gaps.empty:
        print(f"   ⚠️ Warning: Found {len(gaps)} time gaps (Discontinuous Data).")
        print("   First 3 gaps found at:")
        for idx, row in gaps.head(3).iterrows():
            prev_time = df.loc[idx-1, 'date']
            curr_time = row['date']
            print(f"     - Gap between {prev_time} and {curr_time}")
    else:
        print("   ✅ Time continuity is perfect.")

    # 4. 價格邏輯檢查 (Sanity Check)
    # High 必須 >= Low
    invalid_prices = df[df['high'] < df['low']]
    # Volume 必須 >= 0
    invalid_volume = df[df['volume'] < 0]

    if not invalid_prices.empty:
        print(f"   ❌ Error: Found {len(invalid_prices)} rows where High < Low.")
    elif not invalid_volume.empty:
        print(f"   ❌ Error: Found {len(invalid_volume)} rows with negative volume.")
    else:
        print("   ✅ Price/Volume logic is valid.")
        
    print("-" * 50)

if __name__ == "__main__":
    data_dir = './data'
    # 搜尋所有 csv 檔案
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if not csv_files:
        print("No CSV files found in ./data/")
    else:
        print(f"Found {len(csv_files)} files. Starting verification...\n")
        for f in csv_files:
            verify_csv(f)