import pandas as pd
import matplotlib.pyplot as plt
import os

# 確保圖片儲存目錄存在
if not os.path.exists('plots'):
    os.makedirs('plots')

# 讀取數據
csv_path = 'data/BTCUSDT_1h.csv'
print(f"Reading data from {csv_path}...")
df = pd.read_csv(csv_path)
df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
df.set_index('date', inplace=True)

# 畫出收盤價
print("Plotting...")
plt.figure(figsize=(12, 6))
plt.plot(df['close'], label='Close Price', linewidth=1)
plt.title('BTC/USDT 1h - Visual Check')
plt.xlabel('Date')
plt.ylabel('Price (USDT)')
plt.legend()
plt.grid(True)

# 修改這裡：存成圖片而不是彈出視窗
output_file = 'plots/check_BTC_1h.png'
plt.savefig(output_file)
print(f"✅ Plot saved to {output_file}")

# 如果環境支援，才嘗試顯示 (Optional)
# plt.show()