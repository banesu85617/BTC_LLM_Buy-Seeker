import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from feature_eng import FeatureEngineer
import joblib

# 設定
DATA_PATH = '/home/easo/aicryptoseek/data/BTCUSDT_15m.csv'
MODEL_PATH = 'lgbm_model.txt'

def run_training():
    # 1. 準備數據
    fe = FeatureEngineer(DATA_PATH)
    fe.load_data()
    fe.add_features()
    
    # ✅ 修改點 1: 使用更寬鬆的 Target (0.5%)
    print("🎯 Creating targets with threshold=0.5%...")
    df = fe.create_target(look_ahead=4, threshold=0.005)

    cols_to_exclude = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'Target']
    features = [c for c in df.columns if c not in cols_to_exclude]
    
    # 2. Split
    train_size = int(len(df) * 0.8)
    X_train = df.iloc[:train_size][features]
    y_train = df.iloc[:train_size]['Target']
    X_test = df.iloc[train_size:][features]
    y_test = df.iloc[train_size:]['Target']
    
    # 3. 訓練
    print("🤖 Training LightGBM (Forced Learning Mode)...")
    
    # 計算日期範圍，讓我們知道測試集是哪段時間
    print(f"📅 Train Range: {df.iloc[0]['timestamp']} -> {df.iloc[train_size]['timestamp']}")
    print(f"📅 Test  Range: {df.iloc[train_size]['timestamp']} -> {df.iloc[-1]['timestamp']}")

    ratio = len(y_train[y_train==0]) / len(y_train[y_train==1])
    print(f"⚖️ Scale Pos Weight: {ratio:.2f}")

    model = lgb.LGBMClassifier(
        n_estimators=500,      # 固定跑 500 輪
        learning_rate=0.02,    #稍微調高一點點
        max_depth=7,           # 稍微增加深度
        num_leaves=63,         # 增加葉子節點，讓它學得更細
        scale_pos_weight=ratio, 
        random_state=42,
        n_jobs=-1,
        importance_type='gain' # 改用 gain (增益) 來看特徵重要性，通常更準
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)], # 同時監控訓練集和測試集
        eval_metric='auc',
        callbacks=[
            lgb.log_evaluation(period=50) # 每 50 輪印一次，不設 Early Stopping
        ]
    )

    # 4. 評估與機率分析
    print("\n🔍 Evaluation Report:")
    # 獲取預測機率
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # ✅ 修改點 4: 動態尋找最佳閾值 (不一定是 0.5)
    # 我們看看前 10% 高分的預測表現如何
    import numpy as np
    thresholds = np.percentile(y_prob, [90, 95, 98, 99])
    
    print("\n📊 Probability Analysis (Custom Thresholds):")
    for thresh in thresholds:
        custom_pred = (y_prob >= thresh).astype(int)
        precision = custom_pred[y_test == 1].sum() / custom_pred.sum() if custom_pred.sum() > 0 else 0
        print(f"Threshold > {thresh:.4f} | Predicted Buys: {custom_pred.sum()} | Precision (Win Rate): {precision:.2%}")

    # 使用默認 0.5 做最後報告
    y_pred = (y_prob >= 0.5).astype(int)
    print(f"\nAUC Score: {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix (Default 0.5):")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # 保存
    model.booster_.save_model(MODEL_PATH)
    
    # 特徵重要性
    feature_imp = pd.DataFrame({'Feature': features, 'Importance': model.feature_importances_}).sort_values(by='Importance', ascending=False)
    print("\n🌟 Top Features:")
    print(feature_imp.head(5))

if __name__ == "__main__":
    run_training()