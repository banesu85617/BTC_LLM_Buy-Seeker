# model_core/train_model.py (Final Production Version)

import pandas as pd
import lightgbm as lgb
import joblib
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from feature_eng import FeatureEngineer

# 設定
DATA_PATH = '../data/BTCUSDT_15m.csv'
MODEL_PATH = 'lgbm_model_v1.txt' # LightGBM 原生格式

def run_training():
    print("🚀 Starting Production Training...")
    
    # 1. 準備數據
    fe = FeatureEngineer(DATA_PATH)
    fe.load_data()
    fe.add_features() # 這會呼叫所有 v1.1 的新特徵
    
    # 設定 Target
    print("🎯 Creating targets...")
    df = fe.create_target(look_ahead=4, threshold=0.005)

    cols_to_exclude = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'Target']
    features = [c for c in df.columns if c not in cols_to_exclude]
    
    # 保存特徵列表，這在 Phase 3 推論時非常重要！
    joblib.dump(features, 'model_features.pkl')
    print(f"📝 Feature list saved to model_features.pkl ({len(features)} features)")

    # 2. Split
    train_size = int(len(df) * 0.85) # 稍微增加訓練集比例
    
    X_train = df.iloc[:train_size][features]
    y_train = df.iloc[:train_size]['Target']
    
    X_test = df.iloc[train_size:][features]
    y_test = df.iloc[train_size:]['Target']
    
    # 3. 訓練 (開啟 Early Stopping)
    ratio = len(y_train[y_train==0]) / len(y_train[y_train==1])
    print(f"⚖️ Scale Pos Weight: {ratio:.2f}")

    model = lgb.LGBMClassifier(
        n_estimators=3000,      # 給足夠的空間
        learning_rate=0.01,     # 精細學習
        max_depth=6,
        num_leaves=31,
        scale_pos_weight=ratio,
        random_state=42,
        n_jobs=-1
    )

    print("🤖 Training...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric='auc',
        callbacks=[
            lgb.early_stopping(stopping_rounds=100), # 如果 100 輪沒進步就停
            lgb.log_evaluation(period=100)
        ]
    )

    # 4. 保存模型
    model.booster_.save_model(MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")
    
    # 5. 最終驗證
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"🏆 Final Test AUC: {auc:.4f}")

if __name__ == "__main__":
    run_training()