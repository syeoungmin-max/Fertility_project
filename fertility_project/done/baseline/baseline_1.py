import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# 1. 데이터 로드
# ─────────────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")
sub   = pd.read_csv("sample_submission.csv")

TARGET = "임신 성공 여부"
ID_COL = "ID"

y = train[TARGET]
train = train.drop(columns=[TARGET, ID_COL])
test_id = test[ID_COL]
test  = test.drop(columns=[ID_COL])

# ─────────────────────────────────────────
# 2. 전처리
# ─────────────────────────────────────────
# 범주형 컬럼 (문자열) → Label Encoding
cat_cols = train.select_dtypes(include="object").columns.tolist()

le = LabelEncoder()
for col in cat_cols:
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col]  = le.transform(test[col].astype(str))

# ─────────────────────────────────────────
# 3. LightGBM + Stratified K-Fold
# ─────────────────────────────────────────
N_SPLITS = 5
SEED = 42

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

lgb_params = {
    "objective":        "binary",
    "metric":           "auc",
    "learning_rate":    0.05,
    "num_leaves":       64,
    "min_child_samples": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "lambda_l1":        0.1,
    "lambda_l2":        0.1,
    "verbose":         -1,
    "random_state":     SEED,
}

for fold, (tr_idx, val_idx) in enumerate(skf.split(train, y), 1):
    X_tr, X_val = train.iloc[tr_idx], train.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx],     y.iloc[val_idx]

    model = lgb.LGBMClassifier(**lgb_params, n_estimators=1000)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, verbose=False),
            lgb.log_evaluation(period=200),
        ],
    )

    oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds += model.predict_proba(test)[:, 1] / N_SPLITS

    fold_auc = roc_auc_score(y_val, oof_preds[val_idx])
    print(f"Fold {fold} AUC: {fold_auc:.4f}")

oof_auc = roc_auc_score(y, oof_preds)
print(f"\n[OOF AUC] {oof_auc:.4f}")

# ─────────────────────────────────────────
# 4. 제출 파일 저장
# ─────────────────────────────────────────
sub["probability"] = test_preds
sub.to_csv("submission.csv", index=False)
print("\n✅ submission.csv 저장 완료")
print(sub.head())