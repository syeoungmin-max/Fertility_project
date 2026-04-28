import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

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
# 피처 엔지니어링 — 시술 경험
# ─────────────────────────────────────────
hoei_cols = [
    '총 시술 횟수', '클리닉 내 총 시술 횟수', 'IVF 시술 횟수', 'DI 시술 횟수',
    '총 임신 횟수', 'IVF 임신 횟수', 'DI 임신 횟수',
    '총 출산 횟수', 'IVF 출산 횟수', 'DI 출산 횟수',
]
for col in hoei_cols:
    for df in [train, test]:
        df[col] = df[col].astype(str).str.extract(r'(\d+)').astype(float)

def add_features(df):
    df['과거_임신_성공률'] = df['총 임신 횟수'] / (df['총 시술 횟수'] + 1e-6)
    df['출산_성공률']      = df['총 출산 횟수'] / (df['총 임신 횟수'] + 1e-6)
    df['IVF_임신_비율']    = df['IVF 임신 횟수'] / (df['IVF 시술 횟수'] + 1e-6)
    df['클리닉_경험_비율'] = df['클리닉 내 총 시술 횟수'] / (df['총 시술 횟수'] + 1e-6)
    return df

train = add_features(train)
test  = add_features(test)

cat_cols = train.select_dtypes(include="object").columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    train[col] = train[col].astype(str)
    test[col]  = test[col].astype(str)
    le.fit(train[col])
    known = set(le.classes_)
    test[col] = test[col].apply(lambda x: x if x in known else le.classes_[0])
    train[col] = le.transform(train[col])
    test[col]  = le.transform(test[col])

N_SPLITS = 5
SEED = 42
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

lgb_params = {
    "objective": "binary", "metric": "auc", "learning_rate": 0.05,
    "num_leaves": 64, "min_child_samples": 30, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 5, "lambda_l1": 0.1,
    "lambda_l2": 0.1, "verbose": -1, "random_state": SEED,
}

for fold, (tr_idx, val_idx) in enumerate(skf.split(train, y), 1):
    X_tr, X_val = train.iloc[tr_idx], train.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    model = lgb.LGBMClassifier(**lgb_params, n_estimators=1000)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[
        lgb.early_stopping(stopping_rounds=100, verbose=False),
        lgb.log_evaluation(period=200),
    ])
    oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds += model.predict_proba(test)[:, 1] / N_SPLITS
    print(f"Fold {fold} AUC: {roc_auc_score(y_val, oof_preds[val_idx]):.4f}")

print(f"\n[시술 경험 OOF AUC] {roc_auc_score(y, oof_preds):.4f}")
sub["probability"] = test_preds
sub.to_csv("submission_experience.csv", index=False)
