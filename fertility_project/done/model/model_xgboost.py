import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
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
# 피처 엔지니어링 — 불임 원인
# ─────────────────────────────────────────
def add_features(df):
    infertility_cols = [col for col in df.columns if '불임 원인' in col]
    df['총_불임_원인_수'] = df[infertility_cols].sum(axis=1)
    male_cols   = [col for col in df.columns if '남성' in col and '불임 원인' in col]
    female_cols = [col for col in df.columns if '여성' in col and '불임 원인' in col]
    df['남성_불임_원인_수'] = df[male_cols].sum(axis=1)
    df['여성_불임_원인_수'] = df[female_cols].sum(axis=1)
    df['복합_불임_여부']    = ((df['남성_불임_원인_수'] > 0) & (df['여성_불임_원인_수'] > 0)).astype(int)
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

# ─────────────────────────────────────────
# XGBoost + Stratified K-Fold
# ─────────────────────────────────────────
N_SPLITS = 5
SEED = 42
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

xgb_params = {
    "objective":        "binary:logistic",
    "eval_metric":      "auc",
    "learning_rate":    0.05,
    "max_depth":        6,
    "min_child_weight": 30,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "reg_alpha":        0.1,
    "reg_lambda":       0.1,
    "n_estimators":     1000,
    "early_stopping_rounds": 100,
    "random_state":     SEED,
    "verbosity":        0,
}

for fold, (tr_idx, val_idx) in enumerate(skf.split(train, y), 1):
    X_tr, X_val = train.iloc[tr_idx], train.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    model = XGBClassifier(**xgb_params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds += model.predict_proba(test)[:, 1] / N_SPLITS
    print(f"Fold {fold} AUC: {roc_auc_score(y_val, oof_preds[val_idx]):.4f}")

print(f"\n[XGBoost OOF AUC] {roc_auc_score(y, oof_preds):.4f}")
sub["probability"] = test_preds
sub.to_csv("../submission_xgboost.csv", index=False)
print("✅ submission_xgboost.csv 저장 완료")
