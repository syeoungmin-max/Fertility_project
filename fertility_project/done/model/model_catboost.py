import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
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

# CatBoost는 문자열 카테고리를 직접 처리 가능 — Label Encoding 불필요
for col in train.select_dtypes(include="object").columns:
    train[col] = train[col].astype(str).fillna("nan")
    test[col]  = test[col].astype(str).fillna("nan")

cat_cols = train.select_dtypes(include="object").columns.tolist()

# ─────────────────────────────────────────
# CatBoost + Stratified K-Fold
# ─────────────────────────────────────────
N_SPLITS = 5
SEED = 42
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

cat_params = {
    "iterations":        1000,
    "learning_rate":     0.05,
    "depth":             6,
    "l2_leaf_reg":       0.1,
    "eval_metric":       "AUC",
    "early_stopping_rounds": 100,
    "random_seed":       SEED,
    "verbose":           False,
}

for fold, (tr_idx, val_idx) in enumerate(skf.split(train, y), 1):
    X_tr, X_val = train.iloc[tr_idx], train.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    model = CatBoostClassifier(**cat_params)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), cat_features=cat_cols)
    oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds += model.predict_proba(test)[:, 1] / N_SPLITS
    print(f"Fold {fold} AUC: {roc_auc_score(y_val, oof_preds[val_idx]):.4f}")

print(f"\n[CatBoost OOF AUC] {roc_auc_score(y, oof_preds):.4f}")
sub["probability"] = test_preds
sub.to_csv("../submission_catboost.csv", index=False)
print("✅ submission_catboost.csv 저장 완료")
