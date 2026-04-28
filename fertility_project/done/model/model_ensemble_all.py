import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from xgboost import XGBClassifier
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
# 피처 엔지니어링 — 전체 그룹 합산
# ─────────────────────────────────────────
# "X회" 형태 컬럼 → 숫자 변환
hoei_cols = [
    '총 시술 횟수', '클리닉 내 총 시술 횟수', 'IVF 시술 횟수', 'DI 시술 횟수',
    '총 임신 횟수', 'IVF 임신 횟수', 'DI 임신 횟수',
    '총 출산 횟수', 'IVF 출산 횟수', 'DI 출산 횟수',
]
for col in hoei_cols:
    for df in [train, test]:
        df[col] = df[col].astype(str).str.extract(r'(\d+)').astype(float)

# 나이 범주 → 중간값 숫자
age_map = {
    '만18-34세': 26.0, '만35-37세': 36.0, '만38-39세': 38.5,
    '만40-42세': 41.0, '만43-44세': 43.5, '만45-50세': 47.5,
}

def add_features(df):
    # 나이
    df['시술 당시 나이'] = df['시술 당시 나이'].map(age_map)
    df['고령_여부']  = (df['시술 당시 나이'] >= 38).astype(int)
    df['나이_제곱']  = df['시술 당시 나이'] ** 2

    # 배아 품질
    df['배아_이식률']       = df['이식된 배아 수'] / (df['총 생성 배아 수'] + 1e-6)
    df['ICSI_성공률']       = df['미세주입에서 생성된 배아 수'] / (df['미세주입된 난자 수'] + 1e-6)
    df['배아_저장률']       = df['저장된 배아 수'] / (df['총 생성 배아 수'] + 1e-6)
    df['난자_수정률']       = df['혼합된 난자 수'] / (df['수집된 신선 난자 수'] + 1e-6)
    df['미세주입_이식_비율'] = df['미세주입 배아 이식 수'] / (df['이식된 배아 수'] + 1e-6)

    # 시술 경험
    df['과거_임신_성공률'] = df['총 임신 횟수'] / (df['총 시술 횟수'] + 1e-6)
    df['출산_성공률']      = df['총 출산 횟수'] / (df['총 임신 횟수'] + 1e-6)
    df['IVF_임신_비율']    = df['IVF 임신 횟수'] / (df['IVF 시술 횟수'] + 1e-6)
    df['클리닉_경험_비율'] = df['클리닉 내 총 시술 횟수'] / (df['총 시술 횟수'] + 1e-6)

    # 불임 원인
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

# CatBoost용 (문자열 그대로)
train_cb = train.copy()
test_cb  = test.copy()
for col in train_cb.select_dtypes(include="object").columns:
    train_cb[col] = train_cb[col].astype(str).fillna("nan")
    test_cb[col]  = test_cb[col].astype(str).fillna("nan")
cat_cols = train_cb.select_dtypes(include="object").columns.tolist()

# LightGBM / XGBoost용 Label Encoding (train만 fit)
train_enc = train.copy()
test_enc  = test.copy()
le = LabelEncoder()
for col in train_enc.select_dtypes(include="object").columns.tolist():
    train_enc[col] = train_enc[col].astype(str)
    test_enc[col]  = test_enc[col].astype(str)
    le.fit(train_enc[col])
    known = set(le.classes_)
    test_enc[col] = test_enc[col].apply(lambda x: x if x in known else le.classes_[0])
    train_enc[col] = le.transform(train_enc[col])
    test_enc[col]  = le.transform(test_enc[col])

# ─────────────────────────────────────────
# 앙상블 — LightGBM + XGBoost + CatBoost
# ─────────────────────────────────────────
N_SPLITS = 5
SEED = 42
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_lgb  = np.zeros(len(train))
oof_xgb  = np.zeros(len(train))
oof_cat  = np.zeros(len(train))
pred_lgb = np.zeros(len(test))
pred_xgb = np.zeros(len(test))
pred_cat = np.zeros(len(test))

lgb_params = {
    "objective": "binary", "metric": "auc", "learning_rate": 0.05,
    "num_leaves": 64, "min_child_samples": 30, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 5, "lambda_l1": 0.1,
    "lambda_l2": 0.1, "verbose": -1, "random_state": SEED,
}
xgb_params = {
    "objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.05,
    "max_depth": 6, "min_child_weight": 30, "subsample": 0.8,
    "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 0.1,
    "n_estimators": 1000, "early_stopping_rounds": 100,
    "random_state": SEED, "verbosity": 0,
}
cat_params = {
    "iterations": 1000, "learning_rate": 0.05, "depth": 6,
    "l2_leaf_reg": 0.1, "eval_metric": "AUC",
    "early_stopping_rounds": 100, "random_seed": SEED, "verbose": False,
}

for fold, (tr_idx, val_idx) in enumerate(skf.split(train_enc, y), 1):
    X_tr_e, X_val_e = train_enc.iloc[tr_idx], train_enc.iloc[val_idx]
    X_tr_c, X_val_c = train_cb.iloc[tr_idx],  train_cb.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    # LightGBM
    m_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1000)
    m_lgb.fit(X_tr_e, y_tr, eval_set=[(X_val_e, y_val)], callbacks=[
        lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
    oof_lgb[val_idx] = m_lgb.predict_proba(X_val_e)[:, 1]
    pred_lgb += m_lgb.predict_proba(test_enc)[:, 1] / N_SPLITS

    # XGBoost
    m_xgb = XGBClassifier(**xgb_params)
    m_xgb.fit(X_tr_e, y_tr, eval_set=[(X_val_e, y_val)], verbose=False)
    oof_xgb[val_idx] = m_xgb.predict_proba(X_val_e)[:, 1]
    pred_xgb += m_xgb.predict_proba(test_enc)[:, 1] / N_SPLITS

    # CatBoost
    m_cat = CatBoostClassifier(**cat_params)
    m_cat.fit(X_tr_c, y_tr, eval_set=(X_val_c, y_val), cat_features=cat_cols)
    oof_cat[val_idx] = m_cat.predict_proba(X_val_c)[:, 1]
    pred_cat += m_cat.predict_proba(test_cb)[:, 1] / N_SPLITS

    print(f"Fold {fold} | LGB: {roc_auc_score(y_val, oof_lgb[val_idx]):.4f} "
          f"XGB: {roc_auc_score(y_val, oof_xgb[val_idx]):.4f} "
          f"CAT: {roc_auc_score(y_val, oof_cat[val_idx]):.4f}")

oof_ensemble  = (oof_lgb + oof_xgb + oof_cat) / 3
test_ensemble = (pred_lgb + pred_xgb + pred_cat) / 3

print(f"\n[LGB OOF AUC]    {roc_auc_score(y, oof_lgb):.4f}")
print(f"[XGB OOF AUC]    {roc_auc_score(y, oof_xgb):.4f}")
print(f"[CAT OOF AUC]    {roc_auc_score(y, oof_cat):.4f}")
print(f"[앙상블 OOF AUC] {roc_auc_score(y, oof_ensemble):.4f}")

sub["probability"] = test_ensemble
sub.to_csv("submission_ensemble_all.csv", index=False)
print("✅ submission_ensemble_all.csv 저장 완료")
