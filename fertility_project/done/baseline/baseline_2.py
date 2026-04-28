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
# 2. 피처 엔지니어링 (행 단위 연산 — Data Leakage 없음)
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
for df in [train, test]:
    df['시술 당시 나이'] = df['시술 당시 나이'].map(age_map)

def add_features(df):
    # 배아 관련 비율
    df['배아_이식률']   = df['이식된 배아 수'] / (df['총 생성 배아 수'] + 1e-6)
    df['ICSI_성공률']   = df['미세주입에서 생성된 배아 수'] / (df['미세주입된 난자 수'] + 1e-6)
    df['배아_저장률']   = df['저장된 배아 수'] / (df['총 생성 배아 수'] + 1e-6)

    # 시술 경험 관련 비율
    df['과거_임신_성공률'] = df['총 임신 횟수'] / (df['총 시술 횟수'] + 1e-6)
    df['출산_성공률']      = df['총 출산 횟수'] / (df['총 임신 횟수'] + 1e-6)

    # 난자 수정률
    df['난자_수정률'] = df['혼합된 난자 수'] / (df['수집된 신선 난자 수'] + 1e-6)

    # 불임 원인 개수 합산
    infertility_cols = [col for col in df.columns if '불임 원인' in col]
    df['총_불임_원인_수'] = df[infertility_cols].sum(axis=1)

    return df

train = add_features(train)
test  = add_features(test)

# ─────────────────────────────────────────
# 3. 전처리 — Label Encoding (train만 fit)
# ─────────────────────────────────────────
cat_cols = train.select_dtypes(include="object").columns.tolist()

le = LabelEncoder()
for col in cat_cols:
    train[col] = train[col].astype(str)
    test[col]  = test[col].astype(str)

    le.fit(train[col])

    # test에 train에 없는 카테고리가 있으면 train의 첫 번째 클래스로 대체
    known = set(le.classes_)
    test[col] = test[col].apply(lambda x: x if x in known else le.classes_[0])

    train[col] = le.transform(train[col])
    test[col]  = le.transform(test[col])

# ─────────────────────────────────────────
# 4. LightGBM + Stratified K-Fold
# ─────────────────────────────────────────
N_SPLITS = 5
SEED = 42

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

lgb_params = {
    "objective":         "binary",
    "metric":            "auc",
    "learning_rate":     0.05,
    "num_leaves":        64,
    "min_child_samples": 30,
    "feature_fraction":  0.8,
    "bagging_fraction":  0.8,
    "bagging_freq":      5,
    "lambda_l1":         0.1,
    "lambda_l2":         0.1,
    "verbose":          -1,
    "random_state":      SEED,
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
# 5. 제출 파일 저장
# ─────────────────────────────────────────
sub["probability"] = test_preds
sub.to_csv("submission.csv", index=False)
print("\n✅ submission.csv 저장 완료")
print(sub.head())
