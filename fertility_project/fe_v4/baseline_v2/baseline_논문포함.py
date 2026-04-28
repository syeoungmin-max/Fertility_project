"""
난임 시술 임신 성공 여부 예측 — Baseline Pipeline
=====================================================
데이터:
  - train.csv  : 256,351행 × 69컬럼 (타겟: 임신 성공 여부)
  - test.csv   : 90,067행  × 68컬럼
  - sample_submission.csv : ID + probability

타겟 비율: 양성(1) 25.8%  →  불균형 주의

논문 근거 주요 피처:
  - 연령, 난임 원인, 이전 임신 시도 기간, 시술 횟수, 배아 이식 수 등
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# ───────────────────────────────────────────
# 0. 경로 설정
# ───────────────────────────────────────────
DATA_DIR   = Path(".")          # CSV 파일 위치
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED     = 42
N_SPLITS = 5
TARGET   = "임신 성공 여부"


# ───────────────────────────────────────────
# 1. 데이터 로드
# ───────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test  = pd.read_csv(DATA_DIR / "test.csv")
    sub   = pd.read_csv(DATA_DIR / "sample_submission.csv")
    print(f"Train: {train.shape} | Test: {test.shape}")
    print(f"Target ratio: {train[TARGET].mean():.4f}")
    return train, test, sub


# ───────────────────────────────────────────
# 2. 피처 엔지니어링
# ───────────────────────────────────────────

# 횟수 컬럼 (문자열 "N회" → 숫자)
COUNT_COLS = [
    "총 시술 횟수", "클리닉 내 총 시술 횟수",
    "IVF 시술 횟수", "DI 시술 횟수",
    "총 임신 횟수", "IVF 임신 횟수", "DI 임신 횟수",
    "총 출산 횟수", "IVF 출산 횟수", "DI 출산 횟수",
]

# 나이 순서 인코딩
AGE_ORDER = {
    "만18-34세": 0,
    "만35-37세": 1,
    "만38-39세": 2,
    "만40-42세": 3,
    "만43-44세": 4,
    "만45-50세": 5,
    "알 수 없음": -1,
}


def _parse_count(s: str) -> float:
    """'N회' → float. '6회 이상' → 6."""
    if pd.isna(s):
        return np.nan
    s = str(s).replace("회 이상", "").replace("회", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 2-1. 횟수 컬럼 수치화
    for col in COUNT_COLS:
        if col in df.columns:
            df[col + "_num"] = df[col].map(_parse_count)

    # 2-2. 나이 ordinal
    df["시술 당시 나이_ord"] = df["시술 당시 나이"].map(AGE_ORDER).fillna(-1).astype(int)

    # 2-3. 배아 관련 파생
    df["이식된_배아_수_zero"] = (df["이식된 배아 수"] == 0).astype(int)
    df["transfer_rate"] = df["이식된 배아 수"] / (df["총 생성 배아 수"] + 1)
    df["freeze_rate"]   = df["저장된 배아 수"]  / (df["총 생성 배아 수"] + 1)
    df["fertilization_rate"] = (
        df["미세주입에서 생성된 배아 수"] / (df["미세주입된 난자 수"] + 1)
    )

    # 2-4. 나이 × 난자 출처 교호작용
    egg_src_map = {"본인 제공": 0, "기증자 제공": 1, "혼합": 2}
    df["egg_src_num"] = df["난자 출처"].map(egg_src_map).fillna(0)
    df["age_x_egg_source"] = df["시술 당시 나이_ord"] * df["egg_src_num"]

    # 2-5. 결측 플래그
    missing_flag_cols = [
        "배아 이식 경과일", "배아 해동 경과일", "난자 채취 경과일",
        "임신 시도 또는 마지막 임신 경과 연수",
    ]
    for col in missing_flag_cols:
        if col in df.columns:
            df[col + "_missing"] = df[col].isna().astype(int)

    # 2-6. 전체 행 결측 수
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df["row_missing_count"] = df[num_cols].isna().sum(axis=1)

    return df


# ───────────────────────────────────────────
# 3. 전처리
# ───────────────────────────────────────────

def preprocess(train: pd.DataFrame, test: pd.DataFrame):
    """
    피처 엔지니어링 → ID/타겟 분리 → 수치/범주형 결측 처리
    Returns: X_train, y_train, X_test, cat_features
    """
    all_data = pd.concat([train, test], ignore_index=True)
    all_data = feature_engineering(all_data)

    # 사용 안 할 컬럼 제거
    drop_cols = [TARGET, "ID"] + COUNT_COLS   # 원본 횟수 문자열 제거
    drop_cols = [c for c in drop_cols if c in all_data.columns]

    feature_cols = [c for c in all_data.columns if c not in drop_cols]

    n_train = len(train)
    X_train = all_data.iloc[:n_train][feature_cols].copy()
    X_test  = all_data.iloc[n_train:][feature_cols].copy()
    y_train = train[TARGET].copy()

    # 범주형 컬럼 확인 (CatBoost는 str 그대로 사용 가능)
    cat_features = X_train.select_dtypes(include=["object"]).columns.tolist()

    # 수치형 결측 → 중앙값 (train 기준)
    num_features = [c for c in feature_cols if c not in cat_features]
    medians = X_train[num_features].median()
    X_train[num_features] = X_train[num_features].fillna(medians)
    X_test[num_features]  = X_test[num_features].fillna(medians)

    # 범주형 결측 → "Unknown"
    X_train[cat_features] = X_train[cat_features].fillna("Unknown")
    X_test[cat_features]  = X_test[cat_features].fillna("Unknown")

    print(f"\nFeatures: {len(feature_cols)} | Cat: {len(cat_features)} | Num: {len(num_features)}")
    return X_train, y_train, X_test, cat_features


# ───────────────────────────────────────────
# 4. 모델 학습 (Stratified K-Fold)
# ───────────────────────────────────────────

CATBOOST_PARAMS = dict(
    iterations         = 1000,
    learning_rate      = 0.05,
    depth              = 6,
    loss_function      = "Logloss",
    eval_metric        = "AUC",
    random_seed        = SEED,
    verbose            = 100,
    early_stopping_rounds = 50,
    auto_class_weights = "Balanced",   # 불균형 보정
)


def train_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test:  pd.DataFrame,
    cat_features: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stratified K-Fold Cross-Validation.
    Returns: oof_preds, test_preds
    """
    oof_preds  = np.zeros(len(X_train))
    test_preds = np.zeros(len(X_test))
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), 1):
        print(f"\n{'='*50}")
        print(f"Fold {fold} / {N_SPLITS}")
        print(f"{'='*50}")

        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

        tr_pool = Pool(X_tr, y_tr, cat_features=cat_features)
        va_pool = Pool(X_va, y_va, cat_features=cat_features)

        model = CatBoostClassifier(**CATBOOST_PARAMS)
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True)

        oof_preds[va_idx] = model.predict_proba(X_va)[:, 1]
        test_preds        += model.predict_proba(X_test)[:, 1] / N_SPLITS

        fold_auc = roc_auc_score(y_va, oof_preds[va_idx])
        print(f"Fold {fold} AUC: {fold_auc:.5f}")

        # OOF 저장 (앙상블용)
        oof_dir = OUTPUT_DIR / "oof"
        oof_dir.mkdir(exist_ok=True)
        pd.DataFrame({
            "oof_pred": oof_preds[va_idx],
            "label":    y_va.values,
        }).to_csv(oof_dir / f"catboost_baseline_oof_{fold}.csv", index=False)

    total_auc = roc_auc_score(y_train, oof_preds)
    print(f"\n{'='*50}")
    print(f"CV AUC (OOF): {total_auc:.5f}")
    print(f"{'='*50}")
    return oof_preds, test_preds


# ───────────────────────────────────────────
# 5. 제출 파일 생성
# ───────────────────────────────────────────

def save_submission(sub: pd.DataFrame, test_preds: np.ndarray, name: str = "baseline"):
    sub = sub.copy()
    sub["probability"] = test_preds
    path = OUTPUT_DIR / f"submission_{name}.csv"
    sub.to_csv(path, index=False)
    print(f"\n[저장] {path}")
    print(sub.describe())
    return sub


# ───────────────────────────────────────────
# 6. 메인 실행
# ───────────────────────────────────────────

if __name__ == "__main__":
    # 1) 로드
    train, test, sub = load_data()

    # 2) 전처리
    X_train, y_train, X_test, cat_features = preprocess(train, test)

    # 3) 학습
    oof_preds, test_preds = train_cv(X_train, y_train, X_test, cat_features)

    # 4) 제출
    save_submission(sub, test_preds, name="catboost_baseline")

    # 5) OOF 전체 저장 (analysis.py에서 사용)
    oof_df = pd.DataFrame({
        "ID":       train["ID"],
        "oof_pred": oof_preds,
        "label":    y_train.values,
    })
    oof_df.to_csv(OUTPUT_DIR / "oof" / "catboost_baseline_oof_full.csv", index=False)
    print("\nDone.")