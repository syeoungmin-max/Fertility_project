"""
run.py — CatBoost + XGBoost 앙상블 (전면 재작성)
==================================================
전략:
  - CatBoost : str 범주형 그대로 입력 (내장 처리)
  - XGBoost  : OrdinalEncoding → 수치형 입력
               tree_method=hist (CatBoost와 다른 분기 구조 → OOF 상관 낮아짐 기대)
  - 최종 예측: OOF 기반 최적 가중치 탐색 후 앙상블

Data Leakage 방지:
  - train/test 완전 분리 (concat 없음)
  - 결측 대체 → train 중앙값만 사용 → test 적용
  - 인코딩  → train fit → test transform
  - make_features(): row-wise 연산만 (집계 없음)
  - 구간화 경계: 하드코딩 (train 통계 test 참조 없음)

실행:
  python run.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
from catboost import CatBoostClassifier, Pool
import xgboost as xgb

from Features_v3 import make_features, get_feature_cols, TARGET, _DROP_COLS

# ─────────────────────────────────────
# 설정
# ─────────────────────────────────────
DATA_DIR   = Path(".")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED     = 42
N_SPLITS = 5

# 원본 문자열 범주형 (CatBoost 전용)
STR_CAT_COLS = [
    "시술 시기 코드", "시술 당시 나이", "시술 유형", "특정 시술 유형",
    "배란 유도 유형", "난자 출처", "정자 출처",
    "난자 기증자 나이", "정자 기증자 나이",
    "배아 생성 주요 이유",  # CatBoost에서 원본 그대로 처리
]

# ── CatBoost 파라미터 ─────────────────
CB_PARAMS = dict(
    iterations            = 5000,
    learning_rate         = 0.02,
    depth                 = 6,
    l2_leaf_reg           = 5,
    min_data_in_leaf      = 50,
    loss_function         = "Logloss",
    eval_metric           = "AUC",
    random_seed           = SEED,
    verbose               = 200,
    early_stopping_rounds = 200,
    auto_class_weights    = "Balanced",
)

# ── XGBoost 파라미터 ──────────────────
# tree_method=hist: CatBoost symmetric tree와 다른 구조 → 다양성 확보
# scale_pos_weight: 음성/양성 = 190123/66228 ≈ 2.87
XGB_PARAMS = dict(
    n_estimators         = 5000,
    learning_rate        = 0.02,
    max_depth            = 6,
    min_child_weight     = 50,
    subsample            = 0.8,
    colsample_bytree     = 0.8,
    reg_alpha            = 0.1,
    reg_lambda           = 5.0,
    scale_pos_weight     = 2.87,
    tree_method          = "hist",
    eval_metric          = "auc",
    random_state         = SEED,
    n_jobs               = -1,
    verbosity            = 0,
    early_stopping_rounds= 200,
)


# ─────────────────────────────────────
# 1. 로드
# ─────────────────────────────────────
def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test  = pd.read_csv(DATA_DIR / "test.csv")
    sub   = pd.read_csv(DATA_DIR / "sample_submission.csv")
    print(f"Train {train.shape} | Test {test.shape}")
    print(f"양성률: {train[TARGET].mean():.4f}")
    return train, test, sub


# ─────────────────────────────────────
# 2. 피처 생성 — train/test 완전 분리
# ─────────────────────────────────────
def build_features(train, test):
    """row-wise 연산만 수행. 집계 없음."""
    train_fe = make_features(train)
    test_fe  = make_features(test)
    return train_fe, test_fe


# ─────────────────────────────────────
# 3. 전처리 클래스
# ─────────────────────────────────────
class Preprocessor:
    """
    fit()  : train만 보고 통계/인코더 학습
    transform_cb()  : CatBoost용 (str 범주형 유지)
    transform_xgb() : XGBoost용  (OrdinalEncoding → 수치형)

    Leakage 방지:
      - medians: train 기준
      - OrdinalEncoder: train fit → test transform
      - unseen 범주 → -1 (XGBoost는 숫자로 처리)
    """

    def __init__(self, feat_cols_cb: list, feat_cols_xgb: list):
        self.feat_cols_cb  = feat_cols_cb   # CatBoost용 (str 포함)
        self.feat_cols_xgb = feat_cols_xgb  # XGBoost용 (수치형만)
        self.num_cols_cb   = [c for c in feat_cols_cb  if c not in STR_CAT_COLS]
        self.num_cols_xgb  = feat_cols_xgb  # 전부 수치형
        self.medians_      = {}
        self.ord_enc_      = None
        self.cat_idx_cb_   = []

    def fit(self, train_fe: pd.DataFrame):
        # train 중앙값 저장 (수치형만, str 제외)
        all_num = list(set(self.num_cols_cb + self.num_cols_xgb))
        self.medians_ = {}
        for c in all_num:
            if c not in train_fe.columns: continue
            if str(train_fe[c].dtype) in ("object", "string"): continue
            try:
                self.medians_[c] = float(train_fe[c].median())
            except Exception:
                self.medians_[c] = 0.0

        # OrdinalEncoder: train fit (XGBoost용)
        str_in_xgb = [c for c in STR_CAT_COLS if c in self.feat_cols_xgb]
        self._str_in_xgb = str_in_xgb
        if str_in_xgb:
            cat_arr = train_fe[str_in_xgb].fillna("Unknown").astype(str).values
            self.ord_enc_ = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=np.float32,
            ).fit(cat_arr)

        # CatBoost cat_features 인덱스
        self.cat_idx_cb_ = [
            self.feat_cols_cb.index(c)
            for c in STR_CAT_COLS if c in self.feat_cols_cb
        ]
        return self

    def _fill_num(self, X: pd.DataFrame, cols: list) -> pd.DataFrame:
        """train 중앙값으로 수치형 결측 대체"""
        for c in cols:
            if c in X.columns and c in self.medians_:
                X[c] = X[c].fillna(self.medians_[c])
        return X

    def transform_cb(self, df: pd.DataFrame) -> pd.DataFrame:
        """CatBoost용: str 범주형 유지, 수치형 결측 처리"""
        X = df[self.feat_cols_cb].copy()
        X = self._fill_num(X, self.num_cols_cb)
        for c in STR_CAT_COLS:
            if c in X.columns:
                X[c] = X[c].fillna("Unknown").astype(str)
        return X

    def transform_xgb(self, df: pd.DataFrame) -> np.ndarray:
        """XGBoost용: 전부 수치형, 범주형 → OrdinalEncoding"""
        X = df[self.feat_cols_xgb].copy()
        X = self._fill_num(X, self.num_cols_xgb)
        if self.ord_enc_ and self._str_in_xgb:
            cat_arr = X[self._str_in_xgb].fillna("Unknown").astype(str).values
            X[self._str_in_xgb] = self.ord_enc_.transform(cat_arr)
        return X.values.astype(np.float32)


def build_feat_cols(train_fe: pd.DataFrame):
    """CatBoost용 / XGBoost용 피처 목록 분리"""
    base = get_feature_cols(train_fe)         # 수치형만 (문자열 제외)
    base_set = set(base)
    str_present = [c for c in STR_CAT_COLS if c in train_fe.columns and c not in base_set]

    # CatBoost: 수치형 + str 범주형 원본
    feat_cols_cb  = base + str_present

    # XGBoost: 수치형만 (OrdinalEncoding으로 변환해서 추가)
    # → str 컬럼을 따로 OrdinalEncoding 후 포함
    feat_cols_xgb = base + str_present       # transform_xgb에서 수치로 변환

    return feat_cols_cb, feat_cols_xgb


# ─────────────────────────────────────
# 4-A. CatBoost CV
# ─────────────────────────────────────
def run_catboost(X_tr: pd.DataFrame, y, X_te: pd.DataFrame, cat_idx):
    oof  = np.zeros(len(X_tr))
    pred = np.zeros(len(X_te))
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    params = {**CB_PARAMS, "cat_features": cat_idx}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        print(f"  [CB] Fold {fold}/{N_SPLITS}", end=" ")
        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr.iloc[tr_idx], y[tr_idx], cat_features=cat_idx),
            eval_set=Pool(X_tr.iloc[va_idx], y[va_idx], cat_features=cat_idx),
            use_best_model=True,
        )
        oof[va_idx] = model.predict_proba(Pool(X_tr.iloc[va_idx], cat_features=cat_idx))[:, 1]
        pred        += model.predict_proba(Pool(X_te, cat_features=cat_idx))[:, 1] / N_SPLITS
        print(f"→ AUC {roc_auc_score(y[va_idx], oof[va_idx]):.5f}")

    auc = roc_auc_score(y, oof)
    print(f"  [CB] OOF AUC: {auc:.5f}\n")
    return oof, pred, auc


# ─────────────────────────────────────
# 4-B. XGBoost CV
# ─────────────────────────────────────
def run_xgboost(X_tr: np.ndarray, y, X_te: np.ndarray):
    oof  = np.zeros(len(X_tr))
    pred = np.zeros(len(X_te))
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        print(f"  [XGB] Fold {fold}/{N_SPLITS}", end=" ")
        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.fit(
            X_tr[tr_idx], y[tr_idx],
            eval_set=[(X_tr[va_idx], y[va_idx])],
            verbose=False,
        )
        oof[va_idx] = model.predict_proba(X_tr[va_idx])[:, 1]
        pred        += model.predict_proba(X_te)[:, 1] / N_SPLITS
        print(f"→ AUC {roc_auc_score(y[va_idx], oof[va_idx]):.5f}")

    auc = roc_auc_score(y, oof)
    print(f"  [XGB] OOF AUC: {auc:.5f}\n")
    return oof, pred, auc


# ─────────────────────────────────────
# 5. 최적 가중치 탐색
# ─────────────────────────────────────
def find_best_weights(oof_cb, oof_xgb, y):
    best_auc, best_w = 0.0, 0.5
    for w in np.arange(0.05, 1.0, 0.05):
        auc = roc_auc_score(y, oof_cb * w + oof_xgb * (1 - w))
        if auc > best_auc:
            best_auc, best_w = auc, w
    return round(best_w, 2), round(best_auc, 5)


# ─────────────────────────────────────
# 6. 저장
# ─────────────────────────────────────
def save(sub, train_ids, y, oof_cb, oof_xgb, pred_cb, pred_xgb, w_cb):
    w_xgb = round(1 - w_cb, 2)
    oof_final  = oof_cb  * w_cb + oof_xgb  * w_xgb
    pred_final = pred_cb * w_cb + pred_xgb * w_xgb

    sub["probability"] = pred_final
    sub.to_csv(OUTPUT_DIR / "submission_final.csv", index=False)
    print("제출 → output/submission_final.csv")

    pd.DataFrame({
        "ID": train_ids, "oof_cb": oof_cb,
        "oof_xgb": oof_xgb, "oof_final": oof_final, "label": y,
    }).to_csv(OUTPUT_DIR / "oof_final.csv", index=False)
    print("OOF  → output/oof_final.csv")


# ─────────────────────────────────────
# 실행
# ─────────────────────────────────────
if __name__ == "__main__":
    # 1) 로드
    train, test, sub = load_data()
    train_ids = train["ID"].copy()
    y = train[TARGET].values.astype(np.float32)

    # 2) 피처 생성 (train/test 분리, row-wise only)
    print("\n피처 생성 중...")
    train_fe, test_fe = build_features(train, test)
    feat_cols_cb, feat_cols_xgb = build_feat_cols(train_fe)

    # 3) 전처리 (train 통계만 사용)
    prep = Preprocessor(feat_cols_cb, feat_cols_xgb).fit(train_fe)

    X_tr_cb  = prep.transform_cb(train_fe)
    X_te_cb  = prep.transform_cb(test_fe)
    X_tr_xgb = prep.transform_xgb(train_fe)
    X_te_xgb = prep.transform_xgb(test_fe)

    print(f"CatBoost  피처: {X_tr_cb.shape[1]}개 (str범주형 {len(prep.cat_idx_cb_)}개)")
    print(f"XGBoost   피처: {X_tr_xgb.shape[1]}개 (전부 수치형)")
    print(f"결측: CB={X_tr_cb.isna().sum().sum()}, XGB={np.isnan(X_tr_xgb).sum()}")

    # 4) CatBoost
    print("\n" + "="*55)
    print("CatBoost — depth=6, lr=0.02, iter=5000")
    print("="*55)
    oof_cb, pred_cb, auc_cb = run_catboost(X_tr_cb, y, X_te_cb, prep.cat_idx_cb_)

    # 5) XGBoost
    print("="*55)
    print("XGBoost  — hist, depth=6, lr=0.02, iter=5000")
    print("="*55)
    oof_xgb, pred_xgb, auc_xgb = run_xgboost(X_tr_xgb, y, X_te_xgb)

    # 6) 상관 & 최적 가중치
    corr  = np.corrcoef(oof_cb, oof_xgb)[0, 1]
    w_cb, auc_blend = find_best_weights(oof_cb, oof_xgb, y)

    # 7) 요약
    print("="*55)
    print(f"CatBoost  OOF AUC : {auc_cb:.5f}")
    print(f"XGBoost   OOF AUC : {auc_xgb:.5f}")
    print(f"OOF 상관계수      : {corr:.4f}  "
          f"{'→ 앙상블 이득 기대' if corr < 0.95 else '→ 이득 제한적'}")
    print(f"최적 가중치       : CB={w_cb} / XGB={1-w_cb:.2f}")
    print(f"앙상블  OOF AUC   : {auc_blend:.5f}")
    print("="*55)

    # 8) 저장
    save(sub, train_ids, y, oof_cb, oof_xgb, pred_cb, pred_xgb, w_cb)