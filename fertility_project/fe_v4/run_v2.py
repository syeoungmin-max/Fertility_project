"""
run.py — CatBoost (튜닝) + LightGBM 앙상블
=============================================
변경 사항 (이전 대비):
  - Stage2 제거 → 단일 전략으로 단순화
  - CatBoost: depth 7→6, lr 0.03→0.02, iterations 3000→5000
    → best_iter 685(평균)에서 멈추던 것을 1500~2500으로 끌어올림
  - LightGBM 추가: CatBoost와 OOF 상관 낮으면 앙상블 이득
  - 최종 예측: CatBoost OOF + LightGBM OOF → 가중 평균

Data Leakage 방지:
  - train/test 완전 분리 처리
  - 결측 대체: train 중앙값만 사용
  - 범주형 인코딩: train fit → test transform
  - make_features(): row-wise 연산만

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
from sklearn.preprocessing import LabelEncoder
from catboost import CatBoostClassifier, Pool
import lightgbm as lgb

from Features import make_features, TARGET, _DROP_FINAL

# ─────────────────────────────────────
# 설정
# ─────────────────────────────────────
DATA_DIR   = Path(".")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED     = 42
N_SPLITS = 5

CAT_COLS = [
    "시술 시기 코드", "시술 당시 나이", "시술 유형", "특정 시술 유형",
    "배란 유도 유형", "난자 출처", "정자 출처",
    "난자 기증자 나이", "정자 기증자 나이",
]

# ── CatBoost 파라미터 ─────────────────
# depth 6 + lr 0.02: best_iter 1500~2500 예상 (이전 685에서 개선)
# l2_leaf_reg 3→5: 과적합 억제
# min_data_in_leaf: 소수 클래스 리프 분할 방지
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
    early_stopping_rounds = 200,   # lr 낮아졌으니 patience도 늘림
    auto_class_weights    = "Balanced",
)

# ── LightGBM 파라미터 ─────────────────
# CatBoost와 다른 특성:
#   - leaf-wise 트리 (CatBoost는 symmetric)
#   - 범주형 직접 처리 불가 → LabelEncoding 후 입력
LGB_PARAMS = dict(
    n_estimators          = 5000,
    learning_rate         = 0.02,
    num_leaves            = 63,       # 2^depth-1 (depth~6 수준)
    max_depth             = -1,       # leaf-wise라 depth 제한 대신 num_leaves로
    min_child_samples     = 50,
    subsample             = 0.8,
    subsample_freq        = 1,
    colsample_bytree      = 0.8,
    reg_alpha             = 0.1,
    reg_lambda            = 5.0,
    scale_pos_weight      = 190123 / 66228,  # 음/양 비율 (불균형 보정)
    random_state          = SEED,
    n_jobs                = -1,
    verbose               = -1,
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
    train_fe = make_features(train)   # row-wise 연산만
    test_fe  = make_features(test)    # row-wise 연산만
    return train_fe, test_fe


# ─────────────────────────────────────
# 3. 전처리 클래스 (train 통계만 사용)
# ─────────────────────────────────────
class Preprocessor:
    def __init__(self, feat_cols):
        self.feat_cols = feat_cols
        self.num_cols  = [c for c in feat_cols if c not in CAT_COLS]
        self.medians_  = {}
        self.encoders_ = {}
        self.cat_idx_  = [feat_cols.index(c) for c in CAT_COLS
                          if c in feat_cols]

    def fit(self, train_fe: pd.DataFrame):
        X = train_fe[self.feat_cols]
        # 결측 대체값: train 중앙값
        self.medians_ = X[self.num_cols].median().to_dict()
        # 범주형 인코더: train으로만 fit
        for col in CAT_COLS:
            le = LabelEncoder()
            le.fit(X[col].fillna("Unknown").astype(str).values)
            self.encoders_[col] = le
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feat_cols].copy()
        # 수치형: train 중앙값으로 결측 대체
        for col, med in self.medians_.items():
            X[col] = X[col].fillna(med)
        # 범주형: train 인코더로 변환, unseen → 첫 번째 클래스
        for col, le in self.encoders_.items():
            known = set(le.classes_)
            vals  = X[col].fillna("Unknown").astype(str)
            vals  = vals.apply(lambda v: v if v in known else le.classes_[0])
            X[col] = le.transform(vals).astype(np.int32)
        return X


def get_feat_cols(train_fe):
    drop = [c for c in _DROP_FINAL if c in train_fe.columns]
    return [c for c in train_fe.columns if c not in drop]


# ─────────────────────────────────────
# 4-A. CatBoost CV
# ─────────────────────────────────────
def run_catboost(X_tr: pd.DataFrame, y, X_te: pd.DataFrame, prep):
    oof  = np.zeros(len(X_tr))
    pred = np.zeros(len(X_te))
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    cat_idx = prep.cat_idx_
    params  = {**CB_PARAMS, "cat_features": cat_idx}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        print(f"\n  [CatBoost] Fold {fold}/{N_SPLITS}")
        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr.iloc[tr_idx], y[tr_idx], cat_features=cat_idx),
            eval_set=Pool(X_tr.iloc[va_idx], y[va_idx], cat_features=cat_idx),
            use_best_model=True,
        )
        oof[va_idx] = model.predict_proba(Pool(X_tr.iloc[va_idx], cat_features=cat_idx))[:, 1]
        pred        += model.predict_proba(Pool(X_te, cat_features=cat_idx))[:, 1] / N_SPLITS
        print(f"  Fold {fold} AUC: {roc_auc_score(y[va_idx], oof[va_idx]):.5f}")

    auc = roc_auc_score(y, oof)
    print(f"\n  [CatBoost] OOF AUC: {auc:.5f}")
    return oof, pred, auc


# ─────────────────────────────────────
# 4-B. LightGBM CV
# ─────────────────────────────────────
def run_lightgbm(X_tr: pd.DataFrame, y, X_te: pd.DataFrame):
    oof  = np.zeros(len(X_tr))
    pred = np.zeros(len(X_te))
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # LightGBM용 범주형 컬럼 (이미 int로 인코딩됨)
    cat_cols_lgb = [c for c in CAT_COLS if c in X_tr.columns]

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        print(f"\n  [LightGBM] Fold {fold}/{N_SPLITS}")

        model = lgb.LGBMClassifier(**LGB_PARAMS)
        model.fit(
            X_tr.iloc[tr_idx], y[tr_idx],
            eval_set=[(X_tr.iloc[va_idx], y[va_idx])],
            callbacks=[
                lgb.early_stopping(200, verbose=False),
                lgb.log_evaluation(200),
            ],
            categorical_feature=cat_cols_lgb,
        )
        oof[va_idx] = model.predict_proba(X_tr.iloc[va_idx])[:, 1]
        pred        += model.predict_proba(X_te)[:, 1] / N_SPLITS
        print(f"  Fold {fold} AUC: {roc_auc_score(y[va_idx], oof[va_idx]):.5f}")

    auc = roc_auc_score(y, oof)
    print(f"\n  [LightGBM] OOF AUC: {auc:.5f}")
    return oof, pred, auc


# ─────────────────────────────────────
# 5. 앙상블 가중치 탐색
# ─────────────────────────────────────
def find_best_weights(oof_cb, oof_lgb, y):
    """OOF 기반으로 최적 가중치 탐색"""
    best_auc, best_w = 0, 0.5
    for w in np.arange(0.1, 1.0, 0.05):
        blended = oof_cb * w + oof_lgb * (1 - w)
        auc = roc_auc_score(y, blended)
        if auc > best_auc:
            best_auc, best_w = auc, w
    return best_w, best_auc


# ─────────────────────────────────────
# 6. 저장
# ─────────────────────────────────────
def save(sub, train_ids, y, oof_cb, oof_lgb, pred_cb, pred_lgb, w_cb):
    w_lgb = 1 - w_cb

    oof_final  = oof_cb  * w_cb + oof_lgb  * w_lgb
    pred_final = pred_cb * w_cb + pred_lgb * w_lgb
    auc_final  = roc_auc_score(y, oof_final)

    print(f"\n최종 앙상블 AUC: {auc_final:.5f}  (CB {w_cb:.2f} + LGB {w_lgb:.2f})")

    sub["probability"] = pred_final
    sub.to_csv(OUTPUT_DIR / "submission_final.csv", index=False)
    print("제출 → output/submission_final.csv")

    pd.DataFrame({
        "ID":       train_ids,
        "oof_cb":   oof_cb,
        "oof_lgb":  oof_lgb,
        "oof_final": oof_final,
        "label":    y,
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
    train_fe, test_fe = build_features(train, test)
    feat_cols = get_feat_cols(train_fe)

    # 3) 전처리 (train 통계만 사용)
    prep = Preprocessor(feat_cols).fit(train_fe)
    X_tr = prep.transform(train_fe)
    X_te = prep.transform(test_fe)
    print(f"\n피처 {len(feat_cols)}개 | 범주형 {len(prep.cat_idx_)}개")

    # 4) CatBoost
    print("\n" + "="*55)
    print("CatBoost — depth6, lr=0.02, iter=5000")
    print("="*55)
    oof_cb, pred_cb, auc_cb = run_catboost(X_tr, y, X_te, prep)

    # 5) LightGBM
    print("\n" + "="*55)
    print("LightGBM — num_leaves=63, lr=0.02, iter=5000")
    print("="*55)
    oof_lgb, pred_lgb, auc_lgb = run_lightgbm(X_tr, y, X_te)

    # 6) OOF 상관 확인
    corr = np.corrcoef(oof_cb, oof_lgb)[0, 1]
    print(f"\nOOF 상관계수: {corr:.4f}  "
          f"{'(낮음 → 앙상블 이득 큼)' if corr < 0.95 else '(높음 → 이득 제한적)'}")

    # 7) 최적 가중치 탐색
    w_cb, auc_blend = find_best_weights(oof_cb, oof_lgb, y)
    print(f"최적 가중치: CB={w_cb:.2f}, LGB={1-w_cb:.2f}  →  AUC {auc_blend:.5f}")

    # 8) 결과 요약 & 저장
    print(f"\n{'='*55}")
    print(f"CatBoost  OOF AUC : {auc_cb:.5f}")
    print(f"LightGBM  OOF AUC : {auc_lgb:.5f}")
    print(f"앙상블    OOF AUC : {auc_blend:.5f}")
    print(f"{'='*55}")

    save(sub, train_ids, y, oof_cb, oof_lgb, pred_cb, pred_lgb, w_cb)