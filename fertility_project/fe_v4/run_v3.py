"""
run.py — CatBoost + LightGBM 앙상블 (범주형 처리 수정)
=========================================================
이전 대비 핵심 변경:

  [LightGBM 범주형 처리 수정]
  - 이전: LabelEncoded int를 categorical_feature로 넘김
          → LightGBM이 혼란 (int인데 범주형 취급하면 내부 충돌)
  - 변경: 카디널리티 2~24로 낮으므로 OrdinalEncoding int 그대로 연속형 입력
          → categorical_feature 인자 제거
          → LightGBM이 연속형으로 처리 (카디널리티 낮아서 성능 차이 없음)
  - 결과: LightGBM OOF AUC 개선 기대

  [CatBoost 범주형 처리 유지]
  - CatBoost는 str 그대로 cat_features로 넘기는 게 최적
  - Preprocessor: CatBoost용은 str 유지, LightGBM용은 OrdinalEncoding int

  [feat_05_interaction 추가]
  - 배아수_구간, 난자수_구간, 이식배아_과다
  - 단일_배반포 교호, 고령_다회시술 교호

Data Leakage 방지:
  - train/test 완전 분리 (concat 없음)
  - 결측 대체 → train 중앙값만 사용
  - 인코딩 → train fit → test transform
  - make_features(): row-wise 연산만
  - pd.cut 구간 경계: 하드코딩 (train 통계 test 참조 없음)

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
import lightgbm as lgb

from Features_v2 import make_features, TARGET, _DROP_FINAL

# ─────────────────────────────────────
# 설정
# ─────────────────────────────────────
DATA_DIR   = Path(".")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED     = 42
N_SPLITS = 5

# 원본 문자열 범주형 (CatBoost는 str 그대로 처리)
CAT_COLS = [
    "시술 시기 코드", "시술 당시 나이", "시술 유형", "특정 시술 유형",
    "배란 유도 유형", "난자 출처", "정자 출처",
    "난자 기증자 나이", "정자 기증자 나이",
]

# ── CatBoost ─────────────────────────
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

# ── LightGBM ─────────────────────────
# scale_pos_weight = 음성 / 양성 비율 (190123 / 66228 ≈ 2.87)
LGB_PARAMS = dict(
    n_estimators      = 5000,
    learning_rate     = 0.02,
    num_leaves        = 63,
    min_child_samples = 50,
    subsample         = 0.8,
    subsample_freq    = 1,
    colsample_bytree  = 0.8,
    reg_alpha         = 0.1,
    reg_lambda        = 5.0,
    scale_pos_weight  = 2.87,
    random_state      = SEED,
    n_jobs            = -1,
    verbose           = -1,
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
#    make_features() 내부: row-wise 연산만
# ─────────────────────────────────────
def build_features(train, test):
    train_fe = make_features(train)
    test_fe  = make_features(test)
    return train_fe, test_fe


def get_feat_cols(train_fe):
    drop = [c for c in _DROP_FINAL if c in train_fe.columns]
    return [c for c in train_fe.columns if c not in drop]


# ─────────────────────────────────────
# 3. 전처리 — CatBoost용 / LightGBM용 분리
# ─────────────────────────────────────
class Preprocessor:
    """
    fit()은 train 데이터만 봄.
    transform_catboost(): str 범주형 유지 → CatBoost cat_features
    transform_lightgbm(): 범주형을 OrdinalEncoding int → 연속형 취급
    """

    def __init__(self, feat_cols):
        self.feat_cols   = feat_cols
        self.num_cols    = [c for c in feat_cols if c not in CAT_COLS]
        self.medians_    = {}
        self.ord_enc_    = None   # LightGBM용 OrdinalEncoder
        self.cat_idx_cb_ = []     # CatBoost cat_features 인덱스

    def fit(self, train_fe: pd.DataFrame):
        X = train_fe[self.feat_cols]

        # 수치형 결측 대체값: train 중앙값
        self.medians_ = X[self.num_cols].median().to_dict()

        # LightGBM용 OrdinalEncoder: train으로만 fit
        # unseen 범주 → 가장 가까운 알려진 값 (handle_unknown='use_encoded_value')
        cat_data = X[CAT_COLS].fillna("Unknown").astype(str)
        self.ord_enc_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,         # unseen → -1 (연속형처럼 취급)
            dtype=np.float32,
        ).fit(cat_data)

        # CatBoost cat_features 인덱스
        self.cat_idx_cb_ = [self.feat_cols.index(c)
                            for c in CAT_COLS if c in self.feat_cols]
        return self

    def _base_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """수치형 결측 처리 (train 중앙값 사용)"""
        X = df[self.feat_cols].copy()
        for col, med in self.medians_.items():
            X[col] = X[col].fillna(med)
        return X

    def transform_catboost(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        CatBoost용: 범주형 str 유지, 수치형 결측만 처리.
        CatBoost가 내부적으로 범주형 처리.
        """
        X = self._base_transform(df)
        # 범주형 결측 → "Unknown" (str 유지)
        for col in CAT_COLS:
            X[col] = X[col].fillna("Unknown").astype(str)
        return X

    def transform_lightgbm(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        LightGBM용: 범주형을 OrdinalEncoding → int로 변환 후 연속형 입력.
        categorical_feature 인자 없이 모두 수치형으로 처리.
        카디널리티 2~24로 낮아 성능 손실 최소.
        """
        X = self._base_transform(df)
        # 범주형 → OrdinalEncoding (train fit 기준, unseen → -1)
        cat_data = X[CAT_COLS].fillna("Unknown").astype(str)
        X[CAT_COLS] = self.ord_enc_.transform(cat_data)
        return X


# ─────────────────────────────────────
# 4-A. CatBoost CV
# ─────────────────────────────────────
def run_catboost(X_tr: pd.DataFrame, y, X_te: pd.DataFrame, prep):
    oof  = np.zeros(len(X_tr))
    pred = np.zeros(len(X_te))
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    cat_idx = prep.cat_idx_cb_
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
# 4-B. LightGBM CV (범주형 = 연속형 int)
# ─────────────────────────────────────
def run_lightgbm(X_tr: pd.DataFrame, y, X_te: pd.DataFrame):
    oof  = np.zeros(len(X_tr))
    pred = np.zeros(len(X_te))
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # 모든 컬럼이 수치형 — categorical_feature 인자 없음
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
        )
        oof[va_idx] = model.predict_proba(X_tr.iloc[va_idx])[:, 1]
        pred        += model.predict_proba(X_te)[:, 1] / N_SPLITS
        print(f"  Fold {fold} AUC: {roc_auc_score(y[va_idx], oof[va_idx]):.5f}")

    auc = roc_auc_score(y, oof)
    print(f"\n  [LightGBM] OOF AUC: {auc:.5f}")
    return oof, pred, auc


# ─────────────────────────────────────
# 5. OOF 기반 최적 가중치 탐색
# ─────────────────────────────────────
def find_best_weights(oof_cb, oof_lgb, y):
    best_auc, best_w = 0.0, 0.5
    for w in np.arange(0.05, 1.0, 0.05):
        auc = roc_auc_score(y, oof_cb * w + oof_lgb * (1 - w))
        if auc > best_auc:
            best_auc, best_w = auc, w
    return round(best_w, 2), best_auc


# ─────────────────────────────────────
# 6. 저장
# ─────────────────────────────────────
def save(sub, train_ids, y, oof_cb, oof_lgb, pred_cb, pred_lgb, w_cb):
    w_lgb = round(1 - w_cb, 2)
    oof_final  = oof_cb  * w_cb + oof_lgb  * w_lgb
    pred_final = pred_cb * w_cb + pred_lgb * w_lgb

    sub["probability"] = pred_final
    sub.to_csv(OUTPUT_DIR / "submission_final.csv", index=False)
    print("제출 → output/submission_final.csv")

    pd.DataFrame({
        "ID":        train_ids,
        "oof_cb":    oof_cb,
        "oof_lgb":   oof_lgb,
        "oof_final": oof_final,
        "label":     y,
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
    feat_cols = get_feat_cols(train_fe)
    print(f"피처 수: {len(feat_cols)}개")

    # 3) 전처리 (train 통계만 사용)
    prep = Preprocessor(feat_cols).fit(train_fe)

    # CatBoost용 (str 범주형 유지)
    X_tr_cb = prep.transform_catboost(train_fe)
    X_te_cb = prep.transform_catboost(test_fe)

    # LightGBM용 (OrdinalEncoding → 연속형)
    X_tr_lgb = prep.transform_lightgbm(train_fe)
    X_te_lgb = prep.transform_lightgbm(test_fe)

    print(f"CatBoost  피처: {X_tr_cb.shape[1]}개 (범주형 str {len(prep.cat_idx_cb_)}개)")
    print(f"LightGBM  피처: {X_tr_lgb.shape[1]}개 (전부 수치형)")

    # 4) CatBoost
    print("\n" + "="*55)
    print("CatBoost — str 범주형, depth=6, lr=0.02")
    print("="*55)
    oof_cb, pred_cb, auc_cb = run_catboost(X_tr_cb, y, X_te_cb, prep)

    # 5) LightGBM
    print("\n" + "="*55)
    print("LightGBM — OrdinalEncoded int (연속형), lr=0.02")
    print("="*55)
    oof_lgb, pred_lgb, auc_lgb = run_lightgbm(X_tr_lgb, y, X_te_lgb)

    # 6) OOF 상관 & 최적 가중치
    corr   = np.corrcoef(oof_cb, oof_lgb)[0, 1]
    w_cb, auc_blend = find_best_weights(oof_cb, oof_lgb, y)
    w_lgb  = round(1 - w_cb, 2)

    # 7) 결과 요약
    print(f"\n{'='*55}")
    print(f"CatBoost  OOF AUC : {auc_cb:.5f}")
    print(f"LightGBM  OOF AUC : {auc_lgb:.5f}")
    print(f"OOF 상관계수      : {corr:.4f}  "
          f"{'→ 앙상블 이득 기대' if corr < 0.95 else '→ 이득 제한적'}")
    print(f"최적 가중치       : CB={w_cb} / LGB={w_lgb}")
    print(f"앙상블  OOF AUC   : {auc_blend:.5f}")
    print(f"{'='*55}")

    # 8) 저장
    save(sub, train_ids, y, oof_cb, oof_lgb, pred_cb, pred_lgb, w_cb)