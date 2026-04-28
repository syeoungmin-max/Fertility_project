"""
run.py — 최종 실행 파일 (Data Leakage 방지)
=============================================
Leakage 방지 원칙:
  1. train / test 완전 분리 처리 (concat 없음)
  2. 결측 대체 → train 중앙값만 사용, test에 적용
  3. 범주형 인코딩 → train fit, test transform
  4. make_features() 내부는 순수 row-wise 연산만
  5. Scaler 미사용 (CatBoost는 스케일 불필요)
  6. test 데이터 통계 일절 참조 안 함

실행:
  python run.py

필요 파일 (같은 폴더):
  train.csv / test.csv / sample_submission.csv
  features.py
  feat_01_noise.py / feat_02_reason.py
  feat_03_transfer_day.py / feat_04_corr.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

from Features import make_features, TARGET, _DROP_FINAL

# ─────────────────────────────────────
# 설정
# ─────────────────────────────────────
DATA_DIR   = Path(".")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED     = 42
N_SPLITS = 5

# StringDtype 범주형 컬럼 (CatBoost cat_features)
CAT_COLS = [
    "시술 시기 코드", "시술 당시 나이", "시술 유형", "특정 시술 유형",
    "배란 유도 유형", "난자 출처", "정자 출처",
    "난자 기증자 나이", "정자 기증자 나이",
]

CB_PARAMS = dict(
    iterations            = 3000,
    learning_rate         = 0.03,
    depth                 = 7,
    l2_leaf_reg           = 3,
    loss_function         = "Logloss",
    eval_metric           = "AUC",
    random_seed           = SEED,
    verbose               = 200,
    early_stopping_rounds = 100,
    auto_class_weights    = "Balanced",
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
#    make_features()는 row-wise 연산만 수행
# ─────────────────────────────────────
def build_features(train: pd.DataFrame, test: pd.DataFrame):
    # train, test 각각 독립적으로 처리
    # make_features 내부: str 파싱, 플래그, 비율 — 모두 단일 행 연산
    train_fe = make_features(train)
    test_fe  = make_features(test)
    return train_fe, test_fe


# ─────────────────────────────────────
# 3. 전처리 — train 통계만 사용
# ─────────────────────────────────────
class Preprocessor:
    """
    fit()  : train 데이터만 보고 통계/인코더 학습
    transform() : 학습된 통계를 train/test 모두에 적용
    """

    def __init__(self, feat_cols, cat_cols):
        self.feat_cols  = feat_cols
        self.cat_cols   = cat_cols
        self.num_cols   = [c for c in feat_cols if c not in cat_cols]
        self.medians_   = {}   # train 중앙값
        self.encoders_  = {}   # train fit LabelEncoder
        self.cat_idx_   = []   # CatBoost용 인덱스

    def fit(self, train_fe: pd.DataFrame):
        X = train_fe[self.feat_cols].copy()

        # ── 수치형: train 중앙값 저장 ─────────────────────
        self.medians_ = X[self.num_cols].median().to_dict()

        # ── 범주형: train만으로 LabelEncoder fit ──────────
        for col in self.cat_cols:
            le = LabelEncoder()
            vals = X[col].fillna("Unknown").astype(str).values
            le.fit(vals)
            self.encoders_[col] = le

        # CatBoost cat_features 인덱스
        self.cat_idx_ = [self.feat_cols.index(c) for c in self.cat_cols]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        train 통계 기반으로 변환.
        test에 unseen 범주 → "Unknown"으로 대체 후 인코딩.
        """
        X = df[self.feat_cols].copy()

        # 수치형 결측 → train 중앙값
        for col, med in self.medians_.items():
            X[col] = X[col].fillna(med)

        # 범주형 → train 기준 LabelEncoding
        for col, le in self.encoders_.items():
            known = set(le.classes_)
            vals  = X[col].fillna("Unknown").astype(str)
            # unseen 범주 → "Unknown" (train에 없으면 0으로 처리)
            vals  = vals.apply(lambda v: v if v in known else "Unknown")
            # "Unknown"이 classes_에 없으면 첫 번째 클래스로 대체
            if "Unknown" not in known:
                vals = vals.apply(lambda v: le.classes_[0] if v == "Unknown" else v)
            X[col] = le.transform(vals)

        return X.values.astype(np.float32)


def get_feat_cols(train_fe: pd.DataFrame) -> list[str]:
    drop = [c for c in _DROP_FINAL if c in train_fe.columns]
    return [c for c in train_fe.columns if c not in drop]


# ─────────────────────────────────────
# 4. CV 학습 공통
# ─────────────────────────────────────
def run_cv(X_tr, y, X_te, prep, label=""):
    """
    X_tr, X_te : np.ndarray (Preprocessor.transform 결과)
    prep.cat_idx_ : CatBoost cat_features 인덱스
    """
    oof  = np.zeros(len(X_tr))
    pred = np.zeros(len(X_te))
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    params = {**CB_PARAMS}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        print(f"\n  [{label}] Fold {fold}/{N_SPLITS}")
        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr[tr_idx], y[tr_idx]),
            eval_set=Pool(X_tr[va_idx], y[va_idx]),
            use_best_model=True,
        )
        oof[va_idx] = model.predict_proba(X_tr[va_idx])[:, 1]
        pred        += model.predict_proba(X_te)[:, 1] / N_SPLITS
        print(f"  Fold {fold} AUC: {roc_auc_score(y[va_idx], oof[va_idx]):.5f}")

    auc = roc_auc_score(y, oof)
    print(f"\n  [{label}] OOF AUC: {auc:.5f}")
    return oof, pred, auc


# ─────────────────────────────────────
# 5. 2단계 모델
# ─────────────────────────────────────
def train_two_stage(train_fe, test_fe, y):

    feat_cols = get_feat_cols(train_fe)

    # ── Stage 1: 전체 ─────────────────────────────────────
    print("\n" + "="*55)
    print("Stage 1 — 전체 데이터")
    print("="*55)

    prep1 = Preprocessor(feat_cols, CAT_COLS).fit(train_fe)
    X_tr1 = prep1.transform(train_fe)
    X_te1 = prep1.transform(test_fe)   # train 통계 기반 변환

    print(f"피처 {len(feat_cols)}개 | 범주형 {len(prep1.cat_idx_)}개")
    oof1, pred1, auc1 = run_cv(X_tr1, y, X_te1, prep1, "S1")

    # ── Stage 2: 이식가능=1 전용 ──────────────────────────
    print("\n" + "="*55)
    print("Stage 2 — 이식가능=1 케이스 전용")
    print("="*55)

    tr_mask = train_fe["이식가능"].values == 1
    te_mask = test_fe["이식가능"].values  == 1

    # train 이식가능=1 케이스만으로 fit (test 정보 불사용)
    train_fe2 = train_fe[tr_mask].reset_index(drop=True)
    test_fe2  = test_fe[te_mask].reset_index(drop=True)
    y2        = y[tr_mask]

    prep2 = Preprocessor(feat_cols, CAT_COLS).fit(train_fe2)
    X_tr2 = prep2.transform(train_fe2)
    X_te2 = prep2.transform(test_fe2)

    print(f"학습 {len(X_tr2)}건 ({tr_mask.mean()*100:.1f}%) | 테스트 {len(X_te2)}건")
    oof2_sub, pred2_sub, auc2 = run_cv(X_tr2, y2, X_te2, prep2, "S2")

    # Stage2 결과를 전체 크기로 복원
    oof2  = oof1.copy()
    pred2 = pred1.copy()
    oof2[tr_mask]  = oof2_sub
    pred2[te_mask] = pred2_sub

    # ── 앙상블: 이식가능=1은 S1*0.4 + S2*0.6, 나머지는 S1만 ─
    oof_final  = np.where(tr_mask, oof1 * 0.4 + oof2 * 0.6, oof1)
    pred_final = np.where(te_mask, pred1 * 0.4 + pred2 * 0.6, pred1)

    auc_final = roc_auc_score(y, oof_final)
    print(f"\n{'='*55}")
    print(f"Stage1  OOF AUC : {auc1:.5f}")
    print(f"Stage2  OOF AUC : {auc2:.5f}  (이식가능=1 내)")
    print(f"최종 앙상블 AUC : {auc_final:.5f}")
    print(f"{'='*55}")

    return oof_final, pred_final, oof1, oof2


# ─────────────────────────────────────
# 6. 저장
# ─────────────────────────────────────
def save(sub, train_ids, y, oof_final, pred_final, oof1, oof2):
    sub["probability"] = pred_final
    sub.to_csv(OUTPUT_DIR / "submission_final.csv", index=False)
    print("\n제출 → output/submission_final.csv")

    pd.DataFrame({
        "ID":        train_ids,
        "oof_final": oof_final,
        "oof_s1":    oof1,
        "oof_s2":    oof2,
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

    # 2) 피처 생성 — train/test 완전 분리, row-wise 연산만
    train_fe, test_fe = build_features(train, test)

    # 3) 2단계 학습 (모든 통계는 train 기준)
    oof_final, pred_final, oof1, oof2 = train_two_stage(train_fe, test_fe, y)

    # 4) 저장
    save(sub, train_ids, y, oof_final, pred_final, oof1, oof2)