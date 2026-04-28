"""
features.py — 4개 원인 피처 통합 모듈
========================================
feat_01_noise.py        → 이식 불가 / 노이즈 케이스
feat_02_reason.py       → 배아 생성 주요 이유 복수선택 분해
feat_03_transfer_day.py → 배아 이식 경과일 신호
feat_04_corr.py         → 고상관 피처 중복 제거 및 압축

사용법:
    from features import make_features, get_feature_cols

    all_df = pd.concat([train, test], ignore_index=True)
    all_df = make_features(all_df)
    cat_cols, num_cols = get_feature_cols(all_df)
"""

import numpy as np
import pandas as pd

from Feat_01_noise        import make_noise_features
from Feat_02_reason       import make_reason_features
from Feat_03_transfer_day import make_transfer_day_features
from Feat_04_corr         import make_corr_features,        get_drop_cols as _drop4
from Feat_05_interaction  import make_interaction_features

# ─────────────────────────────────────────────
# 상수
# ─────────────────────────────────────────────
TARGET = "임신 성공 여부"

COUNT_COLS = [
    "총 시술 횟수", "클리닉 내 총 시술 횟수",
    "IVF 시술 횟수", "DI 시술 횟수",
    "총 임신 횟수",  "IVF 임신 횟수", "DI 임신 횟수",
    "총 출산 횟수",  "IVF 출산 횟수", "DI 출산 횟수",
]

AGE_ORDER = {
    "만18-34세": 1, "만35-37세": 2, "만38-39세": 3,
    "만40-42세": 4, "만43-44세": 5, "만45-50세": 6,
    "알 수 없음": 0,
}

DONOR_AGE_ORDER = {
    "만20세 이하": 1, "만21-25세": 2, "만26-30세": 3,
    "만31-35세": 4,  "만36-40세": 5, "만41-45세": 6,
    "알 수 없음": 0,
}

HIGH_NULL_COLS = [
    "난자 해동 경과일",
    "PGS 시술 여부",
    "PGD 시술 여부",
    "착상 전 유전 검사 사용 여부",
]

# 최종 제거 컬럼 (원본 + 고상관 중복)
_DROP_FINAL = (
    [TARGET, "ID", "배아 생성 주요 이유"]
    + COUNT_COLS
    + HIGH_NULL_COLS
    + _drop4()   # feat_04에서 정의한 고상관 제거 목록
)


# ─────────────────────────────────────────────
# 헬퍼
# ─────────────────────────────────────────────
def _parse_count(s) -> float:
    if pd.isna(s): return np.nan
    s = str(s).replace("회 이상", "").replace("회", "").strip()
    try:    return float(s)
    except: return np.nan


# ─────────────────────────────────────────────
# 메인 함수
# ─────────────────────────────────────────────
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    raw 데이터프레임 → 피처 엔지니어링 완료 데이터프레임.
    train/test 구분 없이 동일하게 적용 (집계 없이 row-wise 변환만).
    """
    df = df.copy()

    # ── 기본: 횟수 문자열 → 수치 ─────────────────────────
    for col in COUNT_COLS:
        if col in df.columns:
            df[f"{col}_num"] = df[col].map(_parse_count).astype(np.float32)

    # ── 기본: 나이 ordinal ────────────────────────────────
    df["나이_ord"]   = df["시술 당시 나이"].map(AGE_ORDER).fillna(0).astype(np.int8)
    df["나이_고령"]  = df["나이_ord"].isin([4, 5, 6]).astype(np.int8)   # 40세+
    df["나이_젊음"]  = (df["나이_ord"] == 1).astype(np.int8)             # 34세 이하

    # ── 기본: 기증자 나이 ordinal ─────────────────────────
    df["난자기증자_나이_ord"] = df["난자 기증자 나이"].map(DONOR_AGE_ORDER).fillna(0).astype(np.int8)
    df["정자기증자_나이_ord"] = df["정자 기증자 나이"].map(DONOR_AGE_ORDER).fillna(0).astype(np.int8)

    # ── 기본: 고결측 컬럼 → 존재 플래그 ─────────────────
    for col in HIGH_NULL_COLS:
        if col in df.columns:
            df[f"{col}_있음"] = df[col].notna().astype(np.int8)

    # ── 기본: 시술 이력 ───────────────────────────────────
    total_num = df["총 시술 횟수"].map(_parse_count)
    ivf_preg  = df["IVF 임신 횟수"].map(_parse_count)
    df["첫_시술"]     = (total_num.fillna(0) == 0).astype(np.int8)
    df["시술_5회초과"] = (total_num.fillna(0) > 5).astype(np.int8)
    df["IVF임신경험"] = (ivf_preg.fillna(0) > 0).astype(np.int8)

    # ── 기본: 난자/정자 출처 플래그 ──────────────────────
    df["난자_기증받음"] = (df["난자 출처"] == "기증 제공").astype(np.int8)
    df["정자_기증받음"] = (df["정자 출처"] == "기증 제공").astype(np.int8)
    df["난자_미상"]    = (df["난자 출처"] == "알 수 없음").astype(np.int8)

    # ── 기본: 행 결측 수 ──────────────────────────────────
    num_tmp = df.select_dtypes(include=[np.number]).columns
    df["행결측수"] = df[num_tmp].isna().sum(axis=1).astype(np.int16)

    # ── 원인 1: 노이즈 / 이식 불가 케이스 ───────────────
    df = make_noise_features(df)

    # ── 원인 2: 배아 생성 주요 이유 분해 ─────────────────
    df = make_reason_features(df)

    # ── 원인 3: 배아 이식 경과일 신호 ────────────────────
    df = make_transfer_day_features(df)

    # ── 원인 4: 고상관 압축 피처 ─────────────────────────
    df = make_corr_features(df)

    # ── 추가: 교호작용 · 구간화 피처 ──────────────────────
    df = make_interaction_features(df)

    return df


def get_feature_cols(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    make_features() 결과에서 모델 입력 피처 목록 반환.

    Returns
    -------
    cat_cols : CatBoost에 cat_features로 넘길 범주형 컬럼
    num_cols : 수치형 컬럼
    """
    drop = [c for c in _DROP_FINAL if c in df.columns]
    feat_cols = [c for c in df.columns if c not in drop]

    cat_cols = [
        c for c in feat_cols
        if str(df[c].dtype) in ("object", "string")
    ]
    num_cols = [c for c in feat_cols if c not in cat_cols]

    return cat_cols, num_cols