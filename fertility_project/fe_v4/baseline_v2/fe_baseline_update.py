"""
features.py — 피처 엔지니어링 모듈
=====================================
발견된 핵심 신호:
  1. 배아 생성 주요 이유 → 이진 플래그 3개로 분해 (현재시술용 27% vs 4%, 저장용 0.3%)
  2. IVF:IVF / ICSI:ICSI → 사실상 배아 저장 케이스 (임신율 1%), 전용 플래그
  3. 배아 이식 경과일 5일+ → BLASTOCYST 이식 신호 (임신율 40%)
  4. BLASTOCYST 포함 여부 → 임신율 36% vs 26%
  5. 이식 불가 케이스 (배아 수 0) → 명시적 분리
  6. DI 시술 → 배아 관련 컬럼 전체 NaN, 별도 플래그 필요
  7. 나이 "알 수 없음" → 임신율 0%, 전용 플래그
  8. 고상관 피처 (0.99) 중 동결/신선 배아 사용 여부 중복 제거
"""

import numpy as np
import pandas as pd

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
    "알 수 없음": 0,   # 0 = 별도 처리 (임신율 0%)
}

DONOR_AGE_ORDER = {
    "만20세 이하": 1, "만21-25세": 2, "만26-30세": 3,
    "만31-35세": 4,  "만36-40세": 5, "만41-45세": 6,
    "알 수 없음": 0,
}

# 이식 불가 시술 유형 (임신율 ~1%)
DUP_PROC_TYPES = {"IVF:IVF", "ICSI:ICSI"}

# DI 계열 (배아 관련 피처 전체 NaN, 임신율 ~13%)
DI_PROC_TYPES = {"IUI", "ICI", "IVI", "Generic DI"}

# 제거할 고상관 피처 (0.997 상관 — 동결/신선은 한 쪽만 유지)
DROP_HIGH_CORR = [
    "신선 배아 사용 여부",       # 동결 배아 사용 여부와 0.997
    "부부 주 불임 원인",          # 남성 주 불임 원인과 0.914
    "파트너 정자와 혼합된 난자 수", # 혼합된 난자 수와 0.913
    "미세주입에서 생성된 배아 수",  # 미세주입된 난자 수와 0.940
]

# 결측 99%+ → 원본 제거, 존재 플래그만 사용
HIGH_NULL_COLS = [
    "난자 해동 경과일",
    "PGS 시술 여부",
    "PGD 시술 여부",
    "착상 전 유전 검사 사용 여부",
]


# ─────────────────────────────────────────────
# 헬퍼
# ─────────────────────────────────────────────

def _parse_count(s) -> float:
    """'N회' / '6회 이상' → float"""
    if pd.isna(s):
        return np.nan
    s = str(s).replace("회 이상", "").replace("회", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def _contains(series: pd.Series, keyword: str) -> pd.Series:
    return series.fillna("").str.contains(keyword, regex=False).astype(np.int8)


# ─────────────────────────────────────────────
# 메인 함수
# ─────────────────────────────────────────────

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    raw 데이터프레임 → 피처 엔지니어링 완료 데이터프레임 반환.
    train/test 구분 없이 동일하게 적용.
    """
    df = df.copy()

    # ── 1. 횟수 문자열 → 수치 ──────────────────────────────
    for col in COUNT_COLS:
        if col in df.columns:
            df[f"{col}_num"] = df[col].map(_parse_count).astype(np.float32)

    # ── 2. 나이 ordinal + 알 수 없음 플래그 ────────────────
    df["나이_ord"]      = df["시술 당시 나이"].map(AGE_ORDER).fillna(0).astype(np.int8)
    df["나이_unknown"]  = (df["시술 당시 나이"] == "알 수 없음").astype(np.int8)
    df["나이_고령"]      = df["나이_ord"].isin([4, 5, 6]).astype(np.int8)  # 40세+
    df["나이_젊음"]      = (df["나이_ord"] == 1).astype(np.int8)            # 34세 이하

    # ── 3. 기증자 나이 ordinal ─────────────────────────────
    df["난자기증자_나이_ord"] = df["난자 기증자 나이"].map(DONOR_AGE_ORDER).fillna(0).astype(np.int8)
    df["정자기증자_나이_ord"] = df["정자 기증자 나이"].map(DONOR_AGE_ORDER).fillna(0).astype(np.int8)

    # ── 4. 배아 생성 주요 이유 → 이진 플래그 분해 ──────────
    reason = df["배아 생성 주요 이유"]
    df["이유_현재시술용"] = _contains(reason, "현재 시술용")   # 임신율 27.5% vs 4.4%
    df["이유_저장용"]    = _contains(reason, "저장용")          # 임신율 0.3% vs 27%
    df["이유_기증용"]    = _contains(reason, "기증용")          # 임신율 28.4%
    df["이유_연구용"]    = _contains(reason, "연구용")
    df["이유_결측"]      = reason.isna().astype(np.int8)

    # ── 5. 특정 시술 유형 파생 플래그 ──────────────────────
    proc = df["특정 시술 유형"].fillna("Unknown")

    # 이식 불가 케이스 (임신율 1%)
    df["시술_중복이상"] = proc.isin(DUP_PROC_TYPES).astype(np.int8)

    # DI 계열 (배아 관련 피처 전체 NaN, 임신율 13%)
    df["시술_DI계열"]   = proc.isin(DI_PROC_TYPES).astype(np.int8)

    # 배반포 이식 (임신율 36% vs 26%)
    df["시술_BLASTOCYST"] = _contains(proc, "BLASTOCYST")

    # ICSI 포함 여부 (임신율 26.8% vs 24.8%)
    df["시술_ICSI"]    = _contains(proc, "ICSI")

    # AH (hatching) 보조 여부 (임신율 다소 낮음)
    df["시술_AH"]      = _contains(proc, "AH")

    # 복합 시술 여부 (/ 또는 : 포함)
    df["시술_복합"]    = (proc.str.contains("/", regex=False) |
                          proc.str.contains(":", regex=False)).astype(np.int8)

    # ── 6. 이식 가능 여부 & 배아 수 관련 ──────────────────
    df["이식가능"]     = (df["이식된 배아 수"].fillna(0) > 0).astype(np.int8)
    df["이식배아_zero"] = (df["이식된 배아 수"].fillna(-1) == 0).astype(np.int8)

    total_emb = df["총 생성 배아 수"].fillna(0) + 1
    df["이식률"]  = (df["이식된 배아 수"].fillna(0) / total_emb).astype(np.float32)
    df["냉동률"]  = (df["저장된 배아 수"].fillna(0) / total_emb).astype(np.float32)

    # 수정률: ICSI 기준
    icsi_egg = df["미세주입된 난자 수"].fillna(0) + 1
    df["수정률_icsi"] = (df["미세주입에서 생성된 배아 수"].fillna(0) / icsi_egg).astype(np.float32)

    # 난자 수 대비 배아 생성률
    mixed_egg = df["혼합된 난자 수"].fillna(0) + 1
    df["배아생성률"] = (df["총 생성 배아 수"].fillna(0) / mixed_egg).astype(np.float32)

    # ── 7. 배아 이식 경과일 파생 ───────────────────────────
    transfer_day = df["배아 이식 경과일"]
    df["이식경과일_결측"]   = transfer_day.isna().astype(np.int8)   # 결측 = 이식 안 함
    df["이식경과일_배반포"] = (transfer_day >= 5).astype(np.int8)   # 5일+ = 배반포 (임신율 40%)
    df["이식경과일_초기"]   = (transfer_day <= 2).astype(np.int8)   # 2일 이하 (임신율 ~20%)

    # 해동 경과일 결측 플래그
    df["해동경과일_결측"] = df["배아 해동 경과일"].isna().astype(np.int8)

    # ── 8. 시술 이력 관련 파생 ────────────────────────────
    ivf_num = df["IVF 시술 횟수_num"] if "IVF 시술 횟수_num" in df.columns \
              else df["IVF 시술 횟수"].map(_parse_count)
    total_num = df["총 시술 횟수_num"] if "총 시술 횟수_num" in df.columns \
                else df["총 시술 횟수"].map(_parse_count)

    df["첫_시술"] = (total_num.fillna(0) == 0).astype(np.int8)  # 시술 경험 없음 (임신율 높음)
    df["시술_5회초과"] = (total_num.fillna(0) > 5).astype(np.int8)  # 임신율 낮음

    # IVF 임신 경험 여부
    ivf_preg = df["IVF 임신 횟수_num"] if "IVF 임신 횟수_num" in df.columns \
               else df["IVF 임신 횟수"].map(_parse_count)
    df["IVF임신경험"] = (ivf_preg.fillna(0) > 0).astype(np.int8)

    # ── 9. 불임 원인 조합 ─────────────────────────────────
    df["원인_남성만"]  = (
        (df["불임 원인 - 남성 요인"] == 1) &
        (df["불임 원인 - 난관 질환"] == 0) &
        (df["불임 원인 - 배란 장애"] == 0) &
        (df["불임 원인 - 자궁내막증"] == 0)
    ).astype(np.int8)

    df["원인_배란장애만"] = (
        (df["불임 원인 - 배란 장애"] == 1) &
        (df["불임 원인 - 남성 요인"] == 0)
    ).astype(np.int8)

    df["원인_복합"] = (
        (df["남성 주 불임 원인"] + df["여성 주 불임 원인"] +
         df["부부 주 불임 원인"]) > 1
    ).astype(np.int8)

    df["원인_불명확"] = df["불명확 불임 원인"].astype(np.int8)

    # ── 10. 난자/정자 출처 플래그 ─────────────────────────
    df["난자_기증받음"] = (df["난자 출처"] == "기증 제공").astype(np.int8)
    df["정자_기증받음"] = (df["정자 출처"] == "기증 제공").astype(np.int8)
    df["난자_미상"]    = (df["난자 출처"] == "알 수 없음").astype(np.int8)

    # ── 11. 고결측 컬럼 → 존재 플래그 ─────────────────────
    for col in HIGH_NULL_COLS:
        if col in df.columns:
            df[f"{col}_있음"] = df[col].notna().astype(np.int8)

    # ── 12. 행 결측 수 (데이터 품질 지표) ─────────────────
    num_tmp = df.select_dtypes(include=[np.number]).columns
    df["행결측수"] = df[num_tmp].isna().sum(axis=1).astype(np.int16)

    return df


def get_feature_cols(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    make_features() 결과에서 모델 입력 피처 목록 반환.
    Returns: (cat_cols, num_cols)
    """
    drop = (
        [TARGET, "ID"]
        + COUNT_COLS          # 원본 횟수 문자열
        + HIGH_NULL_COLS      # 원본 고결측 컬럼
        + DROP_HIGH_CORR      # 고상관 중복 피처
        + ["배아 생성 주요 이유"]  # 이진 플래그로 대체
    )
    drop = [c for c in drop if c in df.columns]

    feat_cols = [c for c in df.columns if c not in drop]

    cat_cols = [
        c for c in feat_cols
        if str(df[c].dtype) in ("object", "string")
    ]
    num_cols = [c for c in feat_cols if c not in cat_cols]

    return cat_cols, num_cols


# ─────────────────────────────────────────────
# 빠른 검증
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    train = pd.read_csv("train.csv")
    test  = pd.read_csv("test.csv")

    all_df = pd.concat([train, test], ignore_index=True)
    all_df = make_features(all_df)

    train_fe = all_df.iloc[:len(train)].reset_index(drop=True)
    cat_cols, num_cols = get_feature_cols(train_fe)

    print(f"총 피처: {len(cat_cols) + len(num_cols)}개")
    print(f"  범주형: {len(cat_cols)}개 → {cat_cols}")
    print(f"  수치형: {len(num_cols)}개")

    # 주요 신호 검증
    checks = [
        ("이유_현재시술용", "이유_저장용", "이식가능",
         "시술_중복이상", "시술_BLASTOCYST",
         "이식경과일_배반포", "나이_unknown", "첫_시술"),
    ]
    print("\n=== 신호 검증 (임신율) ===")
    for col in checks[0]:
        if col in train_fe.columns:
            g = train_fe.groupby(col)[TARGET].mean()
            print(f"  {col}: {g.to_dict()}")