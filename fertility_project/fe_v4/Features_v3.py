"""
features.py — 피처 엔지니어링 (전면 재작성)
=============================================
원칙:
  1. 원본 데이터 신호를 직접 분석한 결과만 반영
  2. 모든 연산은 단일 행(row) 내에서만 수행 → Leakage 없음
  3. train fit → test transform 구조 (집계 피처는 Preprocessor에서 처리)
  4. XGBoost 입력에 맞게 전부 수치형으로 출력

신호 근거 (실제 데이터 측정값):
  배아 이식 경과일  : 5일 40.4%, 4일 34.4%, NaN 2.4% (이식 없음)
  배아 생성 주요이유: 현재시술용 27.4%, 기증+현재 38.0%, 저장용 0.09%
  특정 시술 유형   : BLASTOCYST 36~37%, IVF:IVF/ICSI:ICSI 1.0%
  이식된 배아 수   : 상관 0.157 (수치형 중 최고)
  총 생성 배아 수  : 상관 0.146
  단일 배아 이식   : 상관 0.133
"""

import numpy as np
import pandas as pd

TARGET = "임신 성공 여부"

# ── 상수 ────────────────────────────────────────────────────

_COUNT_COLS = [
    "총 시술 횟수", "클리닉 내 총 시술 횟수",
    "IVF 시술 횟수", "DI 시술 횟수",
    "총 임신 횟수",  "IVF 임신 횟수", "DI 임신 횟수",
    "총 출산 횟수",  "IVF 출산 횟수", "DI 출산 횟수",
]

_AGE_MAP = {
    "만18-34세": 1, "만35-37세": 2, "만38-39세": 3,
    "만40-42세": 4, "만43-44세": 5, "만45-50세": 6,
    "알 수 없음": 0,
}

_DONOR_AGE_MAP = {
    "만20세 이하": 1, "만21-25세": 2, "만26-30세": 3,
    "만31-35세": 4,  "만36-40세": 5, "만41-45세": 6,
    "알 수 없음": 0,
}

# 거의 정보 없는 컬럼 (nuniq=1 또는 결측 99%+)
_USELESS_COLS = [
    "착상 전 유전 검사 사용 여부",  # 결측 98.9%, nuniq=1
    "불임 원인 - 여성 요인",        # nuniq=1 (전부 0)
    "PGD 시술 여부",               # 결측 99.1%, nuniq=1
    "PGS 시술 여부",               # 결측 99.2%, nuniq=1
    "난자 채취 경과일",             # 결측 22.4%, nuniq=1 (전부 0)
    "난자 해동 경과일",             # 결측 99.4%
]

# XGBoost 입력에서 제외할 컬럼
_DROP_COLS = [TARGET, "ID"] + _COUNT_COLS + _USELESS_COLS


# ── 헬퍼 ────────────────────────────────────────────────────

def _parse_count(s) -> float:
    """'N회' / '6회 이상' → float (row-wise)"""
    if pd.isna(s): return np.nan
    return float(str(s).replace("회 이상", "").replace("회", "").strip())


def _flag(series: pd.Series, keyword: str) -> pd.Series:
    """문자열 포함 여부 → int8 (row-wise)"""
    return series.fillna("").str.contains(keyword, regex=False).astype(np.int8)


# ── 메인 ────────────────────────────────────────────────────

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    row-wise 연산만 수행. train/test 동일하게 적용.
    집계 기반 피처(TE 등)는 Preprocessor.fit_transform()에서 처리.
    """
    df = df.copy()

    # ════════════════════════════════════════
    # A. 횟수 문자열 → 수치
    # ════════════════════════════════════════
    for col in _COUNT_COLS:
        if col in df.columns:
            df[f"{col}_n"] = df[col].map(_parse_count).astype(np.float32)

    # ════════════════════════════════════════
    # B. 나이 인코딩
    # ════════════════════════════════════════
    df["나이_ord"]      = df["시술 당시 나이"].map(_AGE_MAP).fillna(0).astype(np.int8)
    df["나이_unknown"]  = (df["시술 당시 나이"] == "알 수 없음").astype(np.int8)
    df["나이_고령"]      = (df["나이_ord"] >= 4).astype(np.int8)   # 40세+
    df["나이_젊음"]      = (df["나이_ord"] == 1).astype(np.int8)   # 34세-

    df["난자기증자_ord"] = df["난자 기증자 나이"].map(_DONOR_AGE_MAP).fillna(0).astype(np.int8)
    df["정자기증자_ord"] = df["정자 기증자 나이"].map(_DONOR_AGE_MAP).fillna(0).astype(np.int8)

    # ════════════════════════════════════════
    # C. 배아 생성 주요 이유 — 이진 분해
    #    (복수선택 문자열 → 각각 flag)
    #    신호: 현재시술용 27.4% / 기증+현재 38.0% / 저장only 0.09%
    # ════════════════════════════════════════
    reason = df["배아 생성 주요 이유"]
    has_current = _flag(reason, "현재 시술용")
    has_embryo  = _flag(reason, "배아 저장용")
    has_egg     = _flag(reason, "난자 저장용")
    has_donate  = _flag(reason, "기증용")
    is_missing  = reason.isna().astype(np.int8)

    df["이유_현재시술용"] = has_current                                    # 27.4% vs 4.4%
    df["이유_배아저장용"] = has_embryo
    df["이유_난자저장용"] = has_egg
    df["이유_기증용"]     = has_donate
    df["이유_결측"]       = is_missing                                     # DI 계열 12.9%

    # 핵심 조합
    df["이유_저장only"] = (                                                # 0.09%
        ((has_embryo == 1) | (has_egg == 1)) & (has_current == 0)
    ).astype(np.int8)
    df["이유_기증_현재"] = (                                               # 38.0%
        (has_donate == 1) & (has_current == 1)
    ).astype(np.int8)

    # 4단계 그룹 (임신율 순서 0→3)
    grp = pd.Series(0, index=df.index, dtype=np.int8)
    grp[is_missing == 1]                              = 1   # 12.9%
    grp[has_current == 1]                             = 2   # 27.4%
    grp[(has_donate == 1) & (has_current == 1)]       = 3   # 38.0%
    df["이유_그룹"] = grp

    # ════════════════════════════════════════
    # D. 특정 시술 유형 — 플래그 분해
    #    신호: BLASTOCYST 36%, IVF:IVF/ICSI:ICSI 1%, IUI 12.9%
    # ════════════════════════════════════════
    proc = df["특정 시술 유형"].fillna("Unknown")

    df["시술_IVF"]         = _flag(proc, "IVF")
    df["시술_ICSI"]        = _flag(proc, "ICSI")
    df["시술_BLASTOCYST"]  = _flag(proc, "BLASTOCYST")                    # 36~37%
    df["시술_AH"]          = _flag(proc, "AH")

    # IVF/ICSI 중복 패턴 (배아 저장용, 임신율 1%)
    df["시술_비정상"]    = proc.isin({"IVF:IVF", "ICSI:ICSI"}).astype(np.int8)

    # 인공수정 계열 (배아 피처 전체 NaN, 임신율 12.9%)
    df["시술_인공수정"]  = proc.isin({"IUI", "ICI", "IVI", "Generic DI"}).astype(np.int8)

    # IVF only / ICSI only / 혼합
    df["시술_IVF_only"]  = ((df["시술_IVF"]==1) & (df["시술_ICSI"]==0)).astype(np.int8)
    df["시술_ICSI_only"] = ((df["시술_ICSI"]==1) & (df["시술_IVF"]==0)).astype(np.int8)

    # 5단계 그룹 (임신율 순서)
    sg = pd.Series(2, index=df.index, dtype=np.int8)  # 기본: IVF/ICSI 일반
    sg[df["시술_비정상"] == 1]  = 0   # 1%
    sg[df["시술_인공수정"] == 1] = 1   # 12.9%
    sg[df["시술_BLASTOCYST"]==1] = 4   # 36%
    sg[(df["시술_IVF"]==1) & (df["시술_ICSI"]==1) & (df["시술_BLASTOCYST"]==0)] = 3
    df["시술_그룹"] = sg

    # ════════════════════════════════════════
    # E. 배아 이식 경과일
    #    신호: 5일 40.4%, 4일 34.4%, NaN 2.4%
    # ════════════════════════════════════════
    day = df["배아 이식 경과일"]
    df["이식경과일_결측"]  = day.isna().astype(np.int8)        # NaN = 이식 없음 2.4%
    df["이식경과일_배반포"] = (day >= 5).astype(np.int8)       # 40.4%
    df["이식경과일_4일"]   = (day == 4).astype(np.int8)        # 34.4%
    df["이식경과일_초기"]  = (day.isin([1, 2])).astype(np.int8) # 18.7~21.2%
    df["이식경과일_당일"]  = (day == 0).astype(np.int8)        # 25.1%

    # 5단계 구간 (임신율 순서)
    dc = pd.Series(0, index=df.index, dtype=np.int8)   # 0 = 결측
    dc[day.isin([0, 1, 2])] = 1   # 초기 (~21%)
    dc[day == 3]             = 2   # 표준 (25.9%)
    dc[day == 4]             = 3   # 중기 (34.4%)
    dc[day >= 5]             = 4   # 배반포 (40.4%)
    df["이식경과일_구간"] = dc

    # ════════════════════════════════════════
    # F. 이식 가능 여부 & 배아 수
    # ════════════════════════════════════════
    df["이식가능"]      = (df["이식된 배아 수"].fillna(0) > 0).astype(np.int8)
    df["이식배아_zero"] = (df["이식된 배아 수"].fillna(-1) == 0).astype(np.int8)
    df["이식배아_과다"] = (df["이식된 배아 수"].fillna(0) >= 3).astype(np.int8)  # 16.8%

    # 노이즈 케이스 통합 플래그
    df["노이즈_케이스"] = (
        (df["시술_비정상"] == 1) |
        (df["이유_저장only"] == 1) |
        (df["나이_unknown"] == 1) |
        (df["시술_인공수정"] == 1)
    ).astype(np.int8)

    # ════════════════════════════════════════
    # G. 배아·난자 수 구간화 (경계 고정)
    #    경계: 실제 임신율 변곡점 기준 하드코딩
    # ════════════════════════════════════════
    emb = df["총 생성 배아 수"].fillna(-1)
    eg  = pd.Series(0, index=df.index, dtype=np.int8)
    eg[emb.between(1,2)]  = 1  # 14.2%
    eg[emb.between(3,4)]  = 2  # 26.0%
    eg[emb.between(5,6)]  = 3  # 31.4%
    eg[emb.between(7,10)] = 4  # 34.9%
    eg[emb > 10]          = 5  # 34.5%
    df["배아수_구간"] = eg

    egg = df["수집된 신선 난자 수"].fillna(-1)
    ng  = pd.Series(0, index=df.index, dtype=np.int8)
    ng[egg.between(1,3)]   = 1   # 9.9%
    ng[egg.between(4,6)]   = 2   # 20.6%
    ng[egg.between(7,10)]  = 3   # 27.8%
    ng[egg.between(11,15)] = 4   # 32.9%
    ng[egg > 15]           = 5   # 31.1%
    df["난자수_구간"] = ng

    # ════════════════════════════════════════
    # H. 비율 피처 (row-wise)
    # ════════════════════════════════════════
    total_emb = df["총 생성 배아 수"].fillna(0) + 1
    mixed_egg = df["혼합된 난자 수"].fillna(0) + 1
    icsi_egg  = df["미세주입된 난자 수"].fillna(0) + 1

    df["이식률"]        = (df["이식된 배아 수"].fillna(0) / total_emb).astype(np.float32)
    df["냉동률"]        = (df["저장된 배아 수"].fillna(0) / total_emb).astype(np.float32)
    df["수정률_icsi"]   = (df["미세주입에서 생성된 배아 수"].fillna(0) / icsi_egg).astype(np.float32)
    df["수정률_일반"]   = (df["총 생성 배아 수"].fillna(0) / mixed_egg).astype(np.float32)
    df["배아_난자_비율"] = (df["총 생성 배아 수"].fillna(0) / (df["수집된 신선 난자 수"].fillna(0)+1)).astype(np.float32)
    df["기증정자_비율"] = (df["기증자 정자와 혼합된 난자 수"].fillna(0) / mixed_egg).astype(np.float32)

    # ════════════════════════════════════════
    # I. 교호작용 (row-wise)
    # ════════════════════════════════════════
    총시술 = df["총 시술 횟수_n"] if "총 시술 횟수_n" in df.columns \
             else df["총 시술 횟수"].map(_parse_count).fillna(0)

    df["단일_배반포"]   = ((df["단일 배아 이식 여부"].fillna(0)==1) &
                          (df["시술_BLASTOCYST"]==1)).astype(np.int8)   # 42.4%
    df["고령_다회시술"] = ((df["나이_고령"]==1) &
                          (총시술.fillna(0) > 5)).astype(np.int8)       # 14.4%
    df["나이_x_배아수"] = (df["나이_ord"] * df["배아수_구간"]).astype(np.int8)
    df["나이_x_시술수"] = (df["나이_ord"] * 총시술.fillna(0).clip(0,6)).astype(np.float32)

    # ════════════════════════════════════════
    # J. 불임 원인 조합
    # ════════════════════════════════════════
    df["원인_남성계열"] = (
        df["남성 주 불임 원인"].fillna(0) + df["남성 부 불임 원인"].fillna(0)
    ).clip(0,2).astype(np.int8)
    df["원인_여성계열"] = (
        df["여성 주 불임 원인"].fillna(0) + df["여성 부 불임 원인"].fillna(0)
    ).clip(0,2).astype(np.int8)
    df["원인_복합"] = (
        (df["남성 주 불임 원인"].fillna(0) +
         df["여성 주 불임 원인"].fillna(0) +
         df["부부 주 불임 원인"].fillna(0)) >= 2
    ).astype(np.int8)
    df["원인_남성만"] = (
        (df["불임 원인 - 남성 요인"] == 1) &
        (df["불임 원인 - 배란 장애"] == 0) &
        (df["불임 원인 - 난관 질환"] == 0) &
        (df["불임 원인 - 자궁내막증"] == 0)
    ).astype(np.int8)

    # ════════════════════════════════════════
    # K. 결측 패턴 피처
    # ════════════════════════════════════════
    df["해동경과일_결측"] = df["배아 해동 경과일"].isna().astype(np.int8)
    df["행결측수"] = df.isnull().sum(axis=1).astype(np.int16)

    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """XGBoost 입력 피처 목록 (제거 컬럼 제외)"""
    drop = [c for c in _DROP_COLS if c in df.columns]
    # 문자열 컬럼 제거 (Preprocessor에서 인코딩 후 대체됨)
    str_cols = [c for c in df.columns
                if str(df[c].dtype) in ("object", "string") and c not in drop]
    return [c for c in df.columns
            if c not in drop and c not in str_cols]