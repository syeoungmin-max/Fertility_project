"""
feat_01_noise.py — 시술 유형 분리 + 노이즈 케이스 플래그
===========================================================
핵심 전략:
  "인공수정(IUI/ICI/IVI) vs 시험관(IVF/ICSI) vs 비정상 패턴" 3분류

실제 데이터 기반 임신율:
  ICSI               : 27.3%  (122,368건)
  IVF                : 26.1%  ( 91,755건)
  Unknown            : 23.7%  ( 26,939건)
  ICSI / BLASTOCYST  : 35.7%  ( 배반포 이식)
  IVF  / BLASTOCYST  : 36.6%  ( 배반포 이식)
  ICSI:ICSI          :  1.0%  ← 비정상 패턴 (배아 저장용)
  IVF:IVF            :  1.0%  ← 비정상 패턴 (배아 저장용)
  IUI                : 12.9%  (인공수정 — 배아 피처 전체 NaN)
  ICI / IVI          : 13~14% (인공수정 계열)

분리 방법:
  1. IVF 계열 여부 (IVF 문자 포함)
  2. ICSI 계열 여부 (ICSI 문자 포함)
  3. 인공수정 계열 여부 (IUI/ICI/IVI/Generic DI)
  4. 배반포 이식 여부 (BLASTOCYST 문자 포함)
  5. 보조 부화 여부 (AH 문자 포함)
  6. 비정상 중복 패턴 (IVF:IVF, ICSI:ICSI — 임신율 1%)
  7. DI 계열 (배아 피처 전체 NaN)
  8. 나이 "알 수 없음" 플래그 (임신율 0%)

Data Leakage 없음:
  - 모든 연산이 단일 행(row) 내 문자열 포함 여부 / 값 비교
  - 집계 없음
"""

import numpy as np
import pandas as pd

# 비정상 중복 패턴 (임신율 ~1%, 이식 배아 0이 95%)
_NOISE_PROC = {"IVF:IVF", "ICSI:ICSI"}

# 인공수정 계열 (배아 관련 피처 전체 NaN)
_AI_PROC = {"IUI", "ICI", "IVI", "Generic DI"}


def _flag(series: pd.Series, keyword: str) -> pd.Series:
    """단일 행 내 문자열 포함 여부 → int8 (row-wise)"""
    return series.fillna("").str.contains(keyword, regex=False).astype(np.int8)


def make_noise_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    시술 유형 기반 분리 피처 + 노이즈 케이스 플래그 생성.

    New columns
    -----------
    시술_IVF            : 특정 시술 유형에 'IVF' 포함 (시험관 여부)
    시술_ICSI           : 특정 시술 유형에 'ICSI' 포함 (세포질내 정자주입)
    시술_IVF_only       : IVF 포함 & ICSI 미포함
    시술_ICSI_only      : ICSI 포함 & IVF 미포함
    시술_IVF_ICSI_혼합  : IVF & ICSI 동시 포함 (복합 시술)
    시술_BLASTOCYST     : 배반포 이식 여부 → 임신율 36~37%
    시술_AH             : 보조 부화 여부
    시술_인공수정        : IUI/ICI/IVI 등 인공수정 계열 → 임신율 13%
    시술_비정상패턴      : IVF:IVF / ICSI:ICSI → 임신율 1% (저장용 오분류)
    시술_유형_그룹       : 5단계 ordinal (임신율 순서)
                           0 = 비정상패턴 (1%)
                           1 = 인공수정   (13%)
                           2 = IVF/ICSI 일반 (24~27%)
                           3 = IVF/ICSI + 기타 혼합 (23%)
                           4 = BLASTOCYST 포함 (36~37%)

    나이_알수없음        : 시술 당시 나이 == '알 수 없음' → 임신율 0%
    이식가능             : 이식된 배아 수 > 0
    이식배아_zero        : 이식된 배아 수 == 0
    노이즈_이식불가      : 비정상패턴 | 저장only | 나이미상 통합 플래그
    """
    df   = df.copy()
    proc = df["특정 시술 유형"].fillna("Unknown")

    # ── 1. IVF / ICSI 계열 분리 (row-wise) ─────────────────
    has_ivf  = _flag(proc, "IVF")
    has_icsi = _flag(proc, "ICSI")

    df["시술_IVF"]           = has_ivf
    df["시술_ICSI"]          = has_icsi
    df["시술_IVF_only"]      = ((has_ivf == 1) & (has_icsi == 0)).astype(np.int8)
    df["시술_ICSI_only"]     = ((has_icsi == 1) & (has_ivf == 0)).astype(np.int8)
    df["시술_IVF_ICSI_혼합"] = ((has_ivf == 1) & (has_icsi == 1)).astype(np.int8)

    # ── 2. 배반포 / AH (row-wise) ───────────────────────────
    df["시술_BLASTOCYST"] = _flag(proc, "BLASTOCYST")   # 임신율 36~37%
    df["시술_AH"]         = _flag(proc, "AH")            # 보조 부화

    # ── 3. 인공수정 계열 (row-wise) ─────────────────────────
    df["시술_인공수정"] = proc.isin(_AI_PROC).astype(np.int8)

    # ── 4. 비정상 중복 패턴 (row-wise) ─────────────────────
    df["시술_비정상패턴"] = proc.isin(_NOISE_PROC).astype(np.int8)

    # ── 5. 시술 유형 5단계 그룹 (임신율 순서) ───────────────
    group = pd.Series(2, index=df.index, dtype=np.int8)   # 기본: IVF/ICSI 일반
    group[df["시술_비정상패턴"] == 1]  = 0   # 비정상 (1%)
    group[df["시술_인공수정"] == 1]    = 1   # 인공수정 (13%)
    group[df["시술_BLASTOCYST"] == 1]  = 4   # 배반포 (36~37%)
    # IVF/ICSI 혼합이지만 BLASTOCYST 아닌 경우 → 3
    group[
        (df["시술_IVF_ICSI_혼합"] == 1) &
        (df["시술_BLASTOCYST"] == 0)
    ] = 3
    df["시술_유형_그룹"] = group

    # ── 6. 나이 "알 수 없음" 플래그 (row-wise) ──────────────
    df["나이_알수없음"] = (df["시술 당시 나이"] == "알 수 없음").astype(np.int8)

    # ── 7. 이식 가능 여부 (row-wise) ────────────────────────
    df["이식가능"]      = (df["이식된 배아 수"].fillna(0) > 0).astype(np.int8)
    df["이식배아_zero"] = (df["이식된 배아 수"].fillna(-1) == 0).astype(np.int8)

    # ── 8. 통합 노이즈 플래그 ───────────────────────────────
    # 비정상패턴 | 인공수정 | 나이미상 중 하나라도 해당
    df["노이즈_이식불가"] = (
        (df["시술_비정상패턴"] == 1) |
        (df["시술_인공수정"]   == 1) |
        (df["나이_알수없음"]   == 1)
    ).astype(np.int8)

    return df


NEW_COLS = [
    "시술_IVF", "시술_ICSI",
    "시술_IVF_only", "시술_ICSI_only", "시술_IVF_ICSI_혼합",
    "시술_BLASTOCYST", "시술_AH",
    "시술_인공수정", "시술_비정상패턴", "시술_유형_그룹",
    "나이_알수없음", "이식가능", "이식배아_zero", "노이즈_이식불가",
]


# ── 검증 (단독 실행 시) ─────────────────────────────────────
if __name__ == "__main__":
    train  = pd.read_csv("train.csv")
    TARGET = "임신 성공 여부"
    df     = make_noise_features(train)

    print("=== 시술 유형 분리 피처 임신율 검증 ===")
    for col in NEW_COLS:
        g = df.groupby(col)[TARGET].agg(["mean", "count"])
        print(f"\n[{col}]")
        print(g.rename(columns={"mean": "임신율", "count": "건수"}).to_string())