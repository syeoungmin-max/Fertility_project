"""
feat_01_noise.py — 원인 1: 이식 불가 / 노이즈 케이스 분리
=============================================================
문제:
  - IVF:IVF / ICSI:ICSI  : 임신율 1.0%,  이식 배아 0인 비율 95.5%
  - 저장용 케이스          : 임신율 0.3%,  이식 배아 0인 비율 99.2%
  - 나이 "알 수 없음"      : 임신율 0.0%,  329건
  - DI 계열 (IUI/ICI 등)  : 임신율 12.9%, 배아 관련 피처 전체 NaN
  → 이들을 하나의 범주로 묶지 않고 각각 플래그로 명시해
    모델이 별도 패턴으로 학습하게 함
"""

import numpy as np
import pandas as pd

# 이식 불가 시술 유형 (임신율 ~1%)
_DUP_PROC   = {"IVF:IVF", "ICSI:ICSI"}

# DI 계열 (배아 관련 피처 전체 NaN, 임신율 13%)
_DI_PROC    = {"IUI", "ICI", "IVI", "Generic DI"}


def make_noise_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns
    -------
    df with new columns:
        노이즈_중복시술    : IVF:IVF / ICSI:ICSI 케이스 (임신율 1%)
        노이즈_저장용      : 배아 생성 주요 이유에 "저장용" 포함하고 현재시술 미포함
        노이즈_나이미상    : 시술 당시 나이 "알 수 없음" (임신율 0%)
        노이즈_DI계열     : DI 계열 시술 (배아 피처 전체 NaN, 임신율 13%)
        노이즈_이식불가    : 위 4가지 중 하나라도 해당하는 통합 플래그
        이식가능           : 이식된 배아 수 > 0
        이식배아_zero      : 이식된 배아 수 == 0 (명시적)
    """
    df = df.copy()
    proc   = df["특정 시술 유형"].fillna("Unknown")
    reason = df["배아 생성 주요 이유"].fillna("")

    # ── 개별 플래그 ─────────────────────────────────────
    df["노이즈_중복시술"] = proc.isin(_DUP_PROC).astype(np.int8)

    # 저장용 + 현재시술용 미포함 → 사실상 이식 안 함
    df["노이즈_저장용"] = (
        reason.str.contains("저장용", regex=False) &
        ~reason.str.contains("현재 시술용", regex=False)
    ).astype(np.int8)

    df["노이즈_나이미상"] = (df["시술 당시 나이"] == "알 수 없음").astype(np.int8)
    df["노이즈_DI계열"]  = proc.isin(_DI_PROC).astype(np.int8)

    # ── 통합 플래그 ─────────────────────────────────────
    df["노이즈_이식불가"] = (
        (df["노이즈_중복시술"] == 1) |
        (df["노이즈_저장용"]   == 1) |
        (df["노이즈_나이미상"] == 1) |
        (df["노이즈_DI계열"]   == 1)
    ).astype(np.int8)

    # ── 이식 가능 여부 ───────────────────────────────────
    df["이식가능"]     = (df["이식된 배아 수"].fillna(0) > 0).astype(np.int8)
    df["이식배아_zero"] = (df["이식된 배아 수"].fillna(-1) == 0).astype(np.int8)

    return df


NEW_COLS = [
    "노이즈_중복시술", "노이즈_저장용", "노이즈_나이미상",
    "노이즈_DI계열",  "노이즈_이식불가",
    "이식가능", "이식배아_zero",
]


# ── 검증 ────────────────────────────────────────────────
if __name__ == "__main__":
    train = pd.read_csv("train.csv")
    df = make_noise_features(train)
    TARGET = "임신 성공 여부"
    print("=== 노이즈 플래그 검증 ===")
    for col in NEW_COLS:
        g = df.groupby(col)[TARGET].agg(["mean", "count"])
        print(f"\n[{col}]")
        print(g.to_string())