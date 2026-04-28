"""
feat_03_transfer_day.py — 원인 3: 배아 이식 경과일 신호 활용
==============================================================
문제:
  - 결측 17%를 단순 중앙값(5)으로 채우면 배반포 신호 희석
  - 결측 자체가 "이식 안 했음" 신호 (이유_저장용과 겹침)
  - 이식 경과일과 BLASTOCYST 시술의 교호작용이 핵심

이식 경과일별 임신율:
  0일 : 25.1%   1일 : 18.7%   2일 : 21.2%
  3일 : 25.9%   4일 : 34.4%   5일 : 40.4% ← 배반포
  6일 : 30.0%   7일 : 41.1% ← 배반포
  결측 : 이식 안 했거나 DI 케이스
"""

import numpy as np
import pandas as pd


def make_transfer_day_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns
    -------
    df with new columns:
        이식경과일_결측      : 배아 이식 경과일 NaN → 이식 안 함 신호
        이식경과일_배반포    : 5일 이상 (임신율 40.4%)
        이식경과일_중기      : 4일 (임신율 34.4%)
        이식경과일_초기      : 1~2일 (임신율 ~20%, 가장 낮음)
        이식경과일_당일      : 0일 (임신율 25.1%)
        이식경과일_구간      : 0~4 정수 구간 인코딩
                               0 = 결측, 1 = 0~2일(초기), 2 = 3일(표준), 3 = 4일, 4 = 5일+(배반포)
        시술_BLASTOCYST     : 특정 시술 유형에 BLASTOCYST 포함
        배반포_교호작용      : 이식경과일_배반포 & 시술_BLASTOCYST 동시 (임신율 40.8%)
        해동경과일_결측      : 배아 해동 경과일 NaN (84% 결측, 신선 배아 케이스)
    """
    df = df.copy()
    day  = df["배아 이식 경과일"]
    proc = df["특정 시술 유형"].fillna("")

    # ── 결측 플래그 (이식 안 함) ────────────────────────
    df["이식경과일_결측"] = day.isna().astype(np.int8)

    # ── 이식 시기 구분 ──────────────────────────────────
    df["이식경과일_배반포"] = (day >= 5).astype(np.int8)           # 임신율 40%
    df["이식경과일_중기"]   = (day == 4).astype(np.int8)           # 임신율 34%
    df["이식경과일_초기"]   = (day.isin([1, 2])).astype(np.int8)   # 임신율 20%
    df["이식경과일_당일"]   = (day == 0).astype(np.int8)           # 임신율 25%

    # ── 구간 인코딩 (ordinal) ───────────────────────────
    구간 = pd.Series(0, index=df.index, dtype=np.int8)  # 0 = 결측
    구간[day.isin([0, 1, 2])]  = 1   # 초기 (임신율 낮음)
    구간[day == 3]             = 2   # 표준 (임신율 중간)
    구간[day == 4]             = 3   # 중기 (임신율 높음)
    구간[day >= 5]             = 4   # 배반포 (임신율 최고)
    df["이식경과일_구간"] = 구간

    # ── BLASTOCYST 시술 여부 ─────────────────────────────
    df["시술_BLASTOCYST"] = proc.str.contains("BLASTOCYST", regex=False).astype(np.int8)

    # ── 교호작용: 배반포 이식 + BLASTOCYST 시술 ─────────
    df["배반포_교호작용"] = (
        (df["이식경과일_배반포"] == 1) & (df["시술_BLASTOCYST"] == 1)
    ).astype(np.int8)

    # ── 해동 경과일 결측 (신선 배아 케이스) ─────────────
    df["해동경과일_결측"] = df["배아 해동 경과일"].isna().astype(np.int8)

    return df


NEW_COLS = [
    "이식경과일_결측", "이식경과일_배반포", "이식경과일_중기",
    "이식경과일_초기", "이식경과일_당일", "이식경과일_구간",
    "시술_BLASTOCYST", "배반포_교호작용", "해동경과일_결측",
]


# ── 검증 ────────────────────────────────────────────────
if __name__ == "__main__":
    train = pd.read_csv("train.csv")
    df = make_transfer_day_features(train)
    TARGET = "임신 성공 여부"
    print("=== 배아 이식 경과일 피처 검증 ===")
    for col in NEW_COLS:
        g = df.groupby(col)[TARGET].agg(["mean", "count"])
        print(f"\n[{col}]")
        print(g.to_string())