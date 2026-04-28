"""
feat_05_interaction.py — 교호작용 · 구간화 피처
=================================================
데이터 기반 신호:

  총 생성 배아 수 구간:
    0개: 17.2%  1-2개: 14.2%  3-4개: 26.0%
    5-6개: 31.4%  7-10개: 34.9%  11+개: 34.5%  → 단조 증가

  수집된 신선 난자 수 구간:
    0개: 24.0%  1-3개: 9.9%  4-6개: 20.6%
    7-10개: 27.8%  11-15개: 32.9%  16+개: 31.1%  → 단조 증가

  이식 배아 3개 이상: 16.8%  vs  2개 이하: 26.2%  → 과다 이식 부정 신호
  단일배아 × 배반포:  42.4%  vs  기타: 25.8%        → 최고 품질 교호작용
  고령 × 다회 시술:  14.4%  vs  기타: 26.1%         → 누적 실패 패턴

Data Leakage 없음:
  - 모든 연산이 단일 행(row) 내 산술/비교 연산
  - pd.cut 구간 경계는 train 분포를 보고 사전 고정 (하드코딩)
    → test에 그대로 적용해도 train 통계 참조 없음
  - 집계(groupby, mean, merge) 없음
"""

import numpy as np
import pandas as pd


def make_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    교호작용 및 구간화 피처 생성.
    모든 연산은 단일 행(row) 내에서만 수행.

    New columns
    -----------
    배아수_구간      : 총 생성 배아 수 6단계 구간 (0→5, 임신율 단조 증가)
    난자수_구간      : 수집된 신선 난자 수 6단계 구간 (0→5)
    이식배아_과다    : 이식된 배아 수 >= 3 → 임신율 16.8% (과다이식 부정 신호)
    단일_배반포      : 단일 배아 이식 & BLASTOCYST 동시 → 임신율 42.4%
    고령_다회시술    : 나이_고령 & 총시술횟수 > 5 → 임신율 14.4%
    배아_난자_비율   : 총 생성 배아 수 / (수집된 신선 난자 수 + 1)
                       → 수정 효율 (row-wise 연산)
    이식_생성_비율   : 이식된 배아 수 / (총 생성 배아 수 + 1)
                       → 이식 선택 비율 (row-wise 연산)
    """
    df = df.copy()

    # ── 총 생성 배아 수 구간 (경계 고정 — train 분포 기반) ─
    # 경계값은 분석으로 확인된 의미있는 cut-point를 하드코딩
    # → test에 동일하게 적용해도 train 통계 참조 없음
    배아수 = df["총 생성 배아 수"].fillna(-1)
    배아구간 = pd.Series(0, index=df.index, dtype=np.int8)
    배아구간[배아수.between(1, 2)]   = 1
    배아구간[배아수.between(3, 4)]   = 2
    배아구간[배아수.between(5, 6)]   = 3
    배아구간[배아수.between(7, 10)]  = 4
    배아구간[배아수 > 10]            = 5
    df["배아수_구간"] = 배아구간

    # ── 수집된 신선 난자 수 구간 ────────────────────────────
    난자수 = df["수집된 신선 난자 수"].fillna(-1)
    난자구간 = pd.Series(0, index=df.index, dtype=np.int8)
    난자구간[난자수.between(1, 3)]   = 1
    난자구간[난자수.between(4, 6)]   = 2
    난자구간[난자수.between(7, 10)]  = 3
    난자구간[난자수.between(11, 15)] = 4
    난자구간[난자수 > 15]            = 5
    df["난자수_구간"] = 난자구간

    # ── 이식 배아 과다 플래그 ───────────────────────────────
    # 3개 이상 이식 시 임신율 16.8% (1-2개 26.2% 대비 급락)
    df["이식배아_과다"] = (
        df["이식된 배아 수"].fillna(0) >= 3
    ).astype(np.int8)

    # ── 단일배아 × 배반포 교호작용 ──────────────────────────
    # 단일 배아 + BLASTOCYST 동시 → 최고 품질 이식 (임신율 42.4%)
    단일 = df["단일 배아 이식 여부"].fillna(0)
    블라 = df["시술_BLASTOCYST"] if "시술_BLASTOCYST" in df.columns \
           else df["특정 시술 유형"].fillna("").str.contains("BLASTOCYST", regex=False).astype(int)
    df["단일_배반포"] = ((단일 == 1) & (블라 == 1)).astype(np.int8)

    # ── 고령 × 다회 시술 교호작용 ───────────────────────────
    # 40세 이상 & 총 시술 5회 초과 → 임신율 14.4%
    고령 = df["나이_고령"] if "나이_고령" in df.columns \
           else (df["나이_ord"] >= 4).astype(int)
    시술수 = df["총 시술 횟수_num"] if "총 시술 횟수_num" in df.columns \
             else df["총 시술 횟수"].fillna("0회").str.replace("회 이상","").str.replace("회","").astype(float)
    df["고령_다회시술"] = ((고령 == 1) & (시술수.fillna(0) > 5)).astype(np.int8)

    # ── 배아/난자 효율 비율 (row-wise) ──────────────────────
    df["배아_난자_비율"] = (
        df["총 생성 배아 수"].fillna(0) /
        (df["수집된 신선 난자 수"].fillna(0) + 1)
    ).astype(np.float32)

    df["이식_생성_비율"] = (
        df["이식된 배아 수"].fillna(0) /
        (df["총 생성 배아 수"].fillna(0) + 1)
    ).astype(np.float32)

    return df


NEW_COLS = [
    "배아수_구간", "난자수_구간",
    "이식배아_과다", "단일_배반포", "고령_다회시술",
    "배아_난자_비율", "이식_생성_비율",
]


# ── 검증 (단독 실행 시) ─────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from features import make_features
    train  = pd.read_csv("train.csv")
    TARGET = "임신 성공 여부"

    df = make_features(train)
    df = make_interaction_features(df)

    print("=== 교호작용 피처 임신율 검증 ===")
    for col in ["배아수_구간", "난자수_구간", "이식배아_과다",
                "단일_배반포", "고령_다회시술"]:
        g = df.groupby(col)[TARGET].agg(["mean","count"])
        g.columns = ["임신율","건수"]
        print(f"\n[{col}]")
        print(g.to_string())