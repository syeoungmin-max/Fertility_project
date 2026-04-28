"""
feat_02_reason.py — 배아 생성 주요 이유 이진 플래그 분해
===========================================================
문제:
  원본이 복수 선택 문자열 → CatBoost에 그대로 넣으면
  13가지 조합으로 흩어져 신호 손실

실제 데이터 기반 임신율:
  '현재 시술용'                      : 27.36%  ← 메인 케이스 (233,732건)
  '기증용, 현재 시술용'              : 37.98%  ← 기증 난자 + 현재 이식
  '배아 저장용, 현재 시술용'         : 26.51%  ← 저장+이식 혼합
  '기증용, 배아 저장용, 현재 시술용' : 35.00%
  '배아 저장용'                      :  0.09%  ← 사실상 이식 안 함
  '난자 저장용'                      :  0.00%
  '기증용'                           :  0.00%
  결측 (DI 계열)                     : 12.89%

핵심 신호:
  - 현재 시술용 포함 여부: 27.4% vs 2.0%  (가장 강한 이진 신호)
  - 저장용 포함 + 현재시술용 미포함: 0.03% (이식 없음 판별)
  - 기증용 + 현재 시술용 동시: 38.0% (최고 임신율)

Data Leakage 없음:
  - 모든 연산이 단일 행(row) 내에서의 문자열 포함 여부 판단
  - 집계(mean, groupby) 없음
"""

import numpy as np
import pandas as pd


def _flag(series: pd.Series, keyword: str) -> pd.Series:
    """단일 행 내 문자열 포함 여부 → int8 (row-wise, leakage 없음)"""
    return series.fillna("").str.contains(keyword, regex=False).astype(np.int8)


def make_reason_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    배아 생성 주요 이유 컬럼을 이진 플래그로 분해.
    원본 컬럼은 유지 (drop은 features.py에서 처리).

    New columns
    -----------
    이유_현재시술용     : '현재 시술용' 포함 → 임신율 27.4% vs 4.4%
    이유_배아저장용     : '배아 저장용' 포함 → 이식 안 할 가능성 높음
    이유_난자저장용     : '난자 저장용' 포함 → 임신율 0%
    이유_기증용         : '기증용' 포함
    이유_연구용         : '연구용' 포함
    이유_결측           : 결측 (DI 계열과 겹침) → 임신율 12.9%

    이유_저장only       : 저장용 포함 & 현재시술용 미포함 → 임신율 0.03%
    이유_기증_현재      : 기증용 & 현재시술용 동시 → 임신율 38.0%
    이유_그룹           : 4단계 ordinal 인코딩 (임신율 순서)
                          0 = 저장/기증only (임신율 ~0%)
                          1 = 결측/DI       (임신율 13%)
                          2 = 현재시술용    (임신율 27%)
                          3 = 기증+현재     (임신율 38%)
    """
    df = df.copy()
    reason = df["배아 생성 주요 이유"]

    # ── 키워드별 이진 플래그 (row-wise) ────────────────────
    has_current = _flag(reason, "현재 시술용")
    has_embryo  = _flag(reason, "배아 저장용")
    has_egg     = _flag(reason, "난자 저장용")
    has_donate  = _flag(reason, "기증용")
    has_research= _flag(reason, "연구용")
    is_missing  = reason.isna().astype(np.int8)

    df["이유_현재시술용"] = has_current
    df["이유_배아저장용"] = has_embryo
    df["이유_난자저장용"] = has_egg
    df["이유_기증용"]     = has_donate
    df["이유_연구용"]     = has_research
    df["이유_결측"]       = is_missing

    # ── 교호 파생 플래그 ────────────────────────────────────
    # 저장만 있고 현재시술 없음 → 임신율 0.03%
    df["이유_저장only"] = (
        ((has_embryo == 1) | (has_egg == 1)) &
        (has_current == 0)
    ).astype(np.int8)

    # 기증 + 현재시술 동시 → 임신율 38.0%
    df["이유_기증_현재"] = (
        (has_donate == 1) & (has_current == 1)
    ).astype(np.int8)

    # ── 4단계 그룹 인코딩 (임신율 순서) ────────────────────
    group = pd.Series(0, index=df.index, dtype=np.int8)   # 0: 저장only (~0%)
    group[is_missing == 1]                                 = 1  # 결측/DI (13%)
    group[has_current == 1]                                = 2  # 현재시술 (27%)
    group[(has_donate == 1) & (has_current == 1)]          = 3  # 기증+현재 (38%)
    df["이유_그룹"] = group

    return df


NEW_COLS = [
    "이유_현재시술용", "이유_배아저장용", "이유_난자저장용",
    "이유_기증용", "이유_연구용", "이유_결측",
    "이유_저장only", "이유_기증_현재", "이유_그룹",
]


# ── 검증 (단독 실행 시) ─────────────────────────────────────
if __name__ == "__main__":
    train  = pd.read_csv("train.csv")
    TARGET = "임신 성공 여부"
    df     = make_reason_features(train)

    print("=== 이유 플래그별 임신율 ===")
    for col in NEW_COLS:
        g = df.groupby(col)[TARGET].agg(["mean", "count"])
        print(f"\n[{col}]")
        print(g.rename(columns={"mean": "임신율", "count": "건수"}).to_string())