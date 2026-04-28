"""
feat_02_reason.py — 원인 2: 배아 생성 주요 이유 복수선택 분해
================================================================
문제:
  - 원본이 복수 선택 문자열 (예: "기증용, 현재 시술용")
  - CatBoost에 문자열 그대로 넣으면 조합 13가지가 희박하게 퍼져 신호 손실
  - "현재 시술용" 포함 여부만으로 임신율 27.5% vs 4.4%
  - "저장용" 포함 여부만으로 임신율 0.3% vs 27.0%

핵심 조합별 임신율:
  현재 시술용 (단독)          : 27.4%  ← 메인 케이스
  기증용 + 현재 시술용         : 38.0%  ← 기증 난자 + 이식
  배아 저장용 (단독)           :  0.1%  ← 이식 안 함
  난자 저장용 (단독)           :  0.0%  ← 이식 안 함
  결측 (DI 계열)              : 12.9%
"""

import numpy as np
import pandas as pd


def _contains(series: pd.Series, keyword: str) -> pd.Series:
    return series.fillna("").str.contains(keyword, regex=False).astype(np.int8)


def make_reason_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns
    -------
    df with new columns:
        이유_현재시술용   : "현재 시술용" 포함 (임신율 27.5% vs 4.4%)
        이유_저장용_only  : 저장용 포함 & 현재시술용 미포함 (임신율 0.3%)
        이유_저장용_포함  : 저장용 포함 여부 (현재시술용과 같이 있어도 포함)
        이유_기증용       : "기증용" 포함 (난자 기증 케이스, 임신율 28.4%)
        이유_기증_현재    : 기증용 + 현재시술용 동시 (임신율 38.0%)
        이유_결측         : 배아 생성 주요 이유 결측 (DI 계열과 겹침)
        이유_그룹         : 4개 그룹으로 정수 인코딩
                            0 = 저장/기증only (임신율 ~0%)
                            1 = DI/결측       (임신율 13%)
                            2 = 현재시술용    (임신율 27%)
                            3 = 기증+현재     (임신율 38%)
    """
    df = df.copy()
    reason = df["배아 생성 주요 이유"].fillna("")

    has_current = _contains(reason, "현재 시술용")
    has_store   = _contains(reason, "저장용")
    has_donate  = _contains(reason, "기증용")
    is_missing  = df["배아 생성 주요 이유"].isna().astype(np.int8)

    df["이유_현재시술용"]  = has_current
    df["이유_저장용_only"] = ((has_store == 1) & (has_current == 0)).astype(np.int8)
    df["이유_저장용_포함"] = has_store
    df["이유_기증용"]      = has_donate
    df["이유_기증_현재"]   = ((has_donate == 1) & (has_current == 1)).astype(np.int8)
    df["이유_결측"]        = is_missing

    # 4-그룹 인코딩 (임신율 순서)
    group = pd.Series(0, index=df.index, dtype=np.int8)        # 기본: 저장/기증only
    group[is_missing == 1]                              = 1     # DI/결측
    group[has_current == 1]                             = 2     # 현재 시술용
    group[(has_donate == 1) & (has_current == 1)]       = 3     # 기증+현재
    df["이유_그룹"] = group

    return df


NEW_COLS = [
    "이유_현재시술용", "이유_저장용_only", "이유_저장용_포함",
    "이유_기증용", "이유_기증_현재", "이유_결측", "이유_그룹",
]


# ── 검증 ────────────────────────────────────────────────
if __name__ == "__main__":
    train = pd.read_csv("train.csv")
    df = make_reason_features(train)
    TARGET = "임신 성공 여부"
    print("=== 배아 생성 주요 이유 플래그 검증 ===")
    for col in NEW_COLS:
        g = df.groupby(col)[TARGET].agg(["mean", "count"])
        print(f"\n[{col}]")
        print(g.to_string())