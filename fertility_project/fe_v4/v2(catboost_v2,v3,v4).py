"""
4-Group Feature Importance Pipeline
====================================
그룹 구분:
  A. 배아 이식 과정   - 시술의 핵심 프로세스 지표
  B. 난자·정자·수정  - 생식세포 관련 임상 지표
  C. 환자 특성·임상  - 환자 프로파일·이력 지표
  D. 불임 원인·기타  - 보조 진단 및 데이터 품질 지표
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 0. 그룹 정의
# ─────────────────────────────────────────────

GROUP_A_EMBRYO_TRANSFER = [
    "이식된 배아 수",
    "이식된_배아_수_zero",
    "proc_x_transfer_missing",
    "transfer_rate",
    "배아 이식 경과일",
    "배아 이식 경과일_missing",
    "embryo_transfer_days_missing",
    "저장된 배아 수",
    "총 생성 배아 수",
    "freeze_rate",
    "동결 배아 사용 여부",
    "신선 배아 사용 여부",
    "단일 배아 이식 여부",
    "배아 해동 경과일",
    "배아 해동 경과일_missing",
    "해동된 배아 수",
    "미세주입 배아 이식 수",
    "미세주입에서 생성된 배아 수",
    "미세주입 후 저장된 배아 수",
    "기증 배아 사용 여부",
]

GROUP_B_EGG_SPERM = [
    "수집된 신선 난자 수",
    "난자 출처",
    "난자 혼합 경과일",
    "난자 채취 경과일",
    "fertilization_rate",
    "정자 출처",
    "혼합된 난자 수",
    "미세주입된 난자 수",
    "파트너 정자와 혼합된 난자 수",
    "기증자 정자와 혼합된 난자 수",
    "저장된 신선 난자 수",
    "해동 난자 수",
    "난자 해동 경과일",
    "정자 기증자 나이",
    "난자 기증자 나이",
    "is_old_donor",
    "proc_x_thaw_missing",
    "embryo_thaw_days_missing",
]

GROUP_C_PATIENT_CLINICAL = [
    "시술 당시 나이",
    "시술 당시 나이_ord",
    "age_x_egg_source",
    "배란 유도 유형",
    "배란 자극 여부",
    "시술 시기 코드",
    "시술 유형",
    "특정 시술 유형",
    "배아 생성 주요 이유",
    "대리모 여부",
    "IVF 시술 횟수",
    "IVF 시술 횟수_num",
    "IVF 임신 횟수",
    "IVF 임신 횟수_num",
    "IVF 출산 횟수",
    "IVF 출산 횟수_num",
    "DI 시술 횟수",
    "DI 시술 횟수_num",
    "DI 임신 횟수",
    "DI 임신 횟수_num",
    "DI 출산 횟수",
    "DI 출산 횟수_num",
    "총 임신 횟수",
    "총 임신 횟수_num",
    "총 출산 횟수",
    "총 출산 횟수_num",
    "총 시술 횟수",
    "총 시술 횟수_num",
    "클리닉 내 총 시술 횟수",
    "클리닉 내 총 시술 횟수_num",
    "임신 시도 또는 마지막 임신 경과 연수",
    "임신 시도 또는 마지막 임신 경과 연수_missing",
    "proc_IVF",
    "proc_ICSI",
    "proc_IUI",
    "proc_BLASTOCYST",
    "proc_AH",
    "proc_UNKNOWN",
    "overall_success_rate",
    "live_birth_rate",
    "grp_A_te", "grp_A_std", "grp_A_count",
    "grp_B_te", "grp_B_std", "grp_B_count",
    "grp_C_te", "grp_C_std", "grp_C_count",
    "grp_D_te", "grp_D_std", "grp_D_count",
    "grp_E_te", "grp_E_std", "grp_E_count",
]

GROUP_D_INFERTILITY_ETC = [
    "불임 원인 - 남성 요인",
    "불임 원인 - 여성 요인",
    "불임 원인 - 난관 질환",
    "불임 원인 - 배란 장애",
    "불임 원인 - 자궁내막증",
    "불임 원인 - 자궁경부 문제",
    "불임 원인 - 정자 농도",
    "불임 원인 - 정자 운동성",
    "불임 원인 - 정자 형태",
    "불임 원인 - 정자 면역학적 요인",
    "불명확 불임 원인",
    "남성 주 불임 원인",
    "남성 부 불임 원인",
    "여성 주 불임 원인",
    "여성 부 불임 원인",
    "부부 주 불임 원인",
    "부부 부 불임 원인",
    "착상 전 유전 진단 사용 여부",
    "착상 전 유전 검사 사용 여부",
    "PGS 시술 여부",
    "PGD 시술 여부",
    "pgs_missing",
    "pgd_missing",
    "genetic_all_missing_flag",
    "genetic_missing_group_flag",
    "ivf_di_x_genetic_missing",
    "row_missing_count",
    "high_missing_count",
    "representative_missing_group_flag",
]

GROUP_MAP = {
    "A_배아이식": GROUP_A_EMBRYO_TRANSFER,
    "B_난자정자": GROUP_B_EGG_SPERM,
    "C_환자임상": GROUP_C_PATIENT_CLINICAL,
    "D_불임원인": GROUP_D_INFERTILITY_ETC,
}

ALL_FEATURES = (
    GROUP_A_EMBRYO_TRANSFER
    + GROUP_B_EGG_SPERM
    + GROUP_C_PATIENT_CLINICAL
    + GROUP_D_INFERTILITY_ETC
)


# ─────────────────────────────────────────────
# 1. 데이터 로드 & 전처리
# ─────────────────────────────────────────────

def load_and_prepare(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, list, list]:
    """
    데이터프레임에서 4개 그룹 피처만 선택하고
    카테고리 컬럼 목록을 반환합니다.

    Parameters
    ----------
    df         : 원본 데이터프레임
    target_col : 예측 대상 컬럼명

    Returns
    -------
    X          : 피처 데이터프레임
    cat_cols   : 카테고리형 컬럼 목록
    num_cols   : 수치형 컬럼 목록
    """
    available = [c for c in ALL_FEATURES if c in df.columns]
    missing   = [c for c in ALL_FEATURES if c not in df.columns]

    if missing:
        print(f"[경고] 데이터에 없는 피처 {len(missing)}개 스킵: {missing[:5]} ...")

    X = df[available].copy()
    y = df[target_col].copy()

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    # 수치형 결측 중앙값 대체
    X[num_cols] = X[num_cols].fillna(X[num_cols].median())
    # 범주형 결측 'Unknown' 대체
    X[cat_cols] = X[cat_cols].fillna("Unknown")

    print(f"[데이터] 피처 {len(available)}개 | 카테고리 {len(cat_cols)}개 | 수치 {len(num_cols)}개")
    print(f"[데이터] 샘플 수: {len(X):,} | 타깃 비율: {y.mean():.3f}")
    return X, y, cat_cols, num_cols


# ─────────────────────────────────────────────
# 2. 그룹별 피처 필터링 유틸
# ─────────────────────────────────────────────

def get_group_features(df: pd.DataFrame, group: str) -> list:
    """
    지정한 그룹에 속하는 피처 중 df에 실제 존재하는 것만 반환.

    Parameters
    ----------
    df    : 데이터프레임
    group : 'A_배아이식' | 'B_난자정자' | 'C_환자임상' | 'D_불임원인'
    """
    if group not in GROUP_MAP:
        raise ValueError(f"group은 {list(GROUP_MAP.keys())} 중 하나여야 합니다.")
    return [f for f in GROUP_MAP[group] if f in df.columns]


def summarize_groups(df: pd.DataFrame) -> pd.DataFrame:
    """각 그룹별 피처 개수 및 데이터 존재 여부를 요약."""
    rows = []
    for name, feats in GROUP_MAP.items():
        present = [f for f in feats if f in df.columns]
        rows.append({
            "그룹": name,
            "전체 피처": len(feats),
            "데이터 존재": len(present),
            "누락": len(feats) - len(present),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 3. 그룹별 CatBoost 모델 학습
# ─────────────────────────────────────────────

def train_group_model(
    X: pd.DataFrame,
    y: pd.Series,
    group: str,
    cat_cols: list,
    n_splits: int = 5,
    catboost_params: dict = None,
) -> dict:
    """
    단일 그룹 피처만 사용해 CatBoost를 Cross-Validation으로 학습.

    Parameters
    ----------
    X             : 전체 피처 데이터프레임
    y             : 타깃 시리즈
    group         : 그룹명
    cat_cols      : 전체 카테고리 컬럼 목록
    n_splits      : KFold 수
    catboost_params : CatBoost 하이퍼파라미터 (None이면 기본값 사용)

    Returns
    -------
    dict : { 'group', 'auc_scores', 'mean_auc', 'std_auc', 'models', 'features' }
    """
    feats = get_group_features(X, group)
    if not feats:
        print(f"[{group}] 사용 가능한 피처 없음 — 스킵")
        return None

    X_g = X[feats].copy()
    cat_g = [c for c in cat_cols if c in feats]

    default_params = dict(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=False,
        early_stopping_rounds=50,
    )
    if catboost_params:
        default_params.update(catboost_params)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    auc_scores, models = [], []

    print(f"\n[{group}] 피처 {len(feats)}개 | {n_splits}-Fold CV 시작")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_g, y), 1):
        X_tr, X_va = X_g.iloc[tr_idx], X_g.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        tr_pool = Pool(X_tr, y_tr, cat_features=cat_g)
        va_pool = Pool(X_va, y_va, cat_features=cat_g)

        model = CatBoostClassifier(**default_params)
        model.fit(tr_pool, eval_set=va_pool)

        preds = model.predict_proba(X_va)[:, 1]
        auc = roc_auc_score(y_va, preds)
        auc_scores.append(auc)
        models.append(model)
        print(f"  Fold {fold}: AUC = {auc:.4f}")

    mean_auc = np.mean(auc_scores)
    std_auc  = np.std(auc_scores)
    print(f"  → 평균 AUC: {mean_auc:.4f} ± {std_auc:.4f}")

    return {
        "group":      group,
        "auc_scores": auc_scores,
        "mean_auc":   mean_auc,
        "std_auc":    std_auc,
        "models":     models,
        "features":   feats,
    }


def train_all_groups(
    X: pd.DataFrame,
    y: pd.Series,
    cat_cols: list,
    n_splits: int = 5,
    catboost_params: dict = None,
) -> dict:
    """4개 그룹 전체를 순서대로 학습하고 결과 딕셔너리 반환."""
    results = {}
    for group in GROUP_MAP:
        res = train_group_model(X, y, group, cat_cols, n_splits, catboost_params)
        if res:
            results[group] = res
    return results


# ─────────────────────────────────────────────
# 4. 전체 통합 모델 (4그룹 피처 합산)
# ─────────────────────────────────────────────

def train_full_model(
    X: pd.DataFrame,
    y: pd.Series,
    cat_cols: list,
    n_splits: int = 5,
    catboost_params: dict = None,
) -> dict:
    """4개 그룹 피처를 모두 합쳐 통합 CatBoost 모델 학습."""
    return train_group_model(X, y, "A_배아이식", cat_cols, n_splits, catboost_params,)


# (실제 통합 모델은 all_features를 쓰므로 별도로 정의)
def train_combined_model(
    X: pd.DataFrame,
    y: pd.Series,
    cat_cols: list,
    n_splits: int = 5,
    catboost_params: dict = None,
) -> dict:
    """전체 피처(4그룹 합산)로 CatBoost 학습."""
    available = [c for c in ALL_FEATURES if c in X.columns]
    cat_g = [c for c in cat_cols if c in available]
    X_all = X[available].copy()

    default_params = dict(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=False,
        early_stopping_rounds=50,
    )
    if catboost_params:
        default_params.update(catboost_params)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    auc_scores, models = [], []

    print(f"\n[통합모델] 전체 피처 {len(available)}개 | {n_splits}-Fold CV 시작")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y), 1):
        X_tr, X_va = X_all.iloc[tr_idx], X_all.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        tr_pool = Pool(X_tr, y_tr, cat_features=cat_g)
        va_pool = Pool(X_va, y_va, cat_features=cat_g)

        model = CatBoostClassifier(**default_params)
        model.fit(tr_pool, eval_set=va_pool)

        preds = model.predict_proba(X_va)[:, 1]
        auc = roc_auc_score(y_va, preds)
        auc_scores.append(auc)
        models.append(model)
        print(f"  Fold {fold}: AUC = {auc:.4f}")

    mean_auc = np.mean(auc_scores)
    std_auc  = np.std(auc_scores)
    print(f"  → 평균 AUC: {mean_auc:.4f} ± {std_auc:.4f}")

    return {
        "group":      "통합모델",
        "auc_scores": auc_scores,
        "mean_auc":   mean_auc,
        "std_auc":    std_auc,
        "models":     models,
        "features":   available,
    }


# ─────────────────────────────────────────────
# 5. 결과 비교 및 시각화
# ─────────────────────────────────────────────

GROUP_COLORS = {
    "A_배아이식": "#378ADD",
    "B_난자정자": "#1D9E75",
    "C_환자임상": "#D85A30",
    "D_불임원인": "#7F77DD",
    "통합모델":   "#888780",
}

def plot_group_comparison(results: dict, save_path: str = None):
    """그룹별 AUC 박스플롯 비교."""
    fig, ax = plt.subplots(figsize=(10, 5))

    labels, data, colors = [], [], []
    for name, res in results.items():
        labels.append(f"{name}\n(μ={res['mean_auc']:.3f})")
        data.append(res["auc_scores"])
        colors.append(GROUP_COLORS.get(name, "#888780"))

    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color="white", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("AUC", fontsize=11)
    ax.set_title("그룹별 CatBoost CV AUC 비교", fontsize=13, fontweight="bold")
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[저장] {save_path}")
    plt.show()


def plot_feature_importance_by_group(results: dict, top_n: int = 10, save_path: str = None):
    """각 그룹의 best fold 모델에서 feature importance 시각화."""
    n_groups = len(results)
    fig, axes = plt.subplots(1, n_groups, figsize=(5 * n_groups, 6))
    if n_groups == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        best_fold = int(np.argmax(res["auc_scores"]))
        model = res["models"][best_fold]
        feats = res["features"]

        imp = model.get_feature_importance()
        fi  = pd.Series(imp, index=feats).sort_values(ascending=True).tail(top_n)

        color = GROUP_COLORS.get(name, "#888780")
        ax.barh(fi.index, fi.values, color=color, alpha=0.85)
        ax.set_title(f"{name}\n(Best Fold AUC={res['auc_scores'][best_fold]:.3f})",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("Importance", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

    plt.suptitle("그룹별 Feature Importance (Top 10)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[저장] {save_path}")
    plt.show()


def print_summary(results: dict):
    """AUC 요약 테이블 출력."""
    print("\n" + "="*55)
    print(f"{'그룹':<18} {'Mean AUC':>10} {'Std AUC':>10} {'Folds':>8}")
    print("="*55)
    for name, res in results.items():
        print(f"{name:<18} {res['mean_auc']:>10.4f} {res['std_auc']:>10.4f} {len(res['auc_scores']):>8}")
    print("="*55)


# ─────────────────────────────────────────────
# 6. 메인 실행 예시
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # ── 데이터 로드 (경로를 실제 파일로 변경하세요) ──────────────
    # df = pd.read_csv("your_data.csv")
    # TARGET = "임신 성공 여부"   # 예측 대상 컬럼명

    # 아래는 더미 데이터로 동작 확인용 예시입니다
    np.random.seed(42)
    n = 3000
    dummy = {feat: np.random.randn(n) for feat in ALL_FEATURES[:60]}
    dummy["임신 성공 여부"] = np.random.randint(0, 2, n)
    df = pd.DataFrame(dummy)
    TARGET = "임신 성공 여부"
    # ────────────────────────────────────────────────────────────

    # 1) 그룹 요약
    print(summarize_groups(df))

    # 2) 데이터 준비
    X, y, cat_cols, num_cols = load_and_prepare(df, TARGET)

    # 3) 그룹별 모델 학습
    group_results = train_all_groups(X, y, cat_cols, n_splits=5)

    # 4) 통합 모델 학습
    combined_result = train_combined_model(X, y, cat_cols, n_splits=5)
    all_results = {**group_results, "통합모델": combined_result}

    # 5) 결과 출력 및 시각화
    print_summary(all_results)
    plot_group_comparison(all_results, save_path="group_auc_comparison.png")
    plot_feature_importance_by_group(group_results, top_n=10,
                                     save_path="group_feature_importance.png")