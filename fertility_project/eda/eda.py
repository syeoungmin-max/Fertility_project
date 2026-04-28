import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

train = pd.read_csv("train.csv")

TARGET = "임신 성공 여부"

print("=" * 60)
print("1. 데이터 기본 정보")
print("=" * 60)
print(f"행: {train.shape[0]}, 열: {train.shape[1]}")
print(f"\n타겟 분포:")
print(train[TARGET].value_counts())
print(f"임신 성공률: {train[TARGET].mean():.2%}")

# ─────────────────────────────────────────
# 2. 결측치 분석
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("2. 결측치 비율 상위 20개")
print("=" * 60)
missing = (train.isnull().sum() / len(train) * 100).sort_values(ascending=False)
print(missing[missing > 0].head(20).round(2).to_string())

plt.figure(figsize=(12, 6))
missing_top = missing[missing > 0].head(20)
sns.barplot(x=missing_top.values, y=missing_top.index)
plt.title("결측치 비율 상위 20개 컬럼")
plt.xlabel("결측치 비율 (%)")
plt.tight_layout()
plt.savefig("eda/missing_values.png", dpi=150)
plt.close()
print("→ eda/missing_values.png 저장")

# ─────────────────────────────────────────
# 3. 타겟과 수치형 피처 상관관계
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("3. 타겟과 수치형 피처 상관관계 상위 15개")
print("=" * 60)
num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
corr = train[num_cols].corr()[TARGET].drop(TARGET).abs().sort_values(ascending=False)
print(corr.head(15).round(4).to_string())

plt.figure(figsize=(10, 6))
corr.head(15).sort_values().plot(kind='barh')
plt.title("타겟과 수치형 피처 상관관계 (절댓값) 상위 15개")
plt.xlabel("상관계수 절댓값")
plt.tight_layout()
plt.savefig("eda/correlation.png", dpi=150)
plt.close()
print("→ eda/correlation.png 저장")

# ─────────────────────────────────────────
# 4. 범주형 피처별 임신 성공률
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("4. 범주형 피처별 임신 성공률")
print("=" * 60)
cat_cols = train.select_dtypes(include="object").columns.tolist()
cat_cols = [c for c in cat_cols if c != 'ID']

for col in cat_cols:
    rate = train.groupby(col)[TARGET].mean().sort_values(ascending=False)
    print(f"\n[{col}]")
    print(rate.round(4).to_string())

# ─────────────────────────────────────────
# 5. 나이별 임신 성공률
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("5. 나이별 임신 성공률")
print("=" * 60)
age_rate = train.groupby("시술 당시 나이")[TARGET].mean().sort_values(ascending=False)
print(age_rate.round(4).to_string())

plt.figure(figsize=(10, 5))
age_order = ['만18-34세', '만35-37세', '만38-39세', '만40-42세', '만43-44세', '만45-50세']
age_order = [a for a in age_order if a in train["시술 당시 나이"].values]
rate_vals = train.groupby("시술 당시 나이")[TARGET].mean().reindex(age_order)
sns.barplot(x=age_order, y=rate_vals.values)
plt.title("나이별 임신 성공률")
plt.ylabel("임신 성공률")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("eda/age_success_rate.png", dpi=150)
plt.close()
print("→ eda/age_success_rate.png 저장")

# ─────────────────────────────────────────
# 6. 수치형 피처 분포 (성공 vs 실패)
# ─────────────────────────────────────────
top_num_cols = corr.head(6).index.tolist()

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flatten(), top_num_cols):
    for label, group in train.groupby(TARGET):
        group[col].dropna().hist(ax=ax, alpha=0.5, bins=30,
                                  label=f"{'성공' if label == 1 else '실패'}")
    ax.set_title(col)
    ax.legend()
plt.suptitle("상관관계 상위 피처 분포 (성공 vs 실패)")
plt.tight_layout()
plt.savefig("eda/feature_distribution.png", dpi=150)
plt.close()
print("→ eda/feature_distribution.png 저장")

print("\n✅ EDA 완료")
