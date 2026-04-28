"""
난임 시술 임신 성공 여부 예측 — MLP Baseline
=============================================
구조:
  - 범주형 (카디널리티 2~24) → Entity Embedding
  - 수치형 (47개 + 파생) → BatchNorm → Dense
  - 두 갈래를 concat → MLP (512-256-128) → Sigmoid
  - Focal Loss (양성률 25.8% 불균형 대응)
  - Stratified K-Fold (5-Fold)
  - OOF 저장 → 앙상블 가능
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────
# 설정
# ─────────────────────────────────────
DATA_DIR   = Path(".")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET   = "임신 성공 여부"
SEED     = 42
N_SPLITS = 5
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 2048
EPOCHS     = 30
LR         = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE   = 5          # early stopping

COUNT_COLS = [
    "총 시술 횟수", "클리닉 내 총 시술 횟수",
    "IVF 시술 횟수", "DI 시술 횟수",
    "총 임신 횟수", "IVF 임신 횟수", "DI 임신 횟수",
    "총 출산 횟수", "IVF 출산 횟수", "DI 출산 횟수",
]
HIGH_NULL_COLS = [
    "난자 해동 경과일", "PGS 시술 여부",
    "PGD 시술 여부", "착상 전 유전 검사 사용 여부",
]
AGE_ORDER = {
    "만18-34세": 0, "만35-37세": 1, "만38-39세": 2,
    "만40-42세": 3, "만43-44세": 4, "만45-50세": 5,
    "알 수 없음": -1,
}

# 범주형 컬럼 (문자열, ID·타겟 제외)
CAT_COLS = [
    "시술 시기 코드", "시술 당시 나이", "시술 유형", "특정 시술 유형",
    "배란 유도 유형", "배아 생성 주요 이유",
    "난자 출처", "정자 출처", "난자 기증자 나이", "정자 기증자 나이",
]
# COUNT_COLS는 수치화 후 수치형으로 편입

torch.manual_seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────
# 1. 로드
# ─────────────────────────────────────
def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test  = pd.read_csv(DATA_DIR / "test.csv")
    sub   = pd.read_csv(DATA_DIR / "sample_submission.csv")
    print(f"Train {train.shape} | Test {test.shape}")
    print(f"양성률: {train[TARGET].mean():.4f} | Device: {DEVICE}")
    return train, test, sub


# ─────────────────────────────────────
# 2. 피처 엔지니어링
# ─────────────────────────────────────
def _parse_count(s):
    if pd.isna(s): return np.nan
    s = str(s).replace("회 이상", "").replace("회", "").strip()
    try:    return float(s)
    except: return np.nan


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 횟수 문자열 → 숫자
    for col in COUNT_COLS:
        if col in df.columns:
            df[f"{col}_num"] = df[col].map(_parse_count)

    # 나이 ordinal
    df["나이_ord"] = df["시술 당시 나이"].map(AGE_ORDER).fillna(-1).astype(float)

    # 고결측 컬럼 → 존재 플래그
    for col in HIGH_NULL_COLS:
        if col in df.columns:
            df[f"{col}_있음"] = df[col].notna().astype(float)

    # 배아 비율
    total_emb = df["총 생성 배아 수"].fillna(0) + 1
    df["이식률"]   = df["이식된 배아 수"].fillna(0) / total_emb
    df["냉동률"]   = df["저장된 배아 수"].fillna(0) / total_emb
    df["수정률"]   = (df["미세주입에서 생성된 배아 수"].fillna(0)
                    / (df["미세주입된 난자 수"].fillna(0) + 1))
    df["이식_zero"] = (df["이식된 배아 수"] == 0).astype(float)

    # 결측 플래그
    df["이식경과일_결측"] = df["배아 이식 경과일"].isna().astype(float)
    df["해동경과일_결측"] = df["배아 해동 경과일"].isna().astype(float)

    # 행 결측 수
    num_tmp = df.select_dtypes(include=[np.number]).columns
    df["행결측수"] = df[num_tmp].isna().sum(axis=1).astype(float)

    return df


# ─────────────────────────────────────
# 3. 전처리 — 범주형/수치형 분리
# ─────────────────────────────────────
class Preprocessor:
    """fit/transform 분리로 리크 방지"""

    def __init__(self):
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.cat_dims: list[int] = []   # 각 범주형의 카디널리티+1 (unknown 여유)

    def fit_transform(self, df: pd.DataFrame):
        return self._process(df, fit=True)

    def transform(self, df: pd.DataFrame):
        return self._process(df, fit=False)

    def _process(self, df: pd.DataFrame, fit: bool):
        df = df.copy()

        # 범주형: LabelEncoding (0 = unknown)
        cat_arrs = []
        for col in self.cat_cols if not fit else CAT_COLS:
            if fit:
                le = LabelEncoder()
                df[col] = df[col].fillna("__NA__").astype(str)
                le.fit(df[col])
                self.label_encoders[col] = le
            else:
                df[col] = df[col].fillna("__NA__").astype(str)
                le = self.label_encoders[col]
                # unseen → 0
                known = set(le.classes_)
                df[col] = df[col].apply(lambda x: x if x in known else le.classes_[0])
                le = self.label_encoders[col]
            cat_arrs.append(le.transform(df[col]))

        if fit:
            self.cat_cols = CAT_COLS
            self.cat_dims = [len(le.classes_) + 1 for le in self.label_encoders.values()]

        cat_arr = np.stack(cat_arrs, axis=1).astype(np.int64)  # (N, n_cat)

        # 수치형: StandardScaler
        drop = [TARGET, "ID"] + COUNT_COLS + HIGH_NULL_COLS + CAT_COLS
        drop = [c for c in drop if c in df.columns]
        num_df = df.drop(columns=drop, errors="ignore")
        num_df = num_df.select_dtypes(include=[np.number])
        num_df = num_df.fillna(num_df.median() if fit else 0)

        if fit:
            self.num_cols = num_df.columns.tolist()
            num_arr = self.scaler.fit_transform(num_df.values)
        else:
            num_df = num_df[self.num_cols]
            num_arr = self.scaler.transform(num_df.values)

        return cat_arr.astype(np.int64), num_arr.astype(np.float32)


# ─────────────────────────────────────
# 4. Dataset
# ─────────────────────────────────────
class InfertilityDataset(Dataset):
    def __init__(self, cat: np.ndarray, num: np.ndarray, label=None):
        self.cat   = torch.tensor(cat,  dtype=torch.long)
        self.num   = torch.tensor(num,  dtype=torch.float32)
        self.label = (torch.tensor(label, dtype=torch.float32)
                      if label is not None else None)

    def __len__(self):
        return len(self.cat)

    def __getitem__(self, idx):
        if self.label is not None:
            return self.cat[idx], self.num[idx], self.label[idx]
        return self.cat[idx], self.num[idx]


# ─────────────────────────────────────
# 5. 모델
# ─────────────────────────────────────
class MLP(nn.Module):
    """
    Entity Embedding + MLP
    ┌─ 범주형 → Embedding (dim = min(50, (card+1)//2)) ─┐
    │                                                    concat → BN → 512 → 256 → 128 → 1
    └─ 수치형 → BatchNorm ────────────────────────────────┘
    """
    def __init__(self, cat_dims: list[int], num_dim: int,
                 hidden: tuple = (512, 256, 128), dropout: float = 0.3):
        super().__init__()

        # Entity Embeddings
        emb_dims = [min(50, (d + 1) // 2) for d in cat_dims]
        self.embeddings = nn.ModuleList([
            nn.Embedding(cat_dim, emb_dim)
            for cat_dim, emb_dim in zip(cat_dims, emb_dims)
        ])
        emb_total = sum(emb_dims)

        # 수치형 BN
        self.num_bn = nn.BatchNorm1d(num_dim)

        # MLP
        in_dim = emb_total + num_dim
        layers = []
        for h in hidden:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for emb in self.embeddings:
            nn.init.xavier_uniform_(emb.weight)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, cat, num):
        embs = [emb(cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat = torch.cat(embs, dim=1)
        x_num = self.num_bn(num)
        x = torch.cat([x_cat, x_num], dim=1)
        return self.mlp(x).squeeze(1)


# ─────────────────────────────────────
# 6. Focal Loss
# ─────────────────────────────────────
class FocalLoss(nn.Module):
    """Binary Focal Loss — 양성률 불균형 대응"""
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce  = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none")
        prob = torch.sigmoid(logits)
        pt   = torch.where(targets == 1, prob, 1 - prob)
        at   = torch.where(targets == 1,
                           torch.tensor(self.alpha, device=logits.device),
                           torch.tensor(1 - self.alpha, device=logits.device))
        loss = at * (1 - pt) ** self.gamma * bce
        return loss.mean()


# ─────────────────────────────────────
# 7. 학습 루프
# ─────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for cat, num, label in loader:
        cat, num, label = cat.to(device), num.to(device), label.to(device)
        optimizer.zero_grad()
        logits = model(cat, num)
        loss   = criterion(logits, label)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(label)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        cat, num = batch[0].to(device), batch[1].to(device)
        preds.append(torch.sigmoid(model(cat, num)).cpu().numpy())
    return np.concatenate(preds)


# ─────────────────────────────────────
# 8. CV 파이프라인
# ─────────────────────────────────────
def run_cv(cat_all, num_all, y_all, cat_te, num_te, cat_dims):
    oof  = np.zeros(len(y_all))
    pred = np.zeros(len(cat_te))
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(cat_all, y_all), 1):
        print(f"\n── Fold {fold}/{N_SPLITS} ──")

        tr_ds = InfertilityDataset(cat_all[tr_idx], num_all[tr_idx], y_all[tr_idx])
        va_ds = InfertilityDataset(cat_all[va_idx], num_all[va_idx], y_all[va_idx])
        te_ds = InfertilityDataset(cat_te, num_te)

        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
        va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        model     = MLP(cat_dims=cat_dims, num_dim=num_all.shape[1]).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                      weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=1e-5)
        criterion = FocalLoss(alpha=0.25, gamma=2.0)

        best_auc, patience_cnt = 0.0, 0
        best_state = None

        for epoch in range(1, EPOCHS + 1):
            tr_loss = train_one_epoch(model, tr_loader, optimizer, criterion, DEVICE)
            va_pred = predict(model, va_loader, DEVICE)
            va_auc  = roc_auc_score(y_all[va_idx], va_pred)
            scheduler.step()

            print(f"  Epoch {epoch:02d} | loss {tr_loss:.4f} | val AUC {va_auc:.5f}")

            if va_auc > best_auc:
                best_auc    = va_auc
                best_state  = {k: v.clone() for k, v in model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch}")
                    break

        model.load_state_dict(best_state)
        oof[va_idx] = predict(model, va_loader, DEVICE)
        pred        += predict(model, te_loader, DEVICE) / N_SPLITS

        print(f"Fold {fold} Best AUC: {best_auc:.5f}")

        torch.save(best_state, OUTPUT_DIR / f"mlp_fold{fold}.pt")

    print(f"\n▶ OOF AUC: {roc_auc_score(y_all, oof):.5f}")
    return oof, pred


# ─────────────────────────────────────
# 9. 저장
# ─────────────────────────────────────
def save(sub, oof, pred, y_all, train_ids):
    sub["probability"] = pred
    sub.to_csv(OUTPUT_DIR / "submission_mlp.csv", index=False)
    print("제출 → output/submission_mlp.csv")

    pd.DataFrame({
        "ID": train_ids, "oof_pred": oof, "label": y_all,
    }).to_csv(OUTPUT_DIR / "oof_mlp.csv", index=False)
    print("OOF  → output/oof_mlp.csv")


# ─────────────────────────────────────
# 실행
# ─────────────────────────────────────
if __name__ == "__main__":
    # 1) 로드 & FE
    train, test, sub = load_data()
    all_df = pd.concat([train, test], ignore_index=True)
    all_df = feature_engineering(all_df)

    n_tr     = len(train)
    train_fe = all_df.iloc[:n_tr].reset_index(drop=True)
    test_fe  = all_df.iloc[n_tr:].reset_index(drop=True)
    y_all    = train[TARGET].values.astype(np.float32)

    # 2) 전처리 (train fit → test transform)
    prep = Preprocessor()
    cat_tr, num_tr = prep.fit_transform(train_fe)
    cat_te, num_te = prep.transform(test_fe)

    print(f"\n범주형 입력: {cat_tr.shape}  수치형 입력: {num_tr.shape}")
    print(f"Embedding dims: {prep.cat_dims}")

    # 3) CV 학습
    oof, pred = run_cv(cat_tr, num_tr, y_all, cat_te, num_te, prep.cat_dims)

    # 4) 저장
    save(sub, oof, pred, y_all, train["ID"])