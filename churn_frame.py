# -*- coding: utf-8 -*-
"""
churn_frame.py —— 滚动窗口流失预测框架 · 数据与特征层

设计要点（与旧版 01/02/03 的关键区别）
--------------------------------------------------------------------
1. 滑动窗口（sliding）而非扩展窗口：每折只用评分时点前 5 个月的行为。
   理由：零售客户行为漂移明显，远期历史的预测价值低于近期；且 5 个月
   窗口能让每折的特征都紧贴当期季节性。代价是折间训练人群不同，指标
   不能横向比。

2. 每个"折"内部有三个相邻的评分时点（train / val / test），而不是在
   同一批客户上做随机切分：
       训练时点 T0 → 特征 5 个月，标签为之后 2 个月
       验证时点 T1 = T0 + 1 个月
       测试时点 T2 = T0 + 2 个月
   这样验证集是"更晚的一期数据"，既能调参又不污染测试期。

3. 标签 = 未来 60 天（2 个自然月）内是否有任何交易。
   60 天对齐客户复购周期的 P75（49 天），避免把"两个月才买一次"的
   正常客户误判为流失。

4. 全部特征严格只用特征窗口内的数据计算；任何阈值（如分位点）都只
   用训练窗算，杜绝把测试期信息带进特征。

数据口径
--------------------------------------------------------------------
- 时间范围：2009-12 ~ 2010-11，共 12 个完整自然月。
  2010-12 只有 9 天数据（客户 14,482，不足常月一半），整段剔除，
  否则会污染最后一个标签窗口。
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# 路径配置
# ============================================================
RAW_XLSX = r"C:\Users\屈王昊\Desktop\online+retail+ii\online_retail_II.xlsx"
CLEAN_CSV = r"D:\ecommerce-churn-dashboard\data\processed\data_cleaned.csv"
CACHE_DIR = r"D:\ecommerce-churn-dashboard\data\v2"
CACHE_PARQUET = os.path.join(CACHE_DIR, "clean_cache.parquet")
FOLDS_PATH = os.path.join(CACHE_DIR, "folds.parquet")
FIGURE_DIR = os.path.join(CACHE_DIR, "figures")
RESULT_DIR = os.path.join(CACHE_DIR, "results")

# ============================================================
# 窗口配置
# ============================================================
FIRST_MONTH = "2009-12"
LAST_MONTH = "2010-11"          # 2010-12 数据残缺，不纳入
TRAIN_WINDOW = 5                # 训练特征窗口：5 个自然月
LABEL_HORIZON = 2               # 标签窗口：2 个自然月 ~= 60 天
N_FOLDS = 4                     # 可用折数（由数据长度决定，见 fold_specs）

# ============================================================
# 特征清单（12 个）
# ============================================================
FEATURES: List[str] = [
    "Recency",          # 距窗口末最后一次购买的天数
    "Frequency",        # 窗口内不重复订单数
    "Monetary",         # 窗口内消费总额
    "ReturnCount",      # 窗口内退货行数
    "ProductCount",     # 窗口内不重复商品数
    "AvgOrder",         # 平均单笔金额 = Monetary / Frequency
    "PeakRatio",        # 峰值比 = 最大单笔 / 平均单笔（原"高消费率"，改峰值比口径）
    "AvgQty",           # 平均每单件数（只算正数行，排除退货）
    "GapRatio",         # 间隔膨胀率 = Recency / 窗口内平均订单间隔
    "OrderValueCV",     # 单笔金额离散度 = 标准差 / 均值
    "RepeatItemRate",   # 重复购买率 = 买过 >=2 次的 SKU 数 / SKU 总数
    "HasReturn",        # 窗口内是否有退货（0/1）
]

LABEL = "Churn"
KEYS = ["fold", "split", "Customer ID"]


# ============================================================
# 1. 数据加载与清洗
# ============================================================
def load_clean_data(use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    """读取并清洗原始交易数据，返回只含 2009-12 ~ 2010-11 的表。

    清洗规则与原项目第 1 步一致：
        去掉 Customer ID 缺失 → 去重 → 剔除 Quantity==0 → 剔除 Price<=0
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    if use_cache and os.path.exists(CACHE_PARQUET):
        df = pd.read_parquet(CACHE_PARQUET)
        if verbose:
            print(f"[cache] 读取清洗缓存：{CACHE_PARQUET}")
        return df

    if os.path.exists(RAW_XLSX):
        if verbose:
            print(f"[read] 读取原始 Excel（首次较慢，之后走缓存）...")
        df = pd.read_excel(RAW_XLSX, engine="openpyxl")
        df.columns = [c.strip() for c in df.columns]
        df = df.rename(columns={"Customer ID": "Customer ID"})
        src = "xlsx"
    elif os.path.exists(CLEAN_CSV):
        if verbose:
            print(f"[read] 未找到原始 Excel，回退读取已清洗 CSV：{CLEAN_CSV}")
        df = pd.read_csv(CLEAN_CSV, encoding="utf-8-sig")
        src = "csv"
    else:
        raise FileNotFoundError("既找不到原始 Excel，也找不到 data_cleaned.csv")

    if src == "xlsx":
        df = df.dropna(subset=["Customer ID"])
        df = df.drop_duplicates()
        df = df[df["Quantity"] != 0]
        df = df[df["Price"] > 0]
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
        df["TotalPrice"] = df["Quantity"] * df["Price"]
    else:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    df["IsReturn"] = (df["Quantity"] < 0).astype(int)
    df["Customer ID"] = df["Customer ID"].astype(str).str.replace(r"\.0$", "", regex=True)
    # Invoice / StockCode 里混有 'C489449' 这类字符串单号，统一转成字符串，
    # 否则写 parquet 时 pyarrow 会按整数推断而报错
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)

    # 只保留完整月份，剔除 2010-12 残月
    df["Period"] = df["InvoiceDate"].dt.to_period("M")
    keep = pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M")
    n_before = len(df)
    df = df[df["Period"].isin(keep)].copy()

    if verbose:
        print(f"  原始行数 {n_before:,} → 保留 {len(df):,}（剔除 {n_before - len(df):,} 行残月数据）")
        print(f"  客户数 {df['Customer ID'].nunique():,}")
        print(f"  日期范围 {df['InvoiceDate'].min():%Y-%m-%d} ~ {df['InvoiceDate'].max():%Y-%m-%d}")

    cols = ["Customer ID", "Invoice", "StockCode", "Quantity", "InvoiceDate",
            "Price", "TotalPrice", "IsReturn", "Period"]
    df = df[cols].reset_index(drop=True)
    df.to_parquet(CACHE_PARQUET, index=False)
    if verbose:
        print(f"[cache] 已写入缓存：{CACHE_PARQUET}")
    return df


# ============================================================
# 2. 单期特征计算（严格只用传入窗口内的数据）
# ============================================================
def _features_one_cutoff(df: pd.DataFrame,
                         feat_months: Sequence[pd.Period],
                         label_months: Sequence[pd.Period]) -> pd.DataFrame:
    """在某个评分时点上，算出该期所有可评分客户的特征与标签。

    feat_months  : 特征窗口的自然月列表（升序）
    label_months : 标签窗口的自然月列表（升序，紧接特征窗口之后）
    """
    win = df[df["Period"].isin(feat_months)]
    if win.empty:
        return pd.DataFrame(columns=KEYS + FEATURES + [LABEL])

    window_end = feat_months[-1].end_time.normalize()
    window_start = feat_months[0].start_time.normalize()
    window_days = max((window_end - window_start).days, 1)

    # --- 基础聚合 ---
    base = win.groupby("Customer ID").agg(
        LastDate=("InvoiceDate", "max"),
        FirstDate=("InvoiceDate", "min"),
        Frequency=("Invoice", "nunique"),
        Monetary=("TotalPrice", "sum"),
        ReturnCount=("IsReturn", "sum"),
        ProductCount=("StockCode", "nunique"),
        QtyPos=("Quantity", lambda s: float(s[s > 0].sum())),
    )

    # --- 订单级金额：算峰值比与金额离散度 ---
    order_val = (win.groupby(["Customer ID", "Invoice"])["TotalPrice"]
                    .sum().rename("OrderValue").reset_index())
    order_agg = order_val.groupby("Customer ID")["OrderValue"].agg(
        MaxOrder="max", MeanOrder="mean", StdOrder="std")

    # --- 商品级复购：算重复购买率 ---
    sku_cnt = win.groupby(["Customer ID", "StockCode"]).size().rename("Times").reset_index()
    sku_agg = sku_cnt.groupby("Customer ID")["Times"].agg(
        SkuTotal="count", SkuRepeat=lambda s: int((s >= 2).sum()))

    # --- 订单间隔：算间隔膨胀率 ---
    dates = win[["Customer ID", "InvoiceDate"]].drop_duplicates()
    dates = dates.sort_values(["Customer ID", "InvoiceDate"])
    dates["gap"] = dates.groupby("Customer ID")["InvoiceDate"].diff().dt.days
    gap_agg = dates.groupby("Customer ID")["gap"].mean().rename("MeanGap")

    out = base.join(order_agg).join(sku_agg).join(gap_agg)

    # --- 派生特征 ---
    # 用"日期"而非"时刻"相减，否则窗口末日 00:00 会把当天的交易算成 -1 天
    out["Recency"] = (window_end - out["LastDate"].dt.normalize()).dt.days.clip(lower=0)
    out["AvgOrder"] = out["Monetary"] / out["Frequency"].replace(0, np.nan)
    out["AvgQty"] = out["QtyPos"] / out["Frequency"].replace(0, np.nan)

    # 均值订单额可能被"买入又退掉"的客户压到 0 附近，直接做分母会产生 1e17 这种垃圾值。
    # 只保留均值为正的情况，其余置 0；比率再截断上界，避免个别超大批发单主导特征。
    mean_ok = out["MeanOrder"].where(out["MeanOrder"] > 1e-6)
    out["PeakRatio"] = (out["MaxOrder"] / mean_ok).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0, 50)
    out["OrderValueCV"] = (out["StdOrder"] / mean_ok).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0, 10)

    # 平均间隔：只有 1 单的客户用 窗口天数/订单数 兜底，保证不产生缺失
    fallback = window_days / out["Frequency"].replace(0, np.nan)
    mean_gap = out["MeanGap"].fillna(fallback).replace(0, np.nan)
    out["GapRatio"] = (out["Recency"] / mean_gap).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0, 50)

    out["RepeatItemRate"] = (out["SkuRepeat"] / out["SkuTotal"].replace(0, np.nan)).fillna(0.0)
    out["HasReturn"] = (out["ReturnCount"] > 0).astype(int)

    # 缺失兜底：极端情况（金额为 0）统一填 0，避免模型报错
    for col in ["AvgOrder", "PeakRatio", "AvgQty", "GapRatio"]:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # --- 标签：标签窗口内是否发生过任何交易 ---
    lab = df[df["Period"].isin(label_months)]
    active_after = set(lab["Customer ID"].unique())
    out[LABEL] = (~out.index.isin(active_after)).astype(int)
    out[LABEL] = out[LABEL].astype(int)

    # 便于评估时切成"活跃子集"：特征窗口最后 30 天是否有交易
    out["Active30"] = (out["Recency"] <= 30).astype(int)

    out = out.reset_index()
    return out


# ============================================================
# 3. 折结构
# ============================================================
def all_months() -> List[pd.Period]:
    return list(pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"))


def fold_specs(n_folds: int = N_FOLDS) -> List[Dict]:
    """生成每一折的三个评分时点。

    折 k（0 起）：
        train 时点 = 第 k+TRAIN_WINDOW-1 个月末
        val   时点 = train 时点 + 1 个月
        test  时点 = train 时点 + 2 个月
    每个时点各自取"前 5 个月"做特征、"之后 2 个月"做标签。
    """
    months = all_months()
    specs = []
    for k in range(n_folds):
        train_cut = (TRAIN_WINDOW - 1) + k
        fold = {}
        for i, name in enumerate(["train", "val", "test"]):
            cut = train_cut + i
            f0 = cut - TRAIN_WINDOW + 1
            l1 = cut + LABEL_HORIZON
            fold[name] = {
                "cutoff": months[cut],
                "feat": months[f0:cut + 1],
                "label": months[cut + 1:l1 + 1],
            }
        specs.append({"fold": k + 1, **fold})
    return specs


def build_dataset(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """构建全部折的长表：一行 = 一个客户在一个折里的一个划分。"""
    frames = []
    specs = fold_specs()
    for spec in specs:
        for name in ["train", "val", "test"]:
            s = spec[name]
            part = _features_one_cutoff(df, s["feat"], s["label"])
            part.insert(0, "split", name)
            part.insert(0, "fold", spec["fold"])
            part["cutoff"] = str(s["cutoff"])
            part["feat_window"] = f"{s['feat'][0]}~{s['feat'][-1]}"
            part["label_window"] = f"{s['label'][0]}~{s['label'][-1]}"
            frames.append(part)
            if verbose:
                rate = part[LABEL].mean() if len(part) else float("nan")
                print(f"  折{spec['fold']} {name:5s} 特征 {s['feat'][0]}~{s['feat'][-1]} "
                      f"标签 {s['label'][0]}~{s['label'][-1]}  N={len(part):5d}  流失率={rate:.1%}")
    out = pd.concat(frames, ignore_index=True)
    return out


# ============================================================
# 4. 便捷读取
# ============================================================
def get_split(folds: pd.DataFrame, fold: int, split: str) -> pd.DataFrame:
    d = folds[(folds["fold"] == fold) & (folds["split"] == split)].copy()
    return d.reset_index(drop=True)


def ensure_dirs() -> None:
    for p in (CACHE_DIR, FIGURE_DIR, RESULT_DIR):
        os.makedirs(p, exist_ok=True)


def setup_plotting() -> None:
    """统一设置中文显示。

    不指定后端：Jupyter 里用 inline 才能把图嵌进 notebook，
    强设 Agg 会让 plt.show() 变成空操作。
    """
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = [
        "SimHei", "Microsoft YaHei", "Noto Sans SC", "DengXian", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110


# ============================================================
# 5 · 触达信号与 offer 分档
#     用途：把"预测谁要走"翻译成"该在什么时候、给谁、发什么"
#     注意：本节的输出**不参与模型训练**，只用于投放决策，避免信号泄漏进特征
# ============================================================

# offer 分档表（券面额、核销率、触达成本均可在外部覆盖）
OFFER_TIERS: List[Dict] = [
    {"桶": "T1 高价值", "q_lo": 0.80, "q_hi": 1.00,
     "offer": "专属客服外呼 + 免运", "券面额": 0.00, "核销率": 0.00, "触达成本": 1.50},
    {"桶": "T2 中价值", "q_lo": 0.40, "q_hi": 0.80,
     "offer": "15% 券 + 3 封序列", "券面额": 0.15, "核销率": 0.60, "触达成本": 0.15},
    {"桶": "T3 低价值", "q_lo": 0.00, "q_hi": 0.40,
     "offer": "纯邮件 3 封（不发券）", "券面额": 0.00, "核销率": 0.00, "触达成本": 0.15},
]


def build_signals(folds_split: pd.DataFrame,
                  tiers: Optional[List[Dict]] = None) -> pd.DataFrame:
    """在一批客户上派发触达信号 + offer 档位。

    输入需是 churn_frame 产出的特征表（单折单划分），至少含：
        Customer ID / Recency / MeanGap / GapRatio / Monetary / AvgOrder / LastDate

    四条信号（互不包含，按优先级取第一条命中的作为"主信号"，触发判定取并集）：
        S1 退货后沉默     HasReturn=1 且 GapRatio>=1
        S2 大额客户异常   Monetary>=P80 且 Recency > MeanGap
        S3 复购到期       Recency > 1.5 × MeanGap
        S4 一次性未复购   Frequency<=1 且 Recency>30

    触发日 = LastDate + MeanGap，即"预测下次该买的日子"，用于排期。
    """
    df = folds_split.copy().reset_index(drop=True)
    tiers = tiers or OFFER_TIERS

    mean_gap = df["MeanGap"].fillna(df["Recency"]).replace(0, np.nan)
    mean_gap = mean_gap.fillna(df["Recency"].median()).clip(lower=1.0)
    df["_MeanGap"] = mean_gap

    aov_med = df["AvgOrder"].median()
    mon_p80 = df["Monetary"].quantile(0.80)

    has_ret = df.get("HasReturn", pd.Series(0, index=df.index)).fillna(0).astype(int)
    # 四条信号互不包含，优先级从上到下；只标记"主信号"，但触发判定取并集
    rules = [
        ("S1 退货后沉默", (has_ret == 1) & (df["GapRatio"] >= 1.0)),
        ("S2 大额客户异常", (df["Monetary"] >= mon_p80) & (df["Recency"] > df["_MeanGap"])),
        ("S3 复购到期",   df["Recency"] > 1.5 * df["_MeanGap"]),
        ("S4 一次性未复购", (df["Frequency"] <= 1) & (df["Recency"] > 30)),
    ]

    df["信号"] = ""
    df["触发"] = 0
    for name, mask in rules:                      # 先命中的优先，不覆盖
        take = mask & (df["触发"] == 0)
        df.loc[take, "信号"] = name
        df.loc[take, "触发"] = 1

    # 预测下次该买的日子（用于排期，不做特征）
    df["预计下次购买日"] = (pd.to_datetime(df["LastDate"])
                            + pd.to_timedelta(df["_MeanGap"].round(), unit="D")).dt.normalize()


    # ---- 按 Monetary 分位配 offer ----
    q_lo80, q_lo40 = df["Monetary"].quantile(0.80), df["Monetary"].quantile(0.40)
    tier_tbl = pd.DataFrame(tiers)

    def _pick_tier(m):
        if m >= q_lo80:
            return "T1 高价值"
        if m >= q_lo40:
            return "T2 中价值"
        return "T3 低价值"

    df["桶"] = df["Monetary"].map(_pick_tier)
    df = df.merge(tier_tbl[["桶", "offer", "券面额", "核销率", "触达成本"]],
                  on="桶", how="left")

    # 券的有效折价 = 面额 × 核销率（只对核销的人生效）
    df["券有效折价"] = df["券面额"] * df["核销率"]
    df["AOV_used"] = df["AvgOrder"].replace(0, np.nan).fillna(aov_med)

    cols = ["Customer ID", "信号", "触发", "桶", "offer", "券面额", "核销率",
            "券有效折价", "触达成本", "Recency", "_MeanGap", "预计下次购买日",
            "Monetary", "Frequency", "GapRatio", "AOV_used", "Churn"]
    keep = [c for c in cols if c in df.columns]
    out = df[keep].rename(columns={"_MeanGap": "MeanGap"})
    return out.sort_values(["触发", "Monetary"], ascending=[False, False]).reset_index(drop=True)
