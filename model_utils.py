# -*- coding: utf-8 -*-
"""
model_utils.py —— 滚动窗口流失预测框架 · 评估层

统一处理三件事，保证 04/05/06 三个模型的可比性：
1. 阈值只在验证集上选（测试集全程只碰一次）
2. 同时给出"全体客户"和"活跃客户"两种口径
3. 折级指标 + 汇总（均值 ± 标准差）

两种口径为什么要分开看
--------------------------------------------------------------------
- 全体口径：特征窗口内出现过的所有客户。样本大、折间可比，用于模型选型。
- 活跃口径：只保留"特征窗口最后 30 天仍有购买"的客户。
  这才是业务真正要预警的人群——已经三个月没买的人本来就流失了，
  预测他们流失没有动作价值。活跃口径的流失率显著更低（43% vs 57%），
  指标也更贴近实际投放场景。
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve, f1_score,
)

import churn_frame as cf

# 中文字体设置统一走 churn_frame，避免两个模块口径不一致
cf.setup_plotting()


# ============================================================
# 阈值选择：只在验证集上做
# ============================================================
def pick_threshold(y_true: pd.Series, proba: np.ndarray) -> Dict:
    """在验证集 PR 曲线上取 F1 最大的阈值。"""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = np.divide(2 * prec * rec, prec + rec,
                   out=np.zeros_like(prec), where=(prec + rec) > 0)
    i = int(np.argmax(f1))
    best_thr = float(thr[i]) if i < len(thr) else 0.5
    return {"threshold": best_thr, "precision": float(prec[i]),
            "recall": float(rec[i]), "f1": float(f1[i])}


def _metrics(y_true: pd.Series, proba: np.ndarray, thr: float) -> Dict:
    pred = (proba >= thr).astype(int)
    out = {
        "N": int(len(y_true)),
        "churn_rate": float(np.mean(y_true)),
        "auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    out["pr_baseline"] = out["churn_rate"]
    return out


def eval_scope(fold_df: pd.DataFrame, proba: np.ndarray, thr: float) -> Dict:
    """同时算全体口径和活跃口径。"""
    res = {}
    res.update({f"all_{k}": v for k, v in _metrics(fold_df["Churn"], proba, thr).items()})
    mask = fold_df["Active30"].to_numpy() == 1
    if mask.sum() > 20 and 0 < fold_df.loc[mask, "Churn"].mean() < 1:
        res.update({f"act_{k}": v for k, v in
                    _metrics(fold_df.loc[mask, "Churn"], proba[mask], thr).items()})
    else:
        res.update({f"act_{k}": np.nan for k in ["N", "churn_rate", "auc", "pr_auc", "f1", "pr_baseline"]})
    return res


# ============================================================
# 绘图
# ============================================================
def plot_pr_curve(y_true, proba, thr: float, title: str, path: str) -> None:
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    base = float(np.mean(y_true))
    plt.figure(figsize=(7, 5))
    plt.plot(rec, prec, color="#c0392b", linewidth=2.0, label=f"PR-AUC = {ap:.3f}")
    plt.axhline(base, color="#888780", linestyle="--", linewidth=1.0,
                label=f"随机基线 = {base:.3f}")
    plt.xlabel("召回率 Recall")
    plt.ylabel("精确率 Precision")
    plt.title(title)
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, proba, title: str, path: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#185FA5", linewidth=2.0, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], color="#B4B2A9", linestyle="--", linewidth=1.0)
    plt.xlabel("假阳率 FPR")
    plt.ylabel("真阳率 TPR")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_importance(names: List[str], values: np.ndarray, title: str, path: str,
                    note: str = "") -> None:
    order = np.argsort(np.abs(values))
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#c0392b" if v >= 0 else "#27ae60" for v in np.array(values)[order]]
    ax.barh([names[i] for i in order], np.array(values)[order], color=colors, height=0.65)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    if note:
        ax.set_xlabel(note)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    # 刻意不 close：留给调用方的 plt.show() 把图显示在 notebook 里


# ============================================================
# 汇总
# ============================================================
SCOPE_LABEL = {"all": "全体", "act": "活跃"}


def summarize(rows: List[Dict], model_name: str, save: bool = True) -> pd.DataFrame:
    """把逐折结果整理成"每折明细 + 均值±标准差"。"""
    detail = pd.DataFrame(rows)

    def agg(scope: str, metric: str) -> str:
        v = detail[f"{scope}_{metric}"].astype(float)
        return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"

    summary = pd.DataFrame({
        "口径": ["全体", "活跃"],
        "折数": [len(detail)] * 2,
        "AUC (均值±标准差)": [agg("all", "auc"), agg("act", "auc")],
        "PR-AUC (均值±标准差)": [agg("all", "pr_auc"), agg("act", "pr_auc")],
        "F1 (均值±标准差)": [agg("all", "f1"), agg("act", "f1")],
    })

    print(f"\n{'='*66}\n【{model_name}】逐折明细\n{'='*66}")
    show = detail[["fold", "cutoff", "test_window", "all_N", "all_churn_rate",
                   "all_auc", "all_pr_auc", "all_f1", "act_N", "act_auc", "act_pr_auc", "threshold"]]
    print(show.round(3).to_string(index=False))
    print(f"\n【{model_name}】汇总（{len(detail)} 折）")
    print(summary.to_string(index=False))

    if save:
        cf.ensure_dirs()
        detail.to_csv(os.path.join(cf.RESULT_DIR, f"detail_{model_name}.csv"),
                      index=False, encoding="utf-8-sig")
        summary.to_csv(os.path.join(cf.RESULT_DIR, f"summary_{model_name}.csv"),
                       index=False, encoding="utf-8-sig")
    return summary
