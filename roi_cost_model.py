#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROI 重算：把人力成本补进触达成本。

原口径（union.ipynb 第 31 单元格）只计通道费：邮件 £0.15 / 短信 £0.10 / 外呼 £1.50。
本脚本把成本拆成「通道费 + 人力作业成本」，并给出四个口径的对照：

    A 原口径                   通道费 only
    B + 人力成本               通道费 + 人力
    C + 人力 + 修正券口径      券按「折扣金额」从毛利扣，而非乘在收入上
    D + 固定成本               免运（按单）+ 券核销运营（按核销单）

用法：python roi_cost_model.py
"""
import csv
import os
import statistics

RESULTS = r"D:\ecommerce-churn-dashboard\data\v2\results"
PLAN_PATH = os.path.join(RESULTS, "contact_plan_fold4.csv")

# ---------------- 收益假设（与 notebook 保持一致） ----------------
P_REACT = 0.15          # 策略挽回率
P_NATURAL = 0.11        # 自然回流基线
MARGIN = 0.30           # 零售毛利率
BUYS = 1.5              # 挽回后 6 个月购买次数 = 1 + (1 - 50% 再流失)

DISC = {"T1 高价值": 0.00,
        "T2 中价值": 0.15 * 0.60,      # 券面额 15% × 核销率 60% = 有效折价 9%
        "T3 低价值": 0.00}

# ---------------- 成本假设 ----------------
# 通道费：ESP 发送 / 短信网关 / 外呼话务+系统
# 人力：内容制作、名单清洗、发送运维按触达人数摊销；外呼按 10 分钟/通 × £20/h ≈ £3.3，取 3.50
COST = {
    "邮件": {"通道": 0.15, "人力": 0.25, "人力依据": "序列设计+名单清洗 2 人日 ÷ 1,119 人"},
    "短信": {"通道": 0.10, "人力": 0.05, "人力依据": "批量配置，摊销极低"},
    "外呼": {"通道": 1.50, "人力": 3.50, "人力依据": "10 分钟/通 × £20/h，含未接通重拨"},
}
FREESHIP = {"T1 高价值": 4.50, "T2 中价值": 0.0, "T3 低价值": 0.0}   # 免运费，按增量订单计
COUPON_OPS = 0.20        # 券核销的发放/风控/答疑，按核销单计


def load_plan(path=PLAN_PATH):
    with open(path, encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["动作"] == "挽回"]


def compute(rows, with_labor=True, fix_coupon=True, with_fixed=True):
    """返回 (明细行列表, 合计 dict)。"""
    inc = max(P_REACT - P_NATURAL, 0.0)
    buckets = {}
    for r in rows:
        buckets.setdefault((r["桶"], r["offer"], r["渠道"]), []).append(float(r["AOV_used"]))

    detail, agg = [], dict(人数=0, 增量人数=0.0, 增量收入=0.0, 增量毛利=0.0,
                           触达成本=0.0, 固定成本=0.0, 净增毛利=0.0)
    for (tier, offer, ch), aovs in sorted(buckets.items(), key=lambda x: -len(x[1])):
        n = len(aovs)
        aov = statistics.mean(aovs)
        n_inc = n * inc
        rev_full = n_inc * aov * BUYS                       # 原价口径增量收入
        d = DISC[tier]

        if fix_coupon:
            gm = rev_full * (margin_sub := (MARGIN - d))     # 折扣金额直接从毛利率里扣
        else:
            gm = rev_full * (1 - d) * MARGIN                 # 原写法：折扣乘在收入上

        c = COST[ch]
        outreach = n * (c["通道"] + (c["人力"] if with_labor else 0.0))
        fixed = 0.0
        if with_fixed:
            fixed = n_inc * FREESHIP[tier]
            if d > 0:
                fixed += n_inc * COUPON_OPS

        cost = outreach + fixed
        detail.append({
            "桶": tier, "offer": offer, "渠道": ch, "人数": n,
            "平均AOV": round(aov, 1), "有效折价": f"{d:.1%}",
            "增量人数": round(n_inc, 2),
            "增量收入(原价)": round(rev_full, 0),
            "增量毛利": round(gm, 0),
            "触达成本": round(outreach, 1),
            "固定成本": round(fixed, 1),
            "净增毛利": round(gm - cost, 0),
        })
        agg["人数"] += n
        agg["增量人数"] += n_inc
        agg["增量收入"] += rev_full
        agg["增量毛利"] += gm
        agg["触达成本"] += outreach
        agg["固定成本"] += fixed
        agg["净增毛利"] += gm - cost

    agg["ROI"] = agg["净增毛利"] / (agg["触达成本"] + agg["固定成本"])
    return detail, agg


def fmt(a):
    return (f"净增毛利 £{a['净增毛利']:>8,.0f} | 成本 £{(a['触达成本']+a['固定成本']):>7,.1f}"
            f" | ROI {a['ROI']:>5.1f}x")


if __name__ == "__main__":
    rows = load_plan()
    print(f"挽回名单 {len(rows)} 人（来自 {os.path.basename(PLAN_PATH)}）\n")

    variants = [
        ("A 原口径（仅通道费）",          dict(with_labor=False, fix_coupon=False, with_fixed=False)),
        ("B +人力成本",                  dict(with_labor=True,  fix_coupon=False, with_fixed=False)),
        ("C +人力+修正券口径",            dict(with_labor=True,  fix_coupon=True,  with_fixed=False)),
        ("D +人力+修正券+固定成本",        dict(with_labor=True,  fix_coupon=True,  with_fixed=True)),
    ]
    print("=" * 92)
    print(f"{'口径':<26}{'净增毛利':>10}{'总成本':>10}{'ROI':>9}")
    print("=" * 92)
    results = {}
    for name, kw in variants:
        _, a = compute(rows, **kw)
        results[name] = a
        print(f"{name:<26}£{a['净增毛利']:>9,.0f}£{a['触达成本']+a['固定成本']:>9,.1f}{a['ROI']:>8.1f}x")
    print("=" * 92)

    # 采纳口径 D 出明细
    detail, agg = compute(rows, with_labor=True, fix_coupon=True, with_fixed=True)
    print("\n明细（口径 D）")
    print("-" * 118)
    hdr = f"{'桶':<10}{'渠道':<6}{'人数':>5}{'AOV':>8}{'增量人数':>9}{'增量毛利':>10}{'触达成本':>10}{'固定成本':>10}{'净增毛利':>10}"
    print(hdr)
    print("-" * 118)
    for d in detail:
        print(f"{d['桶']:<10}{d['渠道']:<6}{d['人数']:>5}{d['平均AOV']:>8.1f}{d['增量人数']:>9.2f}"
              f"{d['增量毛利']:>10,.0f}{d['触达成本']:>10,.1f}{d['固定成本']:>10,.1f}{d['净增毛利']:>10,.0f}")
    print("-" * 118)
    print(f"{'合计':<10}{'':<6}{agg['人数']:>5}{'':>8}{agg['增量人数']:>9.2f}"
          f"{agg['增量毛利']:>10,.0f}{agg['触达成本']:>10,.1f}{agg['固定成本']:>10,.1f}{agg['净增毛利']:>10,.0f}")

    print(f"\n增量收入（原价）£{agg['增量收入']:,.0f}｜增量毛利 £{agg['增量毛利']:,.0f}"
          f"｜总成本 £{agg['触达成本']+agg['固定成本']:,.1f}｜净增毛利 £{agg['净增毛利']:,.0f}"
          f"｜ROI {agg['ROI']:.1f}x")
    print(f"每挽回 1 人净增毛利 £{agg['净增毛利']/agg['增量人数']:.0f}")
    a0 = results["A 原口径（仅通道费）"]
    print(f"\n与原口径相比：净增毛利 {a0['净增毛利']:,.0f} → {agg['净增毛利']:,.0f}"
          f"（{agg['净增毛利']/a0['净增毛利']-1:+.1%}）｜ROI {a0['ROI']:.1f}x → {agg['ROI']:.1f}x")

    # 落盘
    p1 = os.path.join(RESULTS, "union_winback_final_v2.csv")
    with open(p1, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader(); w.writerows(detail)
    p2 = os.path.join(RESULTS, "union_roi_variants.csv")
    with open(p2, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["口径", "人数", "增量人数", "增量毛利", "触达成本", "固定成本", "净增毛利", "ROI"])
        for name, a in results.items():
            w.writerow([name, a["人数"], round(a["增量人数"], 2), round(a["增量毛利"], 0),
                        round(a["触达成本"], 1), round(a["固定成本"], 1),
                        round(a["净增毛利"], 0), round(a["ROI"], 2)])
    print(f"\n[已保存]\n  {p1}\n  {p2}")
