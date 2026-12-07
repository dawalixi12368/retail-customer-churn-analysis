# 零售客户流失分析与挽回策略 - 完整脚本
# 功能：数据清洗 -> EDA -> RFM分层 -> 流失预测建模 -> 策略优化 -> PDF报告

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 路径配置（请修改为你的实际路径）
FILE_PATH = r""
OUTPUT_DIR = r""
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 步骤 1：数据加载与清洗
print("步骤 1：数据加载与清洗")
df_raw = pd.read_excel(FILE_PATH, engine='openpyxl')
print(f"原始数据行数：{len(df_raw)}")

print("缺失值统计（清洗前）：")
print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])

print("异常值初探：")
print(f"Quantity < 0 的记录数：{(df_raw['Quantity'] < 0).sum()}")
print(f"Price <= 0 的记录数：{(df_raw['Price'] <= 0).sum()}")

df = df_raw.dropna(subset=['Customer ID'])
df = df.drop_duplicates()
df = df[df['Quantity'] != 0]
df = df[df['Price'] > 0]
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['TotalPrice'] = df['Quantity'] * df['Price']
df['IsReturn'] = (df['Quantity'] < 0).astype(int)

print(f"清洗后行数：{len(df)}")
print(f"客户总数：{df['Customer ID'].nunique()}")
print(f"日期范围：{df['InvoiceDate'].min()} ～ {df['InvoiceDate'].max()}")
df.to_csv(os.path.join(OUTPUT_DIR, 'data_cleaned.csv'), encoding='utf-8-sig', index=False)
print("保存：data_cleaned.csv")

# 步骤 2：探索性数据分析（EDA）—— 生成图表
print("\n步骤 2：EDA 图表生成")
df_pos = df[df['Quantity'] > 0].copy()

# 月度销售额趋势
monthly_sales = df_pos.groupby(df_pos['InvoiceDate'].dt.to_period('M'))['TotalPrice'].sum()
monthly_sales.index = monthly_sales.index.astype(str)
plt.figure(figsize=(12,5))
monthly_sales.plot(kind='line', marker='o', color='steelblue')
plt.title('月度销售额趋势（正交易）')
plt.xlabel('月份')
plt.ylabel('销售额')
plt.grid(alpha=1)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'trend_monthly_sales.png'), dpi=150)
plt.close()
print("保存：trend_monthly_sales.png")

# 客户帕累托曲线
customer_value = df_pos.groupby('Customer ID')['TotalPrice'].sum().sort_values(ascending=False)
cum_percent = customer_value.cumsum() / customer_value.sum() * 100
cust_percent = np.arange(1, len(customer_value)+1) / len(customer_value) * 100

plt.figure(figsize=(10,5))
plt.plot(cust_percent, cum_percent, color='darkred', linewidth=2.5)
plt.axhline(y=80, color='gray', linestyle='--', alpha=0.7, label='80%贡献线')
plt.title('客户价值帕累托曲线')
plt.xlabel('客户累计百分比（按消费排序）')
plt.ylabel('累计销售额占比 (%)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'pareto_curve.png'), dpi=150)
plt.close()
print("保存：pareto_curve.png")

# 步骤 3：RFM 客户分层
print("\n步骤 3：RFM 客户分层")
snapshot_date = df['InvoiceDate'].max() + timedelta(days=1)

rfm_table = df_pos.groupby('Customer ID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'Invoice': 'nunique',
    'TotalPrice': 'sum'
}).rename(columns={'InvoiceDate': 'Recency', 'Invoice': 'Frequency', 'TotalPrice': 'Monetary'})

rfm_table['R_Score'] = pd.cut(rfm_table['Recency'].rank(pct=True, method='first'),
                               bins=5, labels=[5,4,3,2,1], include_lowest=True).astype(int)
rfm_table['F_Score'] = pd.cut(rfm_table['Frequency'].rank(pct=True, method='first'),
                               bins=5, labels=[1,2,3,4,5], include_lowest=True).astype(int)
rfm_table['M_Score'] = pd.cut(rfm_table['Monetary'].rank(pct=True, method='first'),
                               bins=5, labels=[1,2,3,4,5], include_lowest=True).astype(int)

def get_segment(row):
    r, f, m = row['R_Score'], row['F_Score'], row['M_Score']
    if r>=4 and f>=4 and m>=4: return '冠军客户'
    elif r>=3 and f>=3 and m>=3: return '忠诚客户'
    elif r>=4 and f<=2 and m>=3: return '高潜力新客'
    elif r<=2 and f>=3 and m>=3: return '流失风险客户'
    elif r<=2 and f<=2 and m<=2: return '沉睡客户'
    else: return '普通客户'

rfm_table['Segment'] = rfm_table.apply(get_segment, axis=1)
rfm_table.rename(columns={
    'Recency': '最近购买距今天数',
    'Frequency': '购买频次',
    'Monetary': '总消费金额',
    'R_Score': '近度得分(1-5)',
    'F_Score': '频度得分(1-5)',
    'M_Score': '价值得分(1-5)',
    'Segment': '客户层级'
}, inplace=True)

rfm_table.to_csv(os.path.join(OUTPUT_DIR, 'rfm_customer_segments.csv'), encoding='utf-8-sig')
print(f"保存：rfm_customer_segments.csv（{len(rfm_table)} 个客户）")

# 步骤 4：流失预测建模（无数据泄露）
print("\n步骤 4：流失预测建模")
max_date = df['InvoiceDate'].max()
split_date = max_date - timedelta(days=30)
print(f"特征截止：{split_date.date()}，预测窗口：{split_date.date()} ～ {max_date.date()}")

past_data = df[df['InvoiceDate'] <= split_date].copy()
features_df = past_data.groupby('Customer ID').agg(
    Past_Recency=('InvoiceDate', lambda x: (split_date - x.max()).days),
    Past_Frequency=('Invoice', 'nunique'),
    Past_Monetary=('TotalPrice', 'sum'),
    Past_AvgOrder=('TotalPrice', 'mean'),
    Past_ReturnCount=('Quantity', lambda x: (x < 0).sum()),
    Past_ProductCount=('StockCode', 'nunique')
).reset_index()

future_customers = df[df['InvoiceDate'] > split_date]['Customer ID'].unique()
all_customers = df['Customer ID'].unique()
churn_df = pd.DataFrame({'Customer ID': all_customers})
churn_df['Churn_Future'] = (~churn_df['Customer ID'].isin(future_customers)).astype(int)

model_df = pd.merge(features_df, churn_df, on='Customer ID', how='inner')
print(f"建模客户数：{len(model_df)}，实际流失率：{model_df['Churn_Future'].mean():.2%}")

X = model_df[['Past_Recency', 'Past_Frequency', 'Past_Monetary',
              'Past_AvgOrder', 'Past_ReturnCount', 'Past_ProductCount']]
y = model_df['Churn_Future']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rf_model = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42)
rf_model.fit(X_train_scaled, y_train)
y_proba_test = rf_model.predict_proba(X_test_scaled)[:, 1]
auc = roc_auc_score(y_test, y_proba_test)
print(f"模型 AUC：{auc:.3f}")

X_all_scaled = scaler.transform(X)
model_df['Churn_Probability'] = rf_model.predict_proba(X_all_scaled)[:, 1]

predictions = model_df[['Customer ID', 'Churn_Future', 'Churn_Probability']].copy()
predictions.rename(columns={'Churn_Future': '实际是否流失(1=是)'}, inplace=True)
predictions.to_csv(os.path.join(OUTPUT_DIR, 'churn_prediction_results.csv'), encoding='utf-8-sig', index=False)
print("保存：churn_prediction_results.csv")

# 特征重要性图
feature_imp = pd.DataFrame({
    '特征': ['最近间隔', '购买频次', '消费金额', '平均客单价', '退货次数', '商品种类'],
    '重要性': rf_model.feature_importances_
}).sort_values('重要性', ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x='重要性', y='特征', data=feature_imp, palette='Reds_r')
plt.title('流失预测特征重要性')
plt.xlabel('重要性得分')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=150)
plt.close()
print("保存：feature_importance.png")

# 步骤 5：最大化资金挽回策略
print("\n步骤 5：最大化资金挽回策略")
try:
    combined = rfm_table.join(predictions.set_index('Customer ID'), how='inner')
    print(f"从内存合并数据，客户数：{len(combined)}")
except:
    print("从CSV读取合并...")
    rfm = pd.read_csv(os.path.join(OUTPUT_DIR, 'rfm_customer_segments.csv'), index_col=0)
    pred = pd.read_csv(os.path.join(OUTPUT_DIR, 'churn_prediction_results.csv'))
    combined = rfm.join(pred.set_index('Customer ID'), how='inner')
    print(f"合并后客户数：{len(combined)}")

if 'AvgOrderValue' not in combined.columns:
    combined['AvgOrderValue'] = combined['总消费金额'] / combined['购买频次'].replace(0, 1)

combined['Expected_Loss'] = combined['Churn_Probability'] * combined['总消费金额']
combined_sorted = combined.reset_index().sort_values('Expected_Loss', ascending=False)
total_customers = len(combined_sorted)
print(f"全量可挽回客户数：{total_customers}")

def get_recall_rate(cover_ratio):
    if cover_ratio <= 0.20:
        return 0.30
    elif cover_ratio <= 0.40:
        return 0.25
    elif cover_ratio <= 0.60:
        return 0.20
    elif cover_ratio <= 0.80:
        return 0.15
    else:
        return 0.10

best_revenue = -1
best_ratio = 0
best_group = None

for ratio in np.arange(0.05, 1.01, 0.05):
    n_target = int(total_customers * ratio)
    if n_target == 0:
        continue
    group = combined_sorted.iloc[:n_target]
    avg_order = group['AvgOrderValue'].mean()
    recall = get_recall_rate(ratio)
    recalled_num = int(n_target * recall)
    revenue = recalled_num * avg_order
    if revenue > best_revenue:
        best_revenue = revenue
        best_ratio = ratio
        best_group = group.copy()

print("\n最优挽回方案（资金最大化）")
print(f"最优覆盖比例：{best_ratio*100:.0f}% 的客户（共 {len(best_group)} 人）")
print(f"该群体平均客单价：{best_group['AvgOrderValue'].mean():,.2f} 元")
print(f"预期召回率：{get_recall_rate(best_ratio)*100:.0f}%")
print(f"预计召回人数：{int(len(best_group) * get_recall_rate(best_ratio))} 人")
print(f"预计挽回资金（折扣前）：{best_revenue:,.2f} 元")

DISCOUNT_RATE = 0.10
net_revenue = best_revenue * (1 - DISCOUNT_RATE)
print(f"扣除 {DISCOUNT_RATE*100:.0f}% 折扣后净收入：{net_revenue:,.2f} 元")

# 更新全局变量
target = best_group
avg_order = target['AvgOrderValue'].mean()
best_recall_rate = get_recall_rate(best_ratio)
expected_recalled = int(len(target) * best_recall_rate)
expected_revenue = best_revenue
best_coverage_pct = best_ratio

# 导出最优名单
target_reset = target.reset_index()
target_reset[['Customer ID', '最近购买距今天数', '总消费金额', '客户层级', 'Churn_Probability', 'Expected_Loss']].to_csv(
    os.path.join(OUTPUT_DIR, 'target_recall_optimized.csv'),
    encoding='utf-8-sig',
    index=False
)
print("保存：target_recall_optimized.csv")

# 步骤 6：生成 PDF 报告
print("\n步骤 6：生成 PDF 报告")

def fmt_money(v):
    return f"{v:,.2f}"

def fmt_int(v):
    return f"{v:,}"

# 准备 level_stats
try:
    level_stats = pd.read_csv(os.path.join(OUTPUT_DIR, '消费等级流失统计表.csv'))
    level_stats = level_stats.set_index('消费等级')
except:
    combined['消费等级'] = pd.qcut(combined['总消费金额'], q=5, labels=['极低','低','中','高','极高'], duplicates='drop')
    level_stats = combined.groupby('消费等级', observed=False).agg(
        客户数=('总消费金额', 'count'),
        实际流失率=('实际是否流失(1=是)', 'mean'),
        平均预测概率=('Churn_Probability', 'mean'),
        平均消费=('总消费金额', 'mean')
    ).round(3)
    level_stats['客户占比(%)'] = (level_stats['客户数'] / level_stats['客户数'].sum() * 100).round(1)

total_target = len(target)
avg_order_val = avg_order
recall_rate_pct = best_recall_rate * 100
recalled_num = expected_recalled
revenue_before = expected_revenue
discount_pct = 10
revenue_after = net_revenue

pdf_path = os.path.join(OUTPUT_DIR, "综合分析报告_最终版_clean.pdf")

with PdfPages(pdf_path) as pdf:
    # 第1页：封面
    fig1 = plt.figure(figsize=(8.27, 11.69))
    ax1 = fig1.add_subplot(111)
    ax1.axis('off')
    ax1.text(0.5, 0.92, '零售客户流失分析与挽回策略报告',
             fontsize=24, ha='center', va='center', weight='bold', color='#1a3a5c')
    ax1.text(0.5, 0.87, f'生成日期：{datetime.now().strftime("%Y-%m-%d %H:%M")}',
             fontsize=12, ha='center', va='center', color='#666')
    ax1.axhline(y=0.82, xmin=0.1, xmax=0.9, color='#ccc', linewidth=1)

    roi_items = [
        ("目标客户数", f"{fmt_int(total_target)} 人"),
        ("平均客单价", f"{fmt_money(avg_order_val)} 元"),
        ("假设召回率", f"{recall_rate_pct:.0f}%"),
        ("预计挽回客户数", f"{fmt_int(recalled_num)} 人"),
        ("预计销售额（折扣前）", f"{fmt_money(revenue_before)} 元"),
        ("折扣率", f"{discount_pct}%"),
        ("扣除折扣后净收入", f"{fmt_money(revenue_after)} 元"),
    ]
    y_start = 0.75
    step = 0.065
    for i, (label, value) in enumerate(roi_items):
        y_pos = y_start - i * step
        ax1.text(0.20, y_pos, label + "：", fontsize=12, ha='right', va='center', color='#333')
        ax1.text(0.25, y_pos, value, fontsize=13, ha='left', va='center', weight='bold', color='#1a3a5c')

    action_y = y_start - len(roi_items) * step - 0.08
    ax1.text(0.15, action_y, '建议后续行动：', fontsize=13, ha='left', va='center', weight='bold', color='#1a3a5c')
    actions = [
        "1. 对目标客户名单进行 A/B 测试（测试组 10% vs 对照组 10%）",
        "2. 在第 45 天未交易时自动触发挽回邮件/优惠券",
        "3. 重点监控退货率高且近期不活跃的高价值客户"
    ]
    for j, action in enumerate(actions):
        ax1.text(0.18, action_y - 0.05 - j*0.045, action, fontsize=10, ha='left', va='center', color='#444')
    ax1.text(0.5, 0.06, '数据说明：基于 Online Retail II 数据集，时序切分防止泄露',
             fontsize=9, ha='center', va='center', color='#999')
    pdf.savefig(fig1)
    plt.close(fig1)

    # 第2~5页：图片
    img_map = [
        ('trend_monthly_sales.png', '月度销售额趋势'),
        ('pareto_curve.png', '客户价值帕累托曲线'),
        ('feature_importance.png', '流失预测特征重要性'),
        ('等级流失对比.png', '各消费等级流失对比')
    ]
    page_num = 2
    for img_name, title in img_map:
        img_path = os.path.join(OUTPUT_DIR, img_name)
        if os.path.exists(img_path):
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_subplot(111)
            ax.imshow(plt.imread(img_path))
            ax.axis('off')
            ax.text(0.5, 0.96, title, fontsize=16, ha='center', va='center', weight='bold', color='#1a3a5c')
            ax.text(0.95, 0.02, f'第 {page_num} 页', fontsize=9, ha='right', va='bottom', color='#999')
            pdf.savefig(fig)
            plt.close(fig)
            page_num += 1

    # 第6页：消费等级统计表
    fig6 = plt.figure(figsize=(8.27, 11.69))
    ax6 = fig6.add_subplot(111)
    ax6.axis('off')
    ax6.text(0.5, 0.94, '各消费等级流失统计', fontsize=18, ha='center', va='center', weight='bold', color='#1a3a5c')
    level_data = level_stats.reset_index()
    col_names = ['消费等级', '客户数', '实际流失率', '平均预测概率', '平均消费', '占比']
    table_rows = []
    for _, row in level_data.iterrows():
        table_rows.append([
            row['消费等级'],
            f"{row['客户数']:,}",
            f"{row['实际流失率']:.1%}",
            f"{row['平均预测概率']:.1%}",
            f"{row['平均消费']:,.0f}",
            f"{row['客户占比(%)']:.1f}%"
        ])
    table_data = [col_names] + table_rows
    table = ax6.table(cellText=table_data, loc='center', cellLoc='center', colWidths=[0.13]*6)
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    for j in range(len(col_names)):
        table[(0, j)].set_text_props(weight='bold', color='white')
        table[(0, j)].set_facecolor('#1a3a5c')
    for i in range(1, len(table_data)):
        for j in range(len(col_names)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f5f7fa')
    pdf.savefig(fig6)
    plt.close(fig6)

    # 第7页：ROI明细
    fig7 = plt.figure(figsize=(8.27, 11.69))
    ax7 = fig7.add_subplot(111)
    ax7.axis('off')
    ax7.text(0.5, 0.94, '挽回策略 ROI 计算明细', fontsize=18, ha='center', va='center', weight='bold', color='#1a3a5c')
    detail_items = [
        ("A. 目标客户数", f"{fmt_int(total_target)} 人"),
        ("B. 平均客单价", f"{fmt_money(avg_order_val)} 元"),
        ("C. 假设召回率", f"{recall_rate_pct:.0f}%"),
        ("D. 预计挽回人数 (A × C)", f"{fmt_int(recalled_num)} 人"),
        ("E. 预计销售额 (D × B)", f"{fmt_money(revenue_before)} 元"),
        ("F. 折扣率", f"{discount_pct}%"),
        ("G. 扣除折扣后净收入 (E × (1-F))", f"{fmt_money(revenue_after)} 元"),
    ]
    y_pos = 0.82
    for label, value in detail_items:
        ax7.text(0.15, y_pos, label, fontsize=12, ha='left', va='center', color='#333')
        ax7.text(0.75, y_pos, value, fontsize=12, ha='right', va='center', weight='bold', color='#1a3a5c')
        y_pos -= 0.065
    ax7.text(0.5, 0.15, '目标客户来源：基于随机森林预测流失概率，结合消费金额分层筛选',
             fontsize=10, ha='center', va='center', color='#666')
    ax7.text(0.5, 0.10, f'最优覆盖比例：前 {best_coverage_pct*100:.0f}% 客户（共 {fmt_int(total_target)} 人）',
             fontsize=10, ha='center', va='center', color='#666')
    pdf.savefig(fig7)
    plt.close(fig7)

print(f"PDF报告已生成：{pdf_path}，共 7 页")
print("所有步骤执行完毕。")
