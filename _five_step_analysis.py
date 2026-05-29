"""
5步量化分析 + EV投资决策 + 回测验证
将"粗胚数据(初赔)"作为个人模型，"最终赔率"作为市场模型
"""
import pandas as pd
import numpy as np
from datetime import datetime

# ─── 1. 读取数据 ───
df_open = pd.read_excel('竞彩足球初赔数据.xlsx')
df_close = pd.read_excel('竞彩足球最终赔率数据.xlsx')

print(f"初赔数据行数: {len(df_open)}")
print(f"最终赔率行数: {len(df_close)}")

# ─── 2. 清洗与匹配 ───
# 比赛标识
df_open['match_key'] = (
    df_open['日期'].astype(str).str[:10] + '|' +
    df_open['联赛'].astype(str) + '|' +
    df_open['主队 VS 客队'].astype(str)
)
df_close['match_key'] = (
    df_close['日期'].astype(str).str[:10] + '|' +
    df_close['联赛'].astype(str) + '|' +
    df_close['主队 VS 客队'].astype(str)
)

# 重命名列避免冲突
df_open = df_open.rename(columns={
    '胜赔率': '胜赔率_开',
    '平赔率': '平赔率_开',
    '负赔率': '负赔率_开',
    '赛果': '赛果_开',
    '比分': '比分_开',
})
df_close = df_close.rename(columns={
    '胜赔率': '胜赔率_关',
    '平赔率': '平赔率_关',
    '负赔率': '负赔率_关',
    '赛果': '赛果_关',
    '比分': '比分_关',
})

# Inner join
merged = pd.merge(
    df_open, df_close,
    on='match_key',
    how='inner',
    suffixes=('', '_close')
)

# 标准列
merged['日期'] = merged['日期'].astype(str).str[:10]
merged['联赛'] = merged['联赛_x'] if '联赛_x' in merged.columns else merged['联赛']
merged['主队'] = merged['主队 VS 客队'].str.split(' VS ').str[0]
merged['客队'] = merged['主队 VS 客队'].str.split(' VS ').str[1]
merged['赛果'] = merged['赛果_关']  # 用最终赔率表的赛果

# 只保留有效赛果
merged = merged[merged['赛果'].isin(['胜', '平', '负'])].copy()
print(f"匹配成功且有赛果的行数: {len(merged)}")

# ─── 3. 5步量化分析 ───

# 赔率列转数值
for col in ['胜赔率_开', '平赔率_开', '负赔率_开', '胜赔率_关', '平赔率_关', '负赔率_关']:
    merged[col] = pd.to_numeric(merged[col], errors='coerce')

merged = merged.dropna(subset=['胜赔率_关', '平赔率_关', '负赔率_关'])

# ─── 第一步：计算市场隐含概率（用最终赔率） ───
merged['胜隐含_市场'] = 1 / merged['胜赔率_关']
merged['平隐含_市场'] = 1 / merged['平赔率_关']
merged['负隐含_市场'] = 1 / merged['负赔率_关']
merged['隐含和_市场'] = merged['胜隐含_市场'] + merged['平隐含_市场'] + merged['负隐含_市场']

# ─── 第二步：抽水 → 真实概率 ───
merged['胜真实_市场'] = merged['胜隐含_市场'] / merged['隐含和_市场']
merged['平真实_市场'] = merged['平隐含_市场'] / merged['隐含和_市场']
merged['负真实_市场'] = merged['负隐含_市场'] / merged['隐含和_市场']
merged['抽水率'] = (merged['隐含和_市场'] - 1) * 100

# ─── 第三步：个人模型估算概率（用初赔的隐含概率作为"粗胚判断"） ───
merged['胜隐含_个人'] = 1 / merged['胜赔率_开']
merged['平隐含_个人'] = 1 / merged['平赔率_开']
merged['负隐含_个人'] = 1 / merged['负赔率_开']
merged['隐含和_个人'] = merged['胜隐含_个人'] + merged['平隐含_个人'] + merged['负隐含_个人']

merged['胜真实_个人'] = merged['胜隐含_个人'] / merged['隐含和_个人']
merged['平真实_个人'] = merged['平隐含_个人'] / merged['隐含和_个人']
merged['负真实_个人'] = merged['负隐含_个人'] / merged['隐含和_个人']

# ─── 第四步：计算期望值 EV ───
# EV = (个人概率 × 最终赔率) - 1
merged['EV_主胜'] = (merged['胜真实_个人'] * merged['胜赔率_关']) - 1
merged['EV_平局'] = (merged['平真实_个人'] * merged['平赔率_关']) - 1
merged['EV_客胜'] = (merged['负真实_个人'] * merged['负赔率_关']) - 1

# 找出最大EV的选项
ev_cols = ['EV_主胜', 'EV_平局', 'EV_客胜']
merged['最大EV'] = merged[ev_cols].max(axis=1)
merged['最大EV选项'] = merged[ev_cols].idxmax(axis=1).map({
    'EV_主胜': '胜', 'EV_平局': '平', 'EV_客胜': '负'
})
merged['最大EV值'] = merged['最大EV'] * 100  # 转为百分比

# ─── 第五步：投资纪律执行 ───
def investment_decision(ev_pct):
    if ev_pct < 5:
        return '不碰'
    elif ev_pct < 8:
        return '轻仓'
    else:
        return '正常仓位'

merged['投资决策'] = merged['最大EV值'].apply(investment_decision)

# 投资金额（假设20元/次，按仓位调整）
def bet_amount(decision):
    if decision == '不碰':
        return 0
    elif decision == '轻仓':
        return 20 * 0.5  # 轻仓投一半
    else:
        return 20  # 正常仓位全投

merged['投资金额'] = merged['投资决策'].apply(bet_amount)

# ─── 判断是否投中 ───
merged['投中'] = (merged['最大EV选项'] == merged['赛果']) & (merged['投资金额'] > 0)

# 回报计算
def calc_return(row):
    if row['投资金额'] == 0:
        return 0
    if row['最大EV选项'] == '胜':
        odds = row['胜赔率_关']
    elif row['最大EV选项'] == '平':
        odds = row['平赔率_关']
    else:
        odds = row['负赔率_关']
    if row['投中']:
        return row['投资金额'] * odds
    else:
        return 0

merged['回报'] = merged.apply(calc_return, axis=1)
merged['净盈亏'] = merged['回报'] - merged['投资金额']

# 个人概率 vs 市场概率 的差值（用于判断偏差大小）
merged['胜偏差'] = (merged['胜真实_个人'] - merged['胜真实_市场']) * 100
merged['平偏差'] = (merged['平真实_个人'] - merged['平真实_市场']) * 100
merged['负偏差'] = (merged['负真实_个人'] - merged['负真实_市场']) * 100

# ─── 4. 输出统计结果 ───
print("\n" + "="*70)
print("5步量化分析 - 整体统计报告")
print("="*70)

total = len(merged)
bet_count = (merged['投资金额'] > 0).sum()
hit_count = merged['投中'].sum()
total_invest = merged['投资金额'].sum()
total_return = merged['回报'].sum()
total_pnl = merged['净盈亏'].sum()

print(f"总比赛场次: {total}")
print(f"触发交易的场次: {bet_count} ({bet_count/total*100:.1f}%)")
hit_rate_str = f"{hit_count/bet_count*100:.1f}%" if bet_count > 0 else "N/A"
print(f"投中场次: {hit_count} ({hit_rate_str} 命中率)")
print(f"总投资金额: {total_invest:.0f} 元")
print(f"总回报金额: {total_return:.0f} 元")
print(f"总净盈亏: {total_pnl:+.0f} 元")
roi_str = f"{total_pnl/total_invest*100:+.1f}%" if total_invest > 0 else "N/A"
print(f"投资回报率: {roi_str}")

# ─── 按投资决策分组统计 ───
print("\n" + "-"*70)
print("按投资决策分组统计")
print("-"*70)
grouped = merged.groupby('投资决策').agg(
    场次=('投资金额', 'count'),
    投资总额=('投资金额', 'sum'),
    回报总额=('回报', 'sum'),
    净盈亏=('净盈亏', 'sum'),
    命中次数=('投中', 'sum'),
)
grouped['命中率'] = (grouped['命中次数'] / grouped['场次'] * 100).round(1)
grouped['回报率'] = (grouped['净盈亏'] / grouped['投资总额'] * 100).round(1)
print(grouped.to_string())

# ─── 按EV区间统计 ───
print("\n" + "-"*70)
print("按EV区间统计")
print("-"*70)
bins = [-float('inf'), 0, 5, 8, 15, 30, float('inf')]
labels = ['EV<0%', '0-5%', '5-8%', '8-15%', '15-30%', '>30%']
merged['EV区间'] = pd.cut(merged['最大EV值'], bins=bins, labels=labels)
ev_grouped = merged.groupby('EV区间', observed=True).agg(
    场次=('投资金额', 'count'),
    投资总额=('投资金额', 'sum'),
    回报总额=('回报', 'sum'),
    净盈亏=('净盈亏', 'sum'),
    命中次数=('投中', 'sum'),
)
ev_grouped['命中率'] = (ev_grouped['命中次数'] / ev_grouped['场次'] * 100).round(1)
ev_grouped['回报率'] = (ev_grouped['净盈亏'] / ev_grouped['投资总额'] * 100).round(1)
print(ev_grouped.to_string())

# ─── 按联赛统计 ───
print("\n" + "-"*70)
print("按联赛统计（交易活跃联赛TOP20）")
print("-"*70)
league_grp = merged[merged['投资金额'] > 0].groupby('联赛').agg(
    交易场次=('投资金额', 'count'),
    投资总额=('投资金额', 'sum'),
    回报总额=('回报', 'sum'),
    净盈亏=('净盈亏', 'sum'),
    命中次数=('投中', 'sum'),
)
league_grp['命中率'] = (league_grp['命中次数'] / league_grp['交易场次'] * 100).round(1)
league_grp['回报率'] = (league_grp['净盈亏'] / league_grp['投资总额'] * 100).round(1)
league_grp = league_grp.sort_values('交易场次', ascending=False).head(20)
print(league_grp.to_string())

# ─── 按选项类型统计 ───
print("\n" + "-"*70)
print("按投注选项统计（胜/平/负）")
print("-"*70)
option_grp = merged[merged['投资金额'] > 0].groupby('最大EV选项').agg(
    交易场次=('投资金额', 'count'),
    投资总额=('投资金额', 'sum'),
    回报总额=('回报', 'sum'),
    净盈亏=('净盈亏', 'sum'),
    命中次数=('投中', 'sum'),
)
option_grp['命中率'] = (option_grp['命中次数'] / option_grp['交易场次'] * 100).round(1)
option_grp['回报率'] = (option_grp['净盈亏'] / option_grp['投资总额'] * 100).round(1)
print(option_grp.to_string())

# ─── 核心逻辑验证：个人概率 > 市场概率 = 有价值 ───
print("\n" + "-"*70)
print("核心逻辑验证：个人概率 > 市场概率 是否有效？")
print("-"*70)

# 检查偏差方向与赛果的关系
for label, col, result in [('主胜', '胜偏差', '胜'), ('平局', '平偏差', '平'), ('客胜', '负偏差', '负')]:
    subset = merged[merged[col] > 0]  # 个人概率 > 市场概率
    if len(subset) > 0:
        hit = (subset['赛果'] == result).sum()
        rate = hit / len(subset) * 100
        print(f"  当个人概率 > 市场概率({label})时: {len(subset)}场, 实际打出{result}: {hit}场, 准确率: {rate:.1f}%")

# ─── 5. 详细交易记录抽样 ───
print("\n" + "-"*70)
print("交易记录抽样（最近10笔有交易的比赛）")
print("-"*70)
trades = merged[merged['投资金额'] > 0].sort_values('日期', ascending=False).head(10)
for _, row in trades.iterrows():
    result_mark = 'Y' if row['投中'] else 'N'
    print(f"  {row['日期']} | {row['联赛']:8s} | {row['主队']:6s}vs{row['客队']:6s} | "
          f"个人→{row['最大EV选项']} | EV={row['最大EV值']:.1f}% | "
          f"{row['投资决策']:4s} | 投{row['投资金额']:.0f}元 | "
          f"赛果={row['赛果']} | 回报={row['回报']:.0f}元 | {result_mark}")

# ─── 6. 最终可行性评估 ───
print("\n" + "="*70)
print("最终可行性评估")
print("="*70)
if total_pnl > 0:
    print(f"  [OK] 方法有效！整体盈利 {total_pnl:.0f} 元（回报率 {total_pnl/total_invest*100:+.1f}%）")
else:
    print(f"  [NO] 方法亏损 {total_pnl:.0f} 元（回报率 {total_pnl/total_invest*100:+.1f}%）")

print(f"  总交易场次: {bet_count}/{total} ({bet_count/total*100:.1f}%)")
hit_rate_str2 = f"{hit_count}/{bet_count} ({hit_count/bet_count*100:.1f}%)" if bet_count > 0 else "N/A"
print(f"  命中率: {hit_rate_str2}")
print(f"  总投资: {total_invest:.0f} 元 | 总回报: {total_return:.0f} 元 | 净盈亏: {total_pnl:+.0f} 元")

if bet_count > 0:
    # 夏普比率简化版
    daily_returns = merged[merged['投资金额'] > 0].groupby('日期')['净盈亏'].sum()
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe = daily_returns.mean() / daily_returns.std() * (252 ** 0.5)
        print(f"  简化夏普比率: {sharpe:.2f}（>1为良好）")

    # 最大回撤
    merged_sorted = merged[merged['投资金额'] > 0].sort_values('日期')
    merged_sorted['累计盈亏'] = merged_sorted['净盈亏'].cumsum()
    max_drawdown = 0
    peak = 0
    for val in merged_sorted['累计盈亏']:
        if val > peak:
            peak = val
        dd = peak - val
        if dd > max_drawdown:
            max_drawdown = dd
    print(f"  最大回撤: {max_drawdown:.0f} 元")

print("\n注意事项:")
print("  1. 本分析将'初赔隐含概率'作为个人模型估算，属于简化处理")
print("  2. 实际应用中，个人模型需基于预期进球数/近期状态/历史数据独立构建")
print("  3. EV>5%才出手的原则大大降低了交易频率，但提高了单笔质量")
print("  4. 历史回测存在过拟合风险，实盘需持续验证")

# ─── 保存结果 ───
merged.to_excel('_5步分析结果.xlsx', index=False)
print("\n详细结果已保存至 _5步分析结果.xlsx")