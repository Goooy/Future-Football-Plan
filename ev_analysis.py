import pandas as pd
import numpy as np

# ==================== 配置 ====================
FILE_INITIAL = "竞彩足球初赔数据.xlsx"
FILE_FINAL   = "竞彩足球最终赔率数据.xlsx"
OUTPUT_EXCEL = "EV分析结果.xlsx"

BINS = [1.5, 2.0, 3.0, 5.0, float('inf')]
LABELS = ['1.50-2.00', '2.01-3.00', '3.01-5.00', '>5.00']

EV_THRESHOLD = 0.05

# ==================== 辅助函数 ====================
def calculate_ev(row, probs):
    odds = [row['胜赔率'], row['平赔率'], row['负赔率']]
    outcomes = ['胜', '平', '负']
    max_ev = -1
    best_outcome = None
    for i, outcome in enumerate(outcomes):
        if odds[i] > 0:
            ev = probs[outcome] * odds[i] - 1
            if ev > max_ev:
                max_ev = ev
                best_outcome = outcome
    if max_ev > EV_THRESHOLD:
        return best_outcome, max_ev, True
    else:
        return None, max_ev, False

def analyze_excel(file_path, sheet_name=0):
    print(f"\n正在分析文件: {file_path}")
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    
    df.columns = df.columns.str.strip()
    
    required_cols = ['胜赔率', '平赔率', '负赔率', '赛果']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"文件 {file_path} 中缺少列: {col}")
    
    df = df[(df['胜赔率'] >= 1.5) & (df['平赔率'] >= 1.5) & (df['负赔率'] >= 1.5)].copy()
    print(f"符合条件的比赛数量: {len(df)}")
    
    df['赔率区间'] = pd.cut(df['胜赔率'], bins=BINS, labels=LABELS, right=False)
    
    interval_probs = {}
    for interval in df['赔率区间'].unique():
        sub = df[df['赔率区间'] == interval]
        total = len(sub)
        if total == 0:
            continue
        p_win = (sub['赛果'] == '胜').sum() / total
        p_draw = (sub['赛果'] == '平').sum() / total
        p_lose = (sub['赛果'] == '负').sum() / total
        interval_probs[interval] = {'胜': p_win, '平': p_draw, '负': p_lose}
        print(f"区间 {interval}: 样本数 {total}, 胜率 {p_win:.1%}, 平率 {p_draw:.1%}, 负率 {p_lose:.1%}")
    
    results = []
    total_bets = 0
    total_hits = 0
    total_profit = 0.0
    
    for idx, row in df.iterrows():
        interval = row['赔率区间']
        probs = interval_probs.get(interval, None)
        if probs is None:
            continue
        best, ev, should_bet = calculate_ev(row, probs)
        actual = row['赛果']
        profit = 0
        if should_bet:
            total_bets += 1
            if best == actual:
                total_hits += 1
                profit = row[best + '赔率'] - 1
            else:
                profit = -1
            total_profit += profit
        results.append({
            '胜赔率': row['胜赔率'],
            '平赔率': row['平赔率'],
            '负赔率': row['负赔率'],
            '赔率区间': interval,
            '个人胜率': probs['胜'],
            '个人平率': probs['平'],
            '个人负率': probs['负'],
            'EV最佳选项': best if best else '无',
            'EV值': ev,
            '是否投注': should_bet,
            '投注选项': best if should_bet else '',
            '实际赛果': actual,
            '盈亏(单位)': profit
        })
    
    summary = {
        '文件': file_path,
        '符合条件场次': len(df),
        '投注场次': total_bets,
        '命中场次': total_hits,
        '命中率': total_hits / total_bets if total_bets > 0 else 0,
        '总盈亏(单位)': total_profit,
        '收益率': total_profit / total_bets if total_bets > 0 else 0,
    }
    return results, summary

# ==================== 主程序 ====================
if __name__ == "__main__":
    res_initial, sum_initial = analyze_excel(FILE_INITIAL)
    res_final, sum_final = analyze_excel(FILE_FINAL)
    
    all_results = []
    all_results.extend(res_initial)
    all_results.extend(res_final)
    
    print("\n" + "="*60)
    print("分析完成！汇总统计：")
    print("="*60)
    for s in [sum_initial, sum_final]:
        print(f"{s['文件']}: 符合条件{s['符合条件场次']}场, 投注{s['投注场次']}场, 命中{s['命中场次']}场, 命中率{s['命中率']:.1%}, 总盈亏{s['总盈亏(单位)']:.2f}, 收益率{s['收益率']:.1%}")
    
    df_out = pd.DataFrame(all_results)
    df_out.to_excel(OUTPUT_EXCEL, index=False)
    print(f"\n详细结果已保存至 {OUTPUT_EXCEL}")