import numpy as np
import pandas as pd
from collections import Counter
import warnings

from features import (
    load_both_odds_data, add_time_features, add_odds_features,
    get_season_stage, make_result_labels
)
from config import FEATURE_COLS_NO_DANGUAN
from comprehensive_analysis import (
    step1_data_overview_and_clean,
    step2_three_layer_sample,
    step3a_probability_statistics,
    step3b_machine_learning,
    step3c_market_economics,
    step4_validation,
    step5_report
)


def run_single_analysis(data, target_odds, file_label='初赔'):
    """对单个数据源执行完整5步分析"""
    w, d, l = target_odds

    print(f'')
    print(f'╔{"═"*58}╗')
    print(f'║  [{file_label}] 全维度量化分析                    ║')
    print(f'║  目标赔率: 胜={w} / 平={d} / 负={l}                  ║')
    print(f'╚{"═"*58}╝')

    data = add_time_features(data)
    data = add_odds_features(data)
    data['stage'] = data['month'].apply(get_season_stage)

    layers, sample_data = step2_three_layer_sample(data, target_odds)
    step3a_res = step3a_probability_statistics(data, sample_data, target_odds, layers)
    step3b_res = step3b_machine_learning(data, target_odds)
    step3c_res = step3c_market_economics(data, target_odds)
    step4_res = step4_validation(step3a_res, step3b_res, step3c_res, sample_data, target_odds)
    step5_report(data, layers, step3a_res, step3b_res, step3c_res, step4_res, target_odds, sample_data)

    return {
        'step3a': step3a_res,
        'step3b': step3b_res,
        'step3c': step3c_res,
        'step4': step4_res
    }


def extract_comparison_metrics(opening_result, closing_result):
    """从两个结果中提取对比指标"""
    def get_ev(res):
        return {k: v for k, v in res['step3a']['ev'].items()}

    def get_ml_proba(res):
        return res['step3b']['ml_proba']

    def get_signal(res):
        return res['step4']['signal_cross_validation']

    def get_bootstrap(res):
        return res['step4']['bootstrap']

    def get_kelly(res):
        return res['step4']['kelly']

    opening_ev = get_ev(opening_result)
    closing_ev = get_ev(closing_result)
    opening_ml = get_ml_proba(opening_result)
    closing_ml = get_ml_proba(closing_result)

    return {
        'ev_comparison': {
            '初赔': opening_ev,
            '终赔': closing_ev,
            '变化': {
                k: round(closing_ev[k] - opening_ev[k], 4) for k in opening_ev
            }
        },
        'ml_comparison': {
            '初赔': opening_ml,
            '终赔': closing_ml,
            '变化': {
                k: round(closing_ml[k] - opening_ml[k], 4) for k in opening_ml
            }
        },
        'signal_comparison': {
            '初赔': get_signal(opening_result)['final_signal'],
            '终赔': get_signal(closing_result)['final_signal'],
            '初赔共识': get_signal(opening_result)['consensus'],
            '终赔共识': get_signal(closing_result)['consensus']
        },
        'bootstrap_comparison': {
            '初赔EV均值': get_bootstrap(opening_result)['ev_mean'],
            '终赔EV均值': get_bootstrap(closing_result)['ev_mean'],
            '初赔EV95CI': get_bootstrap(opening_result)['ev_95ci'],
            '终赔EV95CI': get_bootstrap(closing_result)['ev_95ci']
        },
        'kelly_comparison': {
            '初赔全额': get_kelly(opening_result)['full_kelly'],
            '终赔全额': get_kelly(closing_result)['full_kelly'],
            '初赔半凯利': get_kelly(opening_result)['half_kelly'],
            '终赔半凯利': get_kelly(closing_result)['half_kelly']
        }
    }


def run_dual_analysis(target_odds, show_data_overview=True):
    """双赔率对比分析: 同时分析初赔和终赔"""
    w, d, l = target_odds

    print('')
    print('╔' + '═' * 58 + '╗')
    print('║  双赔率综合对比分析                                ║')
    print('║  目标赔率: 胜={} / 平={} / 负={}                         ║'.format(w, d, l))
    print('╚' + '═' * 58 + '╝')
    print('')

    # 加载两个数据源
    print('加载数据...')
    opening_data, closing_data = load_both_odds_data()

    print(f'  初赔数据: {len(opening_data)} 场')
    print(f'  终赔数据: {len(closing_data)} 场')

    if show_data_overview:
        print(f'\n  初赔 - 时间跨度: {opening_data["date"].min().date()} ~ {opening_data["date"].max().date()}')
        print(f'  终赔 - 时间跨度: {closing_data["date"].min().date()} ~ {closing_data["date"].max().date()}')

        o_leagues = opening_data['league'].nunique()
        c_leagues = closing_data['league'].nunique()
        print(f'  初赔联赛数: {o_leagues} | 终赔联赛数: {c_leagues}')

        o_home = len(opening_data[opening_data['result'] == '胜']) / len(opening_data) * 100
        c_home = len(closing_data[closing_data['result'] == '胜']) / len(closing_data) * 100
        print(f'  初赔主胜率: {o_home:.1f}% | 终赔主胜率: {c_home:.1f}%')

    # 分别运行分析
    print(f'\n{"="*60}')
    print(f'  >>> 开始分析 [初赔数据]')
    print(f'{"="*60}')
    opening_result = run_single_analysis(opening_data, target_odds, '初赔')

    print(f'\n{"="*60}')
    print(f'  >>> 开始分析 [终赔数据]')
    print(f'{"="*60}')
    closing_result = run_single_analysis(closing_data, target_odds, '终赔')

    # 对比分析
    comparison = extract_comparison_metrics(opening_result, closing_result)
    print_dual_comparison_report(target_odds, comparison)

    return {
        'target_odds': {'主胜': w, '平局': d, '客胜': l},
        'opening': opening_result,
        'closing': closing_result,
        'comparison': comparison
    }


def print_dual_comparison_report(target_odds, comparison):
    print('')
    print('╔' + '═' * 60 + '╗')
    print('║        ★ 双赔率对比分析报告 ★                     ║')
    print('╚' + '═' * 60 + '╝')
    print('')

    # 1. 基本面对比
    print('  ┌──────────────────────────────────────────────────────────────────┐')
    print('  │  1. 基本面数据对比                                              │')
    print('  ├────────────────────────────┬─────────────────┬──────────────────┤')
    print('  │  指标                      │  初赔           │  终赔            │')
    print('  ├────────────────────────────┼─────────────────┼──────────────────┤')

    print(f'  │  目标主胜赔率              │  {target_odds[0]:<14.2f}│  {target_odds[0]:<16.2f}│')
    print(f'  │  目标平局赔率              │  {target_odds[1]:<14.2f}│  {target_odds[1]:<16.2f}│')
    print(f'  │  目标客胜赔率              │  {target_odds[2]:<14.2f}│  {target_odds[2]:<16.2f}│')
    print(f'  │  市场隐含主胜概率          │  {1/target_odds[0]/(1/target_odds[0]+1/target_odds[1]+1/target_odds[2])*100:<13.2f}%│  {1/target_odds[0]/(1/target_odds[0]+1/target_odds[1]+1/target_odds[2])*100:<15.2f}%│')
    print(f'  ├────────────────────────────┼─────────────────┼──────────────────┤')

    # EV对比
    ev_op = comparison['ev_comparison']['初赔']
    ev_cl = comparison['ev_comparison']['终赔']
    for lbl in ['主胜', '平局', '客胜']:
        print(f'  │  EV({lbl})                  │  {ev_op[lbl]:<+13.4f}│  {ev_cl[lbl]:<+16.4f}│')

    print(f'  ├────────────────────────────┼─────────────────┼──────────────────┤')

    # ML对比
    ml_op = comparison['ml_comparison']['初赔']
    ml_cl = comparison['ml_comparison']['终赔']
    for lbl in ['主胜', '平局', '客胜']:
        print(f'  │  ML概率({lbl})              │  {ml_op[lbl]:<13.2%}│  {ml_cl[lbl]:<16.2%}│')

    print(f'  ├────────────────────────────┼─────────────────┼──────────────────┤')

    # 信号对比
    sig = comparison['signal_comparison']
    print(f'  │  最终信号                  │  {str(sig["初赔"]):<15}│  {str(sig["终赔"]):<16}│')
    print(f'  │  信号共识度                │  {sig["初赔共识"]:<15}│  {sig["终赔共识"]:<16}│')
    print(f'  └────────────────────────────┴─────────────────┴──────────────────┘')
    print('')

    # 2. 关键变化
    print('  ┌─ 2. 关键指标变化 ─────────────────────────────────────────────────┐')
    ev_change = comparison['ev_comparison']['变化']
    ml_change = comparison['ml_comparison']['变化']
    boot = comparison['bootstrap_comparison']
    kelly = comparison['kelly_comparison']

    for lbl in ['主胜', '平局', '客胜']:
        print(f'  │  EV({lbl})变化: {ev_change[lbl]:+8.4f}  |  ML概率({lbl})变化: {ml_change[lbl]:+8.2%} │')
    print(f'  │                                                                    │')
    print(f'  │  初赔EV 95%CI: [{boot["初赔EV95CI"][0]:.4f}, {boot["初赔EV95CI"][1]:.4f}]                      │')
    print(f'  │  终赔EV 95%CI: [{boot["终赔EV95CI"][0]:.4f}, {boot["终赔EV95CI"][1]:.4f}]                      │')
    print(f'  │                                                                    │')
    print(f'  │  初赔全额凯利: {kelly["初赔全额"]:.2%}  |  初赔半凯利: {kelly["初赔半凯利"]:.2%}            │')
    print(f'  │  终赔全额凯利: {kelly["终赔全额"]:.2%}  |  终赔半凯利: {kelly["终赔半凯利"]:.2%}            │')
    print(f'  └────────────────────────────────────────────────────────────────────┘')
    print('')

    # 3. 综合研判
    signals = [sig["初赔"], sig["终赔"]]
    valid_signals = [s for s in signals if s]
    if len(set(valid_signals)) == 1 and len(valid_signals) == 2:
        conclusion = f'初赔和终赔分析均指向 [{valid_signals[0]}]，结论高度一致'
    elif len(set(valid_signals)) == 2:
        conclusion = f'初赔指向 [{valid_signals[0]}]，终赔指向 [{valid_signals[1]}]，结论分歧，以终赔为准'
    elif valid_signals:
        conclusion = f'仅{valid_signals[0]}数据有明确信号'
    else:
        conclusion = '两数据源均无明确信号'

    print(f'  ┌─ 3. 最终综合结论 ───────────────────────────────────────────┐')
    print(f'  │  {conclusion}')
    print(f'  │')
    print(f'  │  建议:')
    if boot['初赔EV95CI'][0] > 0 and boot['终赔EV95CI'][0] > 0:
        print(f'  │  ✓ 两数据源 EV 下界均为正，可考虑轻仓介入')
        print(f'  │  参考仓位: 保守凯利 {min(kelly["初赔半凯利"], kelly["终赔半凯利"]):.2%}')
    elif boot['初赔EV95CI'][0] > 0 or boot['终赔EV95CI'][0] > 0:
        print(f'  │  ⚠ 仅单数据源 EV 下界为正，需更谨慎')
        print(f'  │  参考仓位: 保守凯利 {min(kelly["初赔半凯利"], kelly["终赔半凯利"], 0.03):.2%}')
    else:
        print(f'  │  ✗ 两数据源 EV 下界均为负，不建议投注')
    print(f'  │')
    print(f'  │  核心差异解读:')
    if abs(ev_change['主胜']) > 0.03:
        print(f'  │  初赔→终赔 EV 变化 {ev_change["主胜"]:+.4f}（主胜方向）')
        print(f'  │  说明市场资金流入使主胜期望发生变化')
    else:
        print(f'  │  初赔→终赔 EV 变化较小，市场对该方向定价基本稳定')
    print(f'  └────────────────────────────────────────────────────────────┘')
    print('')
    print('═' * 62)
    print('  【免责声明】本报告基于两个独立数据源分析')
    print('  仅供参考，不构成投注建议，请理性决策。')
    print('═' * 62)
    print('')


if __name__ == '__main__':
    import sys
    w = float(sys.argv[1]) if len(sys.argv) > 1 else 1.75
    d = float(sys.argv[2]) if len(sys.argv) > 2 else 3.80
    l = float(sys.argv[3]) if len(sys.argv) > 3 else 3.40
    run_dual_analysis((w, d, l))