import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from collections import Counter
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from datetime import datetime, timedelta
import warnings

try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False

from config import EXCEL_PATH
from features import (
    load_and_parse_excel, extract_base_dataframe, add_time_features,
    add_odds_features, make_result_labels, get_season_stage
)
from config import (
    FEATURE_COLS_NO_DANGUAN,
    DEFAULT_MONTH, DEFAULT_DOW, DEFAULT_IS_WEEKEND,
    DEFAULT_LEAGUE_ENC, DEFAULT_HOME_ENC, DEFAULT_AWAY_ENC, DEFAULT_STAGE_ENC
)


# ============================================================
# 第一步：数据加载与预处理
# ============================================================

def step1_data_overview_and_clean():
    df = load_and_parse_excel(EXCEL_PATH)
    data = extract_base_dataframe(df)

    print('=' * 60)
    print('  第一步：数据加载与预处理')
    print('=' * 60)
    print(f'')
    print(f'  ■ 原始数据总场次: {len(data)}')

    # 时间跨度
    min_date = data['date'].min()
    max_date = data['date'].max()
    print(f'  ■ 时间跨度: {min_date.date()} ~ {max_date.date()} (共{(max_date-min_date).days}天)')

    # 所有联赛及场次
    league_counts = data['league'].value_counts()
    print(f'  ■ 联赛数量: {len(league_counts)}')
    print(f'  ■ 联赛分布:')
    for league, count in league_counts.items():
        print(f'      {league}: {count}场')

    # 所有数据字段
    print(f'  ■ 数据字段: {list(data.columns)}')

    print(f'')
    print(f'  ── 数据清洗 ──')

    # 1. 统一联赛名称
    league_name_map = {}
    league_set = data['league'].unique()
    for l in league_set:
        unified = l.replace('　', '').replace(' ', '').strip()
        league_name_map[l] = unified
    data['league'] = data['league'].map(league_name_map)
    print(f'  [清洗] 联赛名称已统一')

    # 2. 删除赔率为空的记录
    before = len(data)
    data = data.dropna(subset=['win_odds', 'draw_odds', 'lose_odds'])
    after = len(data)
    print(f'  [清洗] 删除赔率为空: {before-after}条 (剩余{after}条)')

    # 3. 剔除胜赔<1.05的异常比赛
    before = len(data)
    data = data[data['win_odds'] >= 1.05]
    after = len(data)
    print(f'  [清洗] 剔除胜赔<1.05: {before-after}条 (剩余{after}条)')

    # 4. 确保结果列为"胜/平/负"
    result_counts = data['result'].value_counts()
    print(f'  [清洗] 结果分布: 胜{result_counts.get("胜", 0)} / 平{result_counts.get("平", 0)} / 负{result_counts.get("负", 0)}')

    print(f'')
    print(f'  ■ 清洗后有效数据量: {len(data)} 场')
    print(f'  ■ 胜率: {result_counts.get("胜", 0)/len(data)*100:.1f}%')
    print(f'  ■ 平率: {result_counts.get("平", 0)/len(data)*100:.1f}%')
    print(f'  ■ 负率: {result_counts.get("负", 0)/len(data)*100:.1f}%')
    print(f'=' * 60)
    print(f'')

    return data


# ============================================================
# 第二步：构建三层分析样本
# ============================================================

def step2_three_layer_sample(data, target_odds):
    w, d, l = target_odds
    print('=' * 60)
    print(f'  第二步：构建三层分析样本')
    print(f'  目标赔率: 胜={w}, 平={d}, 负={l}')
    print('=' * 60)

    target_fp_wd = w - d
    target_fp_dl_ratio = d / l
    target_return = 1 / (1 / w + 1 / d + 1 / l)

    layers = {}

    # 2.1 精确匹配层 (±0.05)
    exact_mask = (
        (data['win_odds'] >= w - 0.05) & (data['win_odds'] <= w + 0.05) &
        (data['draw_odds'] >= d - 0.05) & (data['draw_odds'] <= d + 0.05) &
        (data['lose_odds'] >= l - 0.05) & (data['lose_odds'] <= l + 0.05)
    )
    exact = data[exact_mask]
    print(f'')
    print(f'  ■ 精确匹配层 (±0.05)')
    print(f'     样本量: {len(exact)}')
    if len(exact) > 0:
        ef = exact['result'].value_counts(normalize=True) * 100
        print(f'     赛果分布: 胜{ef.get("胜",0):.1f}% / 平{ef.get("平",0):.1f}% / 负{ef.get("负",0):.1f}%')
        el = exact['league'].value_counts()
        print(f'     涉及联赛: {", ".join(f"{l}({c})" for l,c in el.items())}')
    layers['exact'] = {
        'sample_size': len(exact),
        'result_freq': {
            '胜': float(exact['result'].value_counts(normalize=True).get('胜', 0)),
            '平': float(exact['result'].value_counts(normalize=True).get('平', 0)),
            '负': float(exact['result'].value_counts(normalize=True).get('负', 0))
        } if len(exact) > 0 else {'胜': 0, '平': 0, '负': 0},
        'need_expansion': len(exact) < 50
    }

    # 2.2 精密扩样层 (±5%)
    narrow_mask_5 = (
        (data['fingerprint_wd'] >= target_fp_wd * (1 - 0.05)) &
        (data['fingerprint_wd'] <= target_fp_wd * (1 + 0.05)) &
        (data['fingerprint_dl_ratio'] >= target_fp_dl_ratio * (1 - 0.05)) &
        (data['fingerprint_dl_ratio'] <= target_fp_dl_ratio * (1 + 0.05)) &
        (data['return_rate'] >= target_return * (1 - 0.05)) &
        (data['return_rate'] <= target_return * (1 + 0.05))
    )
    narrow5 = data[narrow_mask_5]
    print(f'')
    print(f'  ■ 精密扩样层 (±5%)')
    print(f'     样本量: {len(narrow5)}')
    if len(narrow5) > 0:
        nf = narrow5['result'].value_counts(normalize=True) * 100
        print(f'     赛果分布: 胜{nf.get("胜",0):.1f}% / 平{nf.get("平",0):.1f}% / 负{nf.get("负",0):.1f}%')
    layers['narrow_5pct'] = {
        'sample_size': len(narrow5),
        'result_freq': {
            '胜': float(narrow5['result'].value_counts(normalize=True).get('胜', 0)),
            '平': float(narrow5['result'].value_counts(normalize=True).get('平', 0)),
            '负': float(narrow5['result'].value_counts(normalize=True).get('负', 0))
        } if len(narrow5) > 0 else {'胜': 0, '平': 0, '负': 0}
    }

    # 2.3 宽幅参考层 (±15%)
    wide_mask_15 = (
        (data['fingerprint_wd'] >= target_fp_wd * (1 - 0.15)) &
        (data['fingerprint_wd'] <= target_fp_wd * (1 + 0.15)) &
        (data['fingerprint_dl_ratio'] >= target_fp_dl_ratio * (1 - 0.15)) &
        (data['fingerprint_dl_ratio'] <= target_fp_dl_ratio * (1 + 0.15)) &
        (data['return_rate'] >= target_return * (1 - 0.15)) &
        (data['return_rate'] <= target_return * (1 + 0.15))
    )
    wide15 = data[wide_mask_15]
    print(f'')
    print(f'  ■ 宽幅参考层 (±15%)')
    print(f'     样本量: {len(wide15)}')
    if len(wide15) > 0:
        wf = wide15['result'].value_counts(normalize=True) * 100
        print(f'     赛果分布: 胜{wf.get("胜",0):.1f}% / 平{wf.get("平",0):.1f}% / 负{wf.get("负",0):.1f}%')
    layers['wide_15pct'] = {
        'sample_size': len(wide15),
        'result_freq': {
            '胜': float(wide15['result'].value_counts(normalize=True).get('胜', 0)),
            '平': float(wide15['result'].value_counts(normalize=True).get('平', 0)),
            '负': float(wide15['result'].value_counts(normalize=True).get('负', 0))
        } if len(wide15) > 0 else {'胜': 0, '平': 0, '负': 0}
    }

    # 2.4 扩样验证
    print(f'')
    print(f'  ── 扩样验证 ──')
    passed = True
    for result in ['胜', '平', '负']:
        vals = []
        labels = []
        for label in ['exact', 'narrow_5pct', 'wide_15pct']:
            if layers[label]['sample_size'] > 0:
                vals.append(layers[label]['result_freq'][result] * 100)
                labels.append(label)
        if len(vals) >= 2:
            max_diff = max(vals) - min(vals)
            status = '通过' if max_diff <= 3 else '未通过'
            if max_diff > 3:
                passed = False
            print(f'     {result}: 三层极差={max_diff:.2f}% → {status}')

    print(f'')
    if passed:
        print(f'  ✓ 扩样验证: 通过 (各层频率差异≤3%)')
    else:
        print(f'  ✗ 扩样验证: 未通过 (存在>3%的差异)')
    print(f'=' * 60)
    print(f'')

    layers['validation_passed'] = passed
    return layers, narrow5 if len(narrow5) > 0 else wide15


# ============================================================
# 第三步A：概率统计之眼
# ============================================================

def step3a_probability_statistics(data, sample_data, target_odds, layers):
    w, d, l = target_odds
    print('=' * 60)
    print('  第三步A：概率统计之眼')
    print('=' * 60)

    # 市场去水概率
    implied = np.array([1 / w, 1 / d, 1 / l])
    total_implied = implied.sum()
    market_prob = implied / total_implied * 100

    # 三层加权实际频率 (宽幅层权重0.5, 精密层0.3, 精确层0.2)
    total_weight = 0
    weighted_freq = {'胜': 0, '平': 0, '负': 0}
    layer_weights = {'exact': 0.2, 'narrow_5pct': 0.3, 'wide_15pct': 0.5}
    for layer_name, lw in layer_weights.items():
        if layers[layer_name]['sample_size'] > 0:
            for r in ['胜', '平', '负']:
                weighted_freq[r] += layers[layer_name]['result_freq'][r] * lw
            total_weight += lw
    if total_weight > 0:
        for r in weighted_freq:
            weighted_freq[r] = weighted_freq[r] / total_weight * 100

    # 概率偏差表
    labels = ['主胜', '平局', '客胜']
    odds_map = {'主胜': '胜', '平局': '平', '客胜': '负'}
    print(f'')
    print(f'  ┌─ 概率偏差分析 ─────────────────────────────────┐')
    print(f'  │ {"结果":<6} {"市场概率":<10} {"实际频率":<10} {"偏差":<10} {"判断":<10} │')
    print(f'  ├─────────────────────────────────────────────────┤')
    for lbl in labels:
        r = odds_map[lbl]
        mp = market_prob[labels.index(lbl)]
        ap = weighted_freq[r]
        bias = ap - mp
        judgement = '低估↑' if bias > 1 else ('高估↓' if bias < -1 else '合理')
        print(f'  │ {lbl:<6} {mp:<8.2f}% {ap:<8.2f}% {bias:<+8.2f}% {judgement:<10} │')
    print(f'  └─────────────────────────────────────────────────┘')

    # 卡方检验
    n = max(layers['narrow_5pct']['sample_size'], layers['wide_15pct']['sample_size'], 1)
    observed = np.array([weighted_freq['胜'] / 100 * n,
                         weighted_freq['平'] / 100 * n,
                         weighted_freq['负'] / 100 * n])
    expected = np.array([market_prob[0] / 100 * n,
                         market_prob[1] / 100 * n,
                         market_prob[2] / 100 * n])
    observed = np.maximum(observed, 1)
    expected = np.maximum(expected, 1)
    chi2, p_value = sp_stats.chisquare(f_obs=observed, f_exp=expected)

    print(f'')
    print(f'  ┌─ 卡方检验 ────────────────────────────────────┐')
    print(f'  │ 卡方统计量: {chi2:.4f}')
    print(f'  │ P值:       {p_value:.4f}')
    print(f'  │ 显著性:   {"显著 (P<0.05)" if p_value < 0.05 else "不显著 (P≥0.05)"}')
    if p_value < 0.05:
        print(f'  │ 结论: 市场存在系统性偏差')
    else:
        print(f'  │ 结论: 市场概率与实际频率无显著差异')
    print(f'  └────────────────────────────────────────────────┘')

    # 贝叶斯后验
    prior_alpha = market_prob[0] / 100 * n + 1
    prior_beta = (1 - market_prob[0] / 100) * n + 1
    post_alpha = prior_alpha + weighted_freq['胜'] / 100 * n
    post_beta = prior_beta + (100 - weighted_freq['胜']) / 100 * n
    post_mean = post_alpha / (post_alpha + post_beta) * 100
    hdi_low = max(0, sp_stats.beta.ppf(0.025, post_alpha, post_beta) * 100)
    hdi_high = min(100, sp_stats.beta.ppf(0.975, post_alpha, post_beta) * 100)
    expected_diff = post_mean - market_prob[0]

    print(f'')
    print(f'  ┌─ 贝叶斯后验估计 ──────────────────────────────┐')
    print(f'  │ 市场先验(主胜):      {market_prob[0]:.2f}%')
    print(f'  │ 贝叶斯后验均值:      {post_mean:.2f}%')
    print(f'  │ 95%最高密度区间:    [{hdi_low:.2f}%, {hdi_high:.2f}%]')
    print(f'  │ 预期差:             {expected_diff:+.2f}%')
    print(f'  │ {"✓ 后验概率高于先验,存在价值低估" if expected_diff > 0 else "✗ 后验概率低于先验,存在价值高估"}')
    print(f'  └────────────────────────────────────────────────┘')

    # EV核算
    print(f'')
    print(f'  ┌─ EV核算 (期望收益) ───────────────────────────┐')
    print(f'  │ {"结果":<6} {"频率":<8} {"赔率":<8} {"期望收益":<12} {"判断":<10} │')
    print(f'  ├────────────────────────────────────────────────┤')
    evs = {}
    for i, (lbl, r) in enumerate(zip(labels, ['胜', '平', '负'])):
        freq = weighted_freq[r] / 100
        odds = [w, d, l][i]
        ev = freq * odds - 1
        evs[r] = ev
        mark = '✓ 正期望' if ev > 0 else ('✗ 负期望' if ev < 0 else '= 中性')
        print(f'  │ {lbl:<6} {freq*100:<6.2f}% {odds:<6.2f} {ev:<+10.4f} {mark:<10} │')
    print(f'  └────────────────────────────────────────────────┘')
    print(f'=' * 60)
    print(f'')

    return {
        'market_prob': market_prob.tolist(),
        'weighted_freq': list(weighted_freq.values()),
        'bias_percent': [weighted_freq[r] - market_prob[i] for i, (lbl, r) in enumerate(zip(labels, ['胜', '平', '负']))],
        'chi2': {'stat': chi2, 'p_value': p_value, 'significant': p_value < 0.05},
        'bayesian': {
            'prior': market_prob[0],
            'posterior_mean': post_mean,
            'hdi_low': hdi_low,
            'hdi_high': hdi_high,
            'expected_diff': expected_diff
        },
        'ev': {labels[i]: evs[r] for i, (lbl, r) in enumerate(zip(labels, ['胜', '平', '负']))}
    }


# ============================================================
# 第三步B：机器学习之脑 (含XGBoost + 自动调优)
# ============================================================

def step3b_machine_learning(data, target_odds):
    w, d, l = target_odds
    print('=' * 60)
    print('  第三步B：机器学习之脑')
    print('=' * 60)

    # 特征工程
    sorted_data = data.sort_values('date').copy()
    all_teams = pd.concat([sorted_data['home_team'], sorted_data['away_team']]).unique()
    team_enc = LabelEncoder().fit(all_teams)
    league_enc = LabelEncoder().fit(sorted_data['league'])
    sorted_data['stage'] = sorted_data['month'].apply(get_season_stage)
    stage_enc = LabelEncoder().fit(sorted_data['stage'])

    sorted_data['league_enc'] = league_enc.transform(sorted_data['league'])
    sorted_data['home_enc'] = team_enc.transform(sorted_data['home_team'])
    sorted_data['away_enc'] = team_enc.transform(sorted_data['away_team'])
    sorted_data['stage_enc'] = stage_enc.transform(sorted_data['stage'])
    sorted_data['label'] = make_result_labels(sorted_data)

    # 结构特征
    sorted_data['prob_win'] = 1 / sorted_data['win_odds']
    sorted_data['prob_draw'] = 1 / sorted_data['draw_odds']
    sorted_data['prob_lose'] = 1 / sorted_data['lose_odds']
    total_p = sorted_data['prob_win'] + sorted_data['prob_draw'] + sorted_data['prob_lose']
    sorted_data['fair_win'] = sorted_data['prob_win'] / total_p
    sorted_data['fair_draw'] = sorted_data['prob_draw'] / total_p
    sorted_data['fair_lose'] = sorted_data['prob_lose'] / total_p

    feature_cols = FEATURE_COLS_NO_DANGUAN + ['prob_win', 'prob_draw', 'prob_lose',
                                              'fair_win', 'fair_draw', 'fair_lose']
    feature_cols = [c for c in feature_cols if c in sorted_data.columns]

    X = sorted_data[feature_cols].values
    y = sorted_data['label'].values

    # 过滤NaN标签
    valid_mask = ~np.isnan(y) if np.issubdtype(y.dtype, np.number) else np.ones(len(y), dtype=bool)
    if np.issubdtype(y.dtype, np.number) and valid_mask.sum() < len(y):
        print(f'  [过滤] 移除 {len(y) - valid_mask.sum()} 个NaN标签')
        X = X[valid_mask]
        y = y[valid_mask]
    y = y.astype(int)

    tscv = TimeSeriesSplit(n_splits=5)
    for train_idx, test_idx in tscv.split(X):
        pass
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    print(f'')
    print(f'  训练集: {len(X_train)} 样本 | 测试集: {len(X_test)} 样本')
    print(f'  特征数: {X_train.shape[1]}')
    print(f'')
    print(f'  ┌─ 模型训练与自动调优 ──────────────────────────┐')

    models = {}
    best_model_name = None
    best_acc = 0

    # 1. 逻辑回归
    print(f'  │')
    print(f'  │  [1/4] 逻辑回归...')
    lr = LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced')
    lr_params = {'C': [0.1, 1, 10]}
    lr_gs = GridSearchCV(lr, lr_params, cv=3, scoring='accuracy', n_jobs=-1)
    lr_gs.fit(X_train, y_train)
    lr_acc = accuracy_score(y_test, lr_gs.predict(X_test))
    models['逻辑回归'] = {'model': lr_gs, 'acc': lr_acc, 'best_params': lr_gs.best_params_}
    print(f'  │   最优参数: {lr_gs.best_params_}')
    print(f'  │   准确率: {lr_acc:.4f} ({lr_acc*100:.2f}%)')
    if lr_acc > best_acc:
        best_acc = lr_acc
        best_model_name = '逻辑回归'

    # 2. 随机森林
    print(f'  │')
    print(f'  │  [2/4] 随机森林...')
    rf = RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced')
    rf_params = {'n_estimators': [100, 200], 'max_depth': [6, 10, None]}
    rf_gs = GridSearchCV(rf, rf_params, cv=3, scoring='accuracy', n_jobs=-1)
    rf_gs.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf_gs.predict(X_test))
    models['随机森林'] = {'model': rf_gs, 'acc': rf_acc, 'best_params': rf_gs.best_params_}
    print(f'  │   最优参数: {rf_gs.best_params_}')
    print(f'  │   准确率: {rf_acc:.4f} ({rf_acc*100:.2f}%)')
    if rf_acc > best_acc:
        best_acc = rf_acc
        best_model_name = '随机森林'

    # 3. LightGBM
    print(f'  │')
    print(f'  │  [3/4] LightGBM...')
    lgbm = lgb.LGBMClassifier(objective='multiclass', num_class=3,
                               random_state=42, class_weight='balanced', verbose=-1)
    lgbm_params = {'n_estimators': [100, 200], 'learning_rate': [0.03, 0.1]}
    lgbm_gs = GridSearchCV(lgbm, lgbm_params, cv=3, scoring='accuracy', n_jobs=-1)
    lgbm_gs.fit(X_train, y_train)
    lgbm_acc = accuracy_score(y_test, lgbm_gs.predict(X_test))
    models['LightGBM'] = {'model': lgbm_gs, 'acc': lgbm_acc, 'best_params': lgbm_gs.best_params_}
    print(f'  │   最优参数: {lgbm_gs.best_params_}')
    print(f'  │   准确率: {lgbm_acc:.4f} ({lgbm_acc*100:.2f}%)')
    if lgbm_acc > best_acc:
        best_acc = lgbm_acc
        best_model_name = 'LightGBM'

    # 4. XGBoost
    print(f'  │')
    print(f'  │  [4/4] XGBoost...')
    if _XGB_AVAILABLE:
        xgb_model = xgb.XGBClassifier(objective='multi:softprob', num_class=3,
                                        random_state=42, n_jobs=-1)
        xgb_params = {'n_estimators': [100, 200], 'learning_rate': [0.03, 0.1],
                      'max_depth': [4, 6]}
        xgb_gs = GridSearchCV(xgb_model, xgb_params, cv=3, scoring='accuracy', n_jobs=-1)
        xgb_gs.fit(X_train, y_train)
        xgb_acc = accuracy_score(y_test, xgb_gs.predict(X_test))
        models['XGBoost'] = {'model': xgb_gs, 'acc': xgb_acc, 'best_params': xgb_gs.best_params_}
        print(f'  │   最优参数: {xgb_gs.best_params_}')
        print(f'  │   准确率: {xgb_acc:.4f} ({xgb_acc*100:.2f}%)')
        if xgb_acc > best_acc:
            best_acc = xgb_acc
            best_model_name = 'XGBoost'
    else:
        print(f'  │   XGBoost 未安装,跳过')
    print(f'  │')
    print(f'  └────────────────────────────────────────────────┘')

    # 最优模型预测本场
    best_model = models[best_model_name]['model']

    # 构建目标特征
    target_feat = np.array([[
        DEFAULT_MONTH, DEFAULT_DOW, DEFAULT_IS_WEEKEND,
        DEFAULT_LEAGUE_ENC, DEFAULT_HOME_ENC, DEFAULT_AWAY_ENC, DEFAULT_STAGE_ENC,
        1 / w, 1 / d, 1 / l,
        max(w, d, l) - min(w, d, l),
        w - d, w - l, d - l,
        1 / w, 1 / d, 1 / l,
        (1 / w) / (1/w + 1/d + 1/l),
        (1 / d) / (1/w + 1/d + 1/l),
        (1 / l) / (1/w + 1/d + 1/l)
    ]])

    ml_proba = best_model.predict_proba(target_feat)[0]
    labels_order = ['主胜', '平局', '客胜']

    # 市场隐含概率
    implied = np.array([1 / w, 1 / d, 1 / l])
    market_prob = implied / implied.sum()

    print(f'')
    print(f'  ┌─ 最优模型: {best_model_name} ─────────────────')
    print(f'  │ 准确率: {best_acc:.4f} ({best_acc*100:.2f}%)')
    print(f'  │')
    print(f'  │  ML预测 vs 市场隐含概率 对比:')
    print(f'  │  {"结果":<8} {"ML预测":<12} {"市场概率":<12} {"差异":<10}')
    print(f'  │  ├────────────────────────────────────────────┤')
    for i, lbl in enumerate(labels_order):
        mp = market_prob[i]
        ml_v = ml_proba[i]
        diff = ml_v - mp
        print(f'  │  {lbl:<8} {ml_v:<10.4f} {mp:<10.4f} {diff:<+10.4f}')
    print(f'  └────────────────────────────────────────────────┘')

    # 特征重要性
    print(f'')
    print(f'  重要性前3特征:')
    try:
        if hasattr(best_model, 'best_estimator_') and hasattr(best_model.best_estimator_, 'feature_importances_'):
            importances = best_model.best_estimator_.feature_importances_
            top3 = sorted(zip(feature_cols, importances), key=lambda x: -x[1])[:3]
            for i, (feat, imp) in enumerate(top3):
                print(f'    {i+1}. {feat}: {imp:.4f}')
        elif best_model_name == '逻辑回归':
            coefs = np.abs(best_model.best_estimator_.coef_).mean(axis=0)
            top3 = sorted(zip(feature_cols, coefs), key=lambda x: -x[1])[:3]
            for i, (feat, imp) in enumerate(top3):
                print(f'    {i+1}. {feat}: {imp:.4f}')
    except Exception:
        print(f'    无法获取特征重要性')
    print(f'=' * 60)
    print(f'')

    return {
        'best_model': best_model_name,
        'best_acc': best_acc,
        'all_models': {k: {'acc': v['acc'], 'best_params': str(v['best_params'])} for k, v in models.items()},
        'ml_proba': {labels_order[i]: float(ml_proba[i]) for i in range(3)},
        'market_proba': {labels_order[i]: float(market_prob[i]) for i in range(3)},
        'top3_features': top3 if 'top3' in dir() else []
    }


# ============================================================
# 第三步C：市场经济学之镜
# ============================================================

def step3c_market_economics(data, target_odds, top3_features_info=None):
    w, d, l = target_odds
    print('=' * 60)
    print('  第三步C：市场经济学之镜')
    print('=' * 60)

    # 赔率结构诊断
    print(f'')
    print(f'  ┌─ 赔率结构诊断 ───────────────────────────────┐')
    for label, field, odds_val in [('胜赔', 'win_odds', w), ('平赔', 'draw_odds', d), ('负赔', 'lose_odds', l)]:
        pct = sp_stats.percentileofscore(data[field], odds_val)
        status = '极端' if pct < 10 or pct > 90 else ('偏高' if pct > 75 else ('偏低' if pct < 25 else '常见'))
        print(f'  │ {label}: {odds_val:.2f} → 历史{int(pct)}%分位 → {status}')
    range_val = max(w, d, l) - min(w, d, l)
    range_pct = sp_stats.percentileofscore(data['odds_range'], range_val)
    print(f'  │ 分歧度: {range_val:.2f} → 历史{int(range_pct)}%分位')
    print(f'  └────────────────────────────────────────────────┘')

    # 联赛特异性
    print(f'')
    print(f'  ┌─ 联赛特异性探查 ─────────────────────────────┐')
    overall = data['result'].value_counts(normalize=True) * 100
    printed = 0
    for league in data['league'].value_counts().head(20).index:
        ld = data[data['league'] == league]
        if len(ld) >= 20:
            freq = ld['result'].value_counts(normalize=True) * 100
            max_dev = max(
                abs(freq.get('胜', 0) - overall.get('胜', 0)),
                abs(freq.get('平', 0) - overall.get('平', 0)),
                abs(freq.get('负', 0) - overall.get('负', 0))
            )
            if max_dev > 5:
                printed += 1
                print(f'  │ {league}')
                print(f'  │  胜{freq.get("胜",0):.1f}% vs 全局{overall.get("胜",0):.1f}% | '
                      f'平{freq.get("平",0):.1f}% vs {overall.get("平",0):.1f}% | '
                      f'负{freq.get("负",0):.1f}% vs {overall.get("负",0):.1f}%')
    if printed == 0:
        print(f'  │ 未发现与全局分布显著差异的联赛')
    print(f'  └────────────────────────────────────────────────┘')

    # 时间衰减效应
    data_sorted = data.sort_values('date')
    mid_point = data_sorted['date'].quantile(0.5)
    recent = data_sorted[data_sorted['date'] > mid_point]
    early = data_sorted[data_sorted['date'] <= mid_point]
    rf = recent['result'].value_counts(normalize=True) * 100
    ef = early['result'].value_counts(normalize=True) * 100

    print(f'')
    print(f'  ┌─ 时间衰减效应 ───────────────────────────────┐')
    print(f'  │ 前半段: 胜{ef.get("胜",0):.1f}% 平{ef.get("平",0):.1f}% 负{ef.get("负",0):.1f}%')
    print(f'  │ 后半段: 胜{rf.get("胜",0):.1f}% 平{rf.get("平",0):.1f}% 负{rf.get("负",0):.1f}%')
    print(f'  │ {"结论发生改变" if abs(rf.get("胜",0)-ef.get("胜",0)) > 3 else "结论稳健,未受时间衰减影响"}')
    print(f'  └────────────────────────────────────────────────┘')
    print(f'=' * 60)
    print(f'')

    return {
        'structure': {
            'win_pct': float(sp_stats.percentileofscore(data['win_odds'], w)),
            'draw_pct': float(sp_stats.percentileofscore(data['draw_odds'], d)),
            'lose_pct': float(sp_stats.percentileofscore(data['lose_odds'], l)),
            'range_pct': float(range_pct)
        },
        'time_decay': {
            'early_home_win': float(ef.get('胜', 0)),
            'recent_home_win': float(rf.get('胜', 0)),
            'effect_significant': abs(rf.get('胜', 0) - ef.get('胜', 0)) > 3
        }
    }


# ============================================================
# 第四步：综合研判与稳健性检验
# ============================================================

def step4_validation(step3a_result, step3b_result, step3c_result, sample_data, target_odds):
    w, d, l = target_odds
    print('=' * 60)
    print('  第四步：综合研判与稳健性检验')
    print('=' * 60)

    # 4.1 信号交叉验证
    ev = step3a_result['ev']
    stat_signal = max(ev, key=lambda k: ev[k])
    ml_proba = step3b_result['ml_proba']
    ml_signal = max(ml_proba, key=ml_proba.get)

    # 市场信号: 看结构是否极端
    market_signal = '主胜' if step3c_result.get('structure', {}).get('win_pct', 50) > 80 else \
                    ('客胜' if step3c_result.get('structure', {}).get('lose_pct', 50) < 20 else '平局')

    print(f'')
    print(f'  ┌─ 信号交叉验证 ───────────────────────────────┐')
    print(f'  │ {"信号来源":<16} {"方向":<8} {"置信度":<10} │')
    print(f'  ├──────────────────────────────────────────────┤')
    stat_confidence = max(0, min(1, abs(ev[stat_signal]) / 0.1))
    print(f'  │ {"概率统计信号":<16} {stat_signal:<8} {stat_confidence:<10.2%} │')
    print(f'  │ {"机器学习信号":<16} {ml_signal:<8} {"--":<10} │')
    print(f'  │ {"市场结构信号":<16} {market_signal:<8} {"--":<10} │')
    print(f'  ├──────────────────────────────────────────────┤')

    signals = [stat_signal, ml_signal, market_signal]
    count = Counter(signals)
    top_signal, top_count = count.most_common(1)[0]

    if top_count >= 2:
        effective = True
        print(f'  │ ✓ 有效市场信号: {top_signal} ({top_count}/3一致)')
    else:
        effective = False
        print(f'  │ ✗ 共识不足: 最多仅{top_count}/3一致')
    print(f'  └────────────────────────────────────────────────┘')

    # 4.2 Bootstrap检验
    n_iterations = 1000
    map_name = {'主胜': '胜', '平局': '平', '客胜': '负'}
    target_result = map_name.get(top_signal, '胜')

    if len(sample_data) > 5:
        results = sample_data['result'].values
        n = len(results)
        boot_wr = []
        boot_ev = []
        odds_map = {'主胜': w, '平局': d, '客胜': l}
        odds_for_signal = odds_map.get(top_signal, w)

        for _ in range(n_iterations):
            idx = np.random.choice(n, size=n, replace=True)
            batch = results[idx]
            wr = np.mean(batch == target_result)
            boot_wr.append(wr)
            boot_ev.append(wr * odds_for_signal - 1)

        boot_wr = np.array(boot_wr)
        boot_ev = np.array(boot_ev)
        wr_mean = np.mean(boot_wr)
        wr_low, wr_high = np.percentile(boot_wr, [2.5, 97.5])
        ev_mean = np.mean(boot_ev)
        ev_low, ev_high = np.percentile(boot_ev, [2.5, 97.5])

        print(f'')
        print(f'  ┌─ Bootstrap重抽样检验 ({n_iterations}次) ─────────┐')
        print(f'  │ 信号方向: {top_signal}')
        print(f'  │ 胜率均值:     {wr_mean:.4f} ({wr_mean*100:.2f}%)')
        print(f'  │ 胜率95%CI:   [{wr_low:.4f}, {wr_high:.4f}]')
        print(f'  │ EV均值:       {ev_mean:.4f}')
        print(f'  │ EV 95%CI:    [{ev_low:.4f}, {ev_high:.4f}]')
        print(f'  │ {"✓ EV下界>0,策略稳健" if ev_low > 0 else "⚠ EV下界<0,需谨慎"}')
        print(f'  └────────────────────────────────────────────────────┘')

        # 4.3 凯利公式
        conservative_prob = min(wr_low, step3a_result['bayesian']['hdi_low'] / 100)
        if odds_for_signal > 1 and conservative_prob > 0:
            f_full = (conservative_prob * odds_for_signal - 1) / (odds_for_signal - 1)
            f_full = max(0, min(f_full, 0.5))
        else:
            f_full = 0

        print(f'')
        print(f'  ┌─ 凯利公式 ──────────────────────────────────┐')
        print(f'  │ 保守概率(下界): {conservative_prob:.4f} ({conservative_prob*100:.2f}%)')
        print(f'  │ 全额凯利:       {f_full:.4f} ({f_full*100:.2f}%)')
        print(f'  │ 半凯利:         {f_full/2:.4f} ({f_full/2*100:.2f}%)')
        print(f'  │ 保守(1/4):      {f_full/4:.4f} ({f_full/4*100:.2f}%)')
        print(f'  │ {"建议投注" if f_full > 0.02 else "不建议投注"}')
        print(f'  └────────────────────────────────────────────────┘')
    else:
        wr_mean = ev_mean = wr_low = wr_high = ev_low = ev_high = f_full = 0
        boot_wr = np.array([0])
        boot_ev = np.array([0])
        print(f'  Bootstrap: 样本不足')
    print(f'=' * 60)
    print(f'')

    print(f'=' * 60)
    print(f'')

    return {
        'signal_cross_validation': {
            'stat_signal': stat_signal,
            'ml_signal': ml_signal,
            'market_signal': market_signal,
            'final_signal': top_signal if top_count >= 2 else None,
            'consensus': f'{top_count}/3'
        },
        'bootstrap': {
            'win_rate_mean': float(wr_mean),
            'win_rate_95ci': [float(wr_low), float(wr_high)] if len(sample_data) > 5 else [0, 0],
            'ev_mean': float(ev_mean),
            'ev_95ci': [float(ev_low), float(ev_high)] if len(sample_data) > 5 else [0, 0]
        },
        'kelly': {
            'conservative_prob': float(conservative_prob) if 'conservative_prob' in dir() else 0,
            'full_kelly': float(f_full),
            'half_kelly': float(f_full / 2),
            'quarter_kelly': float(f_full / 4)
        }
    }


# ============================================================
# 第五步：生成最终投资报告
# ============================================================

def step5_report(step1_data, step2_layers, step3a_result, step3b_result,
                  step3c_result, step4_result, target_odds, sample_data):
    w, d, l = target_odds
    ev = step3a_result['ev']
    bayes = step3a_result['bayesian']
    cross = step4_result['signal_cross_validation']
    boot = step4_result['bootstrap']
    kelly = step4_result['kelly']

    print('')
    print('=' * 65)
    print('          ★★★ 第五步：最终投资报告 ★★★')
    print('=' * 65)
    print('')

    # 5.1 核心指标汇总表
    print('  ┌─────────────────────────────────────────────────────────────────┐')
    print('  │  核心指标汇总表                                                  │')
    print('  ├─────────────────────────────────────────────────────────────────┤')
    print(f'  │  分析对象赔率      │  {w:.2f} / {d:.2f} / {l:.2f}                        │')
    print(f'  │  市场隐含主胜概率  │  {1/w/(1/w+1/d+1/l)*100:.2f}%                               │')
    print(f'  │  实际主胜频率      │  {step3a_result["weighted_freq"][0]:.2f}%                               │')
    print(f'  │  概率偏差          │  {step3a_result["bias_percent"][0]:+.2f}%                              │')
    print(f'  │  贝叶斯后验主胜    │  {bayes["posterior_mean"]:.2f}%                               │')
    print(f'  │  95% HDI          │  [{bayes["hdi_low"]:.2f}%, {bayes["hdi_high"]:.2f}%]                  │')
    print(f'  │  预期差            │  {bayes["expected_diff"]:+.2f}%                              │')
    print(f'  │  主胜 EV           │  {ev["主胜"]:+.4f}                               │')
    print(f'  │  卡方检验 P 值     │  {step3a_result["chi2"]["p_value"]:.4f}                               │')
    print(f'  │  最优 ML 模型      │  {step3b_result["best_model"]}                               │')
    print(f'  │  ML 准确率         │  {step3b_result["best_acc"]:.2%}                               │')
    print(f'  │  Bootstrap EV 均值 │  {boot["ev_mean"]:.4f}                               │')
    print(f'  │  EV 95% CI        │  [{boot["ev_95ci"][0]:.4f}, {boot["ev_95ci"][1]:.4f}]                 │')
    print(f'  │  全额凯利          │  {kelly["full_kelly"]:.2%}                               │')
    print(f'  │  信号共识          │  {cross["consensus"]}                                    │')
    print(f'  └─────────────────────────────────────────────────────────────────┘')
    print('')

    # 5.2 最终投资结论
    print('  ╔═══════════════════════════════════════════════════════════════╗')
    final_signal = cross['final_signal'] if cross['final_signal'] else '无共识'
    ev_positive = any(v > 0 for v in ev.values())
    boot_positive = boot['ev_mean'] > 0
    bayes_positive = bayes['expected_diff'] > 0

    if final_signal and ev_positive and boot_positive and bayes_positive:
        confidence_grade = '★★★★★ 极高'
        action = '积极建仓'
    elif final_signal and (ev_positive or boot_positive):
        confidence_grade = '★★★☆☆ 中等'
        action = '轻仓试探'
    elif final_signal:
        confidence_grade = '★★☆☆☆ 偏低'
        action = '谨慎观察'
    else:
        confidence_grade = '★☆☆☆☆ 极低'
        action = '不参与/观望'

    print(f'  ║  最终投资结论')
    print(f'  ║')
    print(f'  ║  【推荐方向】 →  {final_signal if final_signal else "不确定"}')
    print(f'  ║  【置信等级】 →  {confidence_grade}')
    print(f'  ║  【建议行动】 →  {action}')
    print(f'  ╚═══════════════════════════════════════════════════════════════╝')
    print('')

    # 5.3 逐条量化依据
    print('  ┌─ 支撑结论的逐条量化依据 ───────────────────────────────────────┐')
    print(f'  │  ① 概率统计层:')
    print(f'  │     市场隐含主胜概率 {1/w/(1/w+1/d+1/l)*100:.2f}%')
    print(f'  │     三层加权实际频率 {step3a_result["weighted_freq"][0]:.2f}%')
    print(f'  │     偏差 {step3a_result["bias_percent"][0]:+.2f}% '
          f'({"低于" if step3a_result["bias_percent"][0] < 0 else "高于"}市场预期)')
    print(f'  │     P值={step3a_result["chi2"]["p_value"]:.4f} '
          f'({"存在" if step3a_result["chi2"]["significant"] else "无"}系统性偏差)')
    print(f'  │     EV(主胜)={ev["主胜"]:+.4f} | EV(平局)={ev["平局"]:+.4f} | EV(客胜)={ev["客胜"]:+.4f}')
    print(f'  │')
    print(f'  │  ② 机器学习层:')
    print(f'  │     最优模型: {step3b_result["best_model"]} (准确率{step3b_result["best_acc"]:.2%})')
    ml_p = step3b_result['ml_proba']
    mkt_p = step3b_result['market_proba']
    for lbl in ['主胜', '平局', '客胜']:
        print(f'  │     ML({lbl})={ml_p[lbl]:.2%} vs 市场({lbl})={mkt_p[lbl]:.2%} | '
              f'差={ml_p[lbl]-mkt_p[lbl]:+.2%}')
    print(f'  │')
    print(f'  │  ③ 市场/稳健性层:')
    print(f'  │     Bootstrap EV 95%CI: [{boot["ev_95ci"][0]:.4f}, {boot["ev_95ci"][1]:.4f}]')
    print(f'  │     {"✓ EV下界为正" if boot["ev_95ci"][0] > 0 else "⚠ EV下界为负"}')
    print(f'  │     贝叶斯预期差: {bayes["expected_diff"]:+.2f}%')
    print(f'  │     信号共识: {cross["consensus"]}')
    print(f'  └────────────────────────────────────────────────────────────────┘')
    print('')

    # 5.4 风险与风控方案
    robust_level = '高' if boot['ev_95ci'][0] > 0 and bayes['expected_diff'] > 0 else \
                   ('中' if boot['ev_mean'] > 0 else '低')

    risks = []
    if step3a_result['chi2']['p_value'] > 0.05:
        risks.append('卡方检验不显著,市场定价可能已充分反映所有信息')
    if boot['ev_95ci'][0] < 0:
        risks.append('Bootstrap EV 下界为负,存在亏损风险')
    if bayes['expected_diff'] < 0:
        risks.append('贝叶斯后验低于先验,价值高估')
    if len(sample_data) < 30:
        risks.append(f'扩样样本仅{len(sample_data)}场,统计稳定性有限')
    if not risks:
        risks.append('当前未识别到显著风险点')

    print(f'  ┌─ 风险与风控方案 ─────────────────────────────────────────────┐')
    print(f'  │  结论稳健性等级: {robust_level}')
    print(f'  │')
    print(f'  │  潜在风险点:')
    for r in risks:
        print(f'  │  • {r}')
    print(f'  │')
    rec_kelly = kelly['half_kelly'] if robust_level == '高' else \
                kelly['quarter_kelly'] if robust_level == '中' else 0
    stop_loss = f'{-abs(boot["ev_95ci"][0])*2:.2f}单位' if boot['ev_95ci'][0] < 0 else '标准止损'
    print(f'  │  仓位建议: {rec_kelly:.2%} ({"半凯利" if robust_level=="高" else "保守凯利"})')
    print(f'  │  止损建议: {stop_loss}')
    print(f'  │  最大建议仓位: {min(kelly["full_kelly"], 0.1):.2%}')
    print(f'  │  建议: {"可考虑介入" if rec_kelly > 0 else "不建议投注"}')
    print(f'  └────────────────────────────────────────────────────────────────┘')
    print('')

    # 5.5 联赛差异化投注建议
    print(f'  ┌─ 联赛差异化投注建议 ─────────────────────────────────────────┐')
    overall_home = len(step1_data[step1_data['result'] == '胜']) / len(step1_data) * 100
    league_suggestions = []
    for league in step1_data['league'].value_counts().head(10).index:
        ld = step1_data[step1_data['league'] == league]
        if len(ld) >= 30:
            lw = len(ld[ld['result'] == '胜']) / len(ld) * 100
            diff = lw - overall_home
            if abs(diff) > 3:
                league_suggestions.append(f'{league}: 主胜率{lw:.1f}%(vs全局{overall_home:.1f}%),偏差{diff:+.1f}%')
    if league_suggestions:
        for s in league_suggestions:
            print(f'  │  • {s}')
    else:
        print(f'  │  未发现与全局显著差异的联赛,无需差异化策略')
    print(f'  └────────────────────────────────────────────────────────────────┘')
    print('')
    print('=' * 65)
    print('  【免责声明】本报告基于历史数据统计与量化模型生成')
    print('  仅供参考,不构成任何投注建议。请理性决策。')
    print('=' * 65)
    print('')


# ============================================================
# 主入口：完整5步分析
# ============================================================

def run_comprehensive_5step_analysis(target_odds):
    w, d, l = target_odds
    print(f'')
    print(f'')
    print(f'╔{"═"*58}╗')
    print(f'║   竞彩足球全维度综合量化分析报告                 ║')
    print(f'║   目标赔率: 胜={w} / 平={d} / 负={l}                  ║')
    print(f'╚{"═"*58}╝')
    print(f'')

    # Step 1
    data = step1_data_overview_and_clean()

    # Step 2
    data = add_time_features(data)
    data = add_odds_features(data)
    data['stage'] = data['month'].apply(get_season_stage)
    layers, sample_data = step2_three_layer_sample(data, target_odds)

    # Step 3A
    step3a_res = step3a_probability_statistics(data, sample_data, target_odds, layers)

    # Step 3B
    step3b_res = step3b_machine_learning(data, target_odds)

    # Step 3C
    step3c_result = step3c_market_economics(data, target_odds)

    # Step 4
    step4_res = step4_validation(step3a_res, step3b_res, step3c_result, sample_data, target_odds)

    # Step 5
    step5_report(data, layers, step3a_res, step3b_res,
                  step3c_result, step4_res, target_odds, sample_data)

    return {
        'target_odds': {'主胜': w, '平局': d, '客胜': l},
        'step3a': step3a_res,
        'step3b': step3b_res,
        'step3c': step3c_result,
        'step4': step4_res
    }


if __name__ == '__main__':
    run_comprehensive_5step_analysis((1.75, 3.80, 3.40))