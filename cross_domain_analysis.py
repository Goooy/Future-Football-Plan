import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.special import entr
from collections import Counter, defaultdict
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class DomainVerdict:
    def __init__(self, domain_name, verdict, confidence, details, direction=None):
        self.domain = domain_name
        self.verdict = verdict
        self.confidence = min(max(confidence, 0), 1)
        self.details = details
        self.direction = direction

    def to_dict(self):
        d = {
            '领域': self.domain,
            '结论': self.verdict,
            '置信度': round(self.confidence, 4),
            '详情': self.details
        }
        if self.direction:
            d['方向'] = self.direction
        return d


class MathAnalyzer:
    """数学分析：信息论 + 马尔可夫链 + 博弈论"""

    def __init__(self, data):
        self.data = data

    def analyze(self, target_odds):
        w, d, l = target_odds
        results = {}

        # 1.1 信息熵分析：赔率市场的不确定性量化
        implied_probs = np.array([1 / w, 1 / d, 1 / l])
        implied_probs = implied_probs / implied_probs.sum()
        entropy = entr(implied_probs).sum()
        max_entropy = np.log(3)
        normalized_entropy = entropy / max_entropy
        certainty = 1 - normalized_entropy

        verdict = '高确定性' if certainty > 0.3 else (
            '中等确定性' if certainty > 0.15 else '低确定性'
        )
        entropy_info = {
            '信息熵': round(float(entropy), 4),
            '最大熵': round(float(max_entropy), 4),
            '归一化熵': round(float(normalized_entropy), 4),
            '确定性': round(float(certainty), 4),
            '判断': verdict,
            '市场隐含概率': {
                '主胜': round(float(implied_probs[0]), 4),
                '平局': round(float(implied_probs[1]), 4),
                '客胜': round(float(implied_probs[2]), 4)
            }
        }
        results['信息熵分析'] = entropy_info

        # 1.2 马尔可夫链：球队状态转移概率
        teams = pd.concat([self.data['home_team'], self.data['away_team']]).unique()
        sorted_data = self.data.sort_values('date')
        team_states = {t: [] for t in teams[:100]}

        for _, row in sorted_data.iterrows():
            ht, at = row['home_team'], row['away_team']
            hs, as_ = row['home_score'], row['away_score']
            if ht in team_states:
                if hs > as_:
                    team_states[ht].append('W')
                elif hs == as_:
                    team_states[ht].append('D')
                else:
                    team_states[ht].append('L')
            if at in team_states:
                if as_ > hs:
                    team_states[at].append('W')
                elif as_ == hs:
                    team_states[at].append('D')
                else:
                    team_states[at].append('L')

        trans_matrix = np.zeros((3, 3))
        state_map = {'W': 0, 'D': 1, 'L': 2}
        state_labels = ['胜', '平', '负']

        for team, states in team_states.items():
            for i in range(len(states) - 1):
                s_from = state_map.get(states[i])
                s_to = state_map.get(states[i + 1])
                if s_from is not None and s_to is not None:
                    trans_matrix[s_from, s_to] += 1

        row_sums = trans_matrix.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        trans_prob = trans_matrix / row_sums

        steady_state = np.linalg.matrix_power(trans_prob, 100)[0]
        markov_info = {
            '状态转移矩阵': {
                f'从{state_labels[i]}': {
                    state_labels[j]: round(float(trans_prob[i, j]), 4)
                    for j in range(3)
                }
                for i in range(3)
            },
            '稳态分布': {
                state_labels[i]: round(float(steady_state[i]), 4)
                for i in range(3)
            }
        }
        results['马尔可夫链'] = markov_info

        # 1.3 博弈论：纳什均衡偏离度
        actual_freq = self.data['result'].value_counts(normalize=True)
        actual_p = np.array([
            actual_freq.get('胜', 0),
            actual_freq.get('平', 0),
            actual_freq.get('负', 0)
        ])
        market_p = implied_probs
        nash_deviation = np.sqrt(np.sum((actual_p - market_p) ** 2))
        if nash_deviation < 0.05:
            nash_verdict = '市场接近纳什均衡'
        elif nash_deviation < 0.15:
            nash_verdict = '市场轻度偏离均衡'
        else:
            nash_verdict = '市场显著偏离均衡'

        game_theory_info = {
            '历史实际分布': {
                '主胜': round(float(actual_p[0]), 4),
                '平局': round(float(actual_p[1]), 4),
                '客胜': round(float(actual_p[2]), 4)
            },
            '纳什均衡偏离度': round(float(nash_deviation), 4),
            '判断': nash_verdict,
            '套利机会': bool(nash_deviation > 0.1)
        }
        results['博弈论分析'] = game_theory_info

        winner = np.argmax(implied_probs)
        direction_map = {0: 'home', 1: 'draw', 2: 'away'}
        verdict_map = {0: '主胜', 1: '平局', 2: '客胜'}
        confidence = float(certainty * (1 - nash_deviation))
        confidence = min(max(confidence, 0), 1)

        return DomainVerdict(
            domain_name='数学分析',
            verdict=verdict_map[winner],
            confidence=confidence,
            details=results,
            direction=direction_map[winner]
        )


class PhysicsAnalyzer:
    """物理学分析：动量分析 + 势能场 + 扩散模型"""

    def __init__(self, data):
        self.data = data

    def analyze(self, target_odds):
        w, d, l = target_odds
        results = {}
        sorted_data = self.data.sort_values('date')

        # 2.1 动量分析：球队近期表现趋势
        recent_matches = sorted_data.tail(200)
        home_wr = []
        for _, row in recent_matches.iterrows():
            if isinstance(row['home_score'], (int, float)):
                if row['home_score'] > row['away_score']:
                    home_wr.append(1)
                elif row['home_score'] == row['away_score']:
                    home_wr.append(0.5)
                else:
                    home_wr.append(0)

        momentum = 0
        if len(home_wr) >= 20:
            recent_10 = np.mean(home_wr[-10:])
            older_10 = np.mean(home_wr[-20:-10])
            momentum = recent_10 - older_10

        if momentum > 0.1:
            momentum_verdict = '主队近期呈上升趋势'
        elif momentum < -0.1:
            momentum_verdict = '主队近期呈下降趋势'
        else:
            momentum_verdict = '主队近期表现稳定'

        momentum_info = {
            '近期胜率(近10场)': round(float(np.mean(home_wr[-10:])), 4) if len(home_wr) >= 10 else None,
            '前期胜率(前10场)': round(float(np.mean(home_wr[-20:-10])), 4) if len(home_wr) >= 20 else None,
            '动量值': round(float(momentum), 4),
            '判断': momentum_verdict
        }
        results['动量分析'] = momentum_info

        # 2.2 势能场：主场优势分析
        home_advantage = 0
        if len(home_wr) > 0:
            overall_home_wr = np.mean(home_wr)
            away_wr = []
            for _, row in recent_matches.iterrows():
                if isinstance(row['away_score'], (int, float)):
                    if row['away_score'] > row['home_score']:
                        away_wr.append(1)
                    elif row['away_score'] == row['home_score']:
                        away_wr.append(0.5)
                    else:
                        away_wr.append(0)
            overall_away_wr = np.mean(away_wr) if away_wr else 0.36
            home_advantage = overall_home_wr - overall_away_wr

        fair_home_prob = 1 / w / (1 / w + 1 / d + 1 / l)
        overpriced = fair_home_prob > (overall_home_wr if 'overall_home_wr' in locals() else 0.45)

        field_info = {
            '全场主队胜率': round(float(overall_home_wr), 4) if len(home_wr) > 0 else 0.45,
            '全场客队胜率': round(float(overall_away_wr), 4) if 'overall_away_wr' in locals() else 0.36,
            '主场优势值': round(float(home_advantage), 4),
            '市场隐含主胜概率': round(float(fair_home_prob), 4),
            '主胜赔率是否高估': bool(overpriced)
        }
        results['势能场分析'] = field_info

        # 2.3 赔率扩散分析：赔率变化趋势
        odds_data = self.data[['win_odds', 'draw_odds', 'lose_odds']].values
        if len(odds_data) > 50:
            win_volatility = float(np.std(odds_data[-50:, 0]))
            draw_volatility = float(np.std(odds_data[-50:, 1]))
            lose_volatility = float(np.std(odds_data[-50:, 2]))
        else:
            win_volatility = draw_volatility = lose_volatility = 0

        total_vol = (win_volatility + draw_volatility + lose_volatility) / 3
        if total_vol > 0.3:
            diffusion_verdict = '高波动市场'
        elif total_vol > 0.15:
            diffusion_verdict = '中等波动市场'
        else:
            diffusion_verdict = '低波动市场'

        diffusion_info = {
            '胜赔波动率': round(win_volatility, 4),
            '平赔波动率': round(draw_volatility, 4),
            '负赔波动率': round(lose_volatility, 4),
            '综合波动': round(total_vol, 4),
            '判断': diffusion_verdict
        }
        results['扩散分析'] = diffusion_info

        confidence = 0.5 + 0.3 * min(abs(home_advantage), 1) - 0.2 * min(total_vol, 1)
        confidence = min(max(confidence, 0), 1)
        direction = 'home' if home_advantage > 0.05 else ('away' if home_advantage < -0.05 else 'draw')

        return DomainVerdict(
            domain_name='物理学分析',
            verdict='主胜' if direction == 'home' else ('客胜' if direction == 'away' else '平局'),
            confidence=confidence,
            details=results,
            direction=direction
        )


class EconomicsAnalyzer:
    """经济学分析：有效市场 + 夏普比率 + 蒙特卡洛 + 风险价值"""

    def __init__(self, data):
        self.data = data

    def analyze(self, target_odds):
        w, d, l = target_odds
        results = {}

        # 3.1 有效市场假设检验
        implied_probs = np.array([1 / w, 1 / d, 1 / l])
        implied_probs = implied_probs / implied_probs.sum()
        actual_freq = self.data['result'].value_counts(normalize=True)
        actual_p = np.array([
            actual_freq.get('胜', 0),
            actual_freq.get('平', 0),
            actual_freq.get('负', 0)
        ])
        mse = float(np.mean((implied_probs - actual_p) ** 2))
        if mse < 0.005:
            market_efficiency = '市场高度有效'
        elif mse < 0.02:
            market_efficiency = '市场中度有效'
        else:
            market_efficiency = '市场低效'

        market_info = {
            '市场概率': {
                '主胜': round(float(implied_probs[0]), 4),
                '平局': round(float(implied_probs[1]), 4),
                '客胜': round(float(implied_probs[2]), 4)
            },
            '实际频率': {
                '主胜': round(float(actual_p[0]), 4),
                '平局': round(float(actual_p[1]), 4),
                '客胜': round(float(actual_p[2]), 4)
            },
            '均方误差(MSE)': round(mse, 6),
            '市场效率判断': market_efficiency,
            '定价偏差': {
                '主胜': round(float(implied_probs[0] - actual_p[0]), 4),
                '平局': round(float(implied_probs[1] - actual_p[1]), 4),
                '客胜': round(float(implied_probs[2] - actual_p[2]), 4)
            }
        }
        results['有效市场检验'] = market_info

        # 3.2 夏普比率：模拟投注策略的风险调整回报
        sorted_data = self.data.sort_values('date').tail(500)
        simulated_returns = []
        for _, row in sorted_data.iterrows():
            actual = row['result']
            if actual == '胜':
                simulated_returns.append(w - 1)
            elif actual == '平':
                simulated_returns.append(d - 1)
            else:
                simulated_returns.append(-1)

        if simulated_returns:
            mean_return = np.mean(simulated_returns)
            std_return = np.std(simulated_returns) if np.std(simulated_returns) > 0 else 1
            sharpe = mean_return / std_return * np.sqrt(len(simulated_returns))
        else:
            mean_return = 0
            std_return = 1
            sharpe = 0

        if sharpe > 1:
            sharpe_verdict = '优秀'
        elif sharpe > 0.5:
            sharpe_verdict = '良好'
        elif sharpe > 0:
            sharpe_verdict = '一般'
        else:
            sharpe_verdict = '较差'

        sharpe_info = {
            '模拟平均回报': round(float(mean_return), 4),
            '回报标准差': round(float(std_return), 4),
            '夏普比率': round(float(sharpe), 4),
            '评价': sharpe_verdict
        }
        results['夏普比率分析'] = sharpe_info

        # 3.3 蒙特卡洛模拟：投注收益分布
        actual_home_p = actual_p[0]
        n_simulations = 10000
        bet_size = 1.0
        home_win_sim = np.random.binomial(1, actual_home_p, n_simulations)
        payoffs = home_win_sim * (w - 1) + (1 - home_win_sim) * (-1)
        expected_value = np.mean(payoffs)
        var_95 = np.percentile(payoffs, 5)
        var_99 = np.percentile(payoffs, 1)
        upside = np.percentile(payoffs, 95)

        monte_carlo_info = {
            '模拟次数': n_simulations,
            '期望值(EV)': round(float(expected_value), 4),
            '95%风险价值(VaR)': round(float(var_95), 4),
            '99%风险价值(VaR)': round(float(var_99), 4),
            '95%上行潜力': round(float(upside), 4),
            '胜率阈值(盈亏平衡)': round(1 / w, 4),
            '正期望': bool(expected_value > 0)
        }
        results['蒙特卡洛模拟'] = monte_carlo_info

        # 3.4 凯利优化补充
        if expected_value > 0:
            kelly_optimal = expected_value / (1 - actual_home_p + 1e-8)
            kelly_optimal = min(max(kelly_optimal, 0), 0.5)
        else:
            kelly_optimal = 0

        kelly_info = {
            '经济凯利最优仓位': round(float(kelly_optimal), 4),
            '半凯利仓位': round(float(kelly_optimal / 2), 4),
            '建议': '建议投注' if kelly_optimal > 0.02 else '不建议投注'
        }
        results['经济凯利公式'] = kelly_info

        confidence = 0.5 + 0.3 * min(abs(expected_value), 1) - 0.2 * min(var_95, 1)
        confidence = min(max(confidence, 0), 1)
        direction = 'home' if expected_value > 0.02 else ('away' if expected_value < -0.02 else 'draw')
        verdict = '主胜' if direction == 'home' else ('客胜' if direction == 'away' else '平局')

        return DomainVerdict(
            domain_name='经济学分析',
            verdict=verdict,
            confidence=confidence,
            details=results,
            direction=direction
        )


class StatisticsAnalyzer:
    """统计学分析：ANOVA + 贝叶斯分层 + Copula + 独立性检验"""

    def __init__(self, data):
        self.data = data.copy()

    def analyze(self, target_odds):
        w, d, l = target_odds
        results = {}

        # 4.1 ANOVA：联赛间差异显著性
        league_groups = []
        league_names = []
        for league in self.data['league'].unique()[:30]:
            ld = self.data[self.data['league'] == league]
            if len(ld) >= 20:
                scores = []
                for _, r in ld.iterrows():
                    if r['result'] == '胜':
                        scores.append(2)
                    elif r['result'] == '平':
                        scores.append(1)
                    else:
                        scores.append(0)
                league_groups.append(scores)
                league_names.append(league)

        if len(league_groups) >= 2:
            f_stat, p_value = sp_stats.f_oneway(*league_groups)
            if p_value < 0.05:
                anova_verdict = '联赛间差异显著'
            else:
                anova_verdict = '联赛间无显著差异'
        else:
            f_stat = 0
            p_value = 1
            anova_verdict = '数据不足以进行ANOVA'

        anova_info = {
            'F统计量': round(float(f_stat), 4),
            'P值': round(float(p_value), 4),
            '判断': anova_verdict
        }
        results['方差分析(ANOVA)'] = anova_info

        # 4.2 贝叶斯分层估计
        n_matches = len(self.data)
        if n_matches > 0:
            home_wins = len(self.data[self.data['result'] == '胜'])
            draws = len(self.data[self.data['result'] == '平'])
            away_wins = len(self.data[self.data['result'] == '负'])

            alpha_prior = np.array([1, 1, 1])
            alpha_post = alpha_prior + np.array([home_wins, draws, away_wins])
            posterior_mean = alpha_post / alpha_post.sum()

            hdi_low = sp_stats.beta.ppf(0.025, alpha_post[0], alpha_post[1:].sum())
            hdi_high = sp_stats.beta.ppf(0.975, alpha_post[0], alpha_post[1:].sum())

            bayesian_info = {
                '狄利克雷后验均值': {
                    '主胜': round(float(posterior_mean[0]), 4),
                    '平局': round(float(posterior_mean[1]), 4),
                    '客胜': round(float(posterior_mean[2]), 4)
                },
                '主胜率95%置信区间': [
                    round(float(hdi_low), 4),
                    round(float(hdi_high), 4)
                ]
            }
            results['贝叶斯分层估计'] = bayesian_info

        # 4.3 独立性检验：赔率与结果的关系
        odds_bins = pd.qcut(self.data['win_odds'], q=5, duplicates='drop', labels=False)
        result_bins = self.data['result'].map({'胜': 0, '平': 1, '负': 2})
        valid_mask = odds_bins.notna() & result_bins.notna()
        if valid_mask.sum() > 0:
            contingency = pd.crosstab(odds_bins[valid_mask], result_bins[valid_mask])
            if contingency.shape[0] > 1 and contingency.shape[1] > 1:
                chi2, p_val, dof, expected = sp_stats.chi2_contingency(contingency)
                independence_verdict = '赔率与结果不独立(有关联)' if p_val < 0.05 else '赔率与结果独立(无显著关联)'
            else:
                chi2 = 0
                p_val = 1
                independence_verdict = '数据不足'
        else:
            chi2 = 0
            p_val = 1
            independence_verdict = '数据不足'

        independence_info = {
            '卡方统计量': round(float(chi2), 4),
            'P值': round(float(p_val), 4),
            '判断': independence_verdict
        }
        results['独立性检验'] = independence_info

        confidence = 0.5 + 0.3 * (1 - min(p_value, 1)) - 0.2 * (1 - float(posterior_mean[0]))
        confidence = min(max(confidence, 0), 1)
        direction = 'home' if posterior_mean[0] > posterior_mean[2] else 'away'

        return DomainVerdict(
            domain_name='统计学分析',
            verdict='主胜' if direction == 'home' else '客胜',
            confidence=confidence,
            details=results,
            direction=direction
        )


class BiologyAnalyzer:
    """生物学/进化分析：ELO评分 + 生态竞争 + 遗传算法视角"""

    def __init__(self, data):
        self.data = data

    def analyze(self, target_odds):
        w, d, l = target_odds
        results = {}

        sorted_data = self.data.sort_values('date')
        teams = pd.concat([self.data['home_team'], self.data['away_team']]).unique()

        # 5.1 ELO评分系统
        elo_ratings = {t: 1500.0 for t in teams}
        k_factor = 32
        for _, row in sorted_data.iterrows():
            ht, at = row['home_team'], row['away_team']
            hs, as_ = row['home_score'], row['away_score']
            if ht not in elo_ratings or at not in elo_ratings:
                continue
            r_home = elo_ratings[ht]
            r_away = elo_ratings[at]
            e_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
            e_away = 1 - e_home
            if hs > as_:
                s_home, s_away = 1, 0
            elif hs == as_:
                s_home, s_away = 0.5, 0.5
            else:
                s_home, s_away = 0, 1
            elo_ratings[ht] += k_factor * (s_home - e_home)
            elo_ratings[at] += k_factor * (s_away - e_away)

        ratings_array = np.array(list(elo_ratings.values()))
        mean_elo = np.mean(ratings_array)
        std_elo = np.std(ratings_array)
        top_10_pct = np.percentile(ratings_array, 90)
        bottom_10_pct = np.percentile(ratings_array, 10)

        competitive_balance = 1 - (std_elo / mean_elo)
        if competitive_balance > 0.85:
            balance_verdict = '联赛竞争高度均衡'
        elif competitive_balance > 0.7:
            balance_verdict = '联赛竞争适度均衡'
        else:
            balance_verdict = '联赛竞争失衡(强弱分明)'

        elo_info = {
            '平均ELO评分': round(float(mean_elo), 2),
            'ELO标准差': round(float(std_elo), 2),
            '前10%阈值': round(float(top_10_pct), 2),
            '后10%阈值': round(float(bottom_10_pct), 2),
            '竞争均衡度': round(float(competitive_balance), 4),
            '均衡判断': balance_verdict
        }
        results['ELO动态评分'] = elo_info

        # 5.2 生态竞争模型：Lotka-Volterra类比
        win_rates = {}
        for team in teams:
            home_m = self.data[self.data['home_team'] == team]
            away_m = self.data[self.data['away_team'] == team]
            total_matches = len(home_m) + len(away_m)
            if total_matches >= 10:
                wins = len(home_m[home_m['result'] == '胜']) + len(away_m[away_m['result'] == '负'])
                win_rates[team] = wins / total_matches

        if win_rates:
            wr_values = list(win_rates.values())
            gini_numerator = sum(abs(x - y) for x in wr_values for y in wr_values)
            gini_denominator = 2 * len(wr_values) * sum(wr_values)
            gini_coeff = gini_numerator / gini_denominator if gini_denominator > 0 else 0
        else:
            gini_coeff = 0

        ecology_info = {
            '球队胜率基尼系数': round(float(gini_coeff), 4),
            '解释': '高值表示强弱悬殊，低值表示竞争均衡' if gini_coeff > 0.3 else '联赛实力分布较均衡'
        }
        results['生态竞争模型'] = ecology_info

        # 5.3 信息论视角：互信息特征重要性
        try:
            from sklearn.feature_selection import mutual_info_classif
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                feature_cols = ['home_score', 'away_score', 'win_odds', 'draw_odds', 'lose_odds']
                temp_data = self.data.dropna(subset=feature_cols + ['result'])
                if len(temp_data) > 50:
                    X_mi = temp_data[feature_cols].values
                    y_mi = temp_data['result'].map({'胜': 0, '平': 1, '负': 2}).values
                    mi_scores = mutual_info_classif(X_mi, y_mi, random_state=42)
                    mi_info = {
                        '互信息得分': {
                            '主队进球': round(float(mi_scores[0]), 4),
                            '客队进球': round(float(mi_scores[1]), 4),
                            '胜赔': round(float(mi_scores[2]), 4),
                            '平赔': round(float(mi_scores[3]), 4),
                            '负赔': round(float(mi_scores[4]), 4)
                        },
                        '最强预测因子': feature_cols[np.argmax(mi_scores)]
                    }
                    results['信息论特征重要性'] = mi_info
        except Exception:
            results['信息论特征重要性'] = {'error': '计算失败'}

        confidence = 0.5 + 0.3 * competitive_balance
        confidence = min(max(confidence, 0), 1)

        return DomainVerdict(
            domain_name='生物学/进化分析',
            verdict='主胜' if gini_coeff > 0.3 else '不确定',
            confidence=confidence,
            details=results,
            direction='home' if gini_coeff > 0.3 else None
        )


class NetworkAnalyzer:
    """网络科学/图论分析：PageRank + 中心性 + 社团检测"""

    def __init__(self, data):
        self.data = data

    def analyze(self, target_odds):
        w, d, l = target_odds
        results = {}

        teams = pd.concat([self.data['home_team'], self.data['away_team']]).unique()
        team_list = list(teams)
        n_teams = len(team_list)
        team_to_idx = {t: i for i, t in enumerate(team_list)}
        idx_to_team = {i: t for i, t in enumerate(team_list)}

        sorted_data = self.data.sort_values('date')

        # 6.1 PageRank 排名：构建胜负有向图
        adj_matrix = np.zeros((n_teams, n_teams))
        win_matrix = np.zeros((n_teams, n_teams))

        for _, row in sorted_data.iterrows():
            ht, at = row['home_team'], row['away_team']
            hs, as_ = row['home_score'], row['away_score']
            if ht not in team_to_idx or at not in team_to_idx:
                continue
            i, j = team_to_idx[ht], team_to_idx[at]
            adj_matrix[i, j] += 1
            adj_matrix[j, i] += 1
            if hs > as_:
                win_matrix[i, j] += 1
            elif as_ > hs:
                win_matrix[j, i] += 1

        pagerank = self._compute_pagerank(win_matrix, n_teams)
        top_teams = sorted(
            [(idx_to_team[i], pagerank[i]) for i in range(n_teams)],
            key=lambda x: -x[1]
        )[:10]

        pr_array = np.array(pagerank)
        if np.std(pr_array) > 0:
            pr_std = float(np.std(pr_array))
            pr_balance = 1 - min(pr_std / float(np.mean(pr_array)), 1)
        else:
            pr_balance = 1

        pagerank_info = {
            '前10强队': [
                {'球队': t, 'PageRank评分': round(float(s), 4)}
                for t, s in top_teams
            ],
            '实力均衡度': round(float(pr_balance), 4),
            '均衡判断': '联赛实力梯度明显' if pr_balance < 0.7 else '联赛实力较均衡'
        }
        results['PageRank网络排名'] = pagerank_info

        # 6.2 中心性分析
        out_degree = win_matrix.sum(axis=1)
        in_degree = win_matrix.sum(axis=0)
        degree_centrality = (out_degree + in_degree) / max(
            np.max(out_degree + in_degree), 1
        )

        top_central = sorted(
            [(idx_to_team[i], float(degree_centrality[i])) for i in range(n_teams)],
            key=lambda x: -x[1]
        )[:5]

        centrality_info = {
            '核心枢纽球队': [
                {'球队': t, '中心度': round(s, 4)} for t, s in top_central
            ],
            '联赛网络密度': round(float(np.mean(degree_centrality)), 4),
            '解释': '中心度高的球队是联赛格局的关键节点'
        }
        results['网络中心性'] = centrality_info

        # 6.3 胜负网络"小世界"分析
        if n_teams > 2:
            dist_matrix = np.full((n_teams, n_teams), np.inf)
            np.fill_diagonal(dist_matrix, 0)
            for i in range(n_teams):
                for j in range(n_teams):
                    if adj_matrix[i, j] > 0:
                        dist_matrix[i, j] = 1

            for k in range(min(n_teams, 100)):
                for i in range(min(n_teams, 100)):
                    for j in range(min(n_teams, 100)):
                        if dist_matrix[i, k] + dist_matrix[k, j] < dist_matrix[i, j]:
                            dist_matrix[i, j] = dist_matrix[i, k] + dist_matrix[k, j]

            finite_dists = dist_matrix[(dist_matrix > 0) & (dist_matrix < np.inf)]
            if len(finite_dists) > 0:
                avg_path_length = float(np.mean(finite_dists))
                max_path_length = float(np.max(finite_dists))
            else:
                avg_path_length = float('inf')
                max_path_length = float('inf')
        else:
            avg_path_length = float('inf')
            max_path_length = float('inf')

        if avg_path_length < float('inf'):
            if avg_path_length < 3:
                sw_verdict = '高度联通的小世界网络'
            elif avg_path_length < 5:
                sw_verdict = '常规联赛网络'
            else:
                sw_verdict = '松散连接的联赛网络'
        else:
            sw_verdict = '数据不足'

        small_world_info = {
            '平均最短路径': round(avg_path_length, 2) if avg_path_length < float('inf') else 'N/A',
            '最大路径': round(max_path_length, 2) if max_path_length < float('inf') else 'N/A',
            '判断': sw_verdict
        }
        results['小世界网络分析'] = small_world_info

        # 6.4 克制链检测
        dominance_count = {}
        for i in range(n_teams):
            for j in range(n_teams):
                if i != j and win_matrix[i, j] > 0 and win_matrix[j, i] > 0:
                    total = win_matrix[i, j] + win_matrix[j, i]
                    ratio_i = win_matrix[i, j] / total if total > 0 else 0.5
                    if ratio_i > 0.7:
                        pair = (idx_to_team[i], idx_to_team[j])
                        dominance_count[pair] = round(float(ratio_i), 4)

        top_dominance = sorted(
            dominance_count.items(), key=lambda x: -x[1]
        )[:5]

        dominance_info = {
            '显著克制关系': [
                {'克制方': p[0], '被克制方': p[1], '胜率': r}
                for p, r in top_dominance
            ],
            '解释': '克制关系链可能预示冷门方向'
        }
        results['克制链检测'] = dominance_info

        # 计算比分预测的置信度
        if avg_path_length < float('inf') and pr_balance > 0:
            confidence = 0.5 + 0.2 * (1 - min(avg_path_length / 10, 1)) + 0.3 * pr_balance
        else:
            confidence = 0.5
        confidence = min(max(confidence, 0), 1)

        return DomainVerdict(
            domain_name='网络科学/图论分析',
            verdict='主胜' if top_teams[0][0] else '不确定',
            confidence=confidence,
            details=results,
            direction='home' if pr_balance > 0.5 else None
        )

    def _compute_pagerank(self, win_matrix, n, damping=0.85, max_iter=100, tol=1e-6):
        out_degree = win_matrix.sum(axis=1, keepdims=True)
        out_degree = np.where(out_degree == 0, 1, out_degree)
        transition = win_matrix / out_degree
        transition = np.nan_to_num(transition)

        pr = np.ones(n) / n
        for _ in range(max_iter):
            new_pr = (1 - damping) / n + damping * transition.T @ pr
            if np.linalg.norm(new_pr - pr, 1) < tol:
                break
            pr = new_pr
        return pr.tolist()


class BehavioralAnalyzer:
    """心理学/行为经济学分析：前景理论 + 羊群效应 + 锚定效应"""

    def __init__(self, data):
        self.data = data

    def analyze(self, target_odds):
        w, d, l = target_odds
        results = {}

        # 7.1 前景理论分析
        implied_probs = np.array([1 / w, 1 / d, 1 / l])
        implied_probs = implied_probs / implied_probs.sum()
        actual_freq = self.data['result'].value_counts(normalize=True)
        actual_p = np.array([
            actual_freq.get('胜', 0),
            actual_freq.get('平', 0),
            actual_freq.get('负', 0)
        ])

        alpha = 0.88
        beta = 0.88
        lam = 2.25

        actual_prospect = 0
        market_prospect = 0
        for i, prob in enumerate(actual_p):
            odds = [w, d, l][i]
            gain = odds - 1
            if gain > 0:
                actual_prospect += prob * (gain ** alpha)
            else:
                actual_prospect += prob * (-lam * ((-gain) ** beta))
        for i, prob in enumerate(implied_probs):
            odds = [w, d, l][i]
            gain = odds - 1
            if gain > 0:
                market_prospect += prob * (gain ** alpha)
            else:
                market_prospect += prob * (-lam * ((-gain) ** beta))

        prospect_ratio = actual_prospect / market_prospect if market_prospect != 0 else 1
        if prospect_ratio > 1.1:
            pt_verdict = '实际价值高于市场定价(价值洼地)'
        elif prospect_ratio < 0.9:
            pt_verdict = '实际价值低于市场定价(高估区域)'
        else:
            pt_verdict = '定价合理'

        prospect_info = {
            '前景理论参数': {
                '收益敏感度α': alpha,
                '损失敏感度β': beta,
                '损失厌恶系数λ': lam
            },
            '市场前景价值': round(float(market_prospect), 4),
            '实际前景价值': round(float(actual_prospect), 4),
            '价值比率': round(float(prospect_ratio), 4),
            '判断': pt_verdict,
            '损失厌恶解释': '市场对冷门(高赔)的定价受损失厌恶影响可能偏高'
        }
        results['前景理论分析'] = prospect_info

        # 7.2 羊群效应检测
        sorted_data = self.data.sort_values('date')
        odds_series = sorted_data[['win_odds', 'draw_odds', 'lose_odds']].values
        if len(odds_series) > 20:
            changes = np.diff(odds_series[-100:], axis=0)
            if len(changes) > 5:
                corr_matrix = np.corrcoef(changes.T)
                avg_corr = float(
                    (corr_matrix[0, 1] + corr_matrix[0, 2] + corr_matrix[1, 2]) / 3
                )
            else:
                avg_corr = 0
        else:
            avg_corr = 0

        if avg_corr > 0.5:
            herding_verdict = '羊群效应显著(赔率联动性强)'
        elif avg_corr > 0.2:
            herding_verdict = '存在轻度羊群效应'
        else:
            herding_verdict = '无明显羊群效应'

        herding_info = {
            '赔率变化相关性': round(float(avg_corr), 4),
            '判断': herding_verdict,
            '解释': '高相关性意味市场可能存在非理性跟风'
        }
        results['羊群效应检测'] = herding_info

        # 7.3 锚定效应检测
        if len(odds_series) >= 20:
            opening_odds = odds_series[:10].mean(axis=0)
            closing_odds = odds_series[-10:].mean(axis=0)
            anchoring_deviation = float(
                np.mean(np.abs(closing_odds - opening_odds) / opening_odds)
            )
        else:
            opening_odds = [w, d, l]
            closing_odds = [w, d, l]
            anchoring_deviation = 0

        if anchoring_deviation < 0.05:
            anchor_verdict = '锚定效应较强(赔率高度锚定初始值)'
        elif anchoring_deviation < 0.15:
            anchor_verdict = '锚定效应中等'
        else:
            anchor_verdict = '锚定效应较弱(赔率充分调整)'

        target_deviation = 0
        if len(odds_series) > 0:
            recent_mean = odds_series[-20:].mean(axis=0) if len(odds_series) >= 20 else odds_series.mean(axis=0)
            target_deviation = float(
                np.mean(np.abs([w, d, l] - recent_mean) / recent_mean)
            )

        anchoring_info = {
            '初始赔率(前10场均值)': {
                '胜': round(float(opening_odds[0]), 2),
                '平': round(float(opening_odds[1]), 2),
                '负': round(float(opening_odds[2]), 2)
            },
            '近期赔率(后10场均值)': {
                '胜': round(float(closing_odds[0]), 2),
                '平': round(float(closing_odds[1]), 2),
                '负': round(float(closing_odds[2]), 2)
            },
            '锚定偏离度': round(float(anchoring_deviation), 4),
            '目标赔率偏离度': round(float(target_deviation), 4),
            '判断': anchor_verdict
        }
        results['锚定效应检测'] = anchoring_info

        # 7.4 过度反应 vs 反应不足
        sorted_data['result_num'] = sorted_data['result'].map({'胜': 1, '平': 0, '负': -1})
        recent_results = sorted_data['result_num'].dropna().tail(50).values
        if len(recent_results) > 10:
            autocorr = float(np.corrcoef(recent_results[:-1], recent_results[1:])[0, 1]) \
                if len(recent_results) > 1 and np.std(recent_results[:-1]) > 0 and np.std(recent_results[1:]) > 0 else 0

            if autocorr < -0.2:
                reaction_verdict = '存在过度反应(负自相关，赢后易输)'
            elif autocorr > 0.2:
                reaction_verdict = '存在反应不足(正自相关，趋势延续)'
            else:
                reaction_verdict = '市场反应效率较高(无显著自相关)'
        else:
            autocorr = 0
            reaction_verdict = '数据不足'

        reaction_info = {
            '结果序列自相关': round(float(autocorr), 4),
            '判断': reaction_verdict,
            '解释': '负值=均值回归倾向，正值=趋势延续倾向'
        }
        results['过度反应检测'] = reaction_info

        confidence = 0.5 + 0.3 * min(abs(prospect_ratio - 1), 1) + 0.2 * abs(autocorr)
        confidence = min(max(confidence, 0), 1)
        direction = 'home' if prospect_ratio > 1 else ('away' if prospect_ratio < 0.95 else 'draw')

        return DomainVerdict(
            domain_name='心理学/行为经济学分析',
            verdict='主胜' if direction == 'home' else ('客胜' if direction == 'away' else '平局'),
            confidence=confidence,
            details=results,
            direction=direction
        )


class CrossDomainSynthesizer:
    """综合决议引擎：融合多领域分析结果"""

    def __init__(self):
        self.verdicts = []
        self.weights = {
            '数学分析': 0.15,
            '物理学分析': 0.10,
            '经济学分析': 0.20,
            '统计学分析': 0.15,
            '生物学/进化分析': 0.08,
            '网络科学/图论分析': 0.12,
            '心理学/行为经济学分析': 0.12,
            '机器学习分析': 0.08
        }

    def add_verdict(self, verdict):
        self.verdicts.append(verdict)

    def synthesize(self):
        if not self.verdicts:
            return None

        # 加权投票
        vote_scores = {'主胜': 0, '平局': 0, '客胜': 0}
        weighted_confidence = {'主胜': 0, '平局': 0, '客胜': 0}
        total_weight = 0
        details = {}

        for v in self.verdicts:
            domain = v.domain
            weight = self.weights.get(domain, 0.1)
            total_weight += weight

            if v.verdict in vote_scores:
                vote_scores[v.verdict] += weight
                weighted_confidence[v.verdict] += v.confidence * weight

            details[domain] = {
                '结论': v.verdict,
                '置信度': round(v.confidence, 4),
                '方向': v.direction,
                '权重': weight,
                '加权得分': round(weight, 4)
            }

        if total_weight > 0:
            for k in weighted_confidence:
                weighted_confidence[k] /= total_weight

        sorted_votes = sorted(vote_scores.items(), key=lambda x: -x[1])
        winner = sorted_votes[0][0]
        runner_up = sorted_votes[1][1] if len(sorted_votes) > 1 else 0
        margin = sorted_votes[0][1] - runner_up

        if margin < 0.05:
            strength = '弱'
        elif margin < 0.15:
            strength = '中'
        else:
            strength = '强'

        consensus_count = sum(1 for v in self.verdicts if v.verdict == winner)
        consensus_pct = consensus_count / len(self.verdicts)

        avg_confidence = max(
            weighted_confidence[winner],
            sum(v.confidence for v in self.verdicts if v.verdict == winner) / max(consensus_count, 1)
        )

        return {
            '综合结论': winner,
            '综合置信度': round(min(avg_confidence, 1), 4),
            '信号强度': strength,
            '共识度': round(consensus_pct, 4),
            '共识领域数': f'{consensus_count}/{len(self.verdicts)}',
            '加权投票详情': {
                '主胜': round(float(vote_scores['主胜']), 4),
                '平局': round(float(vote_scores['平局']), 4),
                '客胜': round(float(vote_scores['客胜']), 4)
            },
            '各领域裁决': details
        }

    def get_summary(self):
        result = self.synthesize()
        if not result:
            return '无分析结果'

        lines = []
        lines.append('=' * 55)
        lines.append('        多领域交叉数据分析 — 综合决议报告')
        lines.append('=' * 55)
        lines.append(f'')
        lines.append(f'  综合结论: {result["综合结论"]}')
        lines.append(f'  综合置信度: {result["综合置信度"]:.2%}')
        lines.append(f'  信号强度: {result["信号强度"]}')
        lines.append(f'  共识度: {result["共识度"]:.0%} ({result["共识领域数"]})')
        lines.append(f'')
        lines.append(f'  ┌─ 加权投票 ──────────────────────────┐')
        for k, v in result['加权投票详情'].items():
            bar = '█' * int(v * 40)
            lines.append(f'  │ {k}: {v:.2%} {bar}')
        lines.append(f'  └──────────────────────────────────────┘')
        lines.append(f'')
        lines.append(f'  ┌─ 各领域裁决 ────────────────────────┐')
        for domain, info in result['各领域裁决'].items():
            lines.append(f'  │ {domain}: {info["结论"]} (置信度:{info["置信度"]:.0%}, 权重:{info["权重"]:.0%})')
        lines.append(f'  └──────────────────────────────────────┘')
        lines.append(f'')
        lines.append(f'  【领域权重分配】')
        total = sum(self.weights.values())
        for domain, w in sorted(self.weights.items(), key=lambda x: -x[1]):
            bar_len = int(w / total * 30)
            lines.append(f'    {domain}: {"█" * bar_len} {w:.0%}')
        lines.append(f'')
        lines.append(f'  【风险提示】')
        lines.append(f'  本报告融合数学、物理、经济、统计、生物、')
        lines.append(f'  网络科学、行为经济学等多领域分析方法，')
        lines.append(f'  仅供参考，不构成投注建议。')
        lines.append(f'=' * 55)

        return '\n'.join(lines)


def run_cross_domain_analysis(data, target_odds):
    analyzers = [
        MathAnalyzer(data),
        PhysicsAnalyzer(data),
        EconomicsAnalyzer(data),
        StatisticsAnalyzer(data),
        BiologyAnalyzer(data),
        NetworkAnalyzer(data),
        BehavioralAnalyzer(data)
    ]

    synthesizer = CrossDomainSynthesizer()
    detailed_analyses = {}

    for analyzer in analyzers:
        try:
            verdict = analyzer.analyze(target_odds)
            synthesizer.add_verdict(verdict)
            detailed_analyses[verdict.domain] = verdict.to_dict()
        except Exception as e:
            detailed_analyses[type(analyzer).__name__] = {'error': str(e)}

    final = synthesizer.synthesize()
    summary = synthesizer.get_summary()

    return {
        'target_odds': {
            '主胜': target_odds[0],
            '平局': target_odds[1],
            '客胜': target_odds[2]
        },
        '综合决议': final,
        '各领域详细分析': detailed_analyses,
        '综合报告文本': summary
    }