import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from collections import Counter

from config import (
    EXCEL_PATH, FEATURE_COLS_NO_DANGUAN
)
from features import (
    load_and_parse_excel, extract_base_dataframe, add_time_features,
    add_odds_features, fit_encoders, apply_encoders,
    make_result_labels, build_deep_features, encode_with_fallback
)


class DeepAnalyzer:
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.data['date'] = pd.to_datetime(self.data['date'])
        self._prepare_features()
        self.target_odds = None
        self.sample_layers = {}
        self.statistical_results = {}
        self.ml_results = {}
        self.market_results = {}
        self.cross_validation = None
        self.bootstrap_results = None
        self.kelly = None

    def _prepare_features(self):
        self.data = add_time_features(self.data)
        self.data = add_odds_features(self.data)
        all_teams = pd.concat([self.data['home_team'], self.data['away_team']]).unique()
        self.team_encoder = LabelEncoder().fit(all_teams)
        self.league_encoder = LabelEncoder().fit(self.data['league'])
        self.stage_encoder = LabelEncoder().fit(self.data['season_stage'])
        self.feature_cols = FEATURE_COLS_NO_DANGUAN

    def build_three_layer_sample(self, win_odds, draw_odds, lose_odds, tolerance=0.05):
        self.target_odds = (win_odds, draw_odds, lose_odds)
        target_fp_wd = win_odds - draw_odds
        target_fp_dl_ratio = draw_odds / lose_odds
        target_return = 1 / (1 / win_odds + 1 / draw_odds + 1 / lose_odds)
        results = {}

        exact_mask = (
            (self.data['win_odds'] >= win_odds - tolerance) &
            (self.data['win_odds'] <= win_odds + tolerance) &
            (self.data['draw_odds'] >= draw_odds - tolerance) &
            (self.data['draw_odds'] <= draw_odds + tolerance) &
            (self.data['lose_odds'] >= lose_odds - tolerance) &
            (self.data['lose_odds'] <= lose_odds + tolerance)
        )
        exact_sample = self.data[exact_mask]
        results['exact'] = {
            'sample_size': len(exact_sample),
            'result_frequency': (
                (exact_sample['result'].value_counts(normalize=True) * 100).round(2).to_dict()
                if len(exact_sample) > 0 else {}
            ),
            'need_expansion': len(exact_sample) < 50
        }

        narrow_range = 0.15
        narrow_mask = (
            (self.data['fingerprint_wd'] >= target_fp_wd * (1 - narrow_range)) &
            (self.data['fingerprint_wd'] <= target_fp_wd * (1 + narrow_range)) &
            (self.data['fingerprint_dl_ratio'] >= target_fp_dl_ratio * (1 - narrow_range)) &
            (self.data['fingerprint_dl_ratio'] <= target_fp_dl_ratio * (1 + narrow_range)) &
            (self.data['return_rate'] >= target_return * (1 - narrow_range)) &
            (self.data['return_rate'] <= target_return * (1 + narrow_range))
        )
        narrow_sample = self.data[narrow_mask]
        results['narrow'] = {
            'sample_size': len(narrow_sample),
            'result_frequency': (
                (narrow_sample['result'].value_counts(normalize=True) * 100).round(2).to_dict()
                if len(narrow_sample) > 0 else {}
            )
        }

        wide_range = 0.30
        wide_mask = (
            (self.data['fingerprint_wd'] >= target_fp_wd * (1 - wide_range)) &
            (self.data['fingerprint_wd'] <= target_fp_wd * (1 + wide_range)) &
            (self.data['fingerprint_dl_ratio'] >= target_fp_dl_ratio * (1 - wide_range)) &
            (self.data['fingerprint_dl_ratio'] <= target_fp_dl_ratio * (1 + wide_range)) &
            (self.data['return_rate'] >= target_return * (1 - wide_range)) &
            (self.data['return_rate'] <= target_return * (1 + wide_range))
        )
        wide_sample = self.data[wide_mask]
        results['wide'] = {
            'sample_size': len(wide_sample),
            'result_frequency': (
                (wide_sample['result'].value_counts(normalize=True) * 100).round(2).to_dict()
                if len(wide_sample) > 0 else {}
            )
        }
        results['validation'] = self._validate_expansion(results)
        self.sample_layers = results
        return results

    def _validate_expansion(self, layers):
        freq_exact = layers['exact']['result_frequency']
        freq_narrow = layers['narrow']['result_frequency']
        if not freq_exact or not freq_narrow:
            return {'passed': False, 'reason': '精确样本为空', 'conclusion': '样本不足'}
        max_diff = 0
        for r in ['胜', '平', '负']:
            max_diff = max(max_diff, abs(freq_exact.get(r, 0) - freq_narrow.get(r, 0)))
        return {
            'passed': max_diff <= 3.0,
            'max_difference': round(max_diff, 2),
            'threshold': 3.0,
            'conclusion': '通过' if max_diff <= 3.0 else '未通过'
        }

    def statistical_analysis(self):
        if not self.sample_layers:
            raise ValueError('请先运行build_three_layer_sample')
        win_odds, draw_odds, lose_odds = self.target_odds
        sample = self.sample_layers['narrow']['result_frequency']

        implied = np.array([1 / win_odds, 1 / draw_odds, 1 / lose_odds])
        total_implied = implied.sum()
        market_prob = (implied / total_implied) * 100
        actual_prob = np.array([sample.get('胜', 0), sample.get('平', 0), sample.get('负', 0)])

        bias = {
            '胜': {
                '市场概率(%)': round(market_prob[0], 2),
                '实际频率(%)': round(actual_prob[0], 2),
                '偏差(%)': round(actual_prob[0] - market_prob[0], 2)
            },
            '平': {
                '市场概率(%)': round(market_prob[1], 2),
                '实际频率(%)': round(actual_prob[1], 2),
                '偏差(%)': round(actual_prob[1] - market_prob[1], 2)
            },
            '负': {
                '市场概率(%)': round(market_prob[2], 2),
                '实际频率(%)': round(actual_prob[2], 2),
                '偏差(%)': round(actual_prob[2] - market_prob[2], 2)
            }
        }

        n = self.sample_layers['narrow']['sample_size']
        chi2_result = {}
        if n > 0:
            observed = actual_prob * n / 100
            expected = market_prob * n / 100
            chi2, p = stats.chisquare(f_obs=observed, f_exp=expected)
            chi2_result = {
                'chi2': round(chi2, 4),
                'p_value': round(p, 4),
                'significant': bool(p < 0.05)
            }
        else:
            chi2_result = {'error': '样本不足'}

        prior_alpha = market_prob[0] * n / 100 + 1
        prior_beta = (100 - market_prob[0]) * n / 100 + 1
        post_alpha = prior_alpha + actual_prob[0] * n / 100
        post_beta = prior_beta + (100 - actual_prob[0]) * n / 100
        post_mean = post_alpha / (post_alpha + post_beta) * 100
        hdi_low = stats.beta.ppf(0.025, post_alpha, post_beta) * 100
        hdi_high = stats.beta.ppf(0.975, post_alpha, post_beta) * 100
        bayesian = {
            '市场先验(%)': round(market_prob[0], 2),
            '后验均值(%)': round(post_mean, 2),
            '95%HDI低': round(hdi_low, 2),
            '95%HDI高': round(hdi_high, 2),
            '预期差(%)': round(post_mean - market_prob[0], 2)
        }

        ev_results = {}
        for i, res in enumerate(['胜', '平', '负']):
            freq = actual_prob[i] / 100
            odds = [win_odds, draw_odds, lose_odds][i]
            ev = freq * odds - 1
            ev_results[res] = {
                '频率(%)': round(actual_prob[i], 2),
                '赔率': odds,
                'EV': round(ev, 4),
                '正期望': bool(ev > 0)
            }

        self.statistical_results = {
            'prob_bias': bias,
            'chi2': chi2_result,
            'bayesian': bayesian,
            'ev': ev_results
        }
        return self.statistical_results

    def ml_analysis(self):
        if not self.sample_layers:
            raise ValueError('请先运行build_three_layer_sample')
        self.data['league_enc'] = self.league_encoder.transform(self.data['league'])
        self.data['home_enc'] = self.team_encoder.transform(self.data['home_team'])
        self.data['away_enc'] = self.team_encoder.transform(self.data['away_team'])
        self.data['stage_enc'] = self.stage_encoder.transform(self.data['season_stage'])
        self.data['label'] = make_result_labels(self.data)
        X = self.data[self.feature_cols].values
        y = self.data['label'].values

        tscv = TimeSeriesSplit(n_splits=5)
        for train_idx, test_idx in tscv.split(X):
            pass
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        models = {
            'LR': LogisticRegression(max_iter=1000, random_state=42),
            'RF': RandomForestClassifier(
                n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
            ),
            'LGB': lgb.LGBMClassifier(
                objective='multiclass', num_class=3,
                n_estimators=200, learning_rate=0.05,
                random_state=42, verbose=-1
            )
        }

        best_model = None
        best_acc = 0
        model_accs = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            acc = accuracy_score(y_test, model.predict(X_test))
            model_accs[name] = round(acc, 4)
            if acc > best_acc:
                best_acc = acc
                best_model = (name, model)

        target_feat = build_deep_features(*self.target_odds)
        if target_feat and best_model:
            proba = best_model[1].predict_proba([target_feat])[0]
            top3 = []
            if hasattr(best_model[1], 'feature_importances_'):
                imp = best_model[1].feature_importances_
                top3 = sorted(
                    zip(self.feature_cols, imp), key=lambda x: -x[1]
                )[:3]
            self.ml_results = {
                'best_model': best_model[0],
                'all_acc': model_accs,
                'pred_prob': {
                    '平': round(proba[0], 4),
                    '主胜': round(proba[1], 4),
                    '客胜': round(proba[2], 4)
                },
                'top3_features': [(feat, round(val, 4)) for feat, val in top3]
            }
        return self.ml_results

    def _get_narrow_mask(self):
        win_odds, draw_odds, lose_odds = self.target_odds
        target_fp_wd = win_odds - draw_odds
        target_fp_dl_ratio = draw_odds / lose_odds
        target_return = 1 / (1 / win_odds + 1 / draw_odds + 1 / lose_odds)
        narrow_range = 0.15
        return (
            (self.data['fingerprint_wd'] >= target_fp_wd * (1 - narrow_range)) &
            (self.data['fingerprint_wd'] <= target_fp_wd * (1 + narrow_range)) &
            (self.data['fingerprint_dl_ratio'] >= target_fp_dl_ratio * (1 - narrow_range)) &
            (self.data['fingerprint_dl_ratio'] <= target_fp_dl_ratio * (1 + narrow_range)) &
            (self.data['return_rate'] >= target_return * (1 - narrow_range)) &
            (self.data['return_rate'] <= target_return * (1 + narrow_range))
        )

    def market_structure_analysis(self):
        if not self.target_odds:
            raise ValueError('请先运行build_three_layer_sample')
        w, d, l = self.target_odds
        win_pct = stats.percentileofscore(self.data['win_odds'], w)
        draw_pct = stats.percentileofscore(self.data['draw_odds'], d)
        lose_pct = stats.percentileofscore(self.data['lose_odds'], l)
        range_pct = stats.percentileofscore(
            self.data['odds_range'], max(w, d, l) - min(w, d, l)
        )

        structure = {
            '胜赔分位': round(win_pct, 1),
            '平赔分位': round(draw_pct, 1),
            '负赔分位': round(lose_pct, 1),
            '分歧度分位': round(range_pct, 1),
            '结构判断': '常见形态' if 20 <= win_pct <= 80 else '极端形态'
        }

        league_stats = []
        for league in self.data['league'].unique()[:15]:
            ld = self.data[self.data['league'] == league]
            if len(ld) >= 20:
                freq = ld['result'].value_counts(normalize=True) * 100
                overall = self.data['result'].value_counts(normalize=True) * 100
                max_diff = max(
                    abs(freq.get('胜', 0) - overall.get('胜', 0)),
                    abs(freq.get('平', 0) - overall.get('平', 0)),
                    abs(freq.get('负', 0) - overall.get('负', 0))
                )
                if max_diff > 5:
                    league_stats.append({
                        '联赛': league, '样本量': len(ld),
                        '主胜率': round(freq.get('胜', 0), 2),
                        '平局率': round(freq.get('平', 0), 2),
                        '客胜率': round(freq.get('负', 0), 2),
                        '偏差': round(max_diff, 2)
                    })
        league_stats.sort(key=lambda x: x['偏差'], reverse=True)

        self.data['days_from_now'] = (
            pd.Timestamp.now() - self.data['date']
        ).dt.days
        self.data['time_weight'] = np.exp(
            -np.log(2) * self.data['days_from_now'] / 365
        )
        recent = self.data[
            self.data['date'] >= self.data['date'].max() - pd.Timedelta(days=365)
        ]
        if len(recent) > 0:
            rf = recent['result'].value_counts(normalize=True) * 100
            of = self.data['result'].value_counts(normalize=True) * 100
            time_decay = {
                '近期主胜率': round(rf.get('胜', 0), 2),
                '近期平局率': round(rf.get('平', 0), 2),
                '近期客胜率': round(rf.get('负', 0), 2),
                '全期主胜率': round(of.get('胜', 0), 2),
                '时间效应显著': bool(abs(rf.get('胜', 0) - of.get('胜', 0)) > 3)
            }
        else:
            time_decay = {'error': '近期数据不足'}

        self.market_results = {
            'structure': structure,
            'league_specificity': league_stats[:10],
            'time_decay': time_decay
        }
        return self.market_results

    def cross_validate_signal(self):
        if not self.statistical_results or not self.ml_results or not self.market_results:
            return {'error': '请先运行完整的第三步分析'}

        ev_data = self.statistical_results['ev']
        best_ev = max(ev_data, key=lambda x: ev_data[x]['EV'])
        stat_signal = best_ev if ev_data[best_ev]['正期望'] else None

        ml_pred = self.ml_results['pred_prob']
        ml_signal = max(ml_pred, key=ml_pred.get)

        market_info = self.market_results['structure']
        league_info = self.market_results.get('league_specificity', [])
        market_signal = None
        if market_info['结构判断'] == '极端形态' and league_info:
            top_league = league_info[0]
            if top_league['偏差'] > 8 and top_league['主胜率'] > 50:
                market_signal = '主胜'
            elif top_league['客胜率'] > 45:
                market_signal = '客胜'

        signals = [stat_signal, ml_signal, market_signal]
        valid_signals = [s for s in signals if s is not None]

        if len(valid_signals) < 2:
            final_signal = None
            strength = '弱'
            detail = f'统计:{stat_signal}, ML:{ml_signal}, 市场:{market_signal} -> 无一致'
        else:
            count = Counter(valid_signals)
            mc = count.most_common(1)[0]
            if mc[1] >= 2:
                final_signal = mc[0]
                strength = '强' if mc[1] == 3 else '中'
                detail = f'统计:{stat_signal}, ML:{ml_signal}, 市场:{market_signal} -> 一致:{final_signal}'
            else:
                final_signal = None
                strength = '弱'
                detail = f'统计:{stat_signal}, ML:{ml_signal}, 市场:{market_signal} -> 分歧'

        self.cross_validation = {
            'final_signal': final_signal,
            'strength': strength,
            'detail': detail,
            'stat_signal': stat_signal,
            'ml_signal': ml_signal,
            'market_signal': market_signal
        }
        return self.cross_validation

    def bootstrap_analysis(self, n_iterations=1000):
        if not self.cross_validation or not self.cross_validation['final_signal']:
            return {'error': '没有有效信号，跳过Bootstrap'}

        signal = self.cross_validation['final_signal']
        narrow_sample = self.data[self._get_narrow_mask()]
        if len(narrow_sample) == 0:
            return {'error': '扩样层样本为空'}

        results = narrow_sample['result'].values
        n = len(results)

        map_result = {'主胜': '胜', '客胜': '负', '平局': '平'}
        actual_target = map_result.get(signal, signal)

        odds_map = {'主胜': 0, '平局': 1, '客胜': 2}
        odds = self.target_odds[odds_map.get(signal, 0)]

        boot_win_rates = []
        boot_evs = []
        for _ in range(n_iterations):
            idx = np.random.choice(n, size=n, replace=True)
            sample = results[idx]
            win_rate = np.mean(sample == actual_target)
            boot_win_rates.append(win_rate)
            ev = win_rate * odds - 1
            boot_evs.append(ev)

        boot_win_rates = np.array(boot_win_rates)
        boot_evs = np.array(boot_evs)

        self.bootstrap_results = {
            'signal': signal,
            'mean_win_rate': round(boot_win_rates.mean(), 4),
            'win_rate_95CI': (
                round(float(np.percentile(boot_win_rates, 2.5)), 4),
                round(float(np.percentile(boot_win_rates, 97.5)), 4)
            ),
            'mean_EV': round(boot_evs.mean(), 4),
            'EV_95CI': (
                round(float(np.percentile(boot_evs, 2.5)), 4),
                round(float(np.percentile(boot_evs, 97.5)), 4)
            )
        }
        return self.bootstrap_results

    def calculate_kelly(self):
        if not self.bootstrap_results or 'error' in self.bootstrap_results:
            return {'error': 'Bootstrap不可用'}

        wr_low = self.bootstrap_results['win_rate_95CI'][0]
        bayes_low = self.statistical_results['bayesian']['95%HDI低'] / 100
        prob = min(wr_low, bayes_low)

        signal = self.bootstrap_results['signal']
        odds_map = {'主胜': 0, '平局': 1, '客胜': 2}
        odds = self.target_odds[odds_map.get(signal, 0)]

        if odds <= 1:
            return {'error': '赔率无效'}
        f = (prob * odds - 1) / (odds - 1)
        f = max(0, f)

        self.kelly = {
            'full_kelly': round(f, 4),
            'half_kelly': round(f / 2, 4),
            'quarter_kelly': round(f / 4, 4),
            'conservative_prob_used': round(prob, 4)
        }
        return self.kelly

    def run_full_analysis(self, win_odds, draw_odds, lose_odds):
        print('=' * 50)
        print(f'开始全维度分析目标赔率: 胜={win_odds}, 平={draw_odds}, 负={lose_odds}')

        layers = self.build_three_layer_sample(win_odds, draw_odds, lose_odds)
        print(f'[第二步] 精确层: {layers["exact"]["sample_size"]} 场, '
              f'扩样层: {layers["narrow"]["sample_size"]} 场, '
              f'验证: {layers["validation"]["conclusion"]}')

        stat = self.statistical_analysis()
        print('[第三步A] 统计EV:', {k: f'{v["EV"]:.4f}' for k, v in stat['ev'].items()})

        ml = self.ml_analysis()
        print(f'[第三步B] 最优ML模型: {ml.get("best_model", "")} '
              f'准确率 {ml.get("all_acc", {}).get(ml.get("best_model", ""), 0):.2%}')

        market = self.market_structure_analysis()
        print(f'[第三步C] 赔率结构: {market["structure"]["结构判断"]}')

        cross = self.cross_validate_signal()
        print(f'[第四步] 交叉验证信号: {cross["final_signal"]} (强度:{cross["strength"]})')

        boot = self.bootstrap_analysis()
        if 'error' not in boot:
            print(f'         Bootstrap胜率95%CI: {boot["win_rate_95CI"]}, '
                  f'EV95%CI: {boot["EV_95CI"]}')

        kelly = self.calculate_kelly()
        if 'error' not in kelly:
            print(f'         凯利仓位: 全额{kelly["full_kelly"]}, '
                  f'半仓{kelly["half_kelly"]}, 保守{kelly["quarter_kelly"]}')

        report = self.generate_report()
        print('=' * 50)
        print('最终投资报告:')
        print(report)
        print('=' * 50)

        return report

    def generate_report(self):
        report = []
        report.append('========== 竞彩足球量化分析报告 ==========')
        report.append(f'目标赔率: 胜={self.target_odds[0]}, '
                      f'平={self.target_odds[1]}, 负={self.target_odds[2]}')
        report.append('')

        report.append('【核心指标】')
        stat = self.statistical_results
        report.append(
            f'市场隐含概率: 胜{stat["prob_bias"]["胜"]["市场概率(%)"]}% '
            f'平{stat["prob_bias"]["平"]["市场概率(%)"]}% '
            f'负{stat["prob_bias"]["负"]["市场概率(%)"]}%'
        )
        report.append(
            f'历史实际频率: 胜{stat["prob_bias"]["胜"]["实际频率(%)"]}% '
            f'平{stat["prob_bias"]["平"]["实际频率(%)"]}% '
            f'负{stat["prob_bias"]["负"]["实际频率(%)"]}%'
        )
        evs = stat['ev']
        for k in evs:
            report.append(f'    {k}EV: {evs[k]["EV"]:.4f} '
                          f'({"正期望" if evs[k]["正期望"] else "负期望"})')
        report.append(f'卡方检验P值: {stat["chi2"].get("p_value", "N/A")} '
                      f'({"显著" if stat["chi2"].get("significant", False) else "不显著"})')
        report.append(
            f'贝叶斯后验均值: {stat["bayesian"]["后验均值(%)"]}% '
            f'(95%HDI: {stat["bayesian"]["95%HDI低"]}%-'
            f'{stat["bayesian"]["95%HDI高"]}%)'
        )

        report.append('')
        report.append('【机器学习视角】')
        ml = self.ml_results
        report.append(f'最优模型: {ml.get("best_model", "N/A")}')
        report.append(
            f'预测概率: 平{ml["pred_prob"]["平"]:.4f} '
            f'主胜{ml["pred_prob"]["主胜"]:.4f} '
            f'客胜{ml["pred_prob"]["客胜"]:.4f}'
        )

        report.append('')
        report.append('【市场结构诊断】')
        mkt = self.market_results['structure']
        report.append(
            f'赔率分位: 胜{mkt["胜赔分位"]}%, 平{mkt["平赔分位"]}%, '
            f'负{mkt["负赔分位"]}%, 分歧度{mkt["分歧度分位"]}%'
        )
        report.append(f'结构判断: {mkt["结构判断"]}')

        report.append('')
        report.append('【综合研判与信号交叉验证】')
        cross = self.cross_validation
        report.append(f'统计信号: {cross["stat_signal"]}')
        report.append(f'ML信号: {cross["ml_signal"]}')
        report.append(f'市场信号: {cross["market_signal"]}')
        report.append(f'最终信号: {cross["final_signal"]} (强度:{cross["strength"]})')

        if self.bootstrap_results and 'error' not in self.bootstrap_results:
            bt = self.bootstrap_results
            report.append(f'Bootstrap胜率95%CI: {bt["win_rate_95CI"]}')
            report.append(f'Bootstrap EV 95%CI: {bt["EV_95CI"]}')

        if self.kelly and 'error' not in self.kelly:
            kl = self.kelly
            report.append(
                f'凯利仓位建议: 全额{kl["full_kelly"]}, '
                f'半仓{kl["half_kelly"]}, 保守{kl["quarter_kelly"]}'
            )

        report.append('')
        report.append('【风险提示】')
        report.append('本报告基于历史数据统计，不构成投资建议。请严格控制仓位，理性投注。')

        return '\n'.join(report)


if __name__ == '__main__':
    df = load_and_parse_excel(EXCEL_PATH)
    data = extract_base_dataframe(df)

    analyzer = DeepAnalyzer(data)
    analyzer.run_full_analysis(2.00, 3.20, 3.00)