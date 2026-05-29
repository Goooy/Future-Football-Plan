import logging
import sys
import json
import io
import contextlib

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier
from flask import Flask, request, jsonify

from config import (
    EXCEL_PATH, MODEL_PATH, RESULT_MAP, RESULT_LABELS, GOALS_LABELS,
    LGB_PARAMS, CB_PARAMS, RF_PARAMS, FEATURE_COLS,
    DEFAULT_WIN_ODDS, DEFAULT_DRAW_ODDS, DEFAULT_LOSE_ODDS
)
from features import (
    load_and_parse_excel, extract_base_dataframe, add_time_features,
    add_odds_features, fit_encoders, apply_encoders,
    make_result_labels, make_goals_labels, build_prediction_features
)
from cross_domain_analysis import run_cross_domain_analysis
from comprehensive_analysis import run_comprehensive_5step_analysis
from dual_odds_analysis import run_dual_analysis

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def convert_numpy(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_numpy(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def ensemble_proba(models, X):
    probas = [m.predict_proba(X) for m in models]
    return np.mean(probas, axis=0)


def train_models(X_train, y_train_res, y_train_goals):
    models_res = []
    models_goals = []

    logger.info('训练 LightGBM 模型...')
    lgb_res = lgb.LGBMClassifier(**LGB_PARAMS).fit(X_train, y_train_res)
    lgb_goals = lgb.LGBMClassifier(**LGB_PARAMS).fit(X_train, y_train_goals)
    models_res.append(lgb_res)
    models_goals.append(lgb_goals)

    logger.info('训练 CatBoost 模型...')
    class_counts = np.bincount(y_train_res)
    class_weights_cb = [sum(class_counts) / (len(class_counts) * c) for c in class_counts]
    cb_params = CB_PARAMS.copy()
    cb_params['class_weights'] = class_weights_cb
    cb_res = CatBoostClassifier(**cb_params).fit(X_train, y_train_res)

    class_counts_g = np.bincount(y_train_goals)
    class_weights_cb_g = [sum(class_counts_g) / (len(class_counts_g) * c) for c in class_counts_g]
    cb_params_g = CB_PARAMS.copy()
    cb_params_g['class_weights'] = class_weights_cb_g
    cb_goals = CatBoostClassifier(**cb_params_g).fit(X_train, y_train_goals)
    models_res.append(cb_res)
    models_goals.append(cb_goals)

    logger.info('训练 RandomForest 模型...')
    rf_res = RandomForestClassifier(**RF_PARAMS).fit(X_train, y_train_res)
    rf_goals = RandomForestClassifier(**RF_PARAMS).fit(X_train, y_train_goals)
    models_res.append(rf_res)
    models_goals.append(rf_goals)

    return models_res, models_goals


def evaluate_models(models_res, models_goals, X_test, y_test_res, y_test_goals,
                    calib_res, calib_goals):
    X_test_ens_res = ensemble_proba(models_res, X_test)
    X_test_ens_goals = ensemble_proba(models_goals, X_test)

    pred_res = calib_res.predict(X_test_ens_res)
    pred_goals = calib_goals.predict(X_test_ens_goals)

    acc_res = accuracy_score(y_test_res, pred_res)
    acc_goals = accuracy_score(y_test_goals, pred_goals)

    logger.info(f'胜平负准确率: {acc_res:.4f} ({acc_res*100:.2f}%)')
    logger.info(f'总进球准确率: {acc_goals:.4f} ({acc_goals*100:.2f}%)')

    logger.info('胜平负分类报告:\n' + classification_report(
        y_test_res, pred_res, target_names=RESULT_LABELS, zero_division=0
    ))
    logger.info('总进球分类报告:\n' + classification_report(
        y_test_goals, pred_goals, target_names=GOALS_LABELS, zero_division=0
    ))

    cm_res = confusion_matrix(y_test_res, pred_res)
    cm_goals = confusion_matrix(y_test_goals, pred_goals)
    logger.info(f'胜平负混淆矩阵:\n{cm_res}')
    logger.info(f'总进球混淆矩阵:\n{cm_goals}')

    return acc_res, acc_goals


def load_data_and_train():
    logger.info('加载数据...')
    df = load_and_parse_excel(EXCEL_PATH)
    data = extract_base_dataframe(df)
    data_with_features = add_time_features(data.copy())
    data_with_features = add_odds_features(data_with_features)

    team_encoder, league_encoder, stage_encoder = fit_encoders(data_with_features)
    data_with_features = apply_encoders(data_with_features, team_encoder, league_encoder, stage_encoder)

    X = data_with_features[FEATURE_COLS].values
    y_result = make_result_labels(data_with_features)
    y_goals = make_goals_labels(data_with_features)

    tscv = TimeSeriesSplit(n_splits=5)
    for train_idx, test_idx in tscv.split(X):
        pass
    X_train, X_test = X[train_idx], X[test_idx]
    y_train_res = np.array(y_result)[train_idx]
    y_test_res = np.array(y_result)[test_idx]
    y_train_goals = y_goals[train_idx]
    y_test_goals = y_goals[test_idx]

    logger.info(f'训练集: {len(X_train)} 场, 测试集: {len(X_test)} 场')

    models_res, models_goals = train_models(X_train, y_train_res, y_train_goals)

    logger.info('训练概率校准器...')
    calib_res = CalibratedClassifierCV(
        estimator=lgb.LGBMClassifier(), method='sigmoid', cv=3
    ).fit(ensemble_proba(models_res, X_train), y_train_res)
    calib_goals = CalibratedClassifierCV(
        estimator=lgb.LGBMClassifier(), method='sigmoid', cv=3
    ).fit(ensemble_proba(models_goals, X_train), y_train_goals)

    evaluate_models(models_res, models_goals, X_test, y_test_res, y_test_goals,
                    calib_res, calib_goals)

    joblib.dump({
        'models_res': models_res,
        'models_goals': models_goals,
        'calib_res': calib_res,
        'calib_goals': calib_goals,
        'team_encoder': team_encoder,
        'league_encoder': league_encoder,
        'stage_encoder': stage_encoder
    }, MODEL_PATH)
    logger.info(f'模型已保存至 {MODEL_PATH}')

    return models_res, models_goals, calib_res, calib_goals, team_encoder, league_encoder, stage_encoder, data


def create_app(models_res, models_goals, calib_res, calib_goals,
               team_encoder, league_encoder, stage_encoder, raw_data=None):
    app = Flask(__name__)

    @app.route('/predict', methods=['POST'])
    def predict():
        try:
            req = request.json
            league = req['league']
            date_str = req['date']
            home = req['home_team']
            away = req['away_team']
            win_odds = float(req.get('win_odds', DEFAULT_WIN_ODDS))
            draw_odds = float(req.get('draw_odds', DEFAULT_DRAW_ODDS))
            lose_odds = float(req.get('lose_odds', DEFAULT_LOSE_ODDS))
            is_danguan = int(req.get('is_danguan', 0))

            X_pred = build_prediction_features(
                league, date_str, home, away,
                win_odds, draw_odds, lose_odds,
                team_encoder, league_encoder, stage_encoder,
                is_danguan
            )

            proba_res = ensemble_proba(models_res, X_pred)
            proba_goals = ensemble_proba(models_goals, X_pred)
            cal_proba_res = calib_res.predict_proba(proba_res)[0]
            cal_proba_goals = calib_goals.predict_proba(proba_goals)[0]

            res_dict = {RESULT_LABELS[i]: round(cal_proba_res[i], 4) for i in range(3)}
            goals_dict = {GOALS_LABELS[i]: round(cal_proba_goals[i], 4) for i in range(3)}

            return jsonify({
                '胜平负': res_dict,
                '推荐胜平负': max(res_dict, key=res_dict.get),
                '总进球': goals_dict,
                '推荐总进球区间': max(goals_dict, key=goals_dict.get)
            })

        except Exception as e:
            logger.error(f'预测失败: {e}', exc_info=True)
            return jsonify({'error': str(e)}), 400

    @app.route('/cross_domain_analysis', methods=['POST'])
    def cross_domain():
        try:
            req = request.json
            win_odds = float(req.get('win_odds', 0))
            draw_odds = float(req.get('draw_odds', 0))
            lose_odds = float(req.get('lose_odds', 0))
            if not all([win_odds, draw_odds, lose_odds]):
                return jsonify({'error': '请提供完整赔率'}), 400
            if raw_data is None:
                return jsonify({'error': '跨领域分析数据未初始化'}), 500
            result = run_cross_domain_analysis(raw_data, (win_odds, draw_odds, lose_odds))
            result = convert_numpy(result)
            return jsonify(result)
        except Exception as e:
            logger.error(f'跨领域分析失败: {e}', exc_info=True)
            return jsonify({'error': f'分析失败:{str(e)}'}), 500

    @app.route('/comprehensive_analysis', methods=['POST'])
    def comprehensive():
        try:
            req = request.json
            win_odds = float(req.get('win_odds', 0))
            draw_odds = float(req.get('draw_odds', 0))
            lose_odds = float(req.get('lose_odds', 0))
            if not all([win_odds, draw_odds, lose_odds]):
                return jsonify({'error': '请提供完整赔率'}), 400

            with contextlib.redirect_stdout(io.StringIO()) as out:
                result = run_comprehensive_5step_analysis((win_odds, draw_odds, lose_odds))
                report_text = out.getvalue()

            result = convert_numpy(result)
            result['完整报告文本'] = report_text
            return jsonify(result)

        except Exception as e:
            logger.error(f'综合5步分析失败: {e}', exc_info=True)
            return jsonify({'error': f'分析失败:{str(e)}'}), 500

    @app.route('/dual_analysis', methods=['POST'])
    def dual():
        try:
            req = request.json
            win_odds = float(req.get('win_odds', 0))
            draw_odds = float(req.get('draw_odds', 0))
            lose_odds = float(req.get('lose_odds', 0))
            if not all([win_odds, draw_odds, lose_odds]):
                return jsonify({'error': '请提供完整赔率'}), 400

            with contextlib.redirect_stdout(io.StringIO()) as out:
                result = run_dual_analysis((win_odds, draw_odds, lose_odds))
                report_text = out.getvalue()

            result = convert_numpy(result)
            result['完整报告文本'] = report_text
            return jsonify(result)

        except Exception as e:
            logger.error(f'双赔率对比分析失败: {e}', exc_info=True)
            return jsonify({'error': f'分析失败:{str(e)}'}), 500

    return app


if __name__ == '__main__':
    logger.info('=' * 50)
    logger.info('足球赛果预测系统启动')
    logger.info('=' * 50)

    models_res, models_goals, calib_res, calib_goals, team_enc, league_enc, stage_enc, raw_data = load_data_and_train()

    app = create_app(models_res, models_goals, calib_res, calib_goals,
                     team_enc, league_enc, stage_enc, raw_data)
    logger.info('API 服务启动于 http://0.0.0.0:5000')
    app.run(host='0.0.0.0', port=5000)