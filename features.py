import datetime

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from config import (
    SEASON_STAGE_MAP, FEATURE_COLS, FEATURE_COLS_NO_DANGUAN,
    DEFAULT_STAGE, COL_DATE, COL_DANGUAN, COL_LEAGUE, COL_MATCH,
    COL_WIN, COL_DRAW, COL_LOSE, COL_HOME_SCORE, COL_AWAY_SCORE, COL_RESULT,
    DEFAULT_MONTH, DEFAULT_DOW, DEFAULT_IS_WEEKEND, DEFAULT_IS_DANGUAN,
    DEFAULT_STAGE_ENC, DEFAULT_LEAGUE_ENC, DEFAULT_HOME_ENC, DEFAULT_AWAY_ENC,
    EXCEL_PATH_OPENING, EXCEL_PATH_CLOSING
)


def load_odds_data(file_type='opening'):
    """加载指定类型的赔率数据: 'opening' 或 'closing'"""
    file_map = {'opening': EXCEL_PATH_OPENING, 'closing': EXCEL_PATH_CLOSING}
    path = file_map.get(file_type, EXCEL_PATH_OPENING)
    df = pd.read_excel(path)
    has_extra_score = (df.shape[1] >= 11)

    scores = []
    for _, row in df.iterrows():
        val8 = row.iloc[8]
        if isinstance(val8, datetime.time):
            scores.append((val8.hour, val8.minute))
        elif has_extra_score:
            val9 = row.iloc[9]
            if isinstance(val9, datetime.time):
                scores.append((val9.hour, val9.minute))
            elif isinstance(val9, str) and ':' in val9:
                parts = val9.split(':')
                scores.append((int(parts[0]), int(parts[1])))
            else:
                scores.append((np.nan, np.nan))
        elif isinstance(val8, str) and ':' in str(val8):
            parts = str(val8).split(':')
            scores.append((int(parts[0]), int(parts[1])))
        else:
            scores.append((np.nan, np.nan))

    result_col_idx = df.shape[1] - 1
    df['home_score'] = [s[0] for s in scores]
    df['away_score'] = [s[1] for s in scores]

    dates_raw = df.iloc[:, COL_DATE].astype(str).str.replace(
        r'(\d{4}-\d{2}-\d{2})(\d{2}:\d{2}:\d{2})', r'\1 \2', regex=True
    )
    label = '初赔' if file_type == 'opening' else '终赔'
    data = pd.DataFrame({
        'date': pd.to_datetime(dates_raw),
        'danguan': df.iloc[:, COL_DANGUAN],
        'league': df.iloc[:, COL_LEAGUE],
        'match': df.iloc[:, COL_MATCH],
        'win_odds': df.iloc[:, COL_WIN].astype(float),
        'draw_odds': df.iloc[:, COL_DRAW].astype(float),
        'lose_odds': df.iloc[:, COL_LOSE].astype(float),
        'home_score': df['home_score'],
        'away_score': df['away_score'],
        'result': df.iloc[:, result_col_idx],
        'source': label
    })
    data = data.dropna(subset=['home_score', 'away_score', 'win_odds', 'draw_odds', 'lose_odds'])
    data = data.sort_values('date').reset_index(drop=True)
    data[['home_score', 'away_score']] = data[['home_score', 'away_score']].astype(int)
    data[['home_team', 'away_team']] = data['match'].str.split(r'\s*VS\s*', expand=True)
    data['home_team'] = data['home_team'].str.strip()
    data['away_team'] = data['away_team'].str.strip()
    return data


def load_both_odds_data():
    """同时加载初赔和终赔数据"""
    opening = load_odds_data('opening')
    closing = load_odds_data('closing')
    return opening, closing


def parse_score_from_row(row):
    val8 = row.iloc[COL_HOME_SCORE]
    val9 = row.iloc[COL_AWAY_SCORE]
    if isinstance(val8, datetime.time):
        return val8.hour, val8.minute
    if isinstance(val9, datetime.time):
        return val9.hour, val9.minute
    if isinstance(val9, str) and ':' in val9:
        parts = val9.split(':')
        return int(parts[0]), int(parts[1])
    return np.nan, np.nan


def get_season_stage(month):
    return SEASON_STAGE_MAP.get(month, DEFAULT_STAGE)


def load_and_parse_excel(file_path):
    df = pd.read_excel(file_path)
    scores = df.apply(parse_score_from_row, axis=1)
    df['home_score'] = scores.apply(lambda x: x[0])
    df['away_score'] = scores.apply(lambda x: x[1])
    return df


def extract_base_dataframe(df):
    # 赛果是原始数据最后一列, df中额外已添加了home_score, away_score两列
    result_col_idx = df.shape[1] - 1 - 2
    dates_raw = df.iloc[:, COL_DATE].astype(str).str.replace(
        r'(\d{4}-\d{2}-\d{2})(\d{2}:\d{2}:\d{2})', r'\1 \2', regex=True
    )
    data = pd.DataFrame({
        'date': pd.to_datetime(dates_raw),
        'danguan': df.iloc[:, COL_DANGUAN],
        'league': df.iloc[:, COL_LEAGUE],
        'match': df.iloc[:, COL_MATCH],
        'win_odds': df.iloc[:, COL_WIN].astype(float),
        'draw_odds': df.iloc[:, COL_DRAW].astype(float),
        'lose_odds': df.iloc[:, COL_LOSE].astype(float),
        'home_score': df['home_score'],
        'away_score': df['away_score'],
        'result': df.iloc[:, result_col_idx]
    })
    data = data.dropna(subset=['home_score', 'away_score', 'win_odds', 'draw_odds', 'lose_odds'])
    data = data.sort_values('date').reset_index(drop=True)
    data[['home_score', 'away_score']] = data[['home_score', 'away_score']].astype(int)
    data[['home_team', 'away_team']] = data['match'].str.split(r'\s*VS\s*', expand=True)
    data['home_team'] = data['home_team'].str.strip()
    data['away_team'] = data['away_team'].str.strip()
    return data


def add_time_features(data):
    data['month'] = data['date'].dt.month
    data['dayofweek'] = data['date'].dt.dayofweek
    data['is_weekend'] = data['dayofweek'].isin([5, 6]).astype(int)
    data['season_stage'] = data['month'].apply(get_season_stage)
    data['is_danguan'] = data['danguan'].apply(lambda x: 1 if str(x).strip() == '是' else 0)
    return data


def add_odds_features(data):
    win = data['win_odds']
    draw = data['draw_odds']
    lose = data['lose_odds']
    data['inv_win'] = 1 / win
    data['inv_draw'] = 1 / draw
    data['inv_lose'] = 1 / lose
    odds_max = np.maximum(np.maximum(win, draw), lose)
    odds_min = np.minimum(np.minimum(win, draw), lose)
    data['odds_range'] = odds_max - odds_min
    data['diff_wd'] = win - draw
    data['diff_wl'] = win - lose
    data['diff_dl'] = draw - lose
    data['return_rate'] = 1 / (1 / win + 1 / draw + 1 / lose)
    data['fingerprint_wd'] = win - draw
    data['fingerprint_dl_ratio'] = draw / lose
    return data


def fit_encoders(data):
    all_teams = pd.concat([data['home_team'], data['away_team']]).unique()
    team_encoder = LabelEncoder().fit(all_teams)
    league_encoder = LabelEncoder().fit(data['league'])
    stage_encoder = LabelEncoder().fit(data['season_stage'])
    return team_encoder, league_encoder, stage_encoder


def apply_encoders(data, team_encoder, league_encoder, stage_encoder):
    data['league_enc'] = league_encoder.transform(data['league'])
    data['home_enc'] = team_encoder.transform(data['home_team'])
    data['away_enc'] = team_encoder.transform(data['away_team'])
    data['stage_enc'] = stage_encoder.transform(data['season_stage'])
    data['league_month'] = data['league_enc'] * data['month'] + 1
    return data


def encode_with_fallback(encoder, value, default=0):
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    return default


def make_result_labels(data):
    if 'result' in data.columns and not data['result'].isna().all():
        res_map = {'胜': 1, '平': 0, '负': 2}
        y_result = data['result'].map(res_map)
    else:
        y_result = np.where(
            data['home_score'] > data['away_score'], 1,
            np.where(data['home_score'] == data['away_score'], 0, 2)
        )
    return y_result


def make_goals_labels(data):
    goals = data['home_score'] + data['away_score']
    y_goals = np.where(goals <= 1, 0, np.where(goals <= 3, 1, 2))
    return y_goals


def build_prediction_features(league, date_str, home, away, win_odds, draw_odds, lose_odds,
                               team_encoder, league_encoder, stage_encoder, is_danguan=0):
    dt = pd.to_datetime(date_str)
    month = dt.month
    dow = dt.dayofweek
    is_wknd = int(dow in [5, 6])
    stage = get_season_stage(month)

    league_enc_val = encode_with_fallback(league_encoder, league, DEFAULT_LEAGUE_ENC)
    home_enc_val = encode_with_fallback(team_encoder, home, DEFAULT_HOME_ENC)
    away_enc_val = encode_with_fallback(team_encoder, away, DEFAULT_AWAY_ENC)
    stage_enc_val = encode_with_fallback(stage_encoder, stage, DEFAULT_STAGE_ENC)

    inv_win = 1.0 / win_odds
    inv_draw = 1.0 / draw_odds
    inv_lose = 1.0 / lose_odds
    odds_range = max(win_odds, draw_odds, lose_odds) - min(win_odds, draw_odds, lose_odds)
    diff_wd = win_odds - draw_odds
    diff_wl = win_odds - lose_odds
    diff_dl = draw_odds - lose_odds
    league_month = league_enc_val * month + 1

    return [[
        month, dow, is_wknd, is_danguan,
        league_enc_val, home_enc_val, away_enc_val, stage_enc_val,
        inv_win, inv_draw, inv_lose, odds_range,
        diff_wd, diff_wl, diff_dl, league_month
    ]]


def build_deep_features(win_odds, draw_odds, lose_odds):
    w, d, l = win_odds, draw_odds, lose_odds
    return [
        DEFAULT_MONTH, DEFAULT_DOW, DEFAULT_IS_WEEKEND,
        DEFAULT_LEAGUE_ENC, DEFAULT_HOME_ENC, DEFAULT_AWAY_ENC, DEFAULT_STAGE_ENC,
        1 / w, 1 / d, 1 / l,
        max(w, d, l) - min(w, d, l),
        w - d, w - l, d - l
    ]