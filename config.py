import os

# 文件路径
DATA_DIR = r'E:\AI\football_skill'
EXCEL_PATH = os.path.join(DATA_DIR, '竞彩足球初赔数据.xlsx')
EXCEL_PATH_OPENING = os.path.join(DATA_DIR, '竞彩足球初赔数据.xlsx')
EXCEL_PATH_CLOSING = os.path.join(DATA_DIR, '竞彩足球最终赔率数据.xlsx')
MODEL_PATH = os.path.join(DATA_DIR, 'final_model.pkl')

ODDS_FILE_NAMES = {
    'opening': EXCEL_PATH_OPENING,
    'closing': EXCEL_PATH_CLOSING
}

# Excel 列索引配置
COL_DATE = 0
COL_DANGUAN = 1
COL_LEAGUE = 2
COL_MATCH = 3
COL_WIN = 4
COL_DRAW = 5
COL_LOSE = 6
COL_HOME_SCORE = 8
COL_AWAY_SCORE = 9
COL_RESULT = 10

# 结果映射
RESULT_MAP = {'胜': 1, '平': 0, '负': 2}
RESULT_LABELS = ['平局', '主胜', '客胜']
GOALS_LABELS = ['0-1球', '2-3球', '4球及以上']

# 赛季阶段映射
SEASON_STAGE_MAP = {
    7: 'early', 8: 'early',
    9: 'mid', 10: 'mid', 11: 'mid',
    12: 'winter', 1: 'winter', 2: 'winter',
    3: 'late', 4: 'late', 5: 'late'
}

# 特征列定义
FEATURE_COLS = [
    'month', 'dayofweek', 'is_weekend', 'is_danguan',
    'league_enc', 'home_enc', 'away_enc', 'stage_enc',
    'inv_win', 'inv_draw', 'inv_lose', 'odds_range',
    'diff_wd', 'diff_wl', 'diff_dl', 'league_month'
]

FEATURE_COLS_NO_DANGUAN = [
    'month', 'dayofweek', 'is_weekend',
    'league_enc', 'home_enc', 'away_enc', 'stage_enc',
    'inv_win', 'inv_draw', 'inv_lose', 'odds_range',
    'diff_wd', 'diff_wl', 'diff_dl'
]

# 模型参数
LGB_PARAMS = {
    'objective': 'multiclass', 'num_class': 3,
    'n_estimators': 300, 'learning_rate': 0.03,
    'class_weight': 'balanced', 'random_state': 42, 'verbose': -1
}

CB_PARAMS = {
    'iterations': 300, 'learning_rate': 0.03,
    'random_seed': 42, 'verbose': 0, 'objective': 'MultiClass'
}

RF_PARAMS = {
    'n_estimators': 300, 'max_depth': 10,
    'class_weight': 'balanced', 'random_state': 42, 'n_jobs': -1
}

# API 默认赔率
DEFAULT_WIN_ODDS = 2.5
DEFAULT_DRAW_ODDS = 3.2
DEFAULT_LOSE_ODDS = 2.8

# 赛季阶段默认值
DEFAULT_MONTH = 6
DEFAULT_DOW = 5
DEFAULT_IS_WEEKEND = 1
DEFAULT_IS_DANGUAN = 0
DEFAULT_STAGE = 'off'
DEFAULT_STAGE_ENC = 2
DEFAULT_LEAGUE_ENC = 0
DEFAULT_HOME_ENC = 0
DEFAULT_AWAY_ENC = 1