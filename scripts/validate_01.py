"""Validation script - tests data preparation pipeline using cortex source for auth."""
import pandas as pd
import numpy as np
import os
import json
import sys

DATA_DIR = '/Users/maskari/Documents/GitHub/westpac-ml/data'
os.makedirs(DATA_DIR, exist_ok=True)

# Connect to Snowflake using environment variables (injected by cortex source)
from snowflake.snowpark import Session

connection_params = {
    'account': os.environ.get('SNOWFLAKE_ACCOUNT', 'zy40013.ap-southeast-2'),
    'user': os.environ.get('SNOWFLAKE_USER', 'boghbogh'),
    'password': os.environ.get('SNOWFLAKE_PASSWORD', ''),
    'database': 'KAGGLE',
    'schema': 'MMLM',
    'role': 'ACCOUNTADMIN',
    'warehouse': 'COMPUTE_WH'
}

# If password not available, try externalbrowser
if not connection_params['password']:
    connection_params.pop('password')
    connection_params['authenticator'] = 'externalbrowser'

session = Session.builder.configs(connection_params).create()
print(f'Connected: {session.get_current_account()}')

# Pull all feature data
print('Pulling Men\'s features...')
m_team_stats = session.table('KAGGLE.MMLM_FEATURES.M_TEAM_SEASON_STATS').to_pandas()
m_seeds = session.table('KAGGLE.MMLM_FEATURES.M_SEED_FEATURES').to_pandas()
m_massey = session.table('KAGGLE.MMLM_FEATURES.M_MASSEY_ORDINALS_AGG').to_pandas()
m_conf_strength = session.table('KAGGLE.MMLM_FEATURES.M_CONFERENCE_STRENGTH').to_pandas()
m_coaching = session.table('KAGGLE.MMLM_FEATURES.M_COACHING_FEATURES').to_pandas()
m_h2h = session.table('KAGGLE.MMLM_FEATURES.M_HEAD_TO_HEAD').to_pandas()

print('Pulling Women\'s features...')
w_team_stats = session.table('KAGGLE.MMLM_FEATURES.W_TEAM_SEASON_STATS').to_pandas()
w_seeds = session.table('KAGGLE.MMLM_FEATURES.W_SEED_FEATURES').to_pandas()
w_conf_strength = session.table('KAGGLE.MMLM_FEATURES.W_CONFERENCE_STRENGTH').to_pandas()

m_team_conf = session.table('KAGGLE.MMLM.MTEAMCONFERENCES').to_pandas()
w_team_conf = session.table('KAGGLE.MMLM.WTEAMCONFERENCES').to_pandas()
m_tourney = session.table('KAGGLE.MMLM.MNCAATOURNEYCOMPACTRESULTS').to_pandas()
w_tourney = session.table('KAGGLE.MMLM.WNCAATOURNEYCOMPACTRESULTS').to_pandas()
sub_stage1 = session.table('KAGGLE.MMLM.SAMPLESUBMISSIONSTAGE1').to_pandas()
sub_stage2 = session.table('KAGGLE.MMLM.SAMPLESUBMISSIONSTAGE2').to_pandas()

print(f'Men\'s stats: {m_team_stats.shape}, seeds: {m_seeds.shape}, massey: {m_massey.shape}')
print(f'Women\'s stats: {w_team_stats.shape}, seeds: {w_seeds.shape}')

# Build team features
def build_team_features(team_stats, seeds, team_conf, conf_strength, massey=None, coaching=None):
    df = team_stats.copy()
    seed_cols = ['SEASON', 'TEAMID', 'SEED_NUM']
    df = df.merge(seeds[seed_cols], on=['SEASON', 'TEAMID'], how='left')
    df = df.merge(team_conf[['SEASON', 'TEAMID', 'CONFABBREV']], on=['SEASON', 'TEAMID'], how='left')
    df = df.merge(conf_strength, on=['SEASON', 'CONFABBREV'], how='left')
    if massey is not None:
        df = df.merge(massey, on=['SEASON', 'TEAMID'], how='left')
    if coaching is not None:
        coach_cols = ['SEASON', 'TEAMID', 'COACH_SEASONS', 'COACH_TENURE_AT_TEAM', 'COACH_PRIOR_TOURNEY_APPS']
        df = df.merge(coaching[coach_cols], on=['SEASON', 'TEAMID'], how='left')
    return df

m_features = build_team_features(m_team_stats, m_seeds, m_team_conf, m_conf_strength, m_massey, m_coaching)
w_features = build_team_features(w_team_stats, w_seeds, w_team_conf, w_conf_strength)
print(f'Men\'s features: {m_features.shape}, Women\'s: {w_features.shape}')

# Build matchup features
STAT_COLS = [
    'WIN_PCT', 'PPG', 'OPP_PPG', 'MARGIN', 'MARGIN_STD',
    'FG_PCT', 'FG3_PCT', 'FT_PCT',
    'OREB_PG', 'DREB_PG', 'REB_PG', 'AST_PG', 'TO_PG', 'STL_PG', 'BLK_PG',
    'OPP_FG_PCT', 'OPP_FG3_PCT',
    'AST_TO_RATIO', 'HOME_WIN_PCT', 'AWAY_WIN_PCT',
    'OFF_EFF', 'DEF_EFF', 'EST_POSS',
    'SEED_NUM',
    'CONF_AVG_WIN_PCT', 'CONF_AVG_MARGIN'
]
M_EXTRA_COLS = [
    'RANK_MEAN', 'RANK_MEDIAN', 'RANK_BEST', 'RANK_WORST', 'RANK_STD',
    'COACH_SEASONS', 'COACH_TENURE_AT_TEAM', 'COACH_PRIOR_TOURNEY_APPS'
]

def build_matchup_features(tourney_df, features_df, stat_cols, gender='M'):
    rows = []
    for _, game in tourney_df.iterrows():
        season = game['SEASON']
        wteam = game['WTEAMID']
        lteam = game['LTEAMID']
        team1 = min(wteam, lteam)
        team2 = max(wteam, lteam)
        result = 1 if wteam == team1 else 0
        t1_feats = features_df[(features_df['SEASON'] == season) & (features_df['TEAMID'] == team1)]
        t2_feats = features_df[(features_df['SEASON'] == season) & (features_df['TEAMID'] == team2)]
        if len(t1_feats) == 0 or len(t2_feats) == 0:
            continue
        t1 = t1_feats.iloc[0]
        t2 = t2_feats.iloc[0]
        row = {'SEASON': season, 'TEAM1': team1, 'TEAM2': team2, 'RESULT': result}
        for col in stat_cols:
            if col in t1.index and col in t2.index:
                v1 = t1[col] if pd.notna(t1[col]) else 0
                v2 = t2[col] if pd.notna(t2[col]) else 0
                row[f'{col}_DIFF'] = v1 - v2
        rows.append(row)
    return pd.DataFrame(rows)

print('Building Men\'s matchups...')
m_matchups = build_matchup_features(m_tourney, m_features, STAT_COLS + M_EXTRA_COLS, 'M')
print(f'Men\'s matchups: {m_matchups.shape}')

print('Building Women\'s matchups...')
w_matchups = build_matchup_features(w_tourney, w_features, STAT_COLS, 'W')
print(f'Women\'s matchups: {w_matchups.shape}')

# Add H2H
h2h_cols = ['SEASON', 'TEAM1', 'TEAM2', 'H2H_GAMES_TOTAL', 'H2H_TEAM1_WIN_PCT', 'H2H_AVG_MARGIN']
m_matchups = m_matchups.merge(m_h2h[h2h_cols], on=['SEASON', 'TEAM1', 'TEAM2'], how='left')
m_matchups['H2H_GAMES_TOTAL'] = m_matchups['H2H_GAMES_TOTAL'].fillna(0)
m_matchups['H2H_TEAM1_WIN_PCT'] = m_matchups['H2H_TEAM1_WIN_PCT'].fillna(0.5)
m_matchups['H2H_AVG_MARGIN'] = m_matchups['H2H_AVG_MARGIN'].fillna(0)

# Parse submission IDs
def parse_submission_ids(sub_df):
    parts = sub_df['ID'].str.split('_', expand=True)
    sub_df = sub_df.copy()
    sub_df['SEASON'] = parts[0].astype(int)
    sub_df['TEAM1'] = parts[1].astype(int)
    sub_df['TEAM2'] = parts[2].astype(int)
    return sub_df

sub1 = parse_submission_ids(sub_stage1)
sub2 = parse_submission_ids(sub_stage2)

m_teams_set = set(m_team_stats['TEAMID'].unique())
w_teams_set = set(w_team_stats['TEAMID'].unique())

def classify_gender(team1, team2):
    if team1 in m_teams_set or team2 in m_teams_set:
        return 'M'
    elif team1 in w_teams_set or team2 in w_teams_set:
        return 'W'
    return 'UNKNOWN'

sub1['GENDER'] = sub1.apply(lambda r: classify_gender(r['TEAM1'], r['TEAM2']), axis=1)
sub2['GENDER'] = sub2.apply(lambda r: classify_gender(r['TEAM1'], r['TEAM2']), axis=1)
print(f'Stage 1 gender split: {sub1["GENDER"].value_counts().to_dict()}')
print(f'Stage 2 gender split: {sub2["GENDER"].value_counts().to_dict()}')

# Build prediction features
def build_prediction_features(sub_df, features_df, stat_cols, h2h_df=None):
    rows = []
    missing_teams = set()
    for _, row in sub_df.iterrows():
        season = row['SEASON']
        team1 = row['TEAM1']
        team2 = row['TEAM2']
        t1_feats = features_df[(features_df['SEASON'] == season) & (features_df['TEAMID'] == team1)]
        t2_feats = features_df[(features_df['SEASON'] == season) & (features_df['TEAMID'] == team2)]
        feat_row = {'ID': row['ID'], 'SEASON': season, 'TEAM1': team1, 'TEAM2': team2}
        if len(t1_feats) == 0 or len(t2_feats) == 0:
            if len(t1_feats) == 0: missing_teams.add((season, team1))
            if len(t2_feats) == 0: missing_teams.add((season, team2))
            for col in stat_cols:
                feat_row[f'{col}_DIFF'] = 0
            rows.append(feat_row)
            continue
        t1 = t1_feats.iloc[0]
        t2 = t2_feats.iloc[0]
        for col in stat_cols:
            if col in t1.index and col in t2.index:
                v1 = t1[col] if pd.notna(t1[col]) else 0
                v2 = t2[col] if pd.notna(t2[col]) else 0
                feat_row[f'{col}_DIFF'] = v1 - v2
            else:
                feat_row[f'{col}_DIFF'] = 0
        rows.append(feat_row)
    df = pd.DataFrame(rows)
    if h2h_df is not None:
        h2h_merge_cols = ['SEASON', 'TEAM1', 'TEAM2', 'H2H_GAMES_TOTAL', 'H2H_TEAM1_WIN_PCT', 'H2H_AVG_MARGIN']
        df = df.merge(h2h_df[h2h_merge_cols], on=['SEASON', 'TEAM1', 'TEAM2'], how='left')
        df['H2H_GAMES_TOTAL'] = df['H2H_GAMES_TOTAL'].fillna(0)
        df['H2H_TEAM1_WIN_PCT'] = df['H2H_TEAM1_WIN_PCT'].fillna(0.5)
        df['H2H_AVG_MARGIN'] = df['H2H_AVG_MARGIN'].fillna(0)
    if missing_teams:
        print(f'  Warning: {len(missing_teams)} missing team-season combos')
    return df

print('Building Stage 1 prediction features...')
sub1_m = sub1[sub1['GENDER'] == 'M']
pred1_m = build_prediction_features(sub1_m, m_features, STAT_COLS + M_EXTRA_COLS, m_h2h)
sub1_w = sub1[sub1['GENDER'] == 'W']
pred1_w = build_prediction_features(sub1_w, w_features, STAT_COLS)

print('Building Stage 2 prediction features...')
sub2_m = sub2[sub2['GENDER'] == 'M']
pred2_m = build_prediction_features(sub2_m, m_features, STAT_COLS + M_EXTRA_COLS, m_h2h)
sub2_w = sub2[sub2['GENDER'] == 'W']
pred2_w = build_prediction_features(sub2_w, w_features, STAT_COLS)

print(f'Prediction sets: S1M={pred1_m.shape}, S1W={pred1_w.shape}, S2M={pred2_m.shape}, S2W={pred2_w.shape}')

# Save
m_matchups.to_parquet(os.path.join(DATA_DIR, 'm_train_matchups.parquet'), index=False)
w_matchups.to_parquet(os.path.join(DATA_DIR, 'w_train_matchups.parquet'), index=False)
pred1_m.to_parquet(os.path.join(DATA_DIR, 'pred_stage1_mens.parquet'), index=False)
pred1_w.to_parquet(os.path.join(DATA_DIR, 'pred_stage1_womens.parquet'), index=False)
pred2_m.to_parquet(os.path.join(DATA_DIR, 'pred_stage2_mens.parquet'), index=False)
pred2_w.to_parquet(os.path.join(DATA_DIR, 'pred_stage2_womens.parquet'), index=False)

m_feature_cols = [c for c in m_matchups.columns if c.endswith('_DIFF') or c.startswith('H2H_')]
w_feature_cols = [c for c in w_matchups.columns if c.endswith('_DIFF')]

with open(os.path.join(DATA_DIR, 'feature_cols.json'), 'w') as f:
    json.dump({'mens': m_feature_cols, 'womens': w_feature_cols}, f, indent=2)

print(f'\nSaved {len(m_feature_cols)} Men\'s features, {len(w_feature_cols)} Women\'s features')
print(f'Men\'s training rows: {len(m_matchups)}, Women\'s: {len(w_matchups)}')
print(f'All data saved to {DATA_DIR}')

session.close()
print('\nNotebook 01 validation PASSED.')
