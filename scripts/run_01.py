import pandas as pd
import numpy as np
import json, os, sys, warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# Add notebooks dir to path for snowpark_session helper
nb_dir = os.path.join(PROJECT_ROOT, 'notebooks')
if nb_dir not in sys.path:
    sys.path.insert(0, nb_dir)
print(f'Project root: {PROJECT_ROOT}')

from snowpark_session import create_snowpark_session

session = create_snowpark_session('mahdi_aws')
session.use_database('KAGGLE')
session.use_schema('MMLM')
session.use_warehouse('COMPUTE_WH')
print(f'Connected: {session.get_current_account()}')

tables = {
    'm_team_stats': 'KAGGLE.MMLM_FEATURES.M_TEAM_SEASON_STATS',
    'm_seeds': 'KAGGLE.MMLM_FEATURES.M_SEED_FEATURES',
    'm_massey': 'KAGGLE.MMLM_FEATURES.M_MASSEY_ORDINALS_AGG',
    'm_conf_strength': 'KAGGLE.MMLM_FEATURES.M_CONFERENCE_STRENGTH',
    'm_coaching': 'KAGGLE.MMLM_FEATURES.M_COACHING_FEATURES',
    'm_h2h': 'KAGGLE.MMLM_FEATURES.M_HEAD_TO_HEAD',
    'w_team_stats': 'KAGGLE.MMLM_FEATURES.W_TEAM_SEASON_STATS',
    'w_seeds': 'KAGGLE.MMLM_FEATURES.W_SEED_FEATURES',
    'w_conf_strength': 'KAGGLE.MMLM_FEATURES.W_CONFERENCE_STRENGTH',
    'm_team_conf': 'KAGGLE.MMLM.MTEAMCONFERENCES',
    'w_team_conf': 'KAGGLE.MMLM.WTEAMCONFERENCES',
    'm_tourney': 'KAGGLE.MMLM.MNCAATOURNEYCOMPACTRESULTS',
    'w_tourney': 'KAGGLE.MMLM.WNCAATOURNEYCOMPACTRESULTS',
    'sub_stage1': 'KAGGLE.MMLM.SAMPLESUBMISSIONSTAGE1',
    'sub_stage2': 'KAGGLE.MMLM.SAMPLESUBMISSIONSTAGE2',
}

data = {}
for name, tbl in tables.items():
    data[name] = session.table(tbl).to_pandas()
    print(f'  {name}: {data[name].shape}')

print('\nAll data loaded.')

def build_team_features(team_stats, seeds, team_conf, conf_strength, massey=None, coaching=None):
    """Merge all feature sources into one team-season profile."""
    df = team_stats.copy()
    df = df.merge(seeds[['SEASON', 'TEAMID', 'SEED_NUM']], on=['SEASON', 'TEAMID'], how='left')
    df = df.merge(team_conf[['SEASON', 'TEAMID', 'CONFABBREV']], on=['SEASON', 'TEAMID'], how='left')
    df = df.merge(conf_strength, on=['SEASON', 'CONFABBREV'], how='left')
    if massey is not None:
        df = df.merge(massey, on=['SEASON', 'TEAMID'], how='left')
    if coaching is not None:
        coach_cols = ['SEASON', 'TEAMID', 'COACH_SEASONS', 'COACH_TENURE_AT_TEAM', 'COACH_PRIOR_TOURNEY_APPS']
        df = df.merge(coaching[coach_cols], on=['SEASON', 'TEAMID'], how='left')
    return df

m_features = build_team_features(data['m_team_stats'], data['m_seeds'], data['m_team_conf'],
                                  data['m_conf_strength'], data['m_massey'], data['m_coaching'])
w_features = build_team_features(data['w_team_stats'], data['w_seeds'], data['w_team_conf'],
                                  data['w_conf_strength'])

# Index by (SEASON, TEAMID) for fast lookups
m_features = m_features.set_index(['SEASON', 'TEAMID'])
w_features = w_features.set_index(['SEASON', 'TEAMID'])

print(f"Men's features: {m_features.shape}, Women's: {w_features.shape}")

STAT_COLS = [
    'WIN_PCT', 'PPG', 'OPP_PPG', 'MARGIN', 'MARGIN_STD',
    'FG_PCT', 'FG3_PCT', 'FT_PCT',
    'OREB_PG', 'DREB_PG', 'REB_PG', 'AST_PG', 'TO_PG', 'STL_PG', 'BLK_PG',
    'OPP_FG_PCT', 'OPP_FG3_PCT',
    'AST_TO_RATIO', 'HOME_WIN_PCT', 'AWAY_WIN_PCT',
    'OFF_EFF', 'DEF_EFF', 'EST_POSS',
    'SEED_NUM', 'CONF_AVG_WIN_PCT', 'CONF_AVG_MARGIN'
]
M_EXTRA_COLS = [
    'RANK_MEAN', 'RANK_MEDIAN', 'RANK_BEST', 'RANK_WORST', 'RANK_STD',
    'COACH_SEASONS', 'COACH_TENURE_AT_TEAM', 'COACH_PRIOR_TOURNEY_APPS'
]

def build_matchup_features_vectorized(matchup_df, features_df, stat_cols, h2h_df=None):
    """
    Build feature differences for matchups using vectorized merges.
    matchup_df must have columns: SEASON, TEAM1, TEAM2 (and optionally ID, RESULT).
    features_df must be indexed by (SEASON, TEAMID).
    """
    # Only use stat cols that exist in features
    available_cols = [c for c in stat_cols if c in features_df.columns]
    feat_subset = features_df[available_cols].copy()
    
    # Merge team1 features
    t1 = matchup_df[['SEASON', 'TEAM1']].copy()
    t1 = t1.join(feat_subset, on=['SEASON', 'TEAM1'], how='left')
    
    # Merge team2 features
    t2 = matchup_df[['SEASON', 'TEAM2']].copy()
    # Need to set index name to match
    t2_idx = t2.set_index(['SEASON', 'TEAM2'])
    t2_idx.index.names = ['SEASON', 'TEAMID']
    t2 = t2.join(feat_subset, on=['SEASON', 'TEAM2'], how='left', rsuffix='_T2')
    
    # Compute differences
    result = matchup_df.copy()
    for col in available_cols:
        t1_vals = t1[col].fillna(0).values
        t2_col = col + '_T2' if col + '_T2' in t2.columns else col
        t2_vals = t2[t2_col].fillna(0).values
        result[f'{col}_DIFF'] = t1_vals - t2_vals
    
    # Add H2H
    if h2h_df is not None:
        h2h_merge = h2h_df[['SEASON', 'TEAM1', 'TEAM2', 'H2H_GAMES_TOTAL', 'H2H_TEAM1_WIN_PCT', 'H2H_AVG_MARGIN']].copy()
        result = result.merge(h2h_merge, on=['SEASON', 'TEAM1', 'TEAM2'], how='left')
        result['H2H_GAMES_TOTAL'] = result['H2H_GAMES_TOTAL'].fillna(0)
        result['H2H_TEAM1_WIN_PCT'] = result['H2H_TEAM1_WIN_PCT'].fillna(0.5)
        result['H2H_AVG_MARGIN'] = result['H2H_AVG_MARGIN'].fillna(0)
    
    return result

print('Vectorized matchup builder ready.')

def tourney_to_matchups(tourney_df):
    """Convert tournament results to matchup format with labels."""
    df = tourney_df.copy()
    df['TEAM1'] = np.minimum(df['WTEAMID'], df['LTEAMID'])
    df['TEAM2'] = np.maximum(df['WTEAMID'], df['LTEAMID'])
    df['RESULT'] = (df['WTEAMID'] == df['TEAM1']).astype(int)
    return df[['SEASON', 'TEAM1', 'TEAM2', 'RESULT']].reset_index(drop=True)

m_tourney_matchups = tourney_to_matchups(data['m_tourney'])
w_tourney_matchups = tourney_to_matchups(data['w_tourney'])

print(f"Men's tourney matchups: {m_tourney_matchups.shape}")
print(f"Women's tourney matchups: {w_tourney_matchups.shape}")

# Build features
m_matchups = build_matchup_features_vectorized(
    m_tourney_matchups, m_features, STAT_COLS + M_EXTRA_COLS, data['m_h2h'])
w_matchups = build_matchup_features_vectorized(
    w_tourney_matchups, w_features, STAT_COLS)

print(f"\nMen's matchup features: {m_matchups.shape}")
print(f"Women's matchup features: {w_matchups.shape}")
print(f"Men's result balance: {m_matchups['RESULT'].mean():.3f}")
print(f"Women's result balance: {w_matchups['RESULT'].mean():.3f}")

def parse_submission(sub_df, m_teams_set, w_teams_set):
    """Parse submission IDs and classify gender."""
    df = sub_df.copy()
    parts = df['ID'].str.split('_', expand=True)
    df['SEASON'] = parts[0].astype(int)
    df['TEAM1'] = parts[1].astype(int)
    df['TEAM2'] = parts[2].astype(int)
    df['GENDER'] = np.where(
        df['TEAM1'].isin(m_teams_set) | df['TEAM2'].isin(m_teams_set), 'M',
        np.where(df['TEAM1'].isin(w_teams_set) | df['TEAM2'].isin(w_teams_set), 'W', 'UNK'))
    return df

m_teams_set = set(data['m_team_stats']['TEAMID'].unique())
w_teams_set = set(data['w_team_stats']['TEAMID'].unique())

sub1 = parse_submission(data['sub_stage1'], m_teams_set, w_teams_set)
sub2 = parse_submission(data['sub_stage2'], m_teams_set, w_teams_set)

print(f'Stage 1: {sub1.shape[0]} matchups, gender: {sub1["GENDER"].value_counts().to_dict()}')
print(f'Stage 2: {sub2.shape[0]} matchups, gender: {sub2["GENDER"].value_counts().to_dict()}')

# Build prediction features for all 4 subsets
for label, sub, gender, feats, stat_c, h2h in [
    ('S1M', sub1, 'M', m_features, STAT_COLS + M_EXTRA_COLS, data['m_h2h']),
    ('S1W', sub1, 'W', w_features, STAT_COLS, None),
    ('S2M', sub2, 'M', m_features, STAT_COLS + M_EXTRA_COLS, data['m_h2h']),
    ('S2W', sub2, 'W', w_features, STAT_COLS, None),
]:
    subset = sub[sub['GENDER'] == gender][['ID', 'SEASON', 'TEAM1', 'TEAM2']].reset_index(drop=True)
    pred = build_matchup_features_vectorized(subset, feats, stat_c, h2h)
    data[f'pred_{label}'] = pred
    print(f'  {label}: {pred.shape}')

m_matchups.to_parquet(os.path.join(DATA_DIR, 'm_train_matchups.parquet'), index=False)
w_matchups.to_parquet(os.path.join(DATA_DIR, 'w_train_matchups.parquet'), index=False)
data['pred_S1M'].to_parquet(os.path.join(DATA_DIR, 'pred_stage1_mens.parquet'), index=False)
data['pred_S1W'].to_parquet(os.path.join(DATA_DIR, 'pred_stage1_womens.parquet'), index=False)
data['pred_S2M'].to_parquet(os.path.join(DATA_DIR, 'pred_stage2_mens.parquet'), index=False)
data['pred_S2W'].to_parquet(os.path.join(DATA_DIR, 'pred_stage2_womens.parquet'), index=False)

m_feature_cols = [c for c in m_matchups.columns if c.endswith('_DIFF') or c.startswith('H2H_')]
w_feature_cols = [c for c in w_matchups.columns if c.endswith('_DIFF')]

with open(os.path.join(DATA_DIR, 'feature_cols.json'), 'w') as f:
    json.dump({'mens': m_feature_cols, 'womens': w_feature_cols}, f, indent=2)

print(f'Men: {len(m_feature_cols)} features, {len(m_matchups)} training rows')
print(f'Women: {len(w_feature_cols)} features, {len(w_matchups)} training rows')
print(f'All saved to {DATA_DIR}')

session.close()