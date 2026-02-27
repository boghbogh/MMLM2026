"""
v3: Women's Feature Boost + All Improvements
=============================================
- Elo ratings (from v2)
- Safe Massey ordinals day <= 128 (from v2)
- NEW: Strength of Schedule (SOS) — both genders
- NEW: Last-10-games Form (win rate + margin) — both genders
- NEW: Conference Tournament performance (wins + champion flag) — both genders
- NEW: Women's Head-to-Head features (Men's already had these)
- Generates v3 submission and compares to v2 best (Kaggle 0.05606)
"""

import pandas as pd
import numpy as np
import json, os, sys, pickle, warnings, time
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
SUB_DIR = os.path.join(PROJECT_ROOT, 'submissions')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SUB_DIR, exist_ok=True)

import snowflake.connector

# Force unbuffered output
import functools
print = functools.partial(print, flush=True)

CV_SEASONS = [s for s in range(2015, 2026) if s != 2020]
CLIP_LO, CLIP_HI = 0.025, 0.975

# ─────────────────────────────────────────────
# PART 1: Compute Elo Ratings from Regular Season
# ─────────────────────────────────────────────

def compute_elo_ratings(games_df, k=20, home_advantage=100, initial=1500, carryover=0.75):
    """
    Compute Elo ratings from game results.
    
    Args:
        games_df: DataFrame with SEASON, DAYNUM, WTEAMID, LTEAMID, WLOC columns
        k: K-factor for Elo updates
        home_advantage: Elo bonus for home team
        initial: Starting Elo rating
        carryover: How much of previous season's rating to carry over (rest regresses to mean)
    
    Returns:
        DataFrame with SEASON, TEAMID, ELO_END, ELO_PEAK, ELO_LAST_10_FORM
    """
    print("  Computing Elo ratings...")
    
    # Sort games chronologically
    games = games_df.sort_values(['SEASON', 'DAYNUM']).reset_index(drop=True)
    seasons = sorted(games['SEASON'].unique())
    
    # Track ratings
    ratings = {}  # teamid -> current rating
    season_records = []  # per team-season output
    
    for season in seasons:
        # Season carryover: regress toward mean
        if ratings:
            mean_rating = np.mean(list(ratings.values()))
            for team in ratings:
                ratings[team] = carryover * ratings[team] + (1 - carryover) * mean_rating
        
        season_games = games[games['SEASON'] == season].sort_values('DAYNUM')
        
        # Track per-team stats within this season
        team_peak = {}
        team_last_10 = {}  # store last 10 rating changes
        team_start = {}
        
        for _, game in season_games.iterrows():
            winner = int(game['WTEAMID'])
            loser = int(game['LTEAMID'])
            wloc = game.get('WLOC', 'N')
            
            # Initialize if new team
            for t in [winner, loser]:
                if t not in ratings:
                    ratings[t] = initial
                if t not in team_peak:
                    team_peak[t] = ratings[t]
                    team_start[t] = ratings[t]
                    team_last_10[t] = []
            
            # Expected scores
            r_w = ratings[winner]
            r_l = ratings[loser]
            
            # Home advantage adjustment
            if wloc == 'H':
                r_w_adj = r_w + home_advantage
                r_l_adj = r_l
            elif wloc == 'A':
                r_w_adj = r_w
                r_l_adj = r_l + home_advantage
            else:
                r_w_adj = r_w
                r_l_adj = r_l
            
            exp_w = 1.0 / (1.0 + 10 ** ((r_l_adj - r_w_adj) / 400.0))
            exp_l = 1.0 - exp_w
            
            # Update ratings
            ratings[winner] = r_w + k * (1.0 - exp_w)
            ratings[loser] = r_l + k * (0.0 - exp_l)
            
            # Track peaks
            team_peak[winner] = max(team_peak[winner], ratings[winner])
            team_peak[loser] = max(team_peak[loser], ratings[loser])  # shouldn't increase but track anyway
            
            # Track last 10 changes
            team_last_10[winner].append(ratings[winner] - r_w)
            team_last_10[loser].append(ratings[loser] - r_l)
        
        # Record end-of-season stats for all teams that played
        teams_this_season = set()
        for _, game in season_games.iterrows():
            teams_this_season.add(int(game['WTEAMID']))
            teams_this_season.add(int(game['LTEAMID']))
        
        for team in teams_this_season:
            last_10_changes = team_last_10.get(team, [])[-10:]
            form = np.mean(last_10_changes) if last_10_changes else 0.0
            
            season_records.append({
                'SEASON': season,
                'TEAMID': team,
                'ELO_END': ratings.get(team, initial),
                'ELO_PEAK': team_peak.get(team, initial),
                'ELO_LAST_10_FORM': form,
            })
    
    result = pd.DataFrame(season_records)
    print(f"  Elo computed: {len(result)} team-seasons, "
          f"rating range [{result['ELO_END'].min():.0f}, {result['ELO_END'].max():.0f}]")
    return result


# ─────────────────────────────────────────────
# PART 2: Data Pipeline (mirrors run_01.py)
# ─────────────────────────────────────────────

def build_team_features(team_stats, seeds, team_conf, conf_strength,
                        massey=None, coaching=None, elo=None, sos=None,
                        last10=None, conf_tourney=None):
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
    if elo is not None:
        df = df.merge(elo[['SEASON', 'TEAMID', 'ELO_END', 'ELO_PEAK', 'ELO_LAST_10_FORM']],
                       on=['SEASON', 'TEAMID'], how='left')
    if sos is not None:
        df = df.merge(sos[['SEASON', 'TEAMID', 'SOS']], on=['SEASON', 'TEAMID'], how='left')
    if last10 is not None:
        df = df.merge(last10[['SEASON', 'TEAMID', 'LAST_10_WIN_PCT', 'LAST_10_MARGIN']],
                       on=['SEASON', 'TEAMID'], how='left')
    if conf_tourney is not None:
        df = df.merge(conf_tourney[['SEASON', 'TEAMID', 'CONF_TOURNEY_WINS', 'CONF_TOURNEY_CHAMP']],
                       on=['SEASON', 'TEAMID'], how='left')
        df['CONF_TOURNEY_WINS'] = df['CONF_TOURNEY_WINS'].fillna(0)
        df['CONF_TOURNEY_CHAMP'] = df['CONF_TOURNEY_CHAMP'].fillna(0)
    return df


def tourney_to_matchups(tourney_df):
    """Convert tournament results to matchup format with labels."""
    df = tourney_df.copy()
    df['TEAM1'] = np.minimum(df['WTEAMID'], df['LTEAMID'])
    df['TEAM2'] = np.maximum(df['WTEAMID'], df['LTEAMID'])
    df['RESULT'] = (df['WTEAMID'] == df['TEAM1']).astype(int)
    return df[['SEASON', 'TEAM1', 'TEAM2', 'RESULT']].reset_index(drop=True)


def build_matchup_features_vectorized(matchup_df, features_df, stat_cols, h2h_df=None):
    """Build feature differences for matchups."""
    available_cols = [c for c in stat_cols if c in features_df.columns]
    feat_subset = features_df[available_cols].copy()
    
    t1 = matchup_df[['SEASON', 'TEAM1']].copy()
    t1 = t1.join(feat_subset, on=['SEASON', 'TEAM1'], how='left')
    
    t2 = matchup_df[['SEASON', 'TEAM2']].copy()
    t2 = t2.join(feat_subset, on=['SEASON', 'TEAM2'], how='left', rsuffix='_T2')
    
    result = matchup_df.copy()
    for col in available_cols:
        t1_vals = t1[col].fillna(0).values
        t2_col = col + '_T2' if col + '_T2' in t2.columns else col
        t2_vals = t2[t2_col].fillna(0).values
        result[f'{col}_DIFF'] = t1_vals - t2_vals
    
    if h2h_df is not None:
        h2h_merge = h2h_df[['SEASON', 'TEAM1', 'TEAM2', 'H2H_GAMES_TOTAL',
                             'H2H_TEAM1_WIN_PCT', 'H2H_AVG_MARGIN']].copy()
        result = result.merge(h2h_merge, on=['SEASON', 'TEAM1', 'TEAM2'], how='left')
        result['H2H_GAMES_TOTAL'] = result['H2H_GAMES_TOTAL'].fillna(0)
        result['H2H_TEAM1_WIN_PCT'] = result['H2H_TEAM1_WIN_PCT'].fillna(0.5)
        result['H2H_AVG_MARGIN'] = result['H2H_AVG_MARGIN'].fillna(0)
    
    return result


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


# ─────────────────────────────────────────────
# PART 3: Model Training (same as run_02.py, original hyperparams)
# ─────────────────────────────────────────────

def get_models():
    """Return the 6 models with original (simple) hyperparameters."""
    return {
        'LogisticRegression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(C=1.0, max_iter=1000, random_state=42))
        ]),
        'RandomForest': RandomForestClassifier(
            n_estimators=500, max_depth=6, min_samples_leaf=10,
            random_state=42, n_jobs=-1
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, eval_metric='logloss', verbosity=0
        ),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, verbose=-1
        ),
        'CatBoost': CatBoostClassifier(
            iterations=500, depth=4, learning_rate=0.05,
            l2_leaf_reg=3.0, random_seed=42, verbose=0
        ),
        'NeuralNetwork': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', MLPClassifier(
                hidden_layer_sizes=(128, 64, 32), activation='relu',
                learning_rate='adaptive', max_iter=500, random_state=42,
                early_stopping=True, validation_fraction=0.15
            ))
        ])
    }


def leave_one_season_out_cv(model, train_df, feature_cols):
    """Run LOSO CV, return aggregate metrics and OOF predictions."""
    oof_preds = np.full(len(train_df), np.nan)
    per_season = []
    
    for hold_season in CV_SEASONS:
        tr_mask = (train_df['SEASON'] != hold_season)
        val_mask = (train_df['SEASON'] == hold_season)
        if val_mask.sum() == 0:
            continue
        
        X_tr = train_df.loc[tr_mask, feature_cols].fillna(0)
        y_tr = train_df.loc[tr_mask, 'RESULT']
        X_val = train_df.loc[val_mask, feature_cols].fillna(0)
        y_val = train_df.loc[val_mask, 'RESULT']
        
        m = clone(model)
        m.fit(X_tr, y_tr)
        preds = np.clip(m.predict_proba(X_val)[:, 1], CLIP_LO, CLIP_HI)
        oof_preds[val_mask] = preds
        
        brier = brier_score_loss(y_val, preds)
        per_season.append({'season': hold_season, 'brier': brier, 'n': len(y_val)})
    
    valid = ~np.isnan(oof_preds)
    y_all = train_df.loc[valid, 'RESULT'].values
    p_all = oof_preds[valid]
    
    return {
        'brier': brier_score_loss(y_all, p_all),
        'logloss': log_loss(y_all, p_all),
        'auc': roc_auc_score(y_all, p_all),
        'per_season': per_season,
        'oof_preds': oof_preds
    }


def optimize_weights(oof_dict, y_true, valid_mask):
    """Find optimal ensemble weights minimizing Brier score."""
    names = list(oof_dict.keys())
    oof_matrix = np.column_stack([oof_dict[n][valid_mask] for n in names])
    y = y_true[valid_mask]
    
    def obj(w):
        w = w / w.sum()
        blend = np.clip(oof_matrix @ w, CLIP_LO, CLIP_HI)
        return brier_score_loss(y, blend)
    
    n = len(names)
    res = minimize(obj, np.ones(n)/n, method='SLSQP',
                   bounds=[(0, 1)]*n,
                   constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1})
    weights = res.x / res.x.sum()
    return {name: float(w) for name, w in zip(names, weights)}


# ═══════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════

def main():
    start_time = time.time()
    
    print("=" * 70)
    print("v3: Women's Feature Boost + All Improvements")
    print("=" * 70)
    
    # ── Connect to Snowflake via env vars (use cortex source to inject) ──
    print("\n[1/7] Connecting to Snowflake...", flush=True)
    conn = snowflake.connector.connect(
        account=os.environ.get('SNOWFLAKE_ACCOUNT', 'zy40013.ap-southeast-2'),
        user=os.environ.get('SNOWFLAKE_USER', 'boghbogh'),
        password=os.environ.get('SNOWFLAKE_PASSWORD', ''),
        role=os.environ.get('SNOWFLAKE_ROLE', 'ACCOUNTADMIN'),
        warehouse='COMPUTE_WH',
        database='KAGGLE',
        schema='MMLM',
    )
    cur = conn.cursor()
    cur.execute('SELECT CURRENT_USER(), CURRENT_ACCOUNT()')
    print(f"  Connected: {cur.fetchone()}", flush=True)
    
    # ── Create safe Massey view ──
    print("\n[2/7] Creating safe Massey ordinals view (day <= 128)...", flush=True)
    cur.execute("""
        CREATE OR REPLACE VIEW KAGGLE.MMLM_FEATURES.M_MASSEY_ORDINALS_SAFE AS
        WITH latest_rankings AS (
            SELECT SEASON, SYSTEMNAME, TEAMID, ORDINALRANK,
                ROW_NUMBER() OVER (PARTITION BY SEASON, SYSTEMNAME, TEAMID 
                                   ORDER BY RANKINGDAYNUM DESC) AS RN
            FROM KAGGLE.MMLM.MMASSEYORDINALS
            WHERE RANKINGDAYNUM <= 128
        )
        SELECT
            SEASON, TEAMID,
            AVG(ORDINALRANK) AS RANK_MEAN,
            MEDIAN(ORDINALRANK) AS RANK_MEDIAN,
            MIN(ORDINALRANK) AS RANK_BEST,
            MAX(ORDINALRANK) AS RANK_WORST,
            STDDEV(ORDINALRANK) AS RANK_STD,
            COUNT(DISTINCT SYSTEMNAME) AS NUM_SYSTEMS_RANKED
        FROM latest_rankings
        WHERE RN = 1
        GROUP BY SEASON, TEAMID
    """)
    print("  Created M_MASSEY_ORDINALS_SAFE (day <= 128)", flush=True)
    
    # ── Load all data from Snowflake ──
    print("\n[3/7] Loading data from Snowflake...", flush=True)
    
    def sf_read(query):
        """Read a Snowflake query into a pandas DataFrame, converting Decimals to float."""
        cur.execute(query)
        cols = [desc[0] for desc in cur.description]
        rows = cur.fetchall()
        df = pd.DataFrame(rows, columns=cols)
        # Convert Decimal columns to float (snowflake.connector returns Decimal for NUMBER types)
        from decimal import Decimal
        for col in df.columns:
            if df[col].dtype == object and len(df) > 0:
                sample = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else None
                if isinstance(sample, Decimal):
                    df[col] = df[col].astype(float)
        return df
    
    tables = {
        'm_team_stats': 'SELECT * FROM KAGGLE.MMLM_FEATURES.M_TEAM_SEASON_STATS',
        'm_seeds': 'SELECT * FROM KAGGLE.MMLM_FEATURES.M_SEED_FEATURES',
        'm_massey_safe': 'SELECT * FROM KAGGLE.MMLM_FEATURES.M_MASSEY_ORDINALS_SAFE',
        'm_conf_strength': 'SELECT * FROM KAGGLE.MMLM_FEATURES.M_CONFERENCE_STRENGTH',
        'm_coaching': 'SELECT * FROM KAGGLE.MMLM_FEATURES.M_COACHING_FEATURES',
        'm_h2h': 'SELECT * FROM KAGGLE.MMLM_FEATURES.M_HEAD_TO_HEAD',
        'w_team_stats': 'SELECT * FROM KAGGLE.MMLM_FEATURES.W_TEAM_SEASON_STATS',
        'w_seeds': 'SELECT * FROM KAGGLE.MMLM_FEATURES.W_SEED_FEATURES',
        'w_conf_strength': 'SELECT * FROM KAGGLE.MMLM_FEATURES.W_CONFERENCE_STRENGTH',
        'm_team_conf': 'SELECT * FROM KAGGLE.MMLM.MTEAMCONFERENCES',
        'w_team_conf': 'SELECT * FROM KAGGLE.MMLM.WTEAMCONFERENCES',
        'm_tourney': 'SELECT * FROM KAGGLE.MMLM.MNCAATOURNEYCOMPACTRESULTS',
        'w_tourney': 'SELECT * FROM KAGGLE.MMLM.WNCAATOURNEYCOMPACTRESULTS',
        'm_reg_season': 'SELECT * FROM KAGGLE.MMLM.MREGULARSEASONCOMPACTRESULTS',
        'w_reg_season': 'SELECT * FROM KAGGLE.MMLM.WREGULARSEASONCOMPACTRESULTS',
        'sub_stage1': 'SELECT * FROM KAGGLE.MMLM.SAMPLESUBMISSIONSTAGE1',
        'sub_stage2': 'SELECT * FROM KAGGLE.MMLM.SAMPLESUBMISSIONSTAGE2',
        # v3 NEW: Strength of Schedule (both genders)
        'm_sos': """
            WITH game_teams AS (
                SELECT SEASON, WTEAMID AS TEAMID, LTEAMID AS OPP FROM KAGGLE.MMLM.MREGULARSEASONCOMPACTRESULTS
                UNION ALL
                SELECT SEASON, LTEAMID AS TEAMID, WTEAMID AS OPP FROM KAGGLE.MMLM.MREGULARSEASONCOMPACTRESULTS
            ),
            team_wr AS (
                SELECT SEASON, TEAMID, WIN_PCT FROM KAGGLE.MMLM_FEATURES.M_TEAM_SEASON_STATS
            )
            SELECT gt.SEASON, gt.TEAMID, AVG(tw.WIN_PCT) AS SOS
            FROM game_teams gt
            JOIN team_wr tw ON gt.OPP = tw.TEAMID AND gt.SEASON = tw.SEASON
            GROUP BY gt.SEASON, gt.TEAMID
        """,
        'w_sos': """
            WITH game_teams AS (
                SELECT SEASON, WTEAMID AS TEAMID, LTEAMID AS OPP FROM KAGGLE.MMLM.WREGULARSEASONCOMPACTRESULTS
                UNION ALL
                SELECT SEASON, LTEAMID AS TEAMID, WTEAMID AS OPP FROM KAGGLE.MMLM.WREGULARSEASONCOMPACTRESULTS
            ),
            team_wr AS (
                SELECT SEASON, TEAMID, WIN_PCT FROM KAGGLE.MMLM_FEATURES.W_TEAM_SEASON_STATS
            )
            SELECT gt.SEASON, gt.TEAMID, AVG(tw.WIN_PCT) AS SOS
            FROM game_teams gt
            JOIN team_wr tw ON gt.OPP = tw.TEAMID AND gt.SEASON = tw.SEASON
            GROUP BY gt.SEASON, gt.TEAMID
        """,
        # v3 NEW: Last 10 games form (both genders)
        'm_last10': """
            WITH game_results AS (
                SELECT SEASON, WTEAMID AS TEAMID, 1 AS WIN, DAYNUM, WSCORE - LSCORE AS MARGIN
                FROM KAGGLE.MMLM.MREGULARSEASONCOMPACTRESULTS
                UNION ALL
                SELECT SEASON, LTEAMID AS TEAMID, 0 AS WIN, DAYNUM, LSCORE - WSCORE AS MARGIN
                FROM KAGGLE.MMLM.MREGULARSEASONCOMPACTRESULTS
            ),
            ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY SEASON, TEAMID ORDER BY DAYNUM DESC) AS RN
                FROM game_results
            )
            SELECT SEASON, TEAMID,
                AVG(WIN) AS LAST_10_WIN_PCT,
                AVG(MARGIN) AS LAST_10_MARGIN
            FROM ranked WHERE RN <= 10
            GROUP BY SEASON, TEAMID
        """,
        'w_last10': """
            WITH game_results AS (
                SELECT SEASON, WTEAMID AS TEAMID, 1 AS WIN, DAYNUM, WSCORE - LSCORE AS MARGIN
                FROM KAGGLE.MMLM.WREGULARSEASONCOMPACTRESULTS
                UNION ALL
                SELECT SEASON, LTEAMID AS TEAMID, 0 AS WIN, DAYNUM, LSCORE - WSCORE AS MARGIN
                FROM KAGGLE.MMLM.WREGULARSEASONCOMPACTRESULTS
            ),
            ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY SEASON, TEAMID ORDER BY DAYNUM DESC) AS RN
                FROM game_results
            )
            SELECT SEASON, TEAMID,
                AVG(WIN) AS LAST_10_WIN_PCT,
                AVG(MARGIN) AS LAST_10_MARGIN
            FROM ranked WHERE RN <= 10
            GROUP BY SEASON, TEAMID
        """,
        # v3 NEW: Conference tournament performance (both genders)
        'm_conf_tourney': """
            WITH conf_results AS (
                SELECT SEASON, CONFABBREV, WTEAMID, LTEAMID,
                    ROW_NUMBER() OVER (PARTITION BY SEASON, CONFABBREV ORDER BY DAYNUM DESC) AS RN
                FROM KAGGLE.MMLM.MCONFERENCETOURNEYGAMES
            ),
            conf_champs AS (
                SELECT SEASON, WTEAMID AS CHAMPION, CONFABBREV
                FROM conf_results WHERE RN = 1
            ),
            team_wins AS (
                SELECT SEASON, WTEAMID AS TEAMID, COUNT(*) AS CONF_TOURNEY_WINS
                FROM KAGGLE.MMLM.MCONFERENCETOURNEYGAMES
                GROUP BY SEASON, WTEAMID
            )
            SELECT tw.SEASON, tw.TEAMID, tw.CONF_TOURNEY_WINS,
                CASE WHEN cc.CHAMPION IS NOT NULL THEN 1 ELSE 0 END AS CONF_TOURNEY_CHAMP
            FROM team_wins tw
            LEFT JOIN KAGGLE.MMLM.MTEAMCONFERENCES tc 
                ON tw.TEAMID = tc.TEAMID AND tw.SEASON = tc.SEASON
            LEFT JOIN conf_champs cc 
                ON tc.CONFABBREV = cc.CONFABBREV AND tw.SEASON = cc.SEASON AND tw.TEAMID = cc.CHAMPION
        """,
        'w_conf_tourney': """
            WITH conf_results AS (
                SELECT SEASON, CONFABBREV, WTEAMID, LTEAMID,
                    ROW_NUMBER() OVER (PARTITION BY SEASON, CONFABBREV ORDER BY DAYNUM DESC) AS RN
                FROM KAGGLE.MMLM.WCONFERENCETOURNEYGAMES
            ),
            conf_champs AS (
                SELECT SEASON, WTEAMID AS CHAMPION, CONFABBREV
                FROM conf_results WHERE RN = 1
            ),
            team_wins AS (
                SELECT SEASON, WTEAMID AS TEAMID, COUNT(*) AS CONF_TOURNEY_WINS
                FROM KAGGLE.MMLM.WCONFERENCETOURNEYGAMES
                GROUP BY SEASON, WTEAMID
            )
            SELECT tw.SEASON, tw.TEAMID, tw.CONF_TOURNEY_WINS,
                CASE WHEN cc.CHAMPION IS NOT NULL THEN 1 ELSE 0 END AS CONF_TOURNEY_CHAMP
            FROM team_wins tw
            LEFT JOIN KAGGLE.MMLM.WTEAMCONFERENCES tc 
                ON tw.TEAMID = tc.TEAMID AND tw.SEASON = tc.SEASON
            LEFT JOIN conf_champs cc 
                ON tc.CONFABBREV = cc.CONFABBREV AND tw.SEASON = cc.SEASON AND tw.TEAMID = cc.CHAMPION
        """,
        # v3 NEW: Women's Head-to-Head
        'w_h2h': """
            WITH all_games AS (
                SELECT SEASON, WTEAMID, LTEAMID, WSCORE, LSCORE
                FROM KAGGLE.MMLM.WREGULARSEASONCOMPACTRESULTS
                UNION ALL
                SELECT SEASON, WTEAMID, LTEAMID, WSCORE, LSCORE
                FROM KAGGLE.MMLM.WNCAATOURNEYCOMPACTRESULTS
            ),
            matchups AS (
                SELECT SEASON,
                    LEAST(WTEAMID, LTEAMID) AS TEAM1,
                    GREATEST(WTEAMID, LTEAMID) AS TEAM2,
                    CASE WHEN WTEAMID < LTEAMID THEN 1 ELSE 0 END AS TEAM1_WIN,
                    ABS(WSCORE - LSCORE) AS SCORE_DIFF
                FROM all_games
            )
            SELECT m.SEASON, m.TEAM1, m.TEAM2,
                COUNT(*) AS H2H_GAMES_TOTAL,
                SUM(m.TEAM1_WIN) AS H2H_TEAM1_WINS,
                AVG(m.TEAM1_WIN) AS H2H_TEAM1_WIN_PCT,
                AVG(m.SCORE_DIFF) AS H2H_AVG_MARGIN
            FROM matchups m
            GROUP BY m.SEASON, m.TEAM1, m.TEAM2
        """,
    }
    
    data = {}
    for name, query in tables.items():
        data[name] = sf_read(query)
        print(f"  {name}: {data[name].shape}", flush=True)
    
    conn.close()
    print("  Snowflake connection closed.", flush=True)
    
    # ── Compute Elo Ratings ──
    print("\n[4/7] Computing Elo ratings...")
    print("  Men's Elo:")
    m_elo = compute_elo_ratings(data['m_reg_season'])
    print("  Women's Elo:")
    w_elo = compute_elo_ratings(data['w_reg_season'])
    
    # ── Build Features ──
    print("\n[5/7] Building features with all v3 improvements...")
    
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
    
    ELO_COLS = ['ELO_END', 'ELO_PEAK', 'ELO_LAST_10_FORM']
    
    # v3 NEW feature columns (both genders)
    NEW_COLS = ['SOS', 'LAST_10_WIN_PCT', 'LAST_10_MARGIN', 'CONF_TOURNEY_WINS', 'CONF_TOURNEY_CHAMP']
    
    # Men's: stats + safe Massey + coaching + Elo + SOS + Last10 + ConfTourney
    m_features = build_team_features(
        data['m_team_stats'], data['m_seeds'], data['m_team_conf'],
        data['m_conf_strength'], data['m_massey_safe'], data['m_coaching'], m_elo,
        sos=data['m_sos'], last10=data['m_last10'], conf_tourney=data['m_conf_tourney'])
    
    # Women's: stats + Elo + SOS + Last10 + ConfTourney (no Massey, no coaching)
    w_features = build_team_features(
        data['w_team_stats'], data['w_seeds'], data['w_team_conf'],
        data['w_conf_strength'], elo=w_elo,
        sos=data['w_sos'], last10=data['w_last10'], conf_tourney=data['w_conf_tourney'])
    
    m_features = m_features.set_index(['SEASON', 'TEAMID'])
    w_features = w_features.set_index(['SEASON', 'TEAMID'])
    
    m_stat_cols = STAT_COLS + M_EXTRA_COLS + ELO_COLS + NEW_COLS  # 26 + 8 + 3 + 5 = 42
    w_stat_cols = STAT_COLS + ELO_COLS + NEW_COLS                  # 26 + 3 + 5 = 34
    
    print(f"  Men's features: {m_features.shape} (cols: {len(m_stat_cols)})")
    print(f"  Women's features: {w_features.shape} (cols: {len(w_stat_cols)})")
    
    # ── Build matchup features ──
    m_tourney_matchups = tourney_to_matchups(data['m_tourney'])
    w_tourney_matchups = tourney_to_matchups(data['w_tourney'])
    
    m_matchups = build_matchup_features_vectorized(
        m_tourney_matchups, m_features, m_stat_cols, data['m_h2h'])
    w_matchups = build_matchup_features_vectorized(
        w_tourney_matchups, w_features, w_stat_cols, data['w_h2h'])
    
    m_feature_cols = [c for c in m_matchups.columns if c.endswith('_DIFF') or c.startswith('H2H_')]
    w_feature_cols = [c for c in w_matchups.columns if c.endswith('_DIFF') or c.startswith('H2H_')]
    
    print(f"  Men's matchups: {m_matchups.shape}, {len(m_feature_cols)} features")
    print(f"  Women's matchups: {w_matchups.shape}, {len(w_feature_cols)} features")
    
    # Build prediction features
    m_teams_set = set(data['m_team_stats']['TEAMID'].unique())
    w_teams_set = set(data['w_team_stats']['TEAMID'].unique())
    
    sub1 = parse_submission(data['sub_stage1'], m_teams_set, w_teams_set)
    sub2 = parse_submission(data['sub_stage2'], m_teams_set, w_teams_set)
    
    pred_data = {}
    for label, sub, gender, feats, stat_c, h2h in [
        ('pred_stage1_mens', sub1, 'M', m_features, m_stat_cols, data['m_h2h']),
        ('pred_stage1_womens', sub1, 'W', w_features, w_stat_cols, data['w_h2h']),
        ('pred_stage2_mens', sub2, 'M', m_features, m_stat_cols, data['m_h2h']),
        ('pred_stage2_womens', sub2, 'W', w_features, w_stat_cols, data['w_h2h']),
    ]:
        subset = sub[sub['GENDER'] == gender][['ID', 'SEASON', 'TEAM1', 'TEAM2']].reset_index(drop=True)
        pred = build_matchup_features_vectorized(subset, feats, stat_c, h2h)
        pred_data[label] = pred
        print(f"  {label}: {pred.shape}")
    
    # Save updated parquets and feature cols
    m_matchups.to_parquet(os.path.join(DATA_DIR, 'm_train_matchups_v3.parquet'), index=False)
    w_matchups.to_parquet(os.path.join(DATA_DIR, 'w_train_matchups_v3.parquet'), index=False)
    for key in pred_data:
        pred_data[key].to_parquet(os.path.join(DATA_DIR, f'{key}_v3.parquet'), index=False)
    
    with open(os.path.join(DATA_DIR, 'feature_cols_v3.json'), 'w') as f:
        json.dump({'mens': m_feature_cols, 'womens': w_feature_cols}, f, indent=2)
    
    print("  All v3 data saved.")
    
    # ── Train Models ──
    print("\n[6/7] Training all models with LOSO CV...")
    models = get_models()
    results = {'M': {}, 'W': {}}
    oof_predictions = {'M': {}, 'W': {}}
    
    for gender, train_df, feat_cols in [
        ('M', m_matchups, m_feature_cols),
        ('W', w_matchups, w_feature_cols)
    ]:
        gender_label = "Men's" if gender == 'M' else "Women's"
        print(f"\n  ── {gender_label} ──")
        
        for name, model in models.items():
            t0 = time.time()
            cv = leave_one_season_out_cv(model, train_df, feat_cols)
            results[gender][name] = cv
            oof_predictions[gender][name] = cv['oof_preds']
            elapsed = time.time() - t0
            print(f"    {name:<20} Brier={cv['brier']:.5f}  AUC={cv['auc']:.4f}  ({elapsed:.1f}s)")
    
    # ── Optimize ensemble ──
    ensemble_config = {}
    for gender, train_df in [('M', m_matchups), ('W', w_matchups)]:
        gl = 'mens' if gender == 'M' else 'womens'
        valid = ~np.isnan(oof_predictions[gender][list(models.keys())[0]])
        y = train_df['RESULT'].values
        
        weights = optimize_weights(oof_predictions[gender], y, valid)
        
        oof_matrix = np.column_stack([oof_predictions[gender][n][valid] for n in models.keys()])
        w_arr = np.array([weights[n] for n in models.keys()])
        blend = np.clip(oof_matrix @ w_arr, CLIP_LO, CLIP_HI)
        ens_brier = brier_score_loss(y[valid], blend)
        ens_auc = roc_auc_score(y[valid], blend)
        
        ensemble_config[f'{gl}_weights'] = weights
        ensemble_config[f'{gl}_brier'] = float(ens_brier)
        
        print(f"\n  {gl.title()} Ensemble: Brier={ens_brier:.5f}, AUC={ens_auc:.4f}")
        for n, w in sorted(weights.items(), key=lambda x: -x[1]):
            if w > 0.01:
                print(f"    {n}: {w:.4f}")
    
    # ── Save models ──
    final_models = {'M': {}, 'W': {}}
    for gender, train_df, feat_cols in [('M', m_matchups, m_feature_cols), ('W', w_matchups, w_feature_cols)]:
        gl = 'mens' if gender == 'M' else 'womens'
        X_all = train_df[feat_cols].fillna(0)
        y_all = train_df['RESULT']
        
        for name, model in models.items():
            m = clone(model)
            m.fit(X_all, y_all)
            final_models[gender][name] = m
            with open(os.path.join(MODELS_DIR, f'{gl}_{name}_v3.pkl'), 'wb') as f:
                pickle.dump(m, f)
    
    with open(os.path.join(MODELS_DIR, 'ensemble_config_v3.json'), 'w') as f:
        json.dump(ensemble_config, f, indent=2, default=float)
    
    exp_out = {}
    for gender in ['M', 'W']:
        exp_out[gender] = {n: {'brier': float(r['brier']), 'logloss': float(r['logloss']),
                                'auc': float(r['auc'])} for n, r in results[gender].items()}
    with open(os.path.join(DATA_DIR, 'experiment_results_v3.json'), 'w') as f:
        json.dump(exp_out, f, indent=2)
    
    print("\n  All v3 models and configs saved.")
    
    # ── Generate Submissions ──
    print("\n[7/7] Generating submissions...")
    
    def predict_ensemble(pred_df, models_dict, weights, feat_cols):
        X = pred_df[feat_cols].fillna(0)
        model_preds = {}
        for name, model in models_dict.items():
            try:
                model_preds[name] = model.predict_proba(X)[:, 1]
            except Exception:
                model_preds[name] = np.full(len(X), 0.5)
        total_w = sum(weights.values())
        ensemble = sum(weights[n] * model_preds[n] for n in weights) / total_w
        return np.clip(ensemble, CLIP_LO, CLIP_HI), model_preds
    
    m_weights = ensemble_config['mens_weights']
    w_weights = ensemble_config['womens_weights']
    
    preds = {}
    for stage, gender, key, mdls, wts, fcols in [
        (1, 'M', 'pred_stage1_mens', final_models['M'], m_weights, m_feature_cols),
        (1, 'W', 'pred_stage1_womens', final_models['W'], w_weights, w_feature_cols),
        (2, 'M', 'pred_stage2_mens', final_models['M'], m_weights, m_feature_cols),
        (2, 'W', 'pred_stage2_womens', final_models['W'], w_weights, w_feature_cols),
    ]:
        p, _ = predict_ensemble(pred_data[key], mdls, wts, fcols)
        preds[key] = p
        print(f"  S{stage} {gender}: range=[{p.min():.4f}, {p.max():.4f}], mean={p.mean():.4f}")
    
    def build_submission(mens_pred_df, mens_preds, womens_pred_df, womens_preds):
        m = mens_pred_df[['ID']].copy(); m['PRED'] = mens_preds
        w = womens_pred_df[['ID']].copy(); w['PRED'] = womens_preds
        return pd.concat([m, w], ignore_index=True)[['ID', 'PRED']]
    
    sub1_out = build_submission(
        pred_data['pred_stage1_mens'], preds['pred_stage1_mens'],
        pred_data['pred_stage1_womens'], preds['pred_stage1_womens'])
    sub2_out = build_submission(
        pred_data['pred_stage2_mens'], preds['pred_stage2_mens'],
        pred_data['pred_stage2_womens'], preds['pred_stage2_womens'])
    
    # Validate
    for name, sub in [('Stage 1', sub1_out), ('Stage 2', sub2_out)]:
        assert list(sub.columns) == ['ID', 'PRED'], f'{name}: wrong columns'
        assert sub['ID'].duplicated().sum() == 0, f'{name}: duplicate IDs'
        assert sub['PRED'].between(0, 1).all(), f'{name}: out of range'
        assert sub['PRED'].isna().sum() == 0, f'{name}: NaN values'
        print(f"  {name}: {len(sub)} rows, range=[{sub['PRED'].min():.4f}, {sub['PRED'].max():.4f}] -- VALID")
    
    s1_path = os.path.join(SUB_DIR, 'submission_stage1_v3.csv')
    s2_path = os.path.join(SUB_DIR, 'submission_stage2_v3.csv')
    sub1_out.to_csv(s1_path, index=False)
    sub2_out.to_csv(s2_path, index=False)
    
    # ── Compare to v2 baseline ──
    print("\n" + "=" * 70)
    print("COMPARISON: v3 (Women's Boost) vs v2 (Elo + Safe Massey)")
    print("=" * 70)
    
    # Load v2 results
    with open(os.path.join(DATA_DIR, 'experiment_results_v2.json')) as f:
        orig_results = json.load(f)
    with open(os.path.join(MODELS_DIR, 'ensemble_config_v2.json')) as f:
        orig_ensemble = json.load(f)
    
    print(f"\n{'Model':<20} {'v2 Brier':>12} {'v3 Brier':>12} {'Delta':>10}")
    print("-" * 56)
    
    for gender in ['M', 'W']:
        gl = "Men's" if gender == 'M' else "Women's"
        gl_key = 'mens' if gender == 'M' else 'womens'
        print(f"\n  --- {gl} ---")
        for name in sorted(results[gender], key=lambda k: results[gender][k]['brier']):
            orig_b = orig_results[gender].get(name, {}).get('brier', float('nan'))
            new_b = results[gender][name]['brier']
            delta = new_b - orig_b
            marker = "better" if delta < 0 else "WORSE" if delta > 0 else "same"
            print(f"  {name:<20} {orig_b:>12.5f} {new_b:>12.5f} {delta:>+10.5f} {marker}")
        
        orig_ens = orig_ensemble.get(f'{gl_key}_brier', float('nan'))
        new_ens = ensemble_config[f'{gl_key}_brier']
        delta = new_ens - orig_ens
        marker = "better" if delta < 0 else "WORSE" if delta > 0 else "same"
        print(f"  {'Ensemble':<20} {orig_ens:>12.5f} {new_ens:>12.5f} {delta:>+10.5f} {marker}")
    
    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed:.1f}s")
    print(f"\nSubmission files:")
    print(f"  Stage 1: {s1_path} ({len(sub1_out)} rows)")
    print(f"  Stage 2: {s2_path} ({len(sub2_out)} rows)")
    print(f"\nCurrent best Kaggle score: 0.05606 (v2)")
    print(f"Submit {s1_path} to Kaggle to compare.")
    print("Done.")


if __name__ == '__main__':
    main()
