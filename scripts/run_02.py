import pandas as pd
import numpy as np
import json, os, sys, pickle, warnings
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
os.makedirs(MODELS_DIR, exist_ok=True)

nb_dir = os.path.join(PROJECT_ROOT, 'notebooks')
if nb_dir not in sys.path:
    sys.path.insert(0, nb_dir)

print(f'Data: {DATA_DIR}, Models: {MODELS_DIR}')

m_train = pd.read_parquet(os.path.join(DATA_DIR, 'm_train_matchups.parquet'))
w_train = pd.read_parquet(os.path.join(DATA_DIR, 'w_train_matchups.parquet'))

with open(os.path.join(DATA_DIR, 'feature_cols.json')) as f:
    feature_cols = json.load(f)
m_feature_cols = feature_cols['mens']
w_feature_cols = feature_cols['womens']

print(f"Men's: {m_train.shape}, {len(m_feature_cols)} features")
print(f"Women's: {w_train.shape}, {len(w_feature_cols)} features")

from snowpark_session import create_snowpark_session
from snowflake.ml.experiment import ExperimentTracking
from snowflake.ml.registry import Registry

session = create_snowpark_session('mahdi_aws')
session.use_database('KAGGLE')
session.use_schema('MMLM_MODELS')
session.use_warehouse('COMPUTE_WH')

exp = ExperimentTracking(session=session, database_name='KAGGLE', schema_name='MMLM_MODELS')
exp.set_experiment('march_mania_2026')
registry = Registry(session=session, database_name='KAGGLE', schema_name='MMLM_MODELS')

print('Experiment tracking and model registry initialized.')

CV_SEASONS = [s for s in range(2015, 2026) if s != 2020]

models = {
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
        preds = np.clip(m.predict_proba(X_val)[:, 1], 0.025, 0.975)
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

print(f'CV seasons: {CV_SEASONS}')
print(f'Models: {list(models.keys())}')

results = {'M': {}, 'W': {}}
oof_predictions = {'M': {}, 'W': {}}

for gender, train_df, feat_cols in [
    ('M', m_train, m_feature_cols),
    ('W', w_train, w_feature_cols)
]:
    gender_label = "Men's" if gender == 'M' else "Women's"
    print(f'\n{"=" * 60}')
    print(f'{gender_label.upper()} TOURNAMENT')
    print(f'{"=" * 60}')
    
    for name, model in models.items():
        run_name = f'{gender}_{name}'
        print(f'\n  Training {name}...')
        
        cv = leave_one_season_out_cv(model, train_df, feat_cols)
        results[gender][name] = cv
        oof_predictions[gender][name] = cv['oof_preds']
        
        # Log to Snowflake Experiment Tracking
        with exp.start_run(run_name):
            exp.log_params({
                'gender': gender,
                'model_type': name,
                'cv_seasons': str(CV_SEASONS),
                'n_features': str(len(feat_cols)),
                'n_training_rows': str(len(train_df))
            })
            exp.log_metrics({
                'brier_score': cv['brier'],
                'log_loss': cv['logloss'],
                'auc': cv['auc']
            })
            # Log per-season Brier
            for s in cv['per_season']:
                exp.log_metric(f'brier_{s["season"]}', s['brier'])
        
        print(f'    Brier: {cv["brier"]:.5f}  LogLoss: {cv["logloss"]:.5f}  AUC: {cv["auc"]:.4f}')

print('\nAll models trained and logged.')

summary_rows = []
for gender in ['M', 'W']:
    gl = "Men's" if gender == 'M' else "Women's"
    print(f'\n--- {gl} ---')
    print(f'{"Model":<20} {"Brier":>10} {"LogLoss":>10} {"AUC":>10}')
    print('-' * 52)
    for name in sorted(results[gender], key=lambda k: results[gender][k]['brier']):
        r = results[gender][name]
        print(f'{name:<20} {r["brier"]:>10.5f} {r["logloss"]:>10.5f} {r["auc"]:>10.4f}')
        summary_rows.append({'gender': gender, 'model': name,
                             'brier': r['brier'], 'logloss': r['logloss'], 'auc': r['auc']})

pd.DataFrame(summary_rows).to_csv(os.path.join(DATA_DIR, 'model_comparison.csv'), index=False)

def optimize_weights(oof_dict, y_true, valid_mask):
    """Find optimal ensemble weights minimizing Brier score."""
    names = list(oof_dict.keys())
    oof_matrix = np.column_stack([oof_dict[n][valid_mask] for n in names])
    y = y_true[valid_mask]
    
    def obj(w):
        w = w / w.sum()
        blend = np.clip(oof_matrix @ w, 0.025, 0.975)
        return brier_score_loss(y, blend)
    
    n = len(names)
    res = minimize(obj, np.ones(n)/n, method='SLSQP',
                   bounds=[(0, 1)]*n,
                   constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1})
    weights = res.x / res.x.sum()
    return {name: float(w) for name, w in zip(names, weights)}

ensemble_config = {}

for gender, train_df in [('M', m_train), ('W', w_train)]:
    gl = 'mens' if gender == 'M' else 'womens'
    valid = ~np.isnan(oof_predictions[gender][list(models.keys())[0]])
    y = train_df['RESULT'].values
    
    weights = optimize_weights(oof_predictions[gender], y, valid)
    
    # Evaluate ensemble
    oof_matrix = np.column_stack([oof_predictions[gender][n][valid] for n in models.keys()])
    w_arr = np.array([weights[n] for n in models.keys()])
    blend = np.clip(oof_matrix @ w_arr, 0.025, 0.975)
    ens_brier = brier_score_loss(y[valid], blend)
    ens_auc = roc_auc_score(y[valid], blend)
    ens_ll = log_loss(y[valid], blend)
    
    ensemble_config[f'{gl}_weights'] = weights
    ensemble_config[f'{gl}_brier'] = ens_brier
    
    # Log ensemble to experiment tracking
    with exp.start_run(f'{gender}_Ensemble'):
        exp.log_params({'gender': gender, 'model_type': 'Ensemble', 'weights': json.dumps(weights)})
        exp.log_metrics({'brier_score': ens_brier, 'log_loss': ens_ll, 'auc': ens_auc})
    
    print(f"\n{gl.title()} Ensemble: Brier={ens_brier:.5f}, AUC={ens_auc:.4f}")
    for n, w in sorted(weights.items(), key=lambda x: -x[1]):
        if w > 0.01:
            print(f'  {n}: {w:.4f}')

final_models = {'M': {}, 'W': {}}

for gender, train_df, feat_cols in [('M', m_train, m_feature_cols), ('W', w_train, w_feature_cols)]:
    gl = 'mens' if gender == 'M' else 'womens'
    X_all = train_df[feat_cols].fillna(0)
    y_all = train_df['RESULT']
    
    for name, model in models.items():
        m = clone(model)
        m.fit(X_all, y_all)
        final_models[gender][name] = m
        
        # Save locally
        with open(os.path.join(MODELS_DIR, f'{gl}_{name}.pkl'), 'wb') as f:
            pickle.dump(m, f)
    
    # Register best model in Snowflake
    best_name = min(results[gender], key=lambda k: results[gender][k]['brier'])
    best_model = final_models[gender][best_name]
    best_brier = results[gender][best_name]['brier']
    
    try:
        sample = train_df[feat_cols].fillna(0).head(10)
        mv = registry.log_model(
            best_model,
            model_name=f'march_mania_{gl}_best',
            version_name='v1',
            sample_input_data=sample,
            comment=f'Best {gl} model: {best_name}, Brier={best_brier:.5f}'
        )
        print(f'{gl.title()} best ({best_name}) registered to Snowflake Model Registry')
    except Exception as e:
        print(f'{gl.title()} registry failed (non-critical): {e}')
    
    print(f'{gl.title()}: all 6 models saved, best={best_name} (Brier={best_brier:.5f})')

# Save ensemble config
with open(os.path.join(MODELS_DIR, 'ensemble_config.json'), 'w') as f:
    json.dump(ensemble_config, f, indent=2, default=float)

# Save experiment results
exp_out = {}
for gender in ['M', 'W']:
    exp_out[gender] = {n: {'brier': float(r['brier']), 'logloss': float(r['logloss']),
                            'auc': float(r['auc'])} for n, r in results[gender].items()}
with open(os.path.join(DATA_DIR, 'experiment_results.json'), 'w') as f:
    json.dump(exp_out, f, indent=2)

print(f'\nAll artifacts saved to {MODELS_DIR}')

# View experiments in Snowflake
session.sql("SHOW EXPERIMENTS IN SCHEMA KAGGLE.MMLM_MODELS").show()
session.sql("SHOW RUNS IN EXPERIMENT KAGGLE.MMLM_MODELS.march_mania_2026").show()

session.close()
print('Done. Proceed to Notebook 03.')