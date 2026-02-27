"""
Bayesian Hyperparameter Tuning with Optuna
Optimizes all 6 models for Men's and Women's brackets.
Objective: minimize Brier score via Leave-One-Season-Out CV.
"""
import pandas as pd
import numpy as np
import json, os, sys, pickle, warnings, time
warnings.filterwarnings('ignore')
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
SUB_DIR = os.path.join(PROJECT_ROOT, 'submissions')

# Load data
m_train = pd.read_parquet(os.path.join(DATA_DIR, 'm_train_matchups.parquet'))
w_train = pd.read_parquet(os.path.join(DATA_DIR, 'w_train_matchups.parquet'))
with open(os.path.join(DATA_DIR, 'feature_cols.json')) as f:
    feature_cols = json.load(f)
m_feature_cols = feature_cols['mens']
w_feature_cols = feature_cols['womens']

# Load old results for comparison
with open(os.path.join(DATA_DIR, 'experiment_results.json')) as f:
    old_results = json.load(f)
with open(os.path.join(MODELS_DIR, 'ensemble_config.json')) as f:
    old_ensemble = json.load(f)

CV_SEASONS = [s for s in range(2015, 2026) if s != 2020]
N_TRIALS = 40  # per model per gender

print(f"Men's: {m_train.shape}, {len(m_feature_cols)} features")
print(f"Women's: {w_train.shape}, {len(w_feature_cols)} features")
print(f"CV seasons: {CV_SEASONS}")
print(f"Optuna trials per model: {N_TRIALS}")

# ── LOSO CV evaluator ──
def loso_brier(model, train_df, feature_cols):
    oof_preds = np.full(len(train_df), np.nan)
    for hold_season in CV_SEASONS:
        tr_mask = train_df['SEASON'] != hold_season
        val_mask = train_df['SEASON'] == hold_season
        if val_mask.sum() == 0:
            continue
        X_tr = train_df.loc[tr_mask, feature_cols].fillna(0)
        y_tr = train_df.loc[tr_mask, 'RESULT']
        X_val = train_df.loc[val_mask, feature_cols].fillna(0)
        from sklearn.base import clone
        m = clone(model)
        m.fit(X_tr, y_tr)
        preds = np.clip(m.predict_proba(X_val)[:, 1], 0.025, 0.975)
        oof_preds[val_mask] = preds
    valid = ~np.isnan(oof_preds)
    return brier_score_loss(train_df.loc[valid, 'RESULT'].values, oof_preds[valid]), oof_preds

# ── Optuna objective factories ──
def make_lr_objective(train_df, feat_cols):
    def objective(trial):
        C = trial.suggest_float('C', 0.001, 100, log=True)
        penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
        solver = 'saga' if penalty == 'l1' else 'lbfgs'
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(C=C, penalty=penalty, solver=solver,
                                       max_iter=2000, random_state=42))
        ])
        brier, _ = loso_brier(model, train_df, feat_cols)
        return brier
    return objective

def make_rf_objective(train_df, feat_cols):
    def objective(trial):
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int('n_estimators', 200, 1000, step=100),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 3, 30),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
            max_features=trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.5, 0.7]),
            random_state=42, n_jobs=-1
        )
        brier, _ = loso_brier(model, train_df, feat_cols)
        return brier
    return objective

def make_xgb_objective(train_df, feat_cols):
    def objective(trial):
        model = xgb.XGBClassifier(
            n_estimators=trial.suggest_int('n_estimators', 200, 1000, step=100),
            max_depth=trial.suggest_int('max_depth', 2, 8),
            learning_rate=trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10, log=True),
            min_child_weight=trial.suggest_int('min_child_weight', 1, 20),
            gamma=trial.suggest_float('gamma', 0, 5),
            random_state=42, eval_metric='logloss', verbosity=0
        )
        brier, _ = loso_brier(model, train_df, feat_cols)
        return brier
    return objective

def make_lgbm_objective(train_df, feat_cols):
    def objective(trial):
        model = lgb.LGBMClassifier(
            n_estimators=trial.suggest_int('n_estimators', 200, 1000, step=100),
            max_depth=trial.suggest_int('max_depth', 2, 8),
            learning_rate=trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10, log=True),
            min_child_samples=trial.suggest_int('min_child_samples', 5, 50),
            num_leaves=trial.suggest_int('num_leaves', 8, 128),
            random_state=42, verbose=-1
        )
        brier, _ = loso_brier(model, train_df, feat_cols)
        return brier
    return objective

def make_cb_objective(train_df, feat_cols):
    def objective(trial):
        model = CatBoostClassifier(
            iterations=trial.suggest_int('iterations', 200, 1000, step=100),
            depth=trial.suggest_int('depth', 2, 8),
            learning_rate=trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
            l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 0.1, 30, log=True),
            min_data_in_leaf=trial.suggest_int('min_data_in_leaf', 1, 30),
            bagging_temperature=trial.suggest_float('bagging_temperature', 0, 5),
            random_seed=42, verbose=0
        )
        brier, _ = loso_brier(model, train_df, feat_cols)
        return brier
    return objective

def make_nn_objective(train_df, feat_cols):
    def objective(trial):
        n_layers = trial.suggest_int('n_layers', 1, 3)
        layers = []
        for i in range(n_layers):
            layers.append(trial.suggest_int(f'n_units_{i}', 16, 256))
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', MLPClassifier(
                hidden_layer_sizes=tuple(layers),
                activation=trial.suggest_categorical('activation', ['relu', 'tanh']),
                alpha=trial.suggest_float('alpha', 1e-5, 1e-1, log=True),
                learning_rate='adaptive',
                max_iter=trial.suggest_int('max_iter', 300, 1000, step=100),
                early_stopping=True, validation_fraction=0.15,
                random_state=42
            ))
        ])
        brier, _ = loso_brier(model, train_df, feat_cols)
        return brier
    return objective

# ── Run all tuning ──
objective_factories = {
    'LogisticRegression': make_lr_objective,
    'RandomForest': make_rf_objective,
    'XGBoost': make_xgb_objective,
    'LightGBM': make_lgbm_objective,
    'CatBoost': make_cb_objective,
    'NeuralNetwork': make_nn_objective,
}

# Builders to create model from best params
def build_model(name, params):
    if name == 'LogisticRegression':
        p = params.copy()
        solver = 'saga' if p['penalty'] == 'l1' else 'lbfgs'
        return Pipeline([('scaler', StandardScaler()),
                         ('clf', LogisticRegression(C=p['C'], penalty=p['penalty'],
                                                     solver=solver, max_iter=2000, random_state=42))])
    elif name == 'RandomForest':
        return RandomForestClassifier(**params, random_state=42, n_jobs=-1)
    elif name == 'XGBoost':
        return xgb.XGBClassifier(**params, random_state=42, eval_metric='logloss', verbosity=0)
    elif name == 'LightGBM':
        return lgb.LGBMClassifier(**params, random_state=42, verbose=-1)
    elif name == 'CatBoost':
        return CatBoostClassifier(**params, random_seed=42, verbose=0)
    elif name == 'NeuralNetwork':
        p = params.copy()
        n_layers = p.pop('n_layers')
        layers = tuple(p.pop(f'n_units_{i}') for i in range(n_layers))
        # Remove any extra n_units keys from unused layers
        for k in list(p.keys()):
            if k.startswith('n_units_'):
                p.pop(k)
        return Pipeline([('scaler', StandardScaler()),
                         ('clf', MLPClassifier(hidden_layer_sizes=layers,
                                               learning_rate='adaptive',
                                               early_stopping=True, validation_fraction=0.15,
                                               random_state=42, **p))])

tuned_results = {'M': {}, 'W': {}}
tuned_oof = {'M': {}, 'W': {}}
best_params_all = {'M': {}, 'W': {}}

total_start = time.time()

for gender, train_df, feat_cols in [('M', m_train, m_feature_cols), ('W', w_train, w_feature_cols)]:
    gl = "Men's" if gender == 'M' else "Women's"
    print(f'\n{"=" * 60}')
    print(f'TUNING {gl.upper()} TOURNAMENT')
    print(f'{"=" * 60}')

    for model_name, factory in objective_factories.items():
        t0 = time.time()
        print(f'\n  {model_name} ({N_TRIALS} trials)...', end='', flush=True)

        study = optuna.create_study(direction='minimize',
                                     sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(factory(train_df, feat_cols), n_trials=N_TRIALS, show_progress_bar=False)

        best_params = study.best_trial.params
        best_params_all[gender][model_name] = best_params

        # Full CV with best params to get OOF predictions
        best_model = build_model(model_name, best_params)
        brier, oof = loso_brier(best_model, train_df, feat_cols)
        valid = ~np.isnan(oof)
        y_valid = train_df.loc[valid, 'RESULT'].values
        ll = log_loss(y_valid, np.clip(oof[valid], 0.025, 0.975))
        auc = roc_auc_score(y_valid, oof[valid])

        tuned_results[gender][model_name] = {'brier': brier, 'logloss': ll, 'auc': auc}
        tuned_oof[gender][model_name] = oof

        old_brier = old_results[gender][model_name]['brier']
        delta = brier - old_brier
        arrow = "improved" if delta < 0 else "worse" if delta > 0 else "same"
        elapsed = time.time() - t0

        print(f' Brier={brier:.5f} (was {old_brier:.5f}, {arrow} by {abs(delta):.5f}) [{elapsed:.0f}s]')

# ── Optimize ensemble weights ──
print(f'\n{"=" * 60}')
print('OPTIMIZING ENSEMBLE WEIGHTS')
print(f'{"=" * 60}')

def optimize_weights(oof_dict, y_true, valid_mask):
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

new_ensemble_config = {}

for gender, train_df in [('M', m_train), ('W', w_train)]:
    gl = 'mens' if gender == 'M' else 'womens'
    valid = ~np.isnan(tuned_oof[gender][list(tuned_oof[gender].keys())[0]])
    y = train_df['RESULT'].values

    weights = optimize_weights(tuned_oof[gender], y, valid)

    oof_matrix = np.column_stack([tuned_oof[gender][n][valid] for n in tuned_oof[gender]])
    w_arr = np.array([weights[n] for n in tuned_oof[gender]])
    blend = np.clip(oof_matrix @ w_arr, 0.025, 0.975)
    ens_brier = brier_score_loss(y[valid], blend)
    ens_auc = roc_auc_score(y[valid], blend)
    ens_ll = log_loss(y[valid], blend)

    new_ensemble_config[f'{gl}_weights'] = weights
    new_ensemble_config[f'{gl}_brier'] = ens_brier

    old_ens_brier = old_ensemble[f'{gl}_brier']
    delta = ens_brier - old_ens_brier
    arrow = "improved" if delta < 0 else "worse"
    label = "Men's" if gender == 'M' else "Women's"
    print(f'\n{label} Ensemble: Brier={ens_brier:.5f} (was {old_ens_brier:.5f}, {arrow} by {abs(delta):.5f})')
    for n, w in sorted(weights.items(), key=lambda x: -x[1]):
        if w > 0.01:
            print(f'  {n}: {w:.4f}')

# ── Train final models on all data ──
print(f'\n{"=" * 60}')
print('TRAINING FINAL MODELS ON ALL DATA')
print(f'{"=" * 60}')

from sklearn.base import clone
final_models = {'M': {}, 'W': {}}

for gender, train_df, feat_cols in [('M', m_train, m_feature_cols), ('W', w_train, w_feature_cols)]:
    gl = 'mens' if gender == 'M' else 'womens'
    X_all = train_df[feat_cols].fillna(0)
    y_all = train_df['RESULT']

    for name in objective_factories:
        best_model = build_model(name, best_params_all[gender][name])
        m = clone(best_model)
        m.fit(X_all, y_all)
        final_models[gender][name] = m
        with open(os.path.join(MODELS_DIR, f'{gl}_{name}_tuned.pkl'), 'wb') as f:
            pickle.dump(m, f)

    print(f'{gl.title()}: all 6 tuned models saved')

# ── Generate predictions ──
print(f'\n{"=" * 60}')
print('GENERATING PREDICTIONS')
print(f'{"=" * 60}')

CLIP_LO, CLIP_HI = 0.025, 0.975

pred_data = {}
for key in ['pred_stage1_mens', 'pred_stage1_womens', 'pred_stage2_mens', 'pred_stage2_womens']:
    pred_data[key] = pd.read_parquet(os.path.join(DATA_DIR, f'{key}.parquet'))

def predict_ensemble(pred_df, models_dict, weights, feat_cols):
    X = pred_df[feat_cols].fillna(0)
    model_preds = {}
    for name, model in models_dict.items():
        try:
            model_preds[name] = model.predict_proba(X)[:, 1]
        except:
            model_preds[name] = np.full(len(X), 0.5)
    total_w = sum(weights.values())
    ensemble = sum(weights[n] * model_preds[n] for n in weights) / total_w
    return np.clip(ensemble, CLIP_LO, CLIP_HI)

preds = {}
for stage, gender, key, mdls, wts, fcols in [
    (1, 'M', 'pred_stage1_mens',   final_models['M'], new_ensemble_config['mens_weights'], m_feature_cols),
    (1, 'W', 'pred_stage1_womens', final_models['W'], new_ensemble_config['womens_weights'], w_feature_cols),
    (2, 'M', 'pred_stage2_mens',   final_models['M'], new_ensemble_config['mens_weights'], m_feature_cols),
    (2, 'W', 'pred_stage2_womens', final_models['W'], new_ensemble_config['womens_weights'], w_feature_cols),
]:
    preds[key] = predict_ensemble(pred_data[key], mdls, wts, fcols)
    p = preds[key]
    print(f'S{stage} {gender}: range=[{p.min():.4f}, {p.max():.4f}], mean={p.mean():.4f}')

# Build submission
def build_submission(m_pred_df, m_preds, w_pred_df, w_preds):
    m = m_pred_df[['ID']].copy(); m['PRED'] = m_preds
    w = w_pred_df[['ID']].copy(); w['PRED'] = w_preds
    return pd.concat([m, w], ignore_index=True)[['ID', 'PRED']]

sub1 = build_submission(pred_data['pred_stage1_mens'], preds['pred_stage1_mens'],
                         pred_data['pred_stage1_womens'], preds['pred_stage1_womens'])
sub2 = build_submission(pred_data['pred_stage2_mens'], preds['pred_stage2_mens'],
                         pred_data['pred_stage2_womens'], preds['pred_stage2_womens'])

# Validate
for name, sub in [('Stage 1', sub1), ('Stage 2', sub2)]:
    assert list(sub.columns) == ['ID', 'PRED']
    assert sub['ID'].duplicated().sum() == 0
    assert sub['PRED'].between(0, 1).all()
    assert sub['PRED'].isna().sum() == 0
    print(f'{name}: {len(sub)} rows -- VALID')

s1_path = os.path.join(SUB_DIR, 'submission_stage1_tuned.csv')
s2_path = os.path.join(SUB_DIR, 'submission_stage2_tuned.csv')
sub1.to_csv(s1_path, index=False)
sub2.to_csv(s2_path, index=False)

# ── Save all configs ──
with open(os.path.join(MODELS_DIR, 'ensemble_config_tuned.json'), 'w') as f:
    json.dump(new_ensemble_config, f, indent=2, default=float)
with open(os.path.join(MODELS_DIR, 'best_params_tuned.json'), 'w') as f:
    json.dump(best_params_all, f, indent=2, default=str)

tuned_exp = {}
for gender in ['M', 'W']:
    tuned_exp[gender] = {n: {'brier': float(r['brier']), 'logloss': float(r['logloss']),
                              'auc': float(r['auc'])} for n, r in tuned_results[gender].items()}
with open(os.path.join(DATA_DIR, 'experiment_results_tuned.json'), 'w') as f:
    json.dump(tuned_exp, f, indent=2)

# ── Final comparison ──
elapsed = time.time() - total_start
print(f'\n{"=" * 60}')
print(f'COMPARISON: OLD vs TUNED (total time: {elapsed/60:.1f} min)')
print(f'{"=" * 60}')

for gender in ['M', 'W']:
    gl = "Men's" if gender == 'M' else "Women's"
    wt_key = 'mens' if gender == 'M' else 'womens'
    print(f'\n--- {gl} ---')
    print(f'{"Model":<20} {"Old Brier":>12} {"Tuned Brier":>12} {"Delta":>10}')
    print('-' * 56)
    for name in sorted(tuned_results[gender], key=lambda k: tuned_results[gender][k]['brier']):
        old_b = old_results[gender][name]['brier']
        new_b = tuned_results[gender][name]['brier']
        d = new_b - old_b
        mark = '+' if d > 0 else ''
        print(f'{name:<20} {old_b:>12.5f} {new_b:>12.5f} {mark}{d:>9.5f}')
    old_e = old_ensemble[f'{wt_key}_brier']
    new_e = new_ensemble_config[f'{wt_key}_brier']
    d = new_e - old_e
    mark = '+' if d > 0 else ''
    print(f'{"ENSEMBLE":<20} {old_e:>12.5f} {new_e:>12.5f} {mark}{d:>9.5f}')

print(f'\nTuned submissions saved to:')
print(f'  {s1_path}')
print(f'  {s2_path}')
print('Done.')
