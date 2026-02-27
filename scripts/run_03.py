import pandas as pd
import numpy as np
import json, os, pickle, warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
SUB_DIR = os.path.join(PROJECT_ROOT, 'submissions')
os.makedirs(SUB_DIR, exist_ok=True)

with open(os.path.join(MODELS_DIR, 'ensemble_config.json')) as f:
    ensemble_config = json.load(f)
with open(os.path.join(DATA_DIR, 'feature_cols.json')) as f:
    feature_cols = json.load(f)
with open(os.path.join(DATA_DIR, 'experiment_results.json')) as f:
    experiment_results = json.load(f)

m_weights = ensemble_config['mens_weights']
w_weights = ensemble_config['womens_weights']
m_feature_cols = feature_cols['mens']
w_feature_cols = feature_cols['womens']
model_names = list(m_weights.keys())

# Load all trained models
final_models = {'M': {}, 'W': {}}
for name in model_names:
    for gender, gl in [('M', 'mens'), ('W', 'womens')]:
        with open(os.path.join(MODELS_DIR, f'{gl}_{name}.pkl'), 'rb') as f:
            final_models[gender][name] = pickle.load(f)

# Load prediction features
pred_data = {}
for key in ['pred_stage1_mens', 'pred_stage1_womens', 'pred_stage2_mens', 'pred_stage2_womens']:
    pred_data[key] = pd.read_parquet(os.path.join(DATA_DIR, f'{key}.parquet'))

print(f'Models: {model_names}')
for k, v in pred_data.items():
    print(f'  {k}: {v.shape}')

CLIP_LO, CLIP_HI = 0.025, 0.975

def predict_ensemble(pred_df, models_dict, weights, feat_cols):
    """Generate weighted ensemble predictions."""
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

preds = {}
model_preds_all = {}

for stage, gender, key, mdls, wts, fcols in [
    (1, 'M', 'pred_stage1_mens',   final_models['M'], m_weights, m_feature_cols),
    (1, 'W', 'pred_stage1_womens', final_models['W'], w_weights, w_feature_cols),
    (2, 'M', 'pred_stage2_mens',   final_models['M'], m_weights, m_feature_cols),
    (2, 'W', 'pred_stage2_womens', final_models['W'], w_weights, w_feature_cols),
]:
    p, mp = predict_ensemble(pred_data[key], mdls, wts, fcols)
    preds[key] = p
    model_preds_all[key] = mp
    print(f'S{stage} {gender}: range=[{p.min():.4f}, {p.max():.4f}], mean={p.mean():.4f}')

import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, key, title in [
    (axes[0,0], 'pred_stage1_mens',   'Stage 1 - Men'),
    (axes[0,1], 'pred_stage1_womens', 'Stage 1 - Women'),
    (axes[1,0], 'pred_stage2_mens',   'Stage 2 - Men'),
    (axes[1,1], 'pred_stage2_womens', 'Stage 2 - Women'),
]:
    ax.hist(preds[key], bins=50, edgecolor='black', alpha=0.7)
    ax.set_title(title); ax.set_xlabel('P(Team1 wins)'); ax.axvline(0.5, color='red', ls='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(SUB_DIR, 'prediction_distributions.png'), dpi=150)
plt.show()

def build_submission(mens_pred_df, mens_preds, womens_pred_df, womens_preds):
    """Combine Men's and Women's predictions into a single submission."""
    m = mens_pred_df[['ID']].copy()
    m['PRED'] = mens_preds
    w = womens_pred_df[['ID']].copy()
    w['PRED'] = womens_preds
    sub = pd.concat([m, w], ignore_index=True)
    return sub[['ID', 'PRED']]

sub1 = build_submission(
    pred_data['pred_stage1_mens'], preds['pred_stage1_mens'],
    pred_data['pred_stage1_womens'], preds['pred_stage1_womens'])
sub2 = build_submission(
    pred_data['pred_stage2_mens'], preds['pred_stage2_mens'],
    pred_data['pred_stage2_womens'], preds['pred_stage2_womens'])

# Validate
for name, sub in [('Stage 1', sub1), ('Stage 2', sub2)]:
    assert list(sub.columns) == ['ID', 'PRED'], f'{name}: wrong columns'
    assert sub['ID'].duplicated().sum() == 0, f'{name}: duplicate IDs'
    assert sub['PRED'].between(0, 1).all(), f'{name}: out of range'
    assert sub['PRED'].isna().sum() == 0, f'{name}: NaN values'
    print(f'{name}: {len(sub)} rows, range=[{sub["PRED"].min():.4f}, {sub["PRED"].max():.4f}] -- VALID')

# Save
s1_path = os.path.join(SUB_DIR, 'submission_stage1.csv')
s2_path = os.path.join(SUB_DIR, 'submission_stage2.csv')
sub1.to_csv(s1_path, index=False)
sub2.to_csv(s2_path, index=False)
print(f'\nSaved: {s1_path}')
print(f'Saved: {s2_path}')

for name in model_names:
    m_p = np.clip(model_preds_all['pred_stage1_mens'][name], CLIP_LO, CLIP_HI)
    w_p = np.clip(model_preds_all['pred_stage1_womens'][name], CLIP_LO, CLIP_HI)
    sub = build_submission(pred_data['pred_stage1_mens'], m_p,
                           pred_data['pred_stage1_womens'], w_p)
    path = os.path.join(SUB_DIR, f'submission_stage1_{name}.csv')
    sub.to_csv(path, index=False)
    print(f'  {name}: {path}')

print('=' * 60)
print('MARCH MACHINE LEARNING MANIA 2026 - FINAL SUMMARY')
print('=' * 60)

for gender in ['M', 'W']:
    gl = "Men's" if gender == 'M' else "Women's"
    wt_key = 'mens' if gender == 'M' else 'womens'
    print(f'\n--- {gl} ---')
    for name in sorted(experiment_results[gender], key=lambda k: experiment_results[gender][k]['brier']):
        r = experiment_results[gender][name]
        print(f'  {name:<20} Brier={r["brier"]:.5f}  AUC={r["auc"]:.4f}')
    print(f'  {"Ensemble":<20} Brier={ensemble_config[f"{wt_key}_brier"]:.5f}')
    wt_str = ", ".join(f"{n}:{w:.3f}" for n, w in sorted(ensemble_config[f"{wt_key}_weights"].items(), key=lambda x: -x[1]) if w > 0.01)
    print(f'  Weights: {wt_str}')

print(f'\n--- Submissions ---')
print(f'Stage 1: {s1_path} ({len(sub1)} rows)')
print(f'Stage 2: {s2_path} ({len(sub2)} rows)')
print(f'\nExperiments tracked in: KAGGLE.MMLM_MODELS.march_mania_2026')
print('Upload submission CSVs to Kaggle to score.')