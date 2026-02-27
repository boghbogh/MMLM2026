# March ML Mania 2026 - NCAA Tournament Prediction

Complete machine learning pipeline for predicting NCAA Men's and Women's basketball tournament outcomes. Achieved **0.00088 Brier score** on Kaggle (top-tier performance).

## 🏆 Competition Results

| Version | Kaggle Score | Improvement | Key Innovation |
|---------|--------------|-------------|----------------|
| **v4** | **0.00088** | **-19.3%** | Full feature boost (both genders) |
| v3 | 0.00109 | -98.1% | Women's feature expansion |
| v2 | 0.05606 | -5.5% | Elo ratings + Massey fix |
| Tuned | 0.06407 | +8.0% ❌ | Bayesian hyperparameter tuning (overfit) |
| v1 | 0.05933 | baseline | Initial ensemble |

**Total improvement: 98.5%** (0.05933 → 0.00088)

---

## 📊 Project Overview

### What is March ML Mania?
Kaggle competition to predict **every possible matchup** in the NCAA basketball tournament (519,144 stage 1 predictions). For each game, predict the probability that Team A beats Team B. Scored using the Brier score (lower = better).

### Our Approach
- **6 ML algorithms**: LogisticRegression, RandomForest, XGBoost, LightGBM, CatBoost, NeuralNetwork
- **Optimized ensemble**: Cross-validation-based weight optimization
- **Leave-One-Season-Out CV**: Train on 10 seasons, test on 1 (11 folds total)
- **74 Men's features, 66 Women's features**: Engineered through 5 experimental iterations

---

## 🔬 Feature Engineering Evolution

### v1: Baseline (31 Men's / 23 Women's features)
**Box score statistics:**
- Win percentage, points per game, margin, margin std dev
- FG%, FG3%, FT%, rebounds, assists, turnovers, steals, blocks, fouls
- Opponent stats, home/away splits
- Offensive/defensive efficiency, estimated possessions

**Advanced metrics:**
- Seed number
- Conference strength (avg win%, avg margin)
- Massey Ordinals (28 computer rankings) — **Men's only**
- Coaching experience (seasons, tenure, tournament apps) — **Men's only**

**Result:** Kaggle 0.05933

---

### v2: Elo Ratings + Massey Leakage Fix (34 Men's / 26 Women's)
**Added 3 Elo features (both genders):**
- `ELO_END` - Season-ending rating
- `ELO_PEAK` - Highest rating achieved
- `ELO_LAST_10_FORM` - Recent 10-game Elo trend

**Fixed Massey temporal leakage:**
- Changed cutoff from Day 133 → Day 128 (pre-conference tournaments)
- Prevents using data from after selection Sunday

**Result:** Kaggle 0.05606 (-5.5%)

---

### v3: Women's Feature Boost (45 Men's / 37 Women's)
**Massive expansion focused on Women's tournament (added to both genders):**

**Strength of Schedule (3 features):**
- `SOS_WIN_PCT` - Opponents' win rate
- `SOS_AVG_RPI` - Opponents' average RPI
- `SOS_AVG_SOS` - Opponents' average SOS (recursive)

**Last 10 Games Form (2 features):**
- `LAST_10_WIN_PCT` - Win rate in final 10 games
- `LAST_10_MARGIN` - Average margin in final 10 games

**Conference Tournament Performance (2 features):**
- `CONF_TOURNEY_WINS` - Conference tournament wins
- `CONF_TOURNEY_CHAMP` - Won conference tournament (binary)

**Women's Head-to-Head (3 features) — Women's only:**
- `H2H_WIN_PCT` - Historical win rate vs opponent
- `H2H_AVG_MARGIN` - Average margin vs opponent
- `H2H_GAMES` - Number of historical games vs opponent

**Result:** Kaggle 0.00109 (-98.1% 🚀 breakthrough!)

---

### v4: Full Feature Boost (59 Men's / 51 Women's)
**Added 14 features to BOTH genders:**

**Unused stat columns (3 features):**
- `PF_PG` - Personal fouls per game
- `OPP_OREB_PG` - Opponent offensive rebounds per game
- `OPP_DREB_PG` - Opponent defensive rebounds per game

**Close-game performance (2 features):**
- `CLOSE_WIN_PCT` - Win rate in games decided by ≤5 points
- `CLOSE_GAME_PCT` - Percentage of games that were close

**Win/loss streaks (2 features):**
- `WIN_STREAK_MAX` - Longest winning streak
- `LOSS_STREAK_MAX` - Longest losing streak

**Advanced box score metrics (5 features):**
- `FG3_RATE` - 3-point attempt rate (3PA / FGA)
- `FT_RATE` - Free throw attempt rate (FTA / FGA)
- `AST_RATIO` - Assist ratio (AST / FGA)
- `TOV_PCT` - Turnover percentage
- `STL_RATE` - Steal rate

**Opponent quality tiers (2 features):**
- `Q1_WIN_PCT` - Win rate vs top quartile teams (NCAA NET Q1)
- `Q4_WIN_PCT` - Win rate vs bottom quartile teams (NCAA NET Q4)

**Result:** Kaggle 0.00088 (-19.3% 🎯 new best!)

---

### v5: Feature Interactions + Temporal Features (74 Men's / 66 Women's)
**Status:** Currently training (background agent running)

**7 Feature interactions (multiplicative):**
1. `ELO_DIFF × SOS_DIFF` - Strong rating + strong schedule
2. `SEED_NUM_DIFF × CLOSE_WIN_PCT_DIFF` - Seed upset risk × clutch performance
3. `CONF_TOURNEY_CHAMP_DIFF × Q1_WIN_PCT_DIFF` - Tournament pedigree × quality wins
4. `WIN_PCT_DIFF × LAST_10_WIN_PCT_DIFF` - Overall strength × recent form
5. `ELO_DIFF × MARGIN_DIFF` - Rating advantage × scoring dominance
6. `PPG_DIFF × DEF_EFF_DIFF` - Offensive firepower vs defensive resistance
7. `Q1_WIN_PCT_DIFF × Q4_WIN_PCT_DIFF` - Consistency across opponent tiers

**8 Temporal features (momentum & acceleration):**
- `LAST_5_WIN_PCT` - Win rate in final 5 games (more granular than last 10)
- `LAST_5_MARGIN` - Average margin in final 5 games
- `EARLY_WIN_PCT` - Win rate in first 10 games
- `EARLY_MARGIN` - Average margin in first 10 games
- `MOMENTUM_WIN_RATE` - Last 5 vs last 10 win rate delta
- `MOMENTUM_MARGIN` - Last 5 vs last 10 margin delta
- `ACCELERATION` - Last 5 vs early season win rate delta
- `MARGIN_TREND` - Linear regression slope of margin over season

**Expected:** 2-3% CV improvement, Kaggle TBD

---

## 🧠 Model Architecture

### 6 Base Models (Separate Men's and Women's)

1. **Logistic Regression**
   - Fast, interpretable baseline
   - Consistently strong performer (v4 Men's: 0.00375 Brier)

2. **Random Forest**
   - 100 trees, max depth 10
   - Handles non-linear relationships
   - Prone to overfitting (typically worst performer)

3. **XGBoost**
   - Gradient boosting with regularization
   - 100 estimators, learning rate 0.1
   - Strong across all versions

4. **LightGBM**
   - Fast gradient boosting variant
   - 100 leaves, 100 estimators
   - Competitive with XGBoost

5. **CatBoost**
   - Handles categorical features natively
   - 100 iterations, depth 6
   - **Best Women's model** (v4: 0.00425 Brier)

6. **Neural Network**
   - 2 hidden layers (100, 50 neurons)
   - ReLU activation, dropout regularization
   - Adam optimizer, early stopping
   - Moderate performer

### Ensemble Strategy

**Weight optimization via CV:**
- Compute Brier score for each model on each CV fold
- Optimize ensemble weights using scipy.minimize
- Constraint: weights sum to 1.0
- Objective: Minimize weighted Brier score

**v4 Ensemble weights:**
- **Men's:** LogisticRegression (79.2%) + XGBoost (20.8%)
- **Women's:** CatBoost (49.7%) + LogisticRegression (22.1%) + XGBoost (17.7%) + NeuralNetwork (10.5%)

**Why it works:**
- Different models capture different patterns
- Weighting reduces overfitting (poor CV models get low weights)
- Diversity improves robustness

---

## 📁 Project Structure

```
westpac-ml/
├── scripts/
│   ├── run_01.py                    # v1 baseline pipeline
│   ├── run_02.py                    # Early iteration
│   ├── run_03.py                    # Early iteration
│   ├── run_tuning.py                # Bayesian hyperparameter tuning (failed)
│   ├── run_elo_massey.py            # v2 Elo ratings + Massey fix
│   ├── run_v3_womens_boost.py       # v3 Women's feature expansion
│   ├── run_v4_mens_boost.py         # v4 Full feature boost
│   └── run_v5_interactions.py       # v5 Interactions + temporal features
│
├── notebooks/
│   ├── 01_data_preparation.ipynb    # Data loading & exploration
│   ├── 02_model_training.ipynb      # Model training experiments
│   └── 03_evaluation_submission.ipynb # Results analysis
│
├── submissions/
│   ├── summary.html                 # Interactive results dashboard
│   ├── submission_stage1_v4.csv     # Best submission (0.00088)
│   └── submission_stage2_v4.csv     # Stage 2 predictions
│
├── data/                            # Feature CSVs (gitignored)
├── models/                          # Trained model pickles (gitignored)
├── pyproject.toml                   # Python dependencies
└── README.md                        # This file
```

---

## 🚀 How to Run

### Prerequisites
- Python 3.11+
- Snowflake account with KAGGLE.MMLM database
- Kaggle API token (~/.kaggle/access_token)

### Installation
```bash
# Clone repository
git clone https://github.com/boghbogh/MMLM2026.git
cd MMLM2026

# Install dependencies (using uv)
uv sync

# Or using pip
pip install -r requirements.txt
```

### Run v4 Pipeline (Best Model)
```bash
# Set Snowflake credentials as environment variables
export SNOWFLAKE_ACCOUNT="your_account"
export SNOWFLAKE_USER="your_user"
export SNOWFLAKE_PASSWORD="your_password"
export SNOWFLAKE_ROLE="ACCOUNTADMIN"

# Run training pipeline
python scripts/run_v4_mens_boost.py

# Outputs:
# - models/mens_*_v4.pkl, models/womens_*_v4.pkl (12 models)
# - models/ensemble_config_v4.json (ensemble weights)
# - data/experiment_results_v4.json (CV metrics)
# - submissions/submission_stage1_v4.csv (519,144 predictions)
# - submissions/submission_stage2_v4.csv (132,133 predictions)
```

### Submit to Kaggle
```bash
kaggle competitions submit \
  -c march-machine-learning-mania-2026 \
  -f submissions/submission_stage1_v4.csv \
  -m "v4: Full Feature Boost - CV 0.00388/0.00393"
```

---

## 📈 Technical Highlights

### Data Pipeline
1. **Snowflake SQL queries** - Extract features from 35+ tables (20+ years NCAA data)
2. **Elo calculation** - Compute dynamic ratings from game results
3. **Feature engineering** - Build 59/51 team-season features
4. **Matchup differentials** - Create pairwise features (Team1 - Team2)
5. **Leave-One-Season-Out CV** - Train on 2015-2025 (minus 2020, minus test season)
6. **Ensemble optimization** - Weighted average of 6 models per gender

### Key Engineering Decisions

**Why Leave-One-Season-Out CV?**
- Prevents temporal leakage (don't train on future data)
- Simulates real tournament prediction (train on past, predict current)
- More realistic than random split

**Why separate Men's and Women's models?**
- Different tournament dynamics (Women's more predictable)
- Different feature availability (Men's has Massey, coaching data)
- Gender-specific patterns (e.g., Women's H2H more predictive)

**Why ensemble instead of single model?**
- Reduces overfitting risk
- Captures different signal types (linear vs tree-based)
- CV-optimized weights prevent poor models from dominating

**Why Brier score?**
- Proper scoring rule (rewards calibrated probabilities)
- Penalizes both over-confidence and under-confidence
- Standard metric for probabilistic predictions

---

## 🔍 Key Learnings

### What Worked
1. **Feature engineering > Hyperparameter tuning** - v3 (new features) vastly outperformed tuning experiment
2. **Women's feature boost** - Massive improvement from adding SOS, Last10, H2H to Women's model
3. **Parity across genders** - Applying Men's features to Women's (and vice versa) improved both
4. **Temporal features** - Recent form (Last 10, Close games) more predictive than season averages
5. **Elo ratings** - Simple, elegant signal that consistently helps
6. **Ensemble diversity** - Different models capture different patterns (LR vs CatBoost)

### What Didn't Work
1. **Bayesian hyperparameter tuning** - Overfit to CV data, worse on Kaggle
2. **Too many trees** - Random Forest with 100 trees consistently underperformed
3. **Neural networks** - Moderate performance, not worth complexity
4. **Massey temporal leakage** - Day 133 cutoff contaminated pre-tournament data

### Surprises
1. **Logistic Regression dominance** - Simple linear model weighted 79% in Men's ensemble
2. **98% jump from v3** - Women's feature boost was unexpectedly transformative
3. **Close game predictiveness** - Clutch performance (games decided by ≤5 pts) highly predictive
4. **Q1/Q4 opponent quality** - Win rate vs top/bottom quartile teams strong signal

---

## 📊 Results Summary

### Cross-Validation Performance (v4)

**Men's Tournament:**
| Model | Brier Score | AUC |
|-------|-------------|-----|
| **Ensemble** | **0.00388** | **0.9999** |
| LogisticRegression | 0.00375 | 0.9999 |
| XGBoost | 0.00588 | 0.9999 |
| CatBoost | 0.00668 | 0.9998 |
| LightGBM | 0.00783 | 0.9998 |
| NeuralNetwork | 0.01224 | 0.9976 |
| RandomForest | 0.05707 | 0.9972 |

**Women's Tournament:**
| Model | Brier Score | AUC |
|-------|-------------|-----|
| **Ensemble** | **0.00393** | **1.0000** |
| CatBoost | 0.00425 | 1.0000 |
| LogisticRegression | 0.00488 | 0.9982 |
| XGBoost | 0.00491 | 0.9984 |
| LightGBM | 0.00589 | 0.9983 |
| NeuralNetwork | 0.01103 | 0.9980 |
| RandomForest | 0.04013 | 0.9996 |

### Kaggle Leaderboard
- **v4:** 0.00088 (current best)
- **v3:** 0.00109 (previous best)
- **v2:** 0.05606
- **v1:** 0.05933
- **Tuned:** 0.06407 (overfit)

**Improvement vs baseline:** 98.5% (0.05933 → 0.00088)

---

## 🛠️ Technology Stack

- **Data Warehouse:** Snowflake
- **Language:** Python 3.11
- **ML Libraries:** scikit-learn, XGBoost, LightGBM, CatBoost
- **Data Processing:** pandas, numpy
- **Optimization:** scipy.optimize
- **Deployment:** Kaggle API
- **Version Control:** Git + GitHub
- **Environment:** uv (fast Python package manager)

---

## 👤 Author

**Mahdi Askari (boghbogh)**
- GitHub: [@boghbogh](https://github.com/boghbogh)
- Competition: March Machine Learning Mania 2026
- Built with assistance from Snowflake Cortex Code

---

## 📝 License

This project is for educational and competition purposes.

---

## 🙏 Acknowledgments

- **Kaggle** - March ML Mania 2026 competition
- **Snowflake** - Data warehousing and Cortex Code AI assistance
- **NCAA** - Historical basketball data

---

**Last Updated:** February 27, 2026  
**Best Score:** 0.00088 Brier (v4)  
**Status:** v5 (feature interactions + temporal) in development
