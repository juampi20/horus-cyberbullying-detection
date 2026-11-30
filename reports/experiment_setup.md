# A-08, V-01, V-02: experimental setup, reproducibility and verification

Measured on 2026-11-24. Every number below comes from the JSON files in this folder or from a command listed next to it.

## A-08: model configuration

There was no hyperparameter search. Each model used scikit-learn 1.2.2 or xgboost 2.0.3 defaults, with the overrides listed below. A single seed (42) now drives the split, the 5-fold CV, the models and the A-06 sample. The original notebook used `random_state=1` for the split.

| Model | Configuration | 5-fold OOF (s) | Final fit (s) |
|---|---|---|---|
| Logistic Regression | C=1.0, L2, lbfgs, max_iter=1000 | 8.2 | 0.9 |
| Multinomial Naive Bayes | alpha=1.0, fit_prior=True, trained on TF-IDF weights, not raw counts | 0.8 | 0.4 |
| SVM (linear kernel) | C=1.0, probability=True (Platt scaling) | 224.9 | 735.1 |
| Random Forest | 100 trees, max_depth=None, min_samples_leaf=1, max_features=sqrt | 175.0 | 34.8 |
| Gradient Boosting | 100 trees, learning_rate=0.1, max_depth=3, subsample=1.0 | 36.2 | 27.9 |
| XGBoost | 100 trees, eta=0.3, max_depth=6, tree_method=auto, eval_metric=logloss (read from the trained booster) | 25.5 | 12.9 |
| MLP | layers (150, 100, 50), relu, adam, lr=0.001, alpha=0.0001, max_iter=300, early_stopping=True | 2127.2 | 784.9 |

All models share `TfidfVectorizer()` with default settings, fitted on the training split. The vocabulary has 33,920 terms.

The OOF times ran 5 folds in parallel (`n_jobs=5`). Random Forest and XGBoost also used `n_jobs=-1`.

Environment (`train_models.json`): Python 3.11.14, scikit-learn 1.2.2, xgboost 2.0.3, numpy 1.26.4, pandas 2.0.3. The machine was Windows 11 (build 26200) with an AMD64 Family 25 Model 80 processor and 12 logical CPUs, and no GPU was used.

## V-01: reproducibility

| Requirement | Current state |
|---|---|
| Tag or commit for the thesis | None yet. The planned tag is `tesis-v1.0`, created once the corrections are committed. |
| Dependency lock | `requirements.lock`, `backend/requirements.lock` and `frontend/requirements.lock` hold every transitive dependency (`make lock`, `uv pip compile --universal`). CI, the Dockerfiles and `make init_env` install from them. `pyarrow==19.0.1` is pinned because `pyarrow>=20` needs numpy 2 and streamlit 1.35 needs numpy below 2. |
| Dataset hash | SHA-256 `a32acca3bd959c69ab93d3e15d0eda78280f04c285d234965ac27cd9ec905940` (README and `audit_provenance.json`) |
| Seeds | 42 everywhere (`scripts/common.py`) |
| Hardware | See A-08 |
| Single regeneration command | `make thesis-tables`. It runs `make normalize` (executes `notebooks/00_normalize.ipynb` with `HORUS_RENORMALIZE=1`), then `audit_provenance.py`, `train_models.py`, `evaluate_consensus.py` and `eda_ablation.py`. Because `data/raw/` is not redistributed, a fresh clone runs `make thesis-tables-processed` instead: the same last three scripts, which read only the committed `data/processed/cyberbullying_preprocessed.csv`. The per-model cache of `a02` is excluded from git, so a fresh clone retrains every model. |

Check of `make normalize` against the committed `data/processed/cyberbullying_preprocessed.csv`: all 80,974 rows match in `label` and `text_preprocessed`. 697 values of the original `text` column differ, and the difference is whitespace only (zero differences after collapsing spaces). These are the same 697 rows noted in A-01. The committed file was left unchanged.

## V-02: verification evidence

### Tests and coverage

| Suite | Tests | Result | Coverage of application code |
|---|---|---|---|
| Backend (`backend/tests`) | 112 | 112 passed | 99% of `backend/app` (485 statements, 5 missed). `app/services/consensus.py` is at 100%. |
| Frontend (`frontend/tests`) | 37 | 37 passed | 61% of the app modules (249 statements, 98 missed). `streamlit_app.py` is at 41%. |

Both suites ran in fresh Python 3.11 environments installed only from the lock files. The frontend percentage counts `api.py`, `constants.py`, `presentation.py` and `streamlit_app.py`, not the test files. It fell from 67% because the consensus module and its 25 tests moved to the backend.

The last three CI runs on `main` passed:

| Date | Commit | Run |
|---|---|---|
| 2026-10-03 | 8b1550b | https://github.com/juampi20/horus-cyberbullying-detection/actions/runs/37081699950 |
| 2026-09-25 | 54792bb | https://github.com/juampi20/horus-cyberbullying-detection/actions/runs/36192979491 |
| 2026-09-06 | f2b3fc3 | https://github.com/juampi20/horus-cyberbullying-detection/actions/runs/34052482907 |

### Latency per endpoint

The measurement ran in-process with FastAPI's `TestClient`, sending 200 test-set texts per endpoint after 10 warm-up requests (`measure_latency.json`). Translation was replaced by an identity function, so these figures cover normalization and inference only. A production request also waits on the translation provider.

| Endpoint | p50 (ms) | p95 (ms) |
|---|---|---|
| GET /healthcheck | 2.34 | 2.98 |
| GET /info | 2.55 | 3.05 |
| POST /predict (random_forest) | 44.36 | 47.40 |
| POST /predict (logistic_regression) | 10.94 | 12.34 |
| POST /predict (neural_network) | 11.19 | 12.87 |
| POST /compare (7 models and consensus) | 99.13 | 105.66 |

All 1,200 requests (6 endpoints, 200 each) returned 200.

### Findings and how this branch resolves them

- The frontend image used `python:3.9-slim`, which reached end of life in October 2025. It now uses `python:3.11-slim`, the same version as the backend and CI.
- `streamlit-extras==0.4.3` was listed but never imported. It was removed.
- The consensus rule lived in `frontend/consensus.py`, so the API never returned the product verdict. It now lives in `backend/app/services/consensus.py`. `/compare` returns a `consensus` object with `verdict`, `weighted_share`, `agreement_pct`, `margin`, `weights` and `weight_source`. That object is `null` when the metrics file is missing, and the per-model votes are still returned.
- The weights came from the test-set F1 (A-03 leakage). They now come from `F1_OOF`, which `/info` also exposes as `f1_oof`. Every model with metrics sets the scale, and only the models that answered vote.
- `frontend/constants.py` keeps a copy of the margin and the amplification for the static help panel. The backend alone decides the verdict.

### Still missing for V-02

The guide also asks for functional and non-functional requirements, component and sequence diagrams, and a requirement, test case and result matrix. None of those can be measured. They have to be written in the thesis.
