import optuna
import numpy as np
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)

def run_tuna(X_feat_dev, y_dev, groups_dev, n):
    def objective(trial):
        params = {
            "n_estimators": # how manyn trees
                trial.suggest_int("n_estimators", 200, 1500),
            "max_depth": # how tall each tree can grow
                trial.suggest_int("max_depth", 3, 8),
            "learning_rate": # how much each trees contributation is shrunk
                trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_weight": # minimum data required to make a new split
                trial.suggest_int("min_child_weight", 1, 10),
            "subsample": # fraction of training data sued per tree
                trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": # fraction of features used per tree
                trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": # minimum gain required to make a split
                trial.suggest_float("gamma", 0.0, 1.0),
            "reg_alpha": #L1 regularization on leaf weights
                trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": # L2 regularization on leaf weights (square weight penalty)
                trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": 73,
            "n_jobs": -1,
            "verbosity": 0
        }
    
    
        fold_maes = []
    
        for train_idx, val_idx in gkf.split(X_feat_dev,y_dev,groups_dev):
            model = XGBRegressor(**params)
    
            X_train = X_feat_dev[train_idx]
            X_val = X_feat_dev[val_idx]
    
            y_train = y_dev[train_idx]
            y_val = y_dev[val_idx]
    
            model.fit(X_train, y_train)
    
            pred = model.predict(X_val)
    
            fold_maes.append(mean_absolute_error(y_val, pred))
    
        return np.mean(fold_maes)
    
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=73, multivariate=True),
        study_name="pfas_xgb_v1",
        storage="sqlite:///tuna_fish.db",
        load_if_exists=True,
    )
    study.optimize(
        objective,
        n_trials=n,
        show_progress_bar=True,
    )
    
    print("Best MAE:   ", study.best_value)
    print("Best params:", study.best_params)
    return study