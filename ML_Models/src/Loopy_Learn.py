##
from sklearn.utils import resample
from xgboost import XGBRegressor
from scipy.stats import norm
## Uncertainty  for XGBoost ##

## True boostrap or different seeds? Combine both
def active_loop(X_feat_dev, y_dev, groups_dev, best_params):
    def boot_strap(X_feat_dev, y_dev, groups_dev, best_params):
        bootstrap_models = []
        unique_parents = np.unique(groups_dev)
        
        for seed in range(30):
    
            boot_parents = resample(unique_parents, replace=True, random_state=seed)
            
            boot_mask = np.isin(groups_dev, boot_parents)
            X_train = X_feat_dev[boot_mask]
            y_train = y_dev[boot_mask]
            
            model = XGBRegressor(**best_params, random_state=seed)
            model.fit(X_train, y_train)
            
            bootstrap_models.append(model)
    
        return bootstrap_models
        
    def predict_uncertainty(bootstrap_models, X_pool):
        all_predictions = np.array([model.predict(X_pool) for model in bootstrap_models])
        mean_pred = all_predictions.mean(axis=0)
        uncertainty = all_predictions.std(axis=0)
        
        return mean_pred, uncertainty # mu, # sigma

    def Uncertain_Samp(uncertainty,n=10): #highest uncertainty
         top_idx = np.argsort(uncertainty)[::-1][:n]
        return top_idx
    def greedy(mean_pred,n=10):
        lowest_labeled = np.argsort(mean_pred)[:n]
        return lowest_labeled
    def expected_improvement(mean_pred, uncertainty, y_dev, n=10):
        best_bde = y_dev.min()
        Z = (best_bde - mean_pred) / (uncertainty + 1e-9) # how much better could this molecule be than our current best/ uncertainty
        ei = (best_bde - mean_pred) * norm.cdf(Z) + uncertainty * norm.pdf(Z) #probability of improvement, how much certainty contributes
        top_idx = np.argsort(ei)[::-1][:n]
        return top_idx

    def query_by_committee(bootstrap_models, X_pool, n=10): # uncertainty across all models
        all_predictions = np.array([model.predict(X_pool) for model in bootstrap_models])
        disagreement = all_predictions.std(axis=0)
        top_idx = np.argsort(disagreement)[::-1][:n]
        return top_idx

    def bald(bootstrap_models, X_pool, n=10):
        all_predictions = np.array([model.predict(X_pool) for model in bootstrap_models])
        
        # entropy of the mean prediction
        mean_pred = all_predictions.mean(axis=0)
        total_uncertainty = all_predictions.std(axis=0)
        
        # average entropy of individual model predictions
        individual_uncertainty = np.array([all_predictions[i].std(axis=0) for i in range(len(bootstrap_models))])
        avg_individual = individual_uncertainty.mean(axis=0)
        
        # BALD score = total uncertainty - average individual uncertainty
        bald_score = total_uncertainty - avg_individual
        
        top_idx = np.argsort(bald_score)[::-1][:n]
        return top_idx
            
        