from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class PassthroughTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return X
    
class PassthroughSampler(BaseEstimator):
    def fit_resample(self, X, y): return X, y
    def fit(self, X, y=None): return self

def get_rf_pipeline(descriptor: str):
    """
    Retorna el Pipeline base para Random Forest optimizado segun el descriptor.
    """
    if descriptor == "hu":
        return Pipeline([
            ("sampler", PassthroughSampler()),
            ("classifier", RandomForestClassifier(random_state=42, n_jobs=1))
        ])
    elif descriptor == "hog":
        return Pipeline([
            ("var_thresh", VarianceThreshold()),
            ("selector", SelectKBest(score_func=f_classif)),
            ("sampler", PassthroughSampler()),
            ("classifier", RandomForestClassifier(random_state=42, n_jobs=1))
        ])
    elif descriptor == "lbp":
        return Pipeline([
            ("selector", SelectKBest(score_func=f_classif)),
            ("sampler", PassthroughSampler()),
            ("classifier", RandomForestClassifier(random_state=42, n_jobs=1))
        ])
    else:
        raise ValueError(f"Descriptor {descriptor} no soportado para RF")

def get_rf_param_space(descriptor: str):
    """
    Retorna la lista de diccionarios (espacio de busqueda) para RF asegurando
    que las combinaciones sean validas (no mezcla class_weight y OverSampler).
    """
    rf_params = {
        "classifier__n_estimators": [200, 400, 600, 800, 1000],
        "classifier__criterion": ["gini", "entropy", "log_loss"],
        "classifier__max_depth": [None, 5, 10, 15, 20, 30, 40],
        "classifier__min_samples_split": [2, 5, 10, 15, 20],
        "classifier__min_samples_leaf": [1, 2, 4, 8],
        "classifier__max_features": ["sqrt", "log2", 0.1, 0.25, 0.5],
        "classifier__bootstrap": [True, False]
    }
    
    # max_samples solo cuando bootstrap=True (hay que dividirlos en espacios separados)
    # Por simplicidad y para no explotar el grid, usaremos diccionarios mutables
    # Se debe desdoblar bootstrap=True (permite max_samples) y bootstrap=False (no permite)
    
    base_space_boot = rf_params.copy()
    base_space_boot["classifier__bootstrap"] = [True]
    base_space_boot["classifier__max_samples"] = [None, 0.6, 0.8, 0.9]
    
    base_space_noboot = rf_params.copy()
    base_space_noboot["classifier__bootstrap"] = [False]
    
    # Estrategia A: class_weight
    def build_space(boot, weight=True):
        s = boot.copy()
        if weight:
            s["sampler"] = [PassthroughSampler()]
            s["classifier__class_weight"] = ["balanced", "balanced_subsample"]
        else:
            s["sampler"] = [RandomOverSampler(random_state=42)]
            s["classifier__class_weight"] = [None]
        
        if descriptor == "hog":
            s["selector__k"] = [64, 128, 256, 512, 1024, 2048]
        elif descriptor == "lbp":
            s["selector__k"] = [32, 64, 128, "all"]
            
        return s

    spaces = [
        build_space(base_space_boot, True),
        build_space(base_space_noboot, True),
        build_space(base_space_boot, False),
        build_space(base_space_noboot, False),
    ]
    
    return spaces
