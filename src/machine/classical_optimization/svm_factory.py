from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer, Normalizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class PassthroughTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return X
    
class PassthroughSampler(BaseEstimator):
    def fit_resample(self, X, y): return X, y
    def fit(self, X, y=None): return self

def get_svm_pipeline(descriptor: str):
    """
    Retorna el Pipeline base para SVM optimizado segun el descriptor.
    Se utiliza imblearn.pipeline.Pipeline para soportar samplers.
    """
    if descriptor == "hu":
        # escalador -> sampler -> SVC
        return Pipeline([
            ("scaler", StandardScaler()), # Placeholder, se sobreescribe en grid
            ("sampler", PassthroughSampler()), # Placeholder
            ("classifier", SVC(probability=False, random_state=42))
        ])
    elif descriptor == "hog":
        # VarianceThreshold -> StandardScaler -> PCA -> sampler -> SVC
        return Pipeline([
            ("var_thresh", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("pca", PCA(random_state=42)),
            ("sampler", PassthroughSampler()),
            ("classifier", SVC(probability=False, random_state=42))
        ])
    elif descriptor == "lbp":
        # normalizacion -> StandardScaler -> sampler -> SVC
        return Pipeline([
            ("norm", PassthroughTransformer()), # Placeholder
            ("scaler", StandardScaler()),
            ("sampler", PassthroughSampler()),
            ("classifier", SVC(probability=False, random_state=42))
        ])
    else:
        raise ValueError(f"Descriptor {descriptor} no soportado para SVM")

def get_svm_param_space(descriptor: str, is_quick: bool = False):
    """
    Retorna la lista de diccionarios (espacio de busqueda) para SVM asegurando
    que las combinaciones sean validas (no mezcla class_weight y OverSampler).
    """
    # Parametros base de SVM (log uniform / grid)
    C_dist = np.logspace(-3, 3, 7)
    gamma_dist = ["scale", "auto"] + list(np.logspace(-6, 0, 7))
    
    # Estrategia A: Sin oversampling (class_weight='balanced')
    strat_a = {
        "sampler": [PassthroughSampler()],
        "classifier__class_weight": ["balanced"],
        "classifier__kernel": ["linear", "rbf"],
        "classifier__C": C_dist,
        "classifier__shrinking": [True, False],
        "classifier__tol": [1e-3, 1e-4]
    }
    
    # Estrategia B: Con oversampling (class_weight=None)
    strat_b = {
        "sampler": [RandomOverSampler(random_state=42)],
        "classifier__class_weight": [None],
        "classifier__kernel": ["linear", "rbf"],
        "classifier__C": C_dist,
        "classifier__shrinking": [True, False],
        "classifier__tol": [1e-3, 1e-4]
    }

    space_a = strat_a.copy()
    space_b = strat_b.copy()

    if descriptor == "hu":
        scalers = [StandardScaler(), RobustScaler(), PowerTransformer()]
        space_a["scaler"] = scalers
        space_b["scaler"] = scalers
        
    elif descriptor == "hog":
        # PCA components
        n_comps = [32, 64, 128, 192, 0.90, 0.95, 0.99]
        if is_quick:
            n_comps = [c for c in n_comps if not isinstance(c, int) or c <= 128]
            
        whitens = [True, False]
        space_a["pca__n_components"] = n_comps
        space_a["pca__whiten"] = whitens
        space_b["pca__n_components"] = n_comps
        space_b["pca__whiten"] = whitens
        
    elif descriptor == "lbp":
        norms = [PassthroughTransformer(), Normalizer(norm="l1"), Normalizer(norm="l2")]
        space_a["norm"] = norms
        space_b["norm"] = norms
        
    # En RBF, el gamma aplica. Como GridSearchCV permite combinaciones, se deben separar por kernel
    # si queremos ser muy precisos, pero RandomizedSearchCV funciona bien asi.
    
    return [space_a, space_b]
