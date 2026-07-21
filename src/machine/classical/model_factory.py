from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
# Usar imblearn.pipeline para poder integrar oversampling dentro de la validación cruzada
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler

def get_pipeline(classifier_name: str, n_jobs: int = 1):
    """
    Construye y devuelve el pipeline apropiado para el clasificador solicitado.
    """
    if classifier_name == "random_forest":
        return Pipeline([
            ("classifier", RandomForestClassifier(random_state=42, n_jobs=1))
        ])
        
    elif classifier_name == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(class_weight="balanced", random_state=42))
        ])
        
    elif classifier_name == "decision_tree":
        return Pipeline([
            ("classifier", DecisionTreeClassifier(class_weight="balanced", random_state=42))
        ])
        
    elif classifier_name == "mlp":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("sampler", RandomOverSampler(random_state=42)),
            ("classifier", MLPClassifier(
                solver="adam",
                max_iter=400,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=42
            ))
        ])
    else:
        raise ValueError(f"Clasificador no soportado: {classifier_name}")
