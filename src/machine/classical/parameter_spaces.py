import numpy as np

def get_parameter_space(classifier_name: str):
    """
    Retorna el diccionario (o lista de diccionarios) de hiperparámetros
    para el clasificador indicado.
    """
    if classifier_name == "random_forest":
        return {
            "classifier__n_estimators": [100, 200, 300, 500],
            "classifier__max_depth": [None, 5, 10, 20, 30],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", "log2", 0.5],
            "classifier__bootstrap": [True, False],
            "classifier__class_weight": ["balanced", "balanced_subsample"]
        }
        
    elif classifier_name == "svm":
        return [
            {
                "classifier__kernel": ["linear"],
                "classifier__C": np.logspace(-2, 3, 6)  # 0.01 a 1000
            },
            {
                "classifier__kernel": ["rbf"],
                "classifier__C": np.logspace(-2, 3, 6),
                "classifier__gamma": ["scale", "auto"] + list(np.logspace(-5, -1, 5))
            }
        ]
        
    elif classifier_name == "decision_tree":
        return {
            "classifier__criterion": ["gini", "entropy", "log_loss"],
            "classifier__max_depth": [None, 3, 5, 10, 20, 30],
            "classifier__min_samples_split": [2, 5, 10, 20],
            "classifier__min_samples_leaf": [1, 2, 4, 8],
            "classifier__max_features": [None, "sqrt", "log2"],
            "classifier__splitter": ["best", "random"]
        }
        
    elif classifier_name == "mlp":
        return {
            "classifier__hidden_layer_sizes": [
                (64,), (128,), (128, 64), (256, 128)
            ],
            "classifier__activation": ["relu", "tanh"],
            "classifier__alpha": np.logspace(-5, -1, 5),
            "classifier__learning_rate_init": np.logspace(-4, -2, 3),
            "classifier__batch_size": [16, 32, 64],
            "classifier__learning_rate": ["constant", "adaptive"]
        }
    else:
        raise ValueError(f"Clasificador no soportado: {classifier_name}")
