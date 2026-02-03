from catboost import CatBoostClassifier
from evaluation.validation import cross_validate

def catboost_factory():
    return CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=42,
        verbose=False
    )