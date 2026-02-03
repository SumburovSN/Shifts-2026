from typing import Callable, Tuple, List
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def cross_validate(
    model_factory: Callable[[], object],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    cat_features: List[str] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    verbose: bool = True
) -> Tuple[float, float, List[float]]:
    """
    Stratified CV с roc-auc.

    model_factory — функция, возвращающая новый instance модели
    """

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = model_factory()

        if cat_features is not None:
            model.fit(
                X_train, y_train,
                cat_features=cat_features
            )
        else:
            model.fit(X_train, y_train)

        y_pred = model.predict_proba(X_val)[:, 1]
        score = roc_auc_score(y_val, y_pred)
        scores.append(score)

        if verbose:
            print(f'Fold {fold}: ROC-AUC = {score:.5f}')

    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))

    if verbose:
        print('-' * 40)
        print(f'Mean ROC-AUC: {mean_score:.5f}')
        print(f'Std  ROC-AUC: {std_score:.5f}')

    return mean_score, std_score, scores
