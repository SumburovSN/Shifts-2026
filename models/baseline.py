from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def logistic_regression_baseline():
    """
    Baseline-модель: логрег + простая импутация.
    """
    return Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(
        max_iter=3000,
        solver='lbfgs',
        random_state=42
    ))
])
