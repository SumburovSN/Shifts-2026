from typing import List, Tuple
import pandas as pd

# =========================
# Константы проекта
# =========================

TARGET = 'итоговый_статус_займа'
ID_COL = 'id'


# =========================
# Работа с признаками
# =========================

def get_feature_lists(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Возвращает списки:
    - категориальных признаков
    - числовых признаков
    """

    cat_features = (
        df
        .select_dtypes(include=['object', 'string'])
        .columns
        .tolist()
    )

    num_features = (
        df
        .select_dtypes(include=['number'])
        .columns
        .tolist()
    )

    # Чистим служебные поля
    if TARGET in cat_features:
        cat_features.remove(TARGET)

    num_features = [
        col for col in num_features
        if col not in (TARGET, ID_COL)
    ]

    return cat_features, num_features


def get_model_features(df: pd.DataFrame) -> List[str]:
    """
    Все признаки, которые идут в модель.
    """
    cat_features, num_features = get_feature_lists(df)
    return num_features + cat_features
