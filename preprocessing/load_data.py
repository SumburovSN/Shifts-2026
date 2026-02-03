from pathlib import Path
import pandas as pd

# Явно фиксируем проблемный столбец
MIXED_TYPE_COLS = {
    'совокупный_статус_подтверждения_доходов_заемщиков': 'string'
}

def load_csv(
    path: str | Path,
    *,
    usecols: list[str] | None = None
) -> pd.DataFrame:
    """
    Универсальная загрузка CSV с контролем типов и памяти.
    """
    df = pd.read_csv(
        path,
        usecols=usecols,
        low_memory=False
    )

    # Приведение проблемных столбцов
    for col, dtype in MIXED_TYPE_COLS.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype)

    return df


def load_train(path: str | Path) -> pd.DataFrame:
    """
    Загрузка тренировочного датасета.
    """
    return load_csv(path)


def load_test(path: str | Path) -> pd.DataFrame:
    """
    Загрузка тестового датасета.
    """
    return load_csv(path)

