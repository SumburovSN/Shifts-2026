import pandas as pd
from preprocessing.features import get_feature_lists

# ======================
# DROP COLS
# ======================

DROP_COLS = [
    'пени_за_дефолт',                       # пустое в тестовой выборке и кандидат на leakage
    'дата_следующей_выплаты',               # нулевая информативность
    'платежный_график',                     # константа
    'особая_ситуация',                      # константа
    'профессия_заемщика',                   # высокая кардинальность + шум
    'кредитный_баланс_по_возоб_счетам',     # 98% NaN, слишком редкий даже для catBoost
    'совокупный_доход_заемщиков',           # 98% NaN, слишком редкий даже для catBoost
    'совокупный_пдн_заемщиков',             # 98% NaN, слишком редкий даже для catBoost
    'коэфф_невыплаченного_сумм_остатка',    # константа 1345311.53813176
    'непогашенная_сумма_из_тела_займов',    # константа 0.
    'код_политики',                         # константа 1.

]

# ======================
# Специальные признаки
# ======================

# признаки, где NaN ≠ 0 (months since / временные)
SPECIAL_COLS = [
    'кол-во_месяцев_с_последней_просрочки',                             # 50% NaN
    'кол-во_месяцев_с_последнего_займа',                                # 83% NaN
    'кол-во_месяцев_с_последнего_нарушения',                            # 73% NaN
    'кол-во_мес_с_последней_задолженности_по_карте',                    # 76% NaN
    'кол-во_мес_с_последней_задолженности_по_возобновляемому_счету',    # 66% NaN
    'кол-во_месяцев_с_посл_аннуитетного_счета',                         # 61% NaN
]

# ================================
# Бинарные признаки для baseline
# ================================

BINARY_MAPS = {
    'юридический_статус': {'Да': 1, 'Нет': 0},
    'тип_займа': {'Совместный': 1, 'Индивидуальный': 0},
    'тип_предоставления_кредита': {'Перевод': 1, 'Наличные': 0},
    'первоначальный_статус_займа': {'б': 1, 'а': 0},
    'срок_займа': {'5 лет': 1, '3 года': 0},
}

# ======================
# PARSERS
# ======================

def parse_experience(x):
    # '10+ лет', '< 1 года', '3 года', nan -> 10, 0.5, 3, nan
    if pd.isna(x):
        return None
    x = str(x)
    if '10+' in x:
        return 10
    if '<' in x:
        return 0.5
    try:
        return int(x.split()[0])
    except:
        return None


def parse_first_loan_date(x, ref_year=2026):
    if pd.isna(x):
        return None
    try:
        _, year = x.split('-')
        return ref_year - int(year)
    except:
        return None


# ======================
# General preprocessing
# ======================

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Drop junk
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # 2. Experience
    if 'стаж' in df.columns:
        df['стаж_лет'] = df['стаж'].apply(parse_experience)
        df.drop(columns='стаж', inplace=True)

    # 3. First loan date
    if 'дата_первого_займа' in df.columns:
        df['лет_с_первого_займа'] = df['дата_первого_займа'].apply(parse_first_loan_date)
        df.drop(columns='дата_первого_займа', inplace=True)

    return df

# ======================
# Baseline preprocessing
# ======================

def preprocess_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Baseline:
    - drop SPECIAL_COLS
    - fill numeric NaN with 0
    - fill categorical NaN with 'MISSING'
    Don't forget to renew get_feature_lists(df) in notebook!
    """

    df = df.copy()

    # binary to int
    for col in BINARY_MAPS.keys():
        if col in df.columns:
            df[col] = df[col].map(BINARY_MAPS.get(col)).fillna(0).astype(int)

    # special case 2 columns from 1
    if 'пени_за_дефолт' in df.columns:
        df['penalty_true'] = (df['пени_за_дефолт'] == True).astype(int)
        df['penalty_missing'] = df['пени_за_дефолт'].isna().astype(int)
        df = df.drop(columns=['пени_за_дефолт'])

    # drop special cols
    df = df.drop(columns=[c for c in SPECIAL_COLS if c in df.columns])
    cat_features, num_features = get_feature_lists(df)

    # numeric → 0
    df[num_features] = df[num_features].fillna(0)

    return df


# ======================
# CatBoost preprocessing
# ======================

def preprocess_catboost(df: pd.DataFrame) -> pd.DataFrame:
    """
    CatBoost:
    - SPECIAL_COLS → fillna(-10)
    - other numeric → fillna(0)
    - categorical → fillna('MISSING')
    Don't forget to renew get_feature_lists(df) in notebook!
    """
    df = df.copy()

    cat_features, num_features = get_feature_lists(df)

    # special cols → -10
    special_present = [c for c in SPECIAL_COLS if c in df.columns]
    df[special_present] = df[special_present].fillna(-10)

    # остальные числовые → 0
    regular_num = [c for c in num_features if c not in SPECIAL_COLS]
    df[regular_num] = df[regular_num].fillna(0)

    # категориальные → MISSING
    df[cat_features] = df[cat_features].fillna('MISSING')

    return df
