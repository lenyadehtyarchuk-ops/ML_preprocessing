"""Подготовка данных о бронировании отелей."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


NUMERIC_COLUMNS = [
    'is_canceled', 'lead_time', 'arrival_date_year', 'arrival_date_week_number',
    'arrival_date_day_of_month', 'stays_in_weekend_nights', 'stays_in_week_nights',
    'adults', 'children', 'babies', 'is_repeated_guest', 'previous_cancellations',
    'previous_bookings_not_canceled', 'booking_changes', 'agent', 'company',
    'days_in_waiting_list', 'adr', 'required_car_parking_spaces', 'total_of_special_requests',
]
REQUIRED_COLUMNS = NUMERIC_COLUMNS + [
    'hotel', 'arrival_date_month', 'meal', 'country', 'market_segment',
    'distribution_channel', 'reserved_room_type', 'assigned_room_type',
    'deposit_type', 'customer_type', 'reservation_status', 'reservation_status_date',
]


def validate(df):
    """Проверяет структуру выгрузки, числовые поля и допустимые значения."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Отсутствуют столбцы: {', '.join(missing)}")
    if df.empty:
        raise ValueError('Таблица бронирований пуста.')

    df = df.copy()
    for col in NUMERIC_COLUMNS:
        try:
            df[col] = pd.to_numeric(df[col], errors='raise')
        except (ValueError, TypeError) as exc:
            raise ValueError(f'В столбце {col} ожидаются числа.') from exc
    for col in ['is_canceled', 'is_repeated_guest']:
        if not df[col].isin([0, 1]).all():
            raise ValueError(f'{col} должен содержать только 0 или 1.')
    for col in ['adults', 'babies', 'children', 'stays_in_week_nights', 'stays_in_weekend_nights']:
        values = df[col].dropna()
        if (values < 0).any() or (values % 1 != 0).any():
            raise ValueError(f'{col} должен содержать целые неотрицательные числа.')
    return df


def optimize_types(df):
    """Сокращает расход памяти для категорий и целых чисел."""
    df = df.copy()
    cat_cols = ['hotel', 'meal', 'market_segment',
                'customer_type', 'distribution_channel']

    for col in cat_cols:
        df[col] = df[col].astype('category')

    int_cols = ['adults', 'babies', 'lead_time', 'is_canceled']

    for col in int_cols:
        df[col] = pd.to_numeric(df[col], downcast='integer')
    return df


def fix_types(df):
    """Приводит коды агентств и компаний к строкам, нормализует страны и даты."""
    cleaned_df = df.copy()
    for col in ['agent', 'company']:
        cleaned_df[col] = cleaned_df[col].astype('Int64').astype('string')

    cleaned_df['country'] = (
        cleaned_df['country'].astype('string').str.strip().str.upper().replace('', pd.NA)
    )

    # Явный список месяцев не зависит от языка системы.
    month_names = [
        'January', 'February', 'March', 'April', 'May', 'June',
        'July', 'August', 'September', 'October', 'November', 'December'
    ]
    month_numbers = {name: number for number, name in enumerate(month_names, start=1)}
    arrival_month = cleaned_df['arrival_date_month'].astype('string').str.strip().map(month_numbers)
    if arrival_month.isna().any():
        raise ValueError('В arrival_date_month есть неизвестные или пропущенные названия месяцев.')

    cleaned_df['arrival_date'] = pd.to_datetime({
        'year': cleaned_df['arrival_date_year'],
        'month': arrival_month,
        'day': cleaned_df['arrival_date_day_of_month']
    }, errors='raise')
    cleaned_df['reservation_status_date'] = pd.to_datetime(
        cleaned_df['reservation_status_date'], format='%Y-%m-%d', errors='raise'
    )
    if cleaned_df['arrival_date'].isna().any():
        raise ValueError('Для заезда нужны год, месяц и день.')
    return cleaned_df


def remove_duplicates(df):
    """Оставляет первое вхождение каждой полной строки."""
    return df.drop_duplicates(ignore_index=True)


def handle_missing(df):
    """Отмечает пропуски числа детей и заполняет пустые значения."""
    df = df.copy()
    df['children_was_missing'] = df['children'].isna().astype('int8')
    df['children'] = df['children'].fillna(0).astype('int64')
    for col in ['country', 'agent', 'company']:
        df[col] = df[col].fillna('UNKNOWN')
    return df


def handle_outliers(df):
    """Исключает отрицательные значения и добавляет логарифмы цены и срока."""
    cols = ['adr', 'lead_time']
    result = df.loc[~df[cols].lt(0).any(axis=1)].copy()
    for col in cols:
        result[f'{col}_log'] = np.log1p(result[col])
    return result


def add_features(df):
    """Добавляет группу по числу ночей и признак заезда в выходной."""
    features_df = df.copy()

    total_nights = features_df['stays_in_week_nights'] + features_df['stays_in_weekend_nights']
    # Правая граница входит в интервал, поэтому 2 ночи попадают в группу 1–2.
    features_df['stay_length_group'] = pd.cut(
        total_nights,
        bins=[-1, 0, 2, 7, np.inf],
        labels=['0', '1–2', '3–7', '8+'],
        ordered=False
    )
    # В .dt.dayofweek понедельник — 0, суббота — 5, воскресенье — 6.
    features_df['is_weekend_arrival'] = (
        features_df['arrival_date'].dt.dayofweek.ge(5).astype('int8')
    )
    return features_df


def clean(df):
    """Готовит исходную таблицу к выделению признаков и целевой переменной."""
    return (df.pipe(validate)
              .pipe(optimize_types)
              .pipe(fix_types)
              .pipe(remove_duplicates)
              .pipe(handle_missing)
              .pipe(handle_outliers)
              .pipe(add_features))


def split_features_target(features_df):
    """Отделяет цель и исключает итоговый статус, даты и исходники логарифмов."""
    y = features_df['is_canceled']
    # Итоговый статус и его дата известны после предсказываемого события.
    X = features_df.drop(columns=[
        'is_canceled', 'reservation_status', 'reservation_status_date', 'arrival_date',
        # Эти поля могут измениться после оформления брони.
        'assigned_room_type', 'booking_changes', 'days_in_waiting_list',
        'adr', 'lead_time'  # Используем adr_log и lead_time_log из пункта 6.
    ])
    return X, y


def build_preprocessor(X):
    """Создаёт ColumnTransformer для последующего обучения на X_train."""
    binary_cols = ['is_repeated_guest', 'children_was_missing', 'is_weekend_arrival']
    numeric_cols = X.drop(columns=binary_cols).select_dtypes(include='number').columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'string', 'category']).columns.tolist()

    # Медианы и параметры масштабирования вычисляются при fit на X_train.
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', RobustScaler()),
    ])
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN',
                                  keep_empty_features=True)),
        ('encoder', OneHotEncoder(handle_unknown='ignore')),
    ])

    return ColumnTransformer([
        ('numeric', numeric_pipeline, numeric_cols),
        ('categorical', categorical_pipeline, categorical_cols),
        ('binary', 'passthrough', binary_cols),
    ])


def split_data(X, y, test_size=0.2, random_state=42):
    """Делит группы одинаковых признаков с учётом преобладающего класса."""
    if not X.index.equals(y.index) or not X.index.is_unique:
        raise ValueError('Для X и y нужны совпадающие уникальные индексы.')

    # ngroup даёт одинаковый номер строкам, совпадающим по всем признакам X.
    groups = X.groupby(list(X.columns), sort=False, observed=True, dropna=False).ngroup()
    # Если отменена хотя бы половина броней, для стратификации относим группу к классу 1.
    group_class = y.groupby(groups).mean().ge(0.5)
    train_ids, test_ids = train_test_split(
        group_class.index, test_size=test_size, random_state=random_state,
        stratify=group_class
    )
    # По номерам групп выбираем все входящие в них строки с исходными метками.
    train = groups.isin(train_ids)
    test = groups.isin(test_ids)
    return X.loc[train], X.loc[test], y.loc[train], y.loc[test]
