"""Автоматический отчёт по бронированиям отелей."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.sparse import csr_matrix, save_npz

if __package__:
    from . import prep
else:
    import prep


def quality(df):
    """Считает показатели качества и число выбросов по двум методам."""
    missing = df.isna().sum()
    metrics = {
        'Строк': len(df),
        'Столбцов': len(df.columns),
        'Пропущенных ячеек': missing.sum(),
        'Доля пропусков, %': round(100 * missing.sum() / df.size, 4),
        'Полных повторов сверх первого': df.duplicated().sum(),
    }
    for col in ['adr', 'lead_time']:
        values = pd.to_numeric(df[col])
        q1, q3 = values.quantile([0.25, 0.75])
        margin = 1.5 * (q3 - q1)
        metrics[f'{col} · за границами IQR'] = (
            (values < q1 - margin) | (values > q3 + margin)
        ).sum()
        metrics[f'{col} · |z| > 3'] = (
            (values - values.mean()).abs() > 3 * values.std()
        ).sum()
    for col, count in missing[missing > 0].items():
        metrics[f'Пропуски · {col}'] = count
    return pd.DataFrame(metrics.items(), columns=['Показатель', 'Значение'])


def make_summary(df):
    """Сводит бронирования по типу отеля и сегменту продаж."""
    categories = ['hotel', 'market_segment']
    counts = df.pivot_table(
        index=categories, columns='is_canceled', values='adr',
        aggfunc='size', observed=True, fill_value=0
    ).reindex(columns=[0, 1], fill_value=0)
    counts.columns = ['Без отмены', 'Отменено']
    summary = df.groupby(categories, observed=True).agg(
        Бронирований=('is_canceled', 'size'),
        Доля_отмен=('is_canceled', 'mean'),
        Средняя_цена=('adr', 'mean'),
    ).join(counts)
    summary['Доля_отмен'] *= 100
    return summary.rename(columns={
        'Доля_отмен': 'Доля отмен, %', 'Средняя_цена': 'Средняя цена, €'
    }).round(2).reset_index()


def write_excel(path, tables):
    """Оформляет листы и закрепляет строку заголовков."""
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = 'A2'
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='165568')
            for i, col in enumerate(table, start=1):
                width = max(len(col), table[col].astype(str).str.len().max())
                sheet.column_dimensions[get_column_letter(i)].width = min(width + 6, 90)


def save_plots(df, folder):
    """Сохраняет шесть графиков разведочного анализа исходной выборки."""
    folder.mkdir(exist_ok=True)

    def chart(title):
        fig = Figure(figsize=(9, 5), layout='constrained')
        ax = fig.subplots()
        ax.set_title(title, loc='left', pad=14, fontweight='bold')
        return ax

    def save(ax, name):
        ax.figure.savefig(folder / name, dpi=150, bbox_inches='tight')

    missing = df.isna().mean().sort_values()
    ax = chart('Доля пропусков в исходных данных')
    if missing.max() > 0:
        values = missing[missing > 0]
        bars = ax.barh(values.index, values, color='#16766f')
        ax.bar_label(bars, labels=[f'{v:.3%}' for v in values], padding=4)
        ax.set_xlim(0, 1.15)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    else:
        ax.text(0.5, 0.5, 'Все ячейки заполнены', ha='center')
        ax.set_axis_off()
    save(ax, 'missing_values.png')

    for col, title, label in [
        ('lead_time', 'Срок между бронированием и заездом', 'Дней'),
        ('adr', 'Средняя стоимость суток', 'Евро'),
    ]:
        ax = chart(title)
        ax.hist(df[col].dropna(), bins=50, color='#16766f', edgecolor='white')
        ax.set(xlabel=label, ylabel='Бронирований')
        if col == 'adr':
            ax.set_yscale('log')
            ax.set_ylabel('Бронирований (логарифмическая шкала)')
        save(ax, f'{col}.png')

    for col, title in [('hotel', 'типам отелей'), ('market_segment', 'сегментам продаж')]:
        rates = df.groupby(col, observed=True)['is_canceled'].mean().sort_values()
        ax = chart(f'Доля отмен по {title}')
        bars = ax.barh(rates.index.astype(str), rates, color='#286391')
        ax.bar_label(bars, labels=[f'{v:.1%}' for v in rates], padding=4)
        ax.set_xlim(0, 1.12)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        save(ax, f'cancellations_{col}.png')

    labels = {
        'lead_time': 'До заезда', 'adr': 'Стоимость', 'stays_in_week_nights': 'Будни',
        'stays_in_weekend_nights': 'Выходные', 'previous_cancellations': 'Прошлые отмены',
        'is_canceled': 'Отмена',
    }
    ax = chart('Корреляции Пирсона')
    corr = df[list(labels)].rename(columns=labels).corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag', vmin=-1, vmax=1, ax=ax)
    ax.tick_params(axis='x', labelrotation=25)
    save(ax, 'correlation.png')


def make_report(source, target):
    """Готовит выборки и сохраняет отчёт по CSV заданной структуры."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(source, encoding='utf-8-sig', na_values=['NULL'])
    cleaned = prep.clean(raw)
    X, y = prep.split_features_target(cleaned)
    X_train, X_test, y_train, y_test = prep.split_data(X, y)
    preprocessor = prep.build_preprocessor(X_train)
    train = preprocessor.fit_transform(X_train)
    test = preprocessor.transform(X_test)
    names = preprocessor.get_feature_names_out()
    summary = make_summary(cleaned)
    created = cleaned.columns.difference(raw.columns, sort=False)
    features = pd.DataFrame({
        'Созданный признак': created,
        'Тип данных': cleaned[created].dtypes.astype(str).values,
        'Входит в X': ['Да' if col in X else 'Нет' for col in created],
    })

    # Сначала формируем комплект во временной папке на том же диске.
    with TemporaryDirectory(dir=target) as temp:
        folder = Path(temp)
        write_excel(folder / 'report.xlsx', {
            'quality_before': quality(raw), 'quality_after': quality(cleaned),
            'summary': summary, 'features': features,
        })
        for filename, table in [
            ('cleaned_data', cleaned), ('summary', summary),
            ('y_train', y_train), ('y_test', y_test),
            ('feature_names', pd.DataFrame({'feature': names})),
        ]:
            table.to_csv(folder / f'{filename}.csv', index=False, encoding='utf-8-sig')
        save_npz(folder / 'X_train.npz', csr_matrix(train))
        save_npz(folder / 'X_test.npz', csr_matrix(test))
        joblib.dump(preprocessor, folder / 'preprocessor.joblib')
        save_plots(raw, folder / 'plots')
        for file in folder.rglob('*'):
            if file.is_file():
                dest = target / file.relative_to(folder)
                dest.parent.mkdir(exist_ok=True)
                file.replace(dest)
    print(f'Готово: {target.resolve()}')
    print(f'Строк: {len(raw)} -> {len(cleaned)}. Train: {train.shape}. Test: {test.shape}.')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Запуск: python src/report.py data/raw/hotels.csv reports')
    make_report(sys.argv[1], sys.argv[2])
