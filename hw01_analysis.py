import warnings

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def column_summary(transactions):
    return pd.DataFrame({
        "Тип": transactions.dtypes,
        "Пропуски": transactions.isna().sum(),
    })


def prepare_sales(transactions):
    dates = transactions["InvoiceDate"]
    last_day = dates.max().normalize()
    calendar = pd.date_range(dates.min().normalize(), last_day - pd.Timedelta(days=1), name="date")

    stock_code = transactions["StockCode"].astype("string")
    invoice = transactions["InvoiceNo"].astype("string")
    sales = transactions.loc[
        invoice.notna()
        & stock_code.notna()
        & ~invoice.str.startswith("C", na=False)
        & transactions["Quantity"].gt(0)
        & transactions["UnitPrice"].gt(0)
        & dates.lt(last_day)
    ].assign(StockCode=stock_code)

    return sales, calendar


def build_series(product, calendar):
    daily = product.resample("D", on="InvoiceDate")["Quantity"].sum()
    daily = daily.reindex(calendar, fill_value=0)
    weeks = daily.resample("W-SUN")
    months = daily.resample("ME")
    weekly = weeks.sum().loc[weeks.size() == 7]
    month_days = months.size()
    monthly = months.sum().loc[month_days == month_days.index.days_in_month]
    return {"Дни": daily, "Недели": weekly, "Месяцы": monthly}


def summarize_periods(series):
    return pd.DataFrame([
        [label, row.index[0].date(), row.index[-1].date(), len(row)]
        for label, row in series.items()
    ], columns=["Частота", "Первый период", "Последний период", "Наблюдения"])


def calendar_quality(transactions, daily, product_code):
    dates = transactions["InvoiceDate"].dropna().dt.normalize()
    active_days = pd.DatetimeIndex(dates.unique())
    no_transactions = daily.index.difference(active_days)
    no_product = daily.eq(0) & daily.index.isin(active_days)
    stock_code = transactions["StockCode"].astype("string")
    duplicates = transactions.loc[stock_code.eq(product_code)].duplicated().sum()

    quality = pd.DataFrame([{
        "Без продаж товара при других операциях": no_product.sum(),
        "Без операций во всей выгрузке": len(no_transactions),
        "Дубликаты по товару": duplicates,
    }])

    days_total = pd.Series(1, index=daily.index).groupby(daily.index.day_of_week).sum()
    days_without_orders = pd.Series(1, index=no_transactions).groupby(no_transactions.day_of_week).sum()
    by_weekday = pd.DataFrame({
        "Дней в календаре": days_total,
        "Дней без операций": days_without_orders.reindex(days_total.index, fill_value=0),
    })
    by_weekday.index = WEEKDAYS
    missing_dates = no_transactions.to_frame(index=False, name="Даты без операций")

    return quality, missing_dates, by_weekday


def iqr_with_plot(series):
    fig, axes = plt.subplots(len(series), 1, figsize=(11, 8), layout="constrained")
    quality = []
    for ax, (label, row) in zip(axes, series.items()):
        q1, q3 = row.quantile([0.25, 0.75])
        margin = 1.5 * (q3 - q1)
        unusual = row[row.lt(q1 - margin) | row.gt(q3 + margin)]
        quality.append([label, row.isna().sum(), row.eq(0).sum(), len(unusual)])

        ax.plot(row.index, row, label="Продажи")
        ax.scatter(unusual.index, unusual, color="tab:red", s=18, label="Выбросы по IQR")
        ax.set(title=label, xlabel="Конец периода", ylabel="Шт.")
        ax.legend(loc="upper right")
    plt.show()

    return pd.DataFrame(quality, columns=["Частота", "Пропуски", "Нули", "Выбросы"])


def peak_order_summary(product, daily):
    peak_day = daily.idxmax()
    peak_sales = product.loc[product["InvoiceDate"].dt.normalize() == peak_day]
    orders = peak_sales.groupby("InvoiceNo")["Quantity"].sum()
    return pd.DataFrame([{
        "Дата": peak_day.date(),
        "Продано, шт.": daily.max(),
        "Счетов": orders.size,
        "Самый крупный счёт, шт.": orders.max(),
    }])


def describe_series(series):
    return pd.DataFrame({label: row.describe() for label, row in series.items()}).T.round(2)


def rolling_with_plot(daily, window):
    rolling = daily.rolling(window)
    stats = pd.DataFrame({"Среднее": rolling.mean(), "Станд. отклонение": rolling.std()})
    ax = stats.plot(figsize=(11, 3), title=f"Продажи в окне {window} дней")
    ax.set(xlabel="Дата", ylabel="Шт.")
    plt.show()
    return stats.agg(["min", "max"]).round(1)


def plot_weekday_sales(daily):
    weekday_sales = daily.groupby(daily.index.day_of_week).mean()
    weekday_sales.index = WEEKDAYS
    ax = weekday_sales.plot.bar(figsize=(11, 3), rot=0, title="Средние продажи по дням недели")
    ax.set(xlabel="День недели", ylabel="Шт.")
    plt.show()


def stl_with_plot(row, period):
    result = STL(row, period=period, robust=True).fit()
    components = pd.DataFrame({
        "Продажи": row, "Тренд": result.trend, "Сезонность": result.seasonal, "Остаток": result.resid,
    })
    axes = components.plot(subplots=True, sharex=True, figsize=(11, 7), ylabel="Шт.", xlabel="Дата")
    axes[0].set_title("Декомпозиция STL")
    plt.tight_layout()
    plt.show()
    return result


def autocorrelation_with_plot(row, lags, title):
    _, ax = plt.subplots(figsize=(11, 3))
    plot_acf(row, lags=lags, zero=False, ax=ax)
    ax.set(title=title, xlabel="Лаг, дней", ylabel="Автокорреляция")
    plt.show()

    lag_index = range(1, lags + 1)
    return pd.Series([row.autocorr(lag) for lag in lag_index], index=lag_index, name="ACF")


def summarize_seasonality(stl, correlations):
    strength = max(0, 1 - stl.resid.var() / (stl.seasonal + stl.resid).var())
    return pd.DataFrame([{
        "ACF(7)": correlations.loc[7],
        "ACF(14)": correlations.loc[14],
        "Сила сезонности": strength,
    }]).round(2)


def differences_with_plot(daily):
    differences = daily.diff().dropna()
    ax = differences.plot(figsize=(11, 3), title="Первые разности дневных продаж")
    ax.set(xlabel="Дата", ylabel="Изменение, шт.")
    plt.show()
    return differences


def adf_test(row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return adfuller(row)[:2]


def kpss_test(row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", InterpolationWarning)
        return kpss(row)[:2]


def summarize_stationarity(series):
    results = []
    for label, row in series.items():
        _, adf_p = adf_test(row)
        _, kpss_p = kpss_test(row)
        results.append([label, f"{adf_p:.3g}", f"{kpss_p:.3f}"])
    return pd.DataFrame(results, columns=["Ряд", "ADF p", "KPSS p"])
