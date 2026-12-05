import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import SimpleExpSmoothing


def fit_autoregression(features, target):
    """Оценить AR с константой через наименьшие квадраты."""
    design = np.column_stack([np.ones(len(features)), features])
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    return lambda row: float(coefficients[0] + row @ coefficients[1:])


def forecast_from_lags(values, horizon, lags, fit_model):
    """На каждом следующем шаге использовать историю и предыдущие прогнозы."""
    start = max(lags)
    features = np.column_stack([values[start - lag:len(values) - lag] for lag in lags])
    target = values[start:]
    predict = fit_model(features, target)
    history = values.tolist()
    for _ in range(horizon):
        row = np.array([history[-lag] for lag in lags])
        history.append(max(0.0, predict(row)))
    return np.array(history[-horizon:])


def fit_gradient_boosting(features, target):
    """Бустинг одноуровневых деревьев для квадратичной функции потерь."""
    learning_rate = 0.1
    baseline = target.mean()
    residuals = target.astype(float) - baseline
    # Для коротких рядов достаточно двух обучающих примеров в каждом листе.
    min_leaf = max(2, len(target) // 20)
    # Отсортированные индексы и допустимые разрезы одинаковы на всех итерациях.
    splits = []
    for feature in range(features.shape[1]):
        order = np.argsort(features[:, feature])
        sorted_values = features[order, feature]
        cuts = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1
        cuts = cuts[(cuts >= min_leaf) & (cuts <= len(target) - min_leaf)]
        if cuts.size:
            splits.append((feature, order, sorted_values, cuts))

    trees = []
    for _ in range(40):
        best_gain = 0.0
        best_tree = None
        for feature, order, sorted_values, cuts in splits:
            cumulative = np.cumsum(residuals[order])
            sums_left = cumulative[cuts - 1]
            sums_right = cumulative[-1] - sums_left
            left_means = sums_left / cuts
            right_means = sums_right / (len(target) - cuts)
            gain = sums_left * left_means + sums_right * right_means - cumulative[-1] ** 2 / len(target)
            idx = np.argmax(gain)
            if gain[idx] > best_gain:
                best_gain = gain[idx]
                threshold = (sorted_values[cuts[idx] - 1] + sorted_values[cuts[idx]]) / 2
                best_tree = (feature, threshold, left_means[idx], right_means[idx])

        if best_tree is None:
            break

        feature, threshold, left, right = best_tree
        trees.append((feature, threshold, left, right))
        residuals -= learning_rate * np.where(features[:, feature] <= threshold, left, right)

    def predict(row):
        updates = sum(left if row[feature] <= threshold else right
                      for feature, threshold, left, right in trees)
        return baseline + learning_rate * updates

    return predict


def forecast_models(train, horizon, period, lags):
    values = train.to_numpy(dtype=float)
    ses = SimpleExpSmoothing(values, initialization_method="estimated").fit()
    return {
        "Сезонный наивный": np.resize(values[-period:], horizon),
        "SES": ses.forecast(horizon),
        "AR": forecast_from_lags(values, horizon, lags, fit_autoregression),
        "Градиентный бустинг": forecast_from_lags(values, horizon, lags, fit_gradient_boosting),
    }


def error_metrics(actual, predicted):
    errors = np.asarray(predicted) - np.asarray(actual)
    return {
        "MAE": np.abs(errors).mean(),
        "RMSE": np.sqrt((errors ** 2).mean()),
        "WAPE, %": 100 * np.abs(errors).sum() / np.abs(np.asarray(actual)).sum(),
    }


def split_series(series, horizons):
    splits = {}
    for label, row in series.items():
        length = max(horizons[label])
        splits[label] = row.iloc[:-length], row.iloc[-length:]
    return splits


def summarize_splits(splits):
    return pd.DataFrame([
        [label, len(train), len(test), train.index[-1].date(), test.index[0].date(), test.index[-1].date()]
        for label, (train, test) in splits.items()
    ], columns=["Частота", "Обучение", "Тест", "Конец обучения", "Начало теста", "Конец теста"])


def forecast_series(splits, settings):
    forecasts = {}
    for label, (train, test) in splits.items():
        period, lags = settings[label]
        predicted = forecast_models(train, len(test), period, lags)
        forecasts[label] = pd.DataFrame({"Факт": test, **predicted}, index=test.index)
    return forecasts


def evaluate_forecasts(forecasts, horizons):
    rows = []
    for label, table in forecasts.items():
        for horizon in horizons[label]:
            window = table.iloc[:horizon]
            for model in window.columns.drop("Факт"):
                scores = error_metrics(window["Факт"], window[model])
                rows.append({"Частота": label, "Горизонт": horizon, "Модель": model, **scores})
    return pd.DataFrame(rows)


def mae_winners(metrics):
    min_mae = metrics.groupby(["Частота", "Горизонт"], sort=False)["MAE"].transform("min")
    winners = metrics.loc[np.isclose(metrics["MAE"], min_mae), ["Частота", "Горизонт", "Модель", "MAE"]]
    return winners.round({"MAE": 2})


def plot_forecasts(forecasts):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), layout="constrained")
    for ax, (label, table) in zip(axes, forecasts.items()):
        table.plot(ax=ax, marker="o" if len(table) < 10 else None)
        ax.set(title=f"{label}. Факт и прогноз", xlabel="Конец периода", ylabel="Шт.")
        ax.legend(fontsize=8, ncol=3)
    plt.show()


def plot_mae(forecasts, metrics, horizons):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), layout="constrained")
    for ax, label in zip(axes, forecasts):
        scores = metrics.loc[metrics["Частота"].eq(label)].pivot(index="Горизонт", columns="Модель", values="MAE")
        scores.plot(ax=ax, marker="o", legend=ax == axes[-1])
        ax.set(title=label, xlabel="Горизонт, шаги", ylabel="MAE, шт.", xticks=horizons[label])
    plt.show()
