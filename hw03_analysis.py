import matplotlib.pyplot as plt
import pandas as pd

from hw02_analysis import error_metrics, forecast_models


TOTAL = "Все продажи"
OTHER_COUNTRIES = "Другие страны"
OTHER_PRODUCTS = "Другие товары"
WEEKLY_FREQ = "W-SUN"


def split_weeks(sales, calendar, horizon):
    days_in_week = pd.Series(1, index=calendar).resample(WEEKLY_FREQ).sum()
    weeks = days_in_week.loc[days_in_week == 7].index
    train_weeks, test_weeks = weeks[:-horizon], weeks[-horizon:]
    train_sales = sales.loc[
        sales["InvoiceDate"].ge(train_weeks[0] - pd.Timedelta(days=6))
        & sales["InvoiceDate"].lt(train_weeks[-1] + pd.Timedelta(days=1))
    ]
    return train_weeks, test_weeks, train_sales


def build_hierarchy(train_sales, product_code):
    countries = train_sales.groupby("Country")["Quantity"].sum().nlargest(3).index
    train_group = train_sales["Country"].where(train_sales["Country"].isin(countries), OTHER_COUNTRIES)
    item_rows = train_sales.loc[
        train_sales["StockCode"].str.fullmatch(r"[0-9]{5}[A-Z]?", na=False)
        & train_sales["StockCode"].ne(product_code)
    ]

    hierarchy = {}
    for country in [*countries, OTHER_COUNTRIES]:
        volumes = item_rows.loc[train_group.eq(country)].groupby("StockCode")["Quantity"].sum()
        hierarchy[country] = (product_code, *volumes.nlargest(2).index, OTHER_PRODUCTS)
    return hierarchy


def weekly_hierarchy(sales, weeks, hierarchy):
    country = sales["Country"].where(sales["Country"].isin(hierarchy), OTHER_COUNTRIES)
    data = sales.assign(country=country, item=OTHER_PRODUCTS)
    for group, products in hierarchy.items():
        selected = data["country"].eq(group) & data["StockCode"].isin(products)
        data.loc[selected, "item"] = data.loc[selected, "StockCode"]

    week = pd.Grouper(key="InvoiceDate", freq=WEEKLY_FREQ)
    by_country = data.groupby(["country", week])["Quantity"].sum().sort_index()
    by_item = data.groupby(["country", "item", week])["Quantity"].sum().sort_index()
    weekly_sales = {TOTAL: sales.resample(WEEKLY_FREQ, on="InvoiceDate")["Quantity"].sum()}
    for group, products in hierarchy.items():
        weekly_sales[group] = by_country.get(group, pd.Series(dtype=int))
        for item in products:
            weekly_sales[f"{group} / {item}"] = by_item.get((group, item), pd.Series(dtype=int))

    actual = pd.DataFrame({node: row.reindex(weeks, fill_value=0) for node, row in weekly_sales.items()})
    children = {group: [f"{group} / {item}" for item in products] for group, products in hierarchy.items()}
    children[TOTAL] = list(hierarchy)
    return actual, children


def differences(values, children):
    return pd.DataFrame({
        parent: values[parent] - values[nodes].sum(axis=1)
        for parent, nodes in children.items()
    })


def forecast_hierarchy(actual, train_weeks, test_weeks):
    by_node = {
        node: forecast_models(actual.loc[train_weeks, node], len(test_weeks), period=1, lags=(1, 2))
        for node in actual
    }
    return {
        model: pd.DataFrame({node: pred[model] for node, pred in by_node.items()}, index=test_weeks)
        for model in by_node[TOTAL]
    }


def forecast_gaps(forecasts, children):
    return pd.Series({
        model: differences(values, children).abs().max().max()
        for model, values in forecasts.items()
    })


def bottom_up(values, children):
    result = values.copy()
    for parent, nodes in children.items():
        result[parent] = result[nodes].sum(axis=1)
    return result


def evaluate_levels(facts, base, reconciled, children):
    countries = children[TOTAL]
    leaves = [node for country in countries for node in children[country]]
    levels = {"Магазин": [TOTAL], "Страны": countries, "Товары": leaves}
    rows = []
    for model, values in base.items():
        for stage, predicted in (("До", values), ("После", reconciled[model])):
            for level, nodes in levels.items():
                rows.append({"Модель": model, "Уровень": level, "Этап": stage,
                             **error_metrics(facts[nodes], predicted[nodes])})
    return pd.DataFrame(rows)


def summarize_group_errors(facts, base, reconciled, hierarchy):
    return pd.DataFrame({
        "До": {node: error_metrics(facts[node], base[node])["WAPE, %"] for node in hierarchy},
        "После": {node: error_metrics(facts[node], reconciled[node])["WAPE, %"] for node in hierarchy},
    }).round(2).rename_axis("WAPE бустинга по группам, %")


def plot_node_forecasts(facts, base, reconciled, nodes):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), layout="constrained")
    for ax, node in zip(axes, nodes):
        comparison = pd.DataFrame({"Факт": facts[node], "До": base[node], "После": reconciled[node]})
        comparison.plot(ax=ax, marker="o")
        ax.set(title=node, xlabel="Конец недели", ylabel="Шт.")
    plt.show()


def collect_results(facts, base, reconciled):
    return pd.concat({
        model: pd.concat({"Факт": facts, "До": values, "После": reconciled[model]}, axis=1)
        for model, values in base.items()
    }, names=["Модель", "Неделя"])
