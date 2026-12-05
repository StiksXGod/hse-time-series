"""Недельные ряды продаж одного товара по географии."""

from dataclasses import dataclass

import pandas as pd


SKU = "20728"
TOTAL = "total"
HOME = "uk_eire"
AWAY = "outside_uk_eire"
OTHER = "other_countries"
HOME_COUNTRIES = ["United Kingdom", "EIRE"]
LEVEL_NAMES = {0: "Все страны", 1: "Группы стран", 2: "Конечные рынки"}


@dataclass
class Hierarchy:
    series: pd.DataFrame
    nodes: pd.DataFrame
    summing: pd.DataFrame


def build_hierarchy(sales, weeks, selection_weeks):
    """Выделить три крупнейших внешних рынка по первым selection_weeks неделям."""
    transactions = sales.loc[sales.StockCode.eq(SKU), ["date", "Country", "Quantity"]].copy()
    transactions["week"] = transactions.date.dt.to_period("W-SUN").dt.start_time
    transactions = transactions.loc[transactions.week.isin(weeks)].copy()

    rank = transactions.loc[
        transactions.week.lt(weeks[selection_weeks])
        & ~transactions.Country.isin(HOME_COUNTRIES)
    ].groupby("Country").Quantity.sum().sort_values(ascending=False, kind="stable")
    top = rank.head(3).index.to_list()
    leaves = HOME_COUNTRIES + top + [OTHER]
    transactions["leaf"] = transactions.Country.where(
        transactions.Country.isin(HOME_COUNTRIES + top), OTHER,
    )
    transactions["group"] = transactions.leaf.map(
        dict.fromkeys(leaves, AWAY) | dict.fromkeys(HOME_COUNTRIES, HOME),
    )

    names = {
        TOTAL: "Все страны",
        HOME: "Великобритания и Ирландия",
        AWAY: "За пределами Великобритании и Ирландии",
        OTHER: "Остальные страны",
        "United Kingdom": "Великобритания",
        "EIRE": "Ирландия",
        "Spain": "Испания",
        "Italy": "Италия",
        "Portugal": "Португалия",
    }
    ids = [TOTAL, HOME, AWAY, *leaves]
    nodes = pd.DataFrame(
        {
            "name": [names.get(node, node) for node in ids],
            "parent": [None, TOTAL, TOTAL, HOME, HOME, *([AWAY] * (len(top) + 1))],
            "level": [0, 1, 1, *([2] * len(leaves))],
        },
        index=pd.Index(ids, name="node"),
    )
    leaf_parents = nodes.loc[leaves, "parent"]
    summing = pd.DataFrame(0, index=nodes.index, columns=leaves)
    summing.loc[TOTAL] = 1
    for leaf, parent in leaf_parents.items():
        summing.loc[[parent, leaf], leaf] = 1

    total = transactions.groupby("week").Quantity.sum().rename(TOTAL)
    groups = transactions.groupby(["week", "group"]).Quantity.sum().unstack()
    markets = transactions.groupby(["week", "leaf"]).Quantity.sum().unstack()
    series = (
        pd.concat([total, groups, markets], axis=1)
        .reindex(index=weeks, columns=ids)
        .fillna(0)
        .astype("int64")
    )
    return Hierarchy(series, nodes, summing)


def hierarchy_gaps(values, nodes):
    """Посчитать разности «родитель минус сумма детей» для каждой даты."""
    gaps = {
        parent: values[parent] - values[children.index].sum(axis=1)
        for parent, children in nodes.dropna(subset=["parent"]).groupby("parent", sort=False)
    }
    return pd.DataFrame(gaps).rename_axis(columns="node")
