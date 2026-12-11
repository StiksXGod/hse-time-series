# ДЗ 4. Вероятностный прогноз спроса

[Ноутбук с расчётами и графиками](analysis.ipynb)

Online Retail, 3 796 товарных рядов за 372 дня. В оценку вошли 3 405 товаров с достаточной историей на train. Контекст — 56 дней, прогноз — 14 дней. Оценка на семи тестовых стартах с недельным шагом.

| Выборка | Даты включительно |
|---|---|
| Train | 02.12.2010–01.09.2011 |
| Validation | 02.09.2011–13.10.2011 |
| Test | 14.10.2011–08.12.2011 |

## Результаты на test

| Модель | MAE P50 | Pinball P10 | Pinball P50 | Pinball P90 | Покрытие | Ширина |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal naive | 7,27 | 2,53 | 3,63 | 3,02 | 82,5% | 10,25 |
| Глобальная MLP | **5,09** | **0,59** | **2,55** | **2,57** | 92,7% | 13,07 |

MLP снизила MAE на 29,9% и средний pinball loss на 37,8%. По среднему pinball loss она выиграла во всех трёх группах и на всех семи стартах. Для всплесков у MLP выше MAE, а интервал покрывает 28,5% фактов против 11,7% у baseline. [Метрики по группам](results/metrics.csv) · [Нулевые дни, продажи и всплески](results/test_conditional.csv)

![Тестовые прогнозы для трёх групп](figures/forecasts.png)

## Запуск

```bash
python -m pip install -r homework_4/requirements.txt
```

Выполните все ячейки [analysis.ipynb](analysis.ipynb) по порядку. Проверено на Python 3.13. Исходный Excel читается из `homework_1/` или загружается с UCI. [Гиперпараметры](config.py) · [Панель](data/daily_sales.csv.gz) · [Тестовые прогнозы](results/predictions.csv.gz)

Источник данных — Daqing Chen, *Online Retail*, UCI Machine Learning Repository. [Набор данных](https://archive.ics.uci.edu/dataset/352/online+retail)
