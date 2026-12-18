# Steel-plant-project-ML

Прогнозирование энергопотребления металлургического завода (`Usage_kWh`, шаг 15 минут) по датасету
[Steel Industry Energy Consumption (UCI)](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption), 2018 год.

## Команда и вклад участников

| № | Участник | Telegram | Роли |
|---|----------|----------|------|
| 1 | Солдатова Дарья | @lazykapi | MLE / optional DA |
| 2 | Макаров Максим Евгеньевич | @Max_E_Makarov | MLE, DA, при необходимости PM / тимлид |
| 3 | Кудрявцев Фёдор | @frodorec | PM, DA |
| 4 | Дудкин Геннадий Александрович | @Vuvadeadly | ML, DA |
| 5 | Орлов Антон Вадимович | @AntnO | MLE, PM / Lead, DA |
| 6 | Лапшенков Дмитрий | @DipDez | DA, MLE |

Роли указаны так, как их заявили участники (MLE — ML-инженер, DA — аналитик данных, PM — руководитель проекта).
Персональный вклад по задачам (EDA, feature engineering, моделирование, валидация, отчёт) — дополните в таблице ниже по факту распределения работ.

| Участник | Фактический вклад |
|----------|-------------------|
| Солдатова Дарья | EDA, feature engineering, отчет |
| Макаров Максим | EDA, feature engineering, моделирование, валидация |
| Кудрявцев Фёдор | EDA, feature engineering, моделирование, валидация |
| Дудкин Геннадий | EDA, feature engineering, моделирование, валидация |
| Орлов Антон | EDA, feature engineering, моделирование, валидация |
| Лапшенков Дмитрий | EDA, feature engineering, моделирование, валидация |

## Структура

```
data/Steel_industry_data.csv   исходные данные (относительный путь, без локальных папок)
app.py, steel_forecast.py        Streamlit-приложение и общий код признаков
EDA_Case_6.ipynb               ноутбук: EDA -> признаки -> валидация -> модели (с сохранёнными выводами)
requirements.txt               зависимости
models/hgb_forecast.joblib     сохранённый Pipeline (предобработка + модель), создаётся ноутбуком
eda_plots/                     графики, сохраняемые ноутбуком
```

## Запуск

```bash
pip install -r requirements.txt
jupyter notebook EDA_Case_6.ipynb      # Restart & Run All, запускать из корня репозитория
```

## Приложение (Streamlit)

```bash
streamlit run app.py      # из корня репозитория; нужны models/hgb_forecast.joblib (создаёт ноутбук) и data/
```

Вкладки: данные (EDA), прогноз на выбранный момент по реальной истории (+ what-if), качество на тесте и permutation importance. Общий код признаков — `steel_forecast.py` (должен совпадать с `build_features` в ноутбуке).

## Ключевые решения

- **Pipeline и пути.** Скейлеры и one-hot находятся внутри `Pipeline` / `ColumnTransformer` и обучаются только на train-фолдах. Путь к данным ищется от текущей папки вверх (`data/Steel_industry_data.csv`) или берётся из переменной окружения `STEEL_DATA_PATH`; пути строятся через `pathlib`.
- **Хронология.** В исходном файле запись `00:00` стоит в конце суток с датой *того же* дня (фактически 24:00). Мы переносим её на +1 день и сортируем ряд до любых операций.
- **Без утечек.** Из признаков исключены `CO2` (расчётная производная таргета) и `Load_Type`; скользящие окна считаются по `shift(1)`.
- **Две постановки.** A — прогноз на 15 мин вперёд (прошлое + календарь); B — оценка по одновременным датчикам без лагов цели (soft-sensor, с A не сравнивается).
- **Валидация.** Отложенный тест — ноябрь–декабрь; на остальном периоде `TimeSeriesSplit(5)`, метрики MAE / RMSE / R² в формате mean ± std.
- **Модели.** Простой baseline: Naive (t-1, t-96, t-672) и LinearRegression / Ridge / Lasso / ElasticNet в `Pipeline`; усложнение — HistGradientBoosting; подбор через `GridSearchCV` / `RandomizedSearchCV`.

Итоговые числа и выводы — в последнем разделе ноутбука.
