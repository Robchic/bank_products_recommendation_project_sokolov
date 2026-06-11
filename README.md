# Рекомендации банковских продуктов

Проект решает задачу next-product recommendation: по ежемесячному снимку клиента банк получает список продуктов, которые клиент с наибольшей вероятностью купит в следующем месяце.

Основная модель — единый бинарный ранжировщик клиент–продукт на LightGBM. Для каждого клиента сервис формирует кандидатов только из продуктов, которых у клиента ещё нет, оценивает вероятность покупки и возвращает top-7.

## Почему задача решается как ранжирование

Продуктовых колонок 24, и клиент может купить больше одного продукта за месяц. Поэтому обычная multiclass-классификация не подходит: классы не взаимоисключающие. Multi-label модель тоже возможна, но для слабой ВМ менее удобна, потому что обычно требует либо 24 моделей, либо тяжёлого multi-output пайплайна.

Выбран подход candidate ranking:

1. Берём клиента в месяце `t`.
2. Формируем продукты-кандидаты, которых у клиента ещё нет.
3. Цель `1`, если продукт появился в месяце `t+1`; иначе `0`.
4. Модель ранжирует пары «клиент — продукт».
5. В API отдаём top-k продуктов.

Такой подход экономит память, масштабируется на новые продукты и напрямую оптимизируется под бизнес-сценарий рекомендаций.

## Данные

Используется датасет Santander Product Recommendation / `train_ver2.csv.zip`.

Исходный CSV после распаковки занимает около 2.3 ГБ, поэтому проект не читает его целиком в память. Для экспериментов и production training используется потоковая загрузка месячных snapshot-ов.

В проектном ноутбуке использованы месяцы:

- train: `2016-02 -> 2016-03`, `2016-03 -> 2016-04`;
- validation: `2016-04 -> 2016-05`.

Это временной split, а не случайное перемешивание: мы имитируем реальный прогноз следующего месяца.

## Основные метрики

Главная метрика — `MAP@7`, потому что API возвращает ранжированный список рекомендаций.

Дополнительно считаются:

- `Recall@7`: доля реально купленных новых продуктов, попавших в top-7;
- `Precision@7`: средняя точность top-7;
- `MAP@7 positive users`: качество ранжирования среди клиентов, у которых был хотя бы один новый продукт;
- `MAP@7 all users`: более строгая версия, где клиенты без покупок дают нулевой вклад.

Финальная выбранная модель:

- model: `lgbm_tuned_3`;
- `MAP@7 all users`: `0.025108`;
- `MAP@7 positive users`: `0.834663`;
- `Recall@7 positive users`: `0.987677`;
- `Precision@7 positive users`: `0.181740`.

## Сравнение моделей

В экспериментах сравнивались:

1. Popularity baseline — рекомендует самые частые новые продукты из train-периода.
2. SGD log-loss — линейная модель по тем же candidate-признакам.
3. LightGBM baseline.
4. Несколько LightGBM-конфигураций с подбором гиперпараметров.

Лучший вариант — LightGBM с параметрами:

```text
n_estimators=160
learning_rate=0.03
num_leaves=63
min_child_samples=80
subsample=0.80
colsample_bytree=0.90
reg_lambda=3.0
n_jobs=2
```

Подбор намеренно компактный, потому что проект рассчитан на слабую Яндекс ВМ: 2 CPU, 8 GB RAM, без GPU.

## Структура проекта

```text
.
├── artifacts/
│   ├── experiment_metrics.csv
│   ├── metrics.json
│   ├── feature_importance_top30.png
│   └── ...
├── data/
│   └── README.md
├── models/
│   └── bank_product_recommender.joblib
├── notebooks/
│   └── 01_eda_modeling_production.ipynb
├── scripts/
│   ├── run_training.sh
│   └── start_mlflow.sh
├── src/
│   └── bank_product_recommender/
│       ├── api.py
│       ├── config.py
│       ├── features.py
│       ├── inference.py
│       ├── metrics.py
│       ├── schemas.py
│       └── train.py
├── Dockerfile
├── docker-compose.yml
├── monitoring.md
├── README.md
└── requirements.txt
```

## Быстрый запуск API

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export PYTHONPATH=$(pwd)/src
uvicorn bank_product_recommender.api:app --host 0.0.0.0 --port 8000
```

Проверка:

```bash
curl http://localhost:8000/health
```

Пример запроса:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "top_k": 7,
    "clients": [
      {
        "fecha_dato": "2016-05-28",
        "ncodpers": 123456,
        "ind_empleado": "N",
        "pais_residencia": "ES",
        "sexo": "H",
        "age": 35,
        "fecha_alta": "2014-01-10",
        "ind_nuevo": 0,
        "antiguedad": 28,
        "indrel": 1,
        "indrel_1mes": "1",
        "tiprel_1mes": "A",
        "indresi": "S",
        "indext": "N",
        "canal_entrada": "KHE",
        "indfall": "N",
        "tipodom": 1,
        "cod_prov": 28,
        "nomprov": "MADRID",
        "ind_actividad_cliente": 1,
        "renta": 120000,
        "segmento": "02 - PARTICULARES",
        "ind_cco_fin_ult1": 1,
        "ind_recibo_ult1": 0
      }
    ]
  }'
```

Отсутствующие продуктовые признаки API заполнит нулями. В реальном продакшене лучше передавать полный snapshot клиента.

## Запуск в Docker

```bash
docker compose up --build
```

После запуска:

- API: `http://localhost:8000`;
- healthcheck: `http://localhost:8000/health`;
- Prometheus metrics: `http://localhost:8000/metrics`.

## MLflow

Запуск Tracking Server:

```bash
bash scripts/start_mlflow.sh
```

После этого обучение можно запускать с MLflow-логированием:

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
export PYTHONPATH=$(pwd)/src

python -m bank_product_recommender.train \
  --data-path data/train_ver2.csv.zip \
  --output-model models/bank_product_recommender.joblib \
  --mlflow
```

## Обучение

Положите `train_ver2.csv.zip` в `data/` и запустите:

```bash
bash scripts/run_training.sh
```

Скрипт:

- потоково читает только нужные месяцы;
- формирует candidate dataset;
- обучает LightGBM;
- считает validation-метрики;
- сохраняет `models/bank_product_recommender.joblib`;
- сохраняет JSON с метриками рядом с моделью.

## Мониторинг

Сервис отдаёт Prometheus-метрики:

- количество запросов;
- ошибки;
- latency предсказаний;
- количество обработанных клиентских snapshot-ов;
- распределение top-1 рекомендованных продуктов.

Подробности — в `monitoring.md`.

## Дообучение

Рекомендуемый production-цикл:

1. Раз в месяц получить новый snapshot.
2. Построить новые пары `t -> t+1`.
3. Переобучить модель на последних 2–4 переходах.
4. Сравнить новую модель с текущей по `MAP@7`, `Recall@7`, стабильности top-рекомендаций и бизнес-ограничениям.
5. Зарегистрировать новую версию в MLflow Model Registry.
6. Выкатить через Docker image с новой моделью.
7. Мониторить drift признаков и деградацию конверсии рекомендаций.
