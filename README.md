# Извлечение цены покупателя из диалогов Авито

Решение тестового задания Avito Bootcamp. По переписке покупателя и продавца нужно извлечь **максимальную цену, которую покупатель готов заплатить**. Ответ — точный фрагмент исходной реплики с сохранением пробелов, разделителей и сокращений или `NONE`, если подходящей цены нет.

## Эксперимент

1. **Генерация кандидатов.** Регулярные выражения выделяют возможные цены в репликах покупателя. На `train` генератор нашёл точный фрагмент для **6 688 из 6 778** диалогов с ценой (**98,67%**).
2. **Базовый CatBoost.** Модель оценивает каждый фрагмент по формату и величине суммы, позиции в диалоге и признакам соседних реплик. Кандидат с наивысшей оценкой становится ответом, если проходит порог своей категории.
3. **CatBoost с RuBERT.** К табличным признакам добавляются эмбеддинги реплики покупателя и соседних сообщений. [RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2) используется как замороженный ONNX INT8-энкодер на CPU.
4. **Ансамбль.** Оценки двух моделей смешиваются с отдельным весом и порогом `NONE` для каждой категории.

В `train` — 19 876 диалогов, в `val` — 3 621, в `test` — 3 349. Веса и пороги подобраны по внефолдовым предсказаниям на трёх фолдах `train`. Записи с одинаковым `chat_id` попадают в один фолд. Итоговая оценка — на исходном `val`, где у двух диалогов последовательность реплик полностью совпадает с диалогами из `train`.

## Результаты

Основная метрика — среднее F1 по четырём категориям. Истинно положительный ответ — цена, которая посимвольно совпадает с эталоном.

| Категория | CatBoost | CatBoost + RuBERT | Ансамбль |
|---|---:|---:|---:|
| Goods | **0,920128** | 0,911717 | 0,912560 |
| Transport | 0,913333 | 0,913828 | **0,915390** |
| Realty | 0,823151 | 0,817337 | **0,824615** |
| Services | 0,673469 | **0,685714** | 0,680000 |
| **Macro-F1** | 0,832520 | 0,832149 | **0,833141** |

Ансамбль дал лучший Macro-F1 с приростом **0,062 п. п.** к базовому CatBoost. Контекст RuBERT сильнее всего помог в Services, где CatBoost с эмбеддингами улучшил F1 на 1,22 п. п. Для сдачи подготовлен [файл ансамбля](outputs/ensemble/answer.csv) с 3 349 предсказаниями для `test`.

## Файлы проекта

| Файл | Назначение |
|---|---|
| [`01_candidate_coverage.ipynb`](01_candidate_coverage.ipynb) | Покрытие эталонных цен и анализ пропусков генератора кандидатов. |
| [`02_catboost_baseline.ipynb`](02_catboost_baseline.ipynb) | Обучение и оценка CatBoost на табличных признаках. |
| [`03_transformer_ranker.ipynb`](03_transformer_ranker.ipynb) | Извлечение контекстных признаков RuBERT и обучение CatBoost с ними. |
| [`04_ensemble.ipynb`](04_ensemble.ipynb) | Подбор весов ансамбля, сравнение моделей и выгрузка итоговых предсказаний. |
| [`avito_prices/__init__.py`](avito_prices/__init__.py) | Инициализация пакета с общим кодом. |
| [`avito_prices/data.py`](avito_prices/data.py) | Чтение и проверка CSV с диалогами. |
| [`avito_prices/candidates.py`](avito_prices/candidates.py) | Поиск фрагментов, которые могут содержать цены. |
| [`avito_prices/features.py`](avito_prices/features.py) | Сбор табличных признаков для каждого кандидата. |
| [`avito_prices/baseline.py`](avito_prices/baseline.py) | Обучение CatBoost, кросс-валидация, пороги, метрики и запись прогнозов. |
| [`avito_prices/transformer.py`](avito_prices/transformer.py) | Подготовка текстового контекста и вычисление эмбеддингов RuBERT. |
| [`avito_prices/ensemble.py`](avito_prices/ensemble.py) | Смешивание оценок двух моделей и подбор весов по категориям. |
| [`encoder.onnx`](models/rubert-tiny2/encoder.onnx), [`tokenizer.json`](models/rubert-tiny2/tokenizer.json) | Энкодер RuBERT-tiny2 в ONNX INT8 и его токенизатор. |
| [`requirements.txt`](requirements.txt), [`.gitignore`](.gitignore) | Зависимости Python и правила исключения локальных файлов из Git. |

Выгрузки имеют один формат — `chat_id,target_price`.

| Модель | Предсказания на `val` | Предсказания на `test` |
|---|---|---|
| CatBoost | [`val_results.csv`](outputs/catboost/val_results.csv) | [`answer.csv`](outputs/catboost/answer.csv) |
| CatBoost + RuBERT | [`val_results.csv`](outputs/transformer/val_results.csv) | [`answer.csv`](outputs/transformer/answer.csv) |
| Ансамбль | [`val_results.csv`](outputs/ensemble/val_results.csv) | [`answer.csv`](outputs/ensemble/answer.csv) |

## Как запустить

1. Установите зависимости в Python-окружение, выбранное в качестве ядра ноутбуков.

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Поместите `train.csv`, `val.csv` и `test.csv` из задания в `data/Данные_для_кандидатов/`.
3. Запустите ноутбуки `01`–`04` из корня проекта. Для получения финального CSV достаточно запустить `04_ensemble.ipynb`. Он обучает обе модели на CPU и записывает результат в `outputs/ensemble/answer.csv`.
