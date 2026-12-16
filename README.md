# Переранжирование VK MARCO

Финальный проект курса «Информационный поиск и ранжирование». Автор — Равиль Гареев, Kaggle — `raviol` (Ravil Gareev).

Для каждой пары из `objects.csv` модель выставляет скор релевантности. Исходная версия с CatBoostRanker использует точные и нормализованные совпадения, признаки Title, Body и URL, ранги внутри запроса и близость слов. В первой серии экспериментов сравнивались также BM25F, компактная MLP и ансамбли.

**Локальный результат исходной версии — 0,6047 nDCG@10** на 2 181 отложенном запросе. BM25F с параметрами ДЗ2 на той же выборке даёт 0,5939.

## Структура репозитория

```text
├── solution.py       # основной запуск и обучение
├── submission.csv    # лучший сабмит Kaggle (0,64227)
├── src/              # Python-модули ранжирования
│   └── cpp/          # C++-экстракторы признаков и фрагментов
├── configs/          # конфигурация MiniLM
├── models/           # готовые веса и конфигурации v1, v2
├── results/          # метрики и результаты v1, v2, v3
├── docs/             # отчёты и презентации
│   ├── reports/
│   └── slides/
└── requirements*.txt
```

Исходные данные соревнования и скачанные ONNX-веса не хранятся в Git; кэш создаётся в `.cache/`. Все команды ниже запускаются из корня.

## Итоговый сабмит

**0,64227 nDCG@10** на публичном лидерборде Kaggle, на **0,01139** выше CatBoost v2. CatBoost ранжирует все пары из теста, затем MiniLM оценивает 16 лучших кандидатов каждого запроса. Для итогового порядка скоры стандартизуются внутри этого списка и смешиваются с весами 25% CatBoost и 75% MiniLM.

| Метод | Локальный holdout, 850 запросов | Публичный Kaggle |
|---|---:|---:|
| CatBoost v2 | 0,6325 | 0,63088 |
| CatBoost 35% + MiniLM 65%, top-16 | 0,6465 | 0,64155 |
| CatBoost 25% + MiniLM 75%, top-16 | 0,6453 | **0,64227** |

### Воспроизведение

Проверено на Apple Silicon с Python 3.11, C++17-компилятором и CPU-инференсом ONNX Runtime. На macOS для LightGBM может потребоваться `libomp`. Возьми `objects.csv`, `vkmarco-doceval-queries.tsv` и `vkmarco-docs.tsv` из [вкладки Data соревнования](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data). Веса CatBoost уже лежат в `models/v2/`. Команды выполняются из корня репозитория.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_semantic.txt
mkdir -p .cache/minilm
model_url=https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/1427fd652930e4ba29e8149678df786c240d8825
curl -fL "$model_url/onnx/model_qint8_arm64.onnx" -o .cache/minilm/model_qint8_arm64.onnx
curl -fL "$model_url/tokenizer.json" -o .cache/minilm/tokenizer.json
python solution.py /path/to/competition-data --semantic --minilm-weight 0.75 --threads 5 --submission-file submission_v3_minilm.csv
```

Корпус занимает 16,8 ГБ. Для теста подготовка признаков CatBoost на Apple Silicon занимала около 108 секунд с пустым кэшем. Затем строится каталог фрагментов размером около 101 МиБ и MiniLM оценивает 31 768 из 63 546 пар. Нейросетевой этап занимает несколько минут и записывает промежуточные скоры в кэш. Веса и токенизатор MiniLM занимают около 129 МиБ. GPU не требуется. Кэшированный прогон побайтно воспроизводит отправленный CSV с SHA-256 `2f5c0ac5a82cb6f3fa7666c491e17a0acf2a3dbf05c312f80d382d420e66e47a`.

- [Отчёт о семантическом переранжировании](docs/reports/REPORT_V3.md)
- [Слайды защиты](docs/slides/slides_v3.pdf)

## Улучшенный сабмишн

Итоговый вариант второй версии — **CatBoost с признаками фрагментов и категориальным доменом**. Средний nDCG@10 на общем holdout составил **0,6301** против **0,6053** у CatBoost с прежними признаками при том же протоколе. Финальная модель переобучена на всех 14 543 размеченных запросах.

Во второй версии сравниваются CatBoost, LightGBM с `rank_xendcg` и LambdaRank, Listwise MLP и ансамбли. К исходным признакам добавлены совпадения в окнах Body, символьные триграммы, совпадения чисел и признаки домена. Выбор модели сделан по двум dev-выборкам. Первоначальный результат на публичном Kaggle составляет **0,60712**.

Для запуска нужны Python 3.11 и компилятор C++17 под именем `c++`. Для LightGBM на macOS требуется OpenMP (например, `libomp` из Homebrew). Код рассчитан на CPU. Команды запускаются из каталога проекта.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python solution.py /path/to/competition-data --submission-file submission_v2.csv
```

Конфигурация и веса хранятся в `models/v2/`. Для запуска с готовыми весами нужны корпус, тестовые запросы и `objects.csv`. Код строит два набора признаков проходами по корпусу и сохраняет их в кэш. На Apple Silicon подготовка признаков для теста с пустым кэшем заняла около 108 секунд. Кэши для совместного расчёта train и test занимают около 186 МиБ. Для повторного обучения и сравнения методов добавь `--train` и файлы обучающих запросов и оценок.

- [Отчёт о сравнении новых методов](docs/reports/REPORT_V2.md)
- [Обновлённые слайды защиты](docs/slides/slides_v2.pdf)
- [Подробные метрики новой версии](results/v2/metrics.json)

## Как воспроизвести исходный сабмишн

Нужны Python 3.11, C++17-компилятор под именем `c++` и файлы из [вкладки Data соревнования](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data). GPU для обучения и инференса не требуется. Готовые веса находятся в `models/v1/model.cbm`, конфигурация выбора модели — в `models/v1/model.json`. Для инференса используются `vkmarco-docs.tsv`, `vkmarco-doceval-queries.tsv` и `objects.csv`.

Запускать из каталога проекта.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.baseline_solution /path/to/competition-data --submission-file submission_v1.csv
```

Первый запуск читает полный корпус размером 16,8 ГБ и сохраняет вычисленные признаки в `.cache`. На Apple Silicon инференс с пустым кэшем занял 67 секунд и побайтно воспроизвёл CSV. Обработка train и test заняла 72 секунды, обучение и сравнение моделей после подготовки признаков — 96 секунд. Временный кэш train и test занимает около 106 МиБ. Для обучения можно выделить 2 ГиБ оперативной памяти и 1 ГиБ свободного места сверх исходных данных.

## Как повторить сравнение моделей

Для обучения нужны также `vkmarco-doctrain-queries.tsv` и `vkmarco-doctrain-qrels.tsv`. Параметры разбиения зафиксированы в коде. Команда пересчитает метрики, сохранит финальные веса и запишет CSV.

```bash
python -m src.baseline_solution /path/to/competition-data --train --submission-file submission_v1.csv
```

Отдельный прогон BM25F с параметрами ДЗ2.

```bash
python -m src.baseline_solution /path/to/competition-data --baseline --submission-file submission_bm25f.csv
```

- [Отчёт с результатами](docs/reports/REPORT.md)
- [Слайды защиты](docs/slides/slides.pdf)
- [Метрики экспериментов](results/v1/metrics.json)
