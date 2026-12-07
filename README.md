# Перевод шумерских текстов

Нейросетевая система перевода шумерских текстов в латинской транслитерации на
английский язык. Она предназначена для предварительного перевода оцифрованных
документов с последующей проверкой специалистом. Пакет называется `sumbase`.

---

## Содержание проекта

### Постановка задачи

Задача проекта — создать нейросетевую систему, которая переводит шумерские тексты
в латинской транслитерации на английский язык. Основной результат —
воспроизводимый путь от загрузки реального корпуса до обучения и запуска модели.
OCR изображений табличек и преобразование клинописных знаков в транслитерацию
рассматриваем как отдельные расширения за пределами основной задачи и в этом
репозитории не реализуем.

### Формат входных и выходных данных

Вход системы — одна строка шумерской транслитерации или пакет строк UTF-8. Выход —
по одной строке английского перевода на каждый входной пример. Обучающие данные
храним в [JSONL](https://jsonlines.org/) с полями `id`, `src` и `tgt`, отдельно
для `train`, `valid` и `test`. Например, `src`: «1(disz) udu niga», `tgt`:
«1 grain-fed sheep». Текст имеет переменную длину. Для входа и цели задаём предел
128 токенов [ByT5](https://huggingface.co/google/byt5-small); поскольку модель
работает с байтами, это не 128 слов. Длинные примеры при обучении отбрасываются,
при оценке — усекаются; долю исключений и усечений фиксируем в логах.

### Метрики

Основная метрика — [chrF](https://aclanthology.org/W15-3049/) по символьным
n-граммам; дополнительно считаем corpus BLEU, CER и долю точных совпадений. Для
BLEU и chrF используем [SacreBLEU](https://github.com/mjpost/sacrebleu). Все модели
сравниваем на одном тесте. Ориентиры на исходном тесте: предобученная модель —
BLEU 12.12 и chrF 48.40; translation memory — BLEU 24.53 и chrF 44.42. Плановая
цель после дообучения — chrF не ниже 50 и BLEU не ниже 25 на том же протоколе.

### Валидация

Используем опубликованное разбиение train/dev/test корпуса CDLI. Перед обучением
на этапе `prepare` убираем точные дубликаты в train и фиксируем долю входов test,
встречавшихся в train (`test_src_seen_in_train_pct` в `stats.json`).
Гиперпараметры выбираем по valid, лучший чекпоинт — по chrF; test используем для
итоговой оценки. Фиксируем seed 42, ревизию источника и версию кода (git commit id
пишется в MLflow).

### Данные

Основной источник — реальные параллельные шумерско-английские тексты
[CDLI](https://github.com/cdli-gh/Semi-Supervised-NMT-for-Sumerian-English)
(MIT License), подкорпус `UrIIILineByLine`. Начальная конфигурация: до 5000
обучающих и 400 валидационных пар, тест без ограничения. Данные версионируются
через [DVC](https://dvc.org/); при отсутствии кэша DVC корпус скачивается из
открытого источника функцией `download_data()`. Синтетические данные для основной
задачи не используем.

### Моделирование

**Бейзлайн.** Translation memory: по символьным TF-IDF n-граммам (2–4) находим
наиболее похожую строку в train и возвращаем её перевод. Дополнительно оцениваем
готовую модель [`praeclarum/cuneiform`](https://huggingface.co/praeclarum/cuneiform)
без дообучения (zero-shot). Все методы получают одинаковый тест.

**Основная модель.** [`google/byt5-small`](https://huggingface.co/google/byt5-small) —
encoder-decoder Transformer, работающий с UTF-8 байтами. Дообучаем на парах
транслитерация → перевод с cross-entropy и label smoothing. Начальные параметры:
AdamW, lr 5e-4, batch size 32, до 20 эпох, warmup 5%, weight decay 0.01, label
smoothing 0.1; ранняя остановка после трёх проверок без улучшения chrF. Для
итоговой генерации — beam search с четырьмя лучами. Обучение организовано через
[Trainer из Transformers](https://huggingface.co/docs/transformers/main_classes/trainer),
конфигурация — через [Hydra](https://hydra.cc/), логирование — в
[MLflow](https://mlflow.org/).

---

## Технические детали

### Setup

Нужны Python 3.10–3.12 и [uv](https://docs.astral.sh/uv/) 0.10 или новее. Все
версии зафиксированы в `uv.lock`. Команды выполняются из корня репозитория.

```sh
uv sync --locked --extra cpu --extra train --extra data
uv run --no-sync pre-commit install
uv run --no-sync pre-commit run --all-files
uv run --no-sync python -m pytest
```

- `--extra cpu` — колёса PyTorch для CPU; для NVIDIA используйте `--extra cu128`
  (эти варианты взаимоисключающие).
- `--extra train` — обучение, метрики, MLflow и графики.
- `--extra data` — DVC для данных.

Для минимальной установки инференса достаточно: `uv sync --locked --no-dev --extra cpu`.

### Данные (DVC)

Данные под управлением DVC (`data/mt.dvc`). Скачивание встроено в команды `train`
и `evaluate`: если готовых файлов нет, выполняется `dvc pull`, а при отсутствии
кэша — скачивание корпуса CDLI из открытого источника. Можно вызвать явно:

```sh
uv run --no-sync sumbase download --config configs/mt_byt5.yaml
```

Локальный DVC-remote настроен в `.dvc/config` (папка `.dvc-storage`); команда
может хранить данные и веса в общем хранилище через `dvc push` / `dvc pull`.

### Train

Полный путь обучения на корпусе CDLI:

```sh
uv run --no-sync sumbase prepare  --config configs/mt_byt5.yaml
uv run --no-sync sumbase baseline --config configs/mt_byt5.yaml --kind tm
uv run --no-sync sumbase train    --config configs/mt_byt5.yaml
uv run --no-sync sumbase evaluate --config configs/mt_byt5.yaml --split test
```

Конфигурация собирается Hydra из групп `data`, `model`, `train`, `generation`,
`logging` (см. `configs/`). Переопределения в стиле Hydra:

```sh
uv run --no-sync sumbase train --config configs/mt_byt5.yaml -o train.batch_size=8 -o train.epochs=1
```

Быстрая проверка пайплайна на крошечной модели со случайными весами (это проверка
исполнения, а не оценка качества):

```sh
uv run --no-sync sumbase prepare --config configs/smoke/mt.yaml
uv run --no-sync sumbase train   --config configs/smoke/mt.yaml
```

### Logging

Метрики, функции потерь, гиперпараметры и версия кода (git commit id) пишутся в
MLflow. Адрес сервера задаётся в `configs/logging/mlflow.yaml`
(`tracking_uri: http://127.0.0.1:8080`). Если сервер недоступен, логи уходят в
локальный `sqlite:///mlflow.db`, а обучение не прерывается. Графики обучения
(train loss, chrF, BLEU, CER) сохраняются в `plots/<run_name>/`.

Поднять сервер локально для тестов:

```sh
uv run --no-sync mlflow server --host 127.0.0.1 --port 8080
```

### Production preparation

После обучения каталог запуска (`runs/<run_name>/`) содержит `config.yaml` и
`model/` с весами, конфигурацией Hugging Face и токенизатором — это и есть
комплектация поставки модели для инференса. Экспорт в ONNX и сервинг описаны
в разделе Infer ниже.

### Infer

Перевод новых строк обученной моделью. Формат входа — UTF-8, один пример на
строку шумерской транслитерации.

```sh
# одна строка
uv run --no-sync sumbase predict --run runs/mt_byt5_small --text "1(disz) udu niga"

# файл: один пример на строку, результат в TSV (вход \t перевод)
uv run --no-sync sumbase predict --run runs/mt_byt5_small --input input.txt --output predictions.tsv
```

Пример файла `input.txt`:

```
1(disz) udu niga
kiszib3 ad-da
gesz la-ba-an-tuku-am3
```

### Docker

```sh
docker compose build cpu
docker compose run --rm cpu python -m sumbase info
```

Для CUDA используется сервис `gpu`. Сборка образа требует сети.
