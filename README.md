# 🌲 ЭкоПульс

**Прототип системы мониторинга экосистемы** на открытых данных и предобученных моделях
машинного обучения. Система собирает спутниковые снимки, термоточки, погоду, качество
воздуха, кадры фотоловушек и аудиозаписи по одной охраняемой территории, анализирует их
готовыми моделями, находит изменения и аномалии и рассылает оповещения о критических событиях.

Демо-территория: национальный парк «Земля леопарда» (Приморский край).

| Сценарий | Источник данных | Модель / метод | Событие |
|---|---|---|---|
| Пожар на территории | NASA FIRMS (VIIRS) | — | 🔴 критическое |
| Вырубка, гарь, новая дорога | Sentinel-2 L2A | NDVI / dNBR, ConvNeXt-EuroSAT | 🟠 высокое |
| Загрязнение воздуха | Open-Meteo (CAMS) | порог + Isolation Forest | 🟠 высокое |
| Бензопила, выстрел, двигатель | аудиорегистраторы (демо: ESC-50) | AST (AudioSet) | 🔴 критическое |
| Голоса птиц | аудиорегистраторы | BirdNET v2.4 | для учёта видов |
| Животные, люди, транспорт | фотоловушки (демо: Caltech Camera Traps) | MegaDetector v6 + BioCLIP | 🟡 человек в зоне |
| Исчезновение вида | история встреч на фотоловушках | сравнение с прошлыми годами | 🟡 среднее |
| Необычная погода | Open-Meteo (ERA5) | робастный z-score | ⚪ для сведения |

Подробное описание решения, архитектуры и бизнес-задачи: [docs/solution.md](docs/solution.md).

![Спутник: снимки «до / после» и найденные изменения](docs/img/satellite.png)

---

## Содержание

1. [Быстрый старт](#быстрый-старт)
2. [Установка](#установка)
3. [Использование](#использование)
4. [Предобученные модели](#предобученные-модели)
5. [Данные](#данные)
6. [Структура проекта](#структура-проекта)
7. [Настройка и оповещения](#настройка-и-оповещения)
8. [Тесты и качество кода](#тесты-и-качество-кода)
9. [Ограничения прототипа](#ограничения-прототипа)

---

## Быстрый старт

```bash
git clone <адрес репозитория> ecopulse && cd ecopulse
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt                     # с моделями; ~3 ГБ вместе с PyTorch
ecopulse run                                           # загрузка + анализ + оповещения
streamlit run app/dashboard.py                         # дашборд: http://localhost:8501
```

Первый запуск занимает 15–30 минут: скачиваются веса моделей (~1 ГБ), архив ESC-50 (~600 МБ),
метаданные фотоловушек (9 МБ) и 60 кадров. Повторные запуски используют кэш.

## Установка

Требуется **Python 3.10+**. Видеокарта не нужна: все модели работают на CPU.

> **Intel Mac (x86_64):** PyTorch для этой платформы выпускается только до версии 2.2.2,
> поэтому используйте Python 3.11 и перед установкой выполните
> `pip install "torch==2.2.2" "numpy<2"`.

**Без установки — в Google Colab.** Откройте [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb)
в Colab, выполните «Среда выполнения → Выполнить всё» и загрузите архив проекта
(*Code → Download ZIP*). Ноутбук поставит зависимости, прогонит тесты и весь конвейер
с моделями и сохранит отчёт с метриками качества.

Есть два варианта установки:

```bash
# 1. Полный: данные + аналитика + дашборд + предобученные модели
pip install -r requirements-ml.txt

# 2. Лёгкий, без PyTorch: всё, кроме шагов analyze camera / audio и классификации покрова
pip install -r requirements.txt
```

Необязательные ключи (FIRMS, Telegram, Kaggle) задаются в файле `.env`:

```bash
cp .env.example .env   # и заполните нужные строки
```

Без ключей система тоже работает: термоточки берутся из публичной выгрузки FIRMS за 7 дней,
оповещения печатаются в консоль, а шаг Kaggle пропускается с понятным сообщением.

## Использование

Всё управление идёт через команду `ecopulse` (или `python -m ecopulse`):

```bash
ecopulse fetch                    # загрузить все источники
ecopulse fetch weather fires      # только выбранные: weather air fires satellite camera audio kaggle
ecopulse analyze                  # весь анализ: timeseries biodiversity satellite camera audio
ecopulse analyze satellite        # только спутник
ecopulse alerts                   # применить правила, записать события, разослать оповещения
ecopulse run                      # fetch + analyze + alerts
ecopulse status                   # сколько строк в каждой таблице
ecopulse eval-landcover --n 500   # точность модели EuroSAT на тестовой выборке с Hugging Face
```

Если один источник недоступен (нет сети, нет ключа), остальные шаги выполняются.

**Дашборд** (`streamlit run app/dashboard.py`) содержит вкладки:

* **Карта** — граница территории, термоточки, фотоловушки, регистраторы и события по уровням;
* **Спутник** — снимки «до / после», зоны падения NDVI, доли классов земного покрова;
* **Фотоловушки и виды** — встречаемость видов по месяцам, срабатывания правила
  «исчезновение вида», кадры с рамками MegaDetector и видами BioCLIP;
* **Звук** — записи с результатами BirdNET и AST, проигрыватель;
* **Погода и воздух** — временные ряды с отмеченными аномалиями;
* **Журнал событий** — список событий и кнопки «Подтвердить» / «Ложное срабатывание».

![Встречаемость видов на фотоловушках](docs/img/species.png)

**Регулярный запуск.** Чтобы система работала как мониторинг, добавьте задачу в cron:

```cron
0 */3 * * *  cd /path/to/ecopulse && .venv/bin/ecopulse fetch weather air fires && .venv/bin/ecopulse analyze timeseries && .venv/bin/ecopulse alerts
0 6 * * 1    cd /path/to/ecopulse && .venv/bin/ecopulse run
```

## Предобученные модели

Все модели используются **без дообучения**, веса скачиваются автоматически при первом запуске.

| Модель | Где | Что делает в системе | Код |
|---|---|---|---|
| [MegaDetector v6](https://github.com/microsoft/CameraTraps) (`MDV6-yolov9-c`) | Pytorch-Wildlife, веса на Zenodo | Находит на кадре животное, человека, транспорт; отсеивает пустые кадры | `models/camera.py` |
| [BioCLIP](https://huggingface.co/imageomics/bioclip) | Hugging Face | Zero-shot определение вида по вырезанному животному; список видов задаётся в конфиге | `models/camera.py` |
| [BirdNET v2.4 ONNX](https://huggingface.co/tphakala/BirdNET-v2.4) | Hugging Face | 6522 вида птиц по 3-секундным окнам звука 48 кГц | `models/audio.py` |
| [AST AudioSet](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | Hugging Face | Распознаёт бензопилу, выстрел, двигатель (527 классов AudioSet) | `models/audio.py` |
| [ConvNeXt-tiny EuroSAT](https://huggingface.co/mrm8488/convnext-tiny-finetuned-eurosat) | Hugging Face | Класс земного покрова для фрагментов Sentinel-2 64×64 px | `models/landcover.py` |
| Isolation Forest | scikit-learn | Многомерные аномалии в качестве воздуха | `analysis/anomalies.py` |

Как модели используются корректно:

* **Двухступенчатая схема для фотоловушек**, как рекомендуют авторы MegaDetector: детектор
  находит объект, классификатор работает только на вырезанной области с запасом 10%.
* **Сигмоида для многометочных моделей** (BirdNET, AST): в одной записи может звучать и птица,
  и пила, поэтому классы не конкурируют, как при softmax.
* **Вход в формате обучения**: BirdNET получает моно 48 кГц ровно по 3 с, AST — 16 кГц,
  EuroSAT — фрагменты 64×64 пикселя 10 м, как в исходном наборе.
* **Проверка качества на размеченных данных**: `ecopulse analyze camera` сообщает, какую
  долю пустых кадров распознал детектор; `ecopulse eval-landcover` считает точность EuroSAT
  (в Colab: 96.7% на 300 кадрах). Все результаты прогона в Colab собраны в
  [docs/solution.md](docs/solution.md#что-проверено-на-реальных-данных).

## Данные

| Данные | Источник | Ключ | Модуль |
|---|---|---|---|
| Снимки Sentinel-2 L2A | [AWS Open Data, `sentinel-cogs`](https://registry.opendata.aws/sentinel-2-l2a-cogs/) | не нужен | `ingest/satellite.py` |
| Термоточки | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | необязателен | `ingest/fires.py` |
| Погода (ERA5) | [Open-Meteo Historical](https://open-meteo.com/en/docs/historical-weather-api) | не нужен | `ingest/weather.py` |
| Качество воздуха (CAMS) | [Open-Meteo Air Quality](https://open-meteo.com/en/docs/air-quality-api) | не нужен | `ingest/weather.py` |
| Фотоловушки | [Caltech Camera Traps, LILA BC](https://lila.science/datasets/caltech-camera-traps) | не нужен | `ingest/camera_traps.py` |
| Звуки | [ESC-50](https://github.com/karolpiczak/ESC-50) (CC BY-NC) | не нужен | `ingest/audio_samples.py` |
| Качество воздуха, история | [Kaggle: Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) | аккаунт Kaggle | `ingest/kaggle_air.py` |
| Земной покров (оценка модели) | [EuroSAT RGB на Hugging Face](https://huggingface.co/datasets/blanchon/EuroSAT_RGB) | не нужен | `cli.py eval-landcover` |

Все результаты хранятся в одном файле DuckDB `data/ecopulse.duckdb`, скачанные файлы — в `data/raw/`.

## Структура проекта

```
ecopulse/
├── app/dashboard.py            # дашборд Streamlit
├── config.yaml                 # территория, источники, пороги оповещений
├── data/territory/             # контур территории (GeoJSON)
├── docs/solution.md            # описание решения
├── notebooks/colab_run.ipynb   # полный прогон в Google Colab
├── src/ecopulse/
│   ├── cli.py                  # команда ecopulse
│   ├── pipeline.py             # шаги fetch → analyze → alerts
│   ├── config.py, storage.py, geo.py
│   ├── ingest/                 # загрузчики: satellite, fires, weather, camera_traps, audio_samples, kaggle_air
│   ├── models/                 # обёртки моделей: camera, audio, landcover
│   ├── analysis/               # indices (NDVI, dNBR, зоны), anomalies, biodiversity
│   └── alerts/                 # rules (правила событий), notify (Telegram / консоль)
└── tests/                      # pytest, без сети и без весов моделей
```

## Настройка и оповещения

Все параметры — в [`config.yaml`](config.yaml) с комментариями. Главное:

* `territory` — контур (GeoJSON), центр и буфер для термоточек;
* `satellite` — тайл Sentinel-2, окно анализа, даты «до» и «после»;
* `camera_traps.species_candidates` — список видов для BioCLIP (латинские названия);
* `alerts` — все пороги: падение NDVI, площадь, PM2.5 / NO2, доля для «исчезновения вида».

**Правила оповещений** (`src/ecopulse/alerts/rules.py`):

| Событие | Условие | Уровень |
|---|---|---|
| Термоаномалия | точка FIRMS внутри территории или в буфере 5 км | критический |
| Гарь / потеря растительности | падение NDVI > 0.2 на участке ≥ 0.5 га; гарь, если dNBR > 0.27 | высокий |
| Загрязнение воздуха | PM2.5 > 35 или NO2 > 40 мкг/м³ три часа подряд | высокий |
| Звук угрозы | Chainsaw, Gunshot, Sawing… с уверенностью ≥ 0.7 | критический |
| Человек / транспорт на фотоловушке | детекция MegaDetector | средний |
| Исчезновение вида | встреч за 30 дней < 30% от ожидаемого по прошлым годам | средний |
| Аномалия погоды / воздуха | \|z\| > 4 или Isolation Forest | низкий |

Рассылаются свежие (за 7 дней) события уровня «средний» и выше. Повторные запуски не
дублируют события, а статус, проставленный человеком в дашборде, сохраняется.

**Telegram.** Создайте бота у @BotFather, напишите ему, узнайте `chat_id` через
`https://api.telegram.org/bot<токен>/getUpdates` и впишите `TELEGRAM_BOT_TOKEN`
и `TELEGRAM_CHAT_ID` в `.env`.

## Тесты и качество кода

```bash
pip install -e ".[dev]"
pytest          # 33 теста: парсеры, хранилище, индексы, аномалии, правила, сквозной сценарий
ruff check .    # линтер
```

Тесты не ходят в сеть и не загружают веса моделей, поэтому проходят за пару секунд.

## Ограничения прототипа

* **Граница парка упрощена** до прямоугольника. Для внедрения нужен официальный контур ООПТ.
* **Фотоловушки и аудио — демо-наборы не из парка.** Caltech Camera Traps снят в Калифорнии,
  ESC-50 — коллекция звуков без координат. На карте камеры и регистраторы размещены условно,
  чтобы показать работу системы. Список видов для BioCLIP включает и фауну Приморья,
  и виды из демо-набора; в реальной системе он сокращается до местной фауны.
* **Спутниковый анализ идёт по небольшому окну 8×9 км** внутри парка, чтобы снимки читались
  за секунды. Окно и даты меняются в `config.yaml`. На демо-окне система находит две узкие
  полосы потери растительности между маем 2024 и маем 2025 (похоже на новые лесные дороги).
* **Облачность** маскируется по карте классификации Sentinel-2 (SCL) с буфером 200 м;
  тонкую дымку маска может пропустить.
* **Kaggle-набор качества воздуха** относится к Индии и нужен только для демонстрации детектора
  аномалий на длинном ряду. Воздух над парком берётся из модели CAMS через Open-Meteo.

## Лицензия

Код — MIT (см. [LICENSE](LICENSE)). Данные и веса моделей распространяются на условиях
их авторов: ESC-50 — CC BY-NC 3.0, Caltech Camera Traps — CDLA-Permissive,
BirdNET — CC BY-NC-SA 4.0, остальные — по ссылкам в таблицах выше.
