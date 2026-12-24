<h1 align="center">Новостной граф → прогноз нефтяного баланса</h1>

<p align="center">
  <i>Используем новости и структуру нефтяной инфраструктуры, чтобы прогнозировать<br>
  inventory surprise и торговать WTI calendar spread</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Deep_Learning-GNN-blue" alt="Deep Learning">
  <img src="https://img.shields.io/badge/Domain-Oil_Market-black" alt="Oil Market">
  <img src="https://img.shields.io/badge/Output-Trading_Signal-green" alt="Trading Signal">
  <img src="https://img.shields.io/badge/Курсовая_работа-2026%2F2027-orange" alt="Курсовая работа">
</p>

---

## Сервис FastAPI

**Чекпойнт 4 · BASE.** В команде трое участников BASE и один участник PRO.
24 декабря 2026 года Павел Ахтямов разрешил нашей команде сдать чекпойнт
по требованиям BASE, хотя Роман Сергунцов учится в PRO.

[Открыть сервис](https://serguntsov.ru/) · [Swagger UI](https://serguntsov.ru/docs) · [Вклад участников](#состав-команды)

Шесть моделей OLS и Ridge прогнозируют отклонение недельного изменения запасов
нефти в США от консенсуса. [Результаты исследования](docs/news_pipeline_and_baseline_report_ru.md)
проверяются на 96 релизах EIA с 2 января 2025 по 28 октября 2026 года.
Коэффициенты и недельные признаки входят в `src/service/regression.json`.
Для запуска не нужны полные тексты статей или ключи источников.

В корне проекта создайте `.env` по образцу `.env.example`. Задайте разные
случайные значения для `POSTGRES_PASSWORD`, `ADMIN_PASSWORD` (от 16 символов)
и `JWT_SECRET` (от 32 символов). Для каждого значения можно выполнить
`openssl rand -hex 32`. Логин по умолчанию — `admin`.

```bash
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:8000/health
curl -fsS 'http://127.0.0.1:8000/experiments?method=ols&limit=3&offset=0'
curl -fsS http://127.0.0.1:8000/forward \
  -H 'Content-Type: application/json' \
  -d '{"model":"m1_counts_ols","release_date":"2025-01-02","article_count":3500}'
```

[Клиент](http://127.0.0.1:8000/) · [Swagger UI](http://127.0.0.1:8000/docs)

При старте Alembic применяет миграции к PostgreSQL. В клиенте выберите модель
и дату релиза. Пустые поля сохраняют архивные значения. Кнопка «Рассчитать
прогноз» записывает сценарий в общую историю. Для удаления одной записи
отправьте `username` и `password` в `POST /token`, вставьте `access_token`
в **Authorize** и выполните `DELETE /history/{prediction_id}`. JWT действует 30 минут.

### Дополнительные задания BASE

| Пункт | Реализация |
|---|---|
| Структура приложения | Маршруты в `app.py`, схемы в `schemas.py`, расчёты в `regression.py`, работа с БД в `database.py`, JWT в `auth.py`. Сессия и проверка прав подключаются через `Depends`. |
| Миграции и настройки | Alembic создаёт таблицы экспериментов и прогнозов. В `.env.example` перечислены настройки без секретов. |
| Docker | `.dockerignore` ограничивает содержимое сборки. Процесс приложения работает с правами `10001:10001`. |
| Тесты | `python3 -m pytest -q tests/service` с установленными зависимостями проекта и группы `tests`. TestClient проверяет `/info`, прогноз, историю, ошибки 422 и 401 и удаление по JWT в отдельной тестовой БД. |
| Фильтры и страницы | [Эксперименты по методу](https://serguntsov.ru/experiments?method=ols&limit=2&offset=0) и [история по модели](https://serguntsov.ru/history?model=m1_counts_ols&limit=10&offset=0). Параметр `limit` задаёт размер страницы, `offset` пропускает первые записи. |
| Изменение данных по JWT | Администратор может удалить один расчёт по его идентификатору. Остальная история и результаты экспериментов сохраняются. |

### Воспроизведение результатов

Для пересчёта распакуйте [снимок от 20.11.2026](https://drive.google.com/file/d/1vbnUTNlZ4WQ1Ms6qebLcQkEqcCYAHy-V/view)
в отдельную папку `snapshot`. Из корня проекта с установленными зависимостями
группы `eda` выполните команды ниже. Экспорт сверяет прогнозы каждой модели
с результатами регрессии перед записью файла.

```bash
PYTHONPATH=eda:src python3 scripts/prepare_monday.py snapshot
python3 scripts/run_baseline_regression.py
PYTHONPATH=src python3 scripts/export_regression.py data/interim/baseline_regression \
  oil-news-graph-dataset-2026-11-20 src/service/regression.json
```

## Работа с репозиторием

### 1. Установка uv

Один раз на машину. [uv](https://docs.astral.sh/uv/) — единственное, что
ставится вручную: Python и пакеты он поднимет сам.

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Можно и так: `brew install uv` (macOS), `pipx install uv` (любая ОС). После
установки перезапустите терминал и проверьте:

```bash
uv --version
```

Отдельно ставить Python не нужно: uv скачает версию, которую требует проект
(3.12, см. `.python-version`), и не тронет системный.

### 2. Окружение проекта

Один раз после клона, из корня репозитория:

```bash
uv sync --all-groups
uv run pre-commit install
```

- `uv sync --all-groups` создаёт `.venv` и ставит все зависимости из `uv.lock`.
- `uv run pre-commit install` включает проверку на `git commit`: `ruff check --fix`
  и `ruff format` по изменённым `.py`-файлам. Настройки ruff лежат в
  `pyproject.toml` и одни на всех.

### 3. Повседневная работа

Команды запускаются через `uv run`: `uv run python ...`, `uv run pytest`,
`uv run jupyter lab`. Новая зависимость добавляется так: `uv add <пакет>`, а
для инструментов разработки — `uv add --group lint <пакет>`. Изменённые
`pyproject.toml` и `uv.lock` коммитятся вместе.

---

## Итоговая тема

> **Прогнозирование неожиданного изменения запасов нефти (inventory surprise) на основе
> динамического гетерогенного графа новостных событий и его применение к торговле
> календарным спрэдом WTI.**

Главная логика работы: **мы не угадываем цену нефти напрямую.** Мы прогнозируем физический
дефицит или избыток, который меняет форму фьючерсной кривой.

Цена нефти включает макроэкономику, курс доллара, геополитику и общий risk appetite.
Календарный спрэд лучше изолирует эффект «нефть сейчас» против «нефти потом».

### Целевая переменная

```
Inventory Surpriseₜ = Actual ΔStocksₜ − Consensusₜ
Spread              = F_near − F_far
```

### Ключевой вопрос исследования

**Есть ли в новостном графе информация, которой ещё нет в ожиданиях аналитиков и в текущем
спрэде?** Основная проверка — дают ли GNN-признаки прирост качества сверх истории EIA,
консенсуса и текущей формы фьючерсной кривой.

---

## Состав команды

| Участник | GitHub | Зона ответственности в чекпойнте 4 |
|:--|:--|:--|
| Лященко Андрей · BASE | [@stirringrook](https://github.com/stirringrook) | Фильтры и пагинация в `GET /experiments` и `GET /history`. Тесты API на pytest и TestClient для проверки прогноза, валидации и доступа по JWT. Восстановление недельных данных из снимка для воспроизведения расчётов сервиса (`prepare_monday.py`). |
| Карих Дмитрий · BASE | [@papafranchesco](https://github.com/papafranchesco) | Маршруты FastAPI и схемы Pydantic, документация Swagger, веб-интерфейс с графиком прогнозов и историей расчётов, инструкция запуска в README. |
| Андреев Иван · BASE | [@xenonblaq](https://github.com/xenonblaq) | Подключение шести обученных моделей к `POST /forward` через экспорт коэффициентов в `regression.json`. Выдача метрик и прогнозов по неделям через `GET /experiments/{id}/metrics`, сравнение моделей по выбранной метрике через `GET /models/compare`. |
| Сергунцов Роман · PRO | [@serguntsov](https://github.com/serguntsov) | Таблицы PostgreSQL и сессии SQLAlchemy, миграции Alembic, выдача и проверка JWT, защита удаления записей из истории, сборка и запуск через Docker Compose. |

## Куратор

| Куратор | GitHub |
|:--|:--|
| Гераськина Надежда | [@NGeraskina](https://github.com/NGeraskina) |

---

## Архитектура пайплайна

```mermaid
flowchart LR
    A["Новости<br/>и события"] --> B["Нефтяной<br/>граф"]
    B --> C["Прогноз<br/>запасов"]
    C --> D["Сигнал<br/>на спрэд"]

    style A fill:#1f2937,stroke:#4b5563,color:#f9fafb
    style B fill:#1e3a5f,stroke:#3b82f6,color:#f9fafb
    style C fill:#1e4620,stroke:#22c55e,color:#f9fafb
    style D fill:#4a2511,stroke:#f59e0b,color:#f9fafb
```

Экономическая цепочка: **новости о нефти → динамический граф → прогноз inventory surprise →
WTI calendar spread.**

---

## Источники данных

| | Блок | Источники | Что берём |
|:--|:--|:--|:--|
| **A** | Новости | Reuters, Bloomberg, GDELT | запросы: `oil`, `refinery`, `outage`, `OPEC`, `pipeline`, `Cushing`, `export`, `import` |
| **B** | Баланс нефти | EIA Weekly Petroleum Status Report | запасы, добыча, импорт, экспорт, загрузка НПЗ, Cushing, PADD |
| **C** | Консенсус | Investing, Trading Economics, Reuters polls, Bloomberg, Refinitiv | forecast перед публикацией EIA |
| **D** | Рынок | CME / NYMEX WTI futures | цены `F_near` и `F_far`, объём, open interest, сроки экспирации |

### Как вычленяем консенсус

1. Берём источники с полем `Forecast`: Investing, Trading Economics.
2. Если есть Bloomberg / Refinitiv — используем их `consensus`.
3. Для Reuters polls парсим текст: _«inventories likely fell by 1.3 million barrels»_.
4. Приводим к одному знаку: **draw — отрицательно**, **build — положительно**.
5. Сохраняем дату релиза и **время доступности** прогноза.

---

## Новости → события → гетерогенный граф

Мы не используем новости как «мешок текстов»: статья превращается в **событие**, а событие —
в часть нефтяной системы.

<table>
<tr><th>Шаг</th><th>Что делаем</th></tr>
<tr>
<td><b>1. Фильтрация</b></td>
<td>Дедупликация, язык, дата публикации. Убираем прямые утечки: API / EIA / аналитические прогнозы.</td>
</tr>
<tr>
<td><b>2. Классы событий</b></td>
<td><code>outage</code>, <code>maintenance</code>, <code>production_change</code>, <code>export/import_change</code>, <code>OPEC_decision</code>, <code>weather</code>, <code>pipeline_issue</code></td>
</tr>
<tr>
<td><b>3. Временной снимок</b></td>
<td>Для недели <code>t</code> строим граф <b>только из событий, известных до публикации отчёта EIA</b>.</td>
</tr>
</table>

### Пример извлечения структуры

> _«Valero temporarily shuts 300,000 bpd Port Arthur refinery for unplanned maintenance»_

`NER + Event extraction` →

| Поле | Значение |
|:--|:--|
| Компания | Valero |
| Объект | Port Arthur refinery |
| Регион | PADD 3 / Gulf Coast |
| Тип события | `outage` / `maintenance` |
| Мощность | 300 kb/d |
| Длительность | если указана в тексте |

### Схема графа

```mermaid
flowchart TD
    N["Новость"] --> E["Событие<br/><i>outage</i>"]
    E --> R["Регион<br/>PADD 3"]
    E --> C["Компания<br/>Valero"]
    E --> F["НПЗ<br/>Port Arthur"]
    F --> P["Продукт<br/>Crude"]
    F -->|"Refinery inputs ↓"| S["Stocks ↑"]

    style N fill:#1f2937,stroke:#6b7280,color:#f9fafb
    style E fill:#4a2511,stroke:#f59e0b,color:#f9fafb
    style R fill:#1e3a5f,stroke:#3b82f6,color:#f9fafb
    style C fill:#1e3a5f,stroke:#3b82f6,color:#f9fafb
    style F fill:#1e3a5f,stroke:#3b82f6,color:#f9fafb
    style P fill:#1e3a5f,stroke:#3b82f6,color:#f9fafb
    style S fill:#1e4620,stroke:#22c55e,color:#f9fafb
```

**Признаки для модели:** GNN-эмбеддинги узлов, число событий по типам и регионам,
«потерянная» мощность НПЗ, центральность событий, давность и вес источника.

---

## Дизайн проверки

Наращиваем информацию по одному блоку, чтобы увидеть вклад каждого.

| Модель | Входы |
|:--|:--|
| **M0** | история EIA |
| **M1** | `+ counts / sentiment` |
| **M2** | `+ text embeddings` |
| **M3** | `+ GNN embeddings` |
| **M4** | `+ consensus + curve` |
| **M5** | `+ GNN + consensus + API` |

**Входы полной модели:** история EIA (запасы, импорт, экспорт, добыча, НПЗ) · графовые
эмбеддинги `h_US`, `h_PADD3`, `h_Cushing` · консенсус рынка · текущий спрэд `F_near − F_far`.

### Метрики

| Группа | Показатели |
|:--|:--|
| Качество прогноза | MAE, RMSE для surprise, точность знака, корреляция с фактом |
| Торговое качество | PnL, Sharpe, max drawdown |

> **Разделение только по времени:** `train → validation → test`. Никакого случайного
> перемешивания — иначе получим утечку из будущего.

---

## Торговый сигнал

| Условие | Позиция |
|:--|:--|
| Ожидаем **draw** сильнее рынка | **Long** `F_near` + **Short** `F_far` |
| Ожидаем **build** сильнее рынка | **Short** `F_near` + **Long** `F_far` |

- **Backwardation:** `F_near > F_far` → спрэд положительный
- **Contango:** `F_near < F_far` → спрэд отрицательный

---

## План работы

```mermaid
gantt
    title План курсовой работы
    dateFormat YYYY-MM-DD
    axisFormat %b
    section Данные
    Сбор и хранение данных      :p1, 2026-10-06, 2026-11-30
    section Новости
    События из текста           :p2, 2026-11-10, 2026-12-25
    section Граф
    Гетерогенный граф           :p3, 2026-12-15, 2027-01-31
    section Модели
    Baseline M0-M2              :p4, 2027-01-20, 2027-02-28
    GNN M3-M5                   :p5, 2027-02-20, 2027-03-31
    section Торговля
    Сигнал и бэктест            :p6, 2027-03-20, 2027-04-30
    section Защита
    Текст и защита              :p7, 2027-04-15, 2027-05-31
```

<details>
<summary><b>Этап 1 · Данные и инфраструктура</b> — октябрь–ноябрь 2026</summary>

- Загрузка истории EIA Weekly Petroleum Status Report (запасы, добыча, импорт, экспорт, загрузка НПЗ, Cushing, PADD)
- Загрузка WTI futures: `F_near`, `F_far`, объём, open interest, календарь экспираций
- Сбор консенсус-прогнозов с фиксацией **времени доступности** каждого прогноза
- Сбор новостного корпуса по ключевым запросам
- Единая схема хранения и таймстемпы доступности для всех источников

**Готово, когда:** собран временной ряд `Inventory Surprise` за весь доступный период, и для
каждой недели известно, какие данные были доступны до публикации отчёта.
</details>

<details>
<summary><b>Этап 2 · Новости → события</b> — ноябрь–декабрь 2026</summary>

- Фильтрация: дедупликация, язык, дата публикации
- Удаление прямых утечек: API / EIA / аналитические прогнозы
- `NER + Event extraction`: компания, объект, регион, тип события, мощность, длительность
- Классификация по семи классам событий
- Ручная валидация выборки извлечённых событий

**Готово, когда:** на размеченной вручную выборке измерено качество извлечения событий и
подтверждено отсутствие утечек.
</details>

<details>
<summary><b>Этап 3 · Построение графа</b> — декабрь 2026 – январь 2027</summary>

- Схема гетерогенного графа: узлы `Новость`, `Событие`, `Регион`, `Компания`, `НПЗ`, `Продукт`
- Недельные временные снимки графа
- Расчёт признаков: «потерянная» мощность НПЗ, центральность событий, давность и вес источника
- Формальная **anti-leakage** проверка: в снимке недели `t` нет событий после релиза EIA

**Готово, когда:** автоматический тест подтверждает, что ни один снимок не содержит
информации из будущего.
</details>

<details>
<summary><b>Этап 4 · Baseline-модели M0–M2</b> — январь–февраль 2027</summary>

- `M0`: только история EIA
- `M1`: `+ counts / sentiment`
- `M2`: `+ text embeddings`
- Фиксация протокола разбиения `train → validation → test` только по времени

**Готово, когда:** MAE / RMSE и точность знака посчитаны для M0–M2 на одном и том же
временном разбиении.
</details>

<details>
<summary><b>Этап 5 · GNN и полные модели M3–M5</b> — февраль–март 2027</summary>

- `M3`: `+ GNN embeddings` (`h_US`, `h_PADD3`, `h_Cushing`)
- `M4`: `+ consensus + curve`
- `M5`: `+ GNN + consensus + API`
- Сравнение вклада каждого блока признаков

**Готово, когда:** измерено, даёт ли `M3` прирост над `M2`, и даёт ли `M5` прирост над `M4` —
то есть содержит ли граф информацию сверх консенсуса и формы кривой.
</details>

<details>
<summary><b>Этап 6 · Торговая часть и бэктест</b> — март–апрель 2027</summary>

- Правило перехода от прогноза к позиции на calendar spread
- Бэктест только по времени, с учётом издержек и сроков экспирации
- PnL, Sharpe, max drawdown

**Готово, когда:** есть кривая PnL на тестовом периоде и ответ, связан ли прогноз surprise с
фактическим изменением спрэда.
</details>

<details>
<summary><b>Этап 7 · Текст курсовой и защита</b> — апрель–май 2027</summary>

- Описание данных, методологии, результатов и ограничений
- Воспроизводимость: фиксация версий данных и кода
- Подготовка презентации и защита

**Готово, когда:** работа сдана и защищена.
</details>

---

## Ожидаемый вывод

> Если GNN улучшает прогноз inventory surprise, и этот прогноз связан с изменением спрэда,
> значит **новостной граф содержит применимую рыночную информацию.**

---

## Структура репозитория

```
.
├── data/            # сырые и обработанные данные (не коммитим)
├── notebooks/       # исследовательские ноутбуки
├── src/
│   ├── ingest/      # загрузка EIA, futures, консенсуса, новостей
│   ├── events/      # NER и извлечение событий
│   ├── graph/       # построение гетерогенного графа и снимков
│   ├── models/      # M0–M5
│   └── backtest/    # торговый сигнал и бэктест
├── reports/         # результаты, графики, текст работы
└── README.md
```
