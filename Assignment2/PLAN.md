# Assignment 2 (DLC): план выполнения

**Тема:** Operation Night Shift — CNN для фишинговых URL и LSTM/GRU для аномалий в логах HDFS
**Дедлайн отчёта:** 28 декабря, 23:59 (Moodle) · **Защита:** неделя 4, индивидуально, на английском
**Вес:** 25 баллов (1-я аттестация); в самих заданиях расписано 10 баллов
**Условия:** [Assignment2_DLC.pdf](Assignment2_DLC.pdf)

---

## Текущий статус

`[x]` — выполнено · `[~]` — частично · `[ ]` — не начато

| Этап | Содержание | Баллы | Срок | Статус |
|---|---|---|---|---|
| 0 | Подготовка | — | 25 дек | 🟡 остались вопросы преподавателю (0.2) |
| 1 | Task 1: URL, сплит по доменам, baseline | 2 | 25 дек | ✅ |
| 2 | Task 2: символьная CNN | 3 | 26 дек | ✅ |
| 3 | Task 3: red team | 1 | 26 дек | ✅ |
| 4 | Task 4: LSTM/GRU для логов | 3 | 26–27 дек | ✅ |
| 5 | Task 5: `predict.py`, прогноз, CISO brief | 1 | 27 дек | ✅ |
| 6 | Отчёт | — | 27–28 дек | 🟡 вписать команду в `report/DLC_A2_TeamName_report.docx` |
| 7 | Сборка архива и сдача | — | 28 дек, до 20:00 | 🟡 архив собран с заглушкой `TeamName`, пересобрать и загрузить |
| 8 | Подготовка к защите | — | после сдачи | ⬜ |

---

## Правило: пункт → запись в .md → коммит

**Пункт** — это заголовок вида 1.1, 2.3 и т. д. После каждого выполненного пункта:

1. Убедиться, что код работает, а вывод сохранён в ноутбуке.
2. Обновить `PLAN.md`: поставить `[x]` и добавить строку в «Журнал выполнения» (что сделано, главные числа).
3. Если получены результаты, внести их в `README.md` (на английском: оттуда они пойдут в отчёт).
4. Проверить `git status`: не должно быть датасетов, `*.pt`, `*.joblib`, `*.zip`.
5. Сделать коммит. **Файлы и сообщение указаны в конце каждого пункта; `PLAN.md` входит в каждый коммит.**
6. В конце этапа обновить таблицу статусов и сделать `git push`.

Не переходить к следующему пункту, пока не закоммичен предыдущий. Хеши коммитов нужны для Appendix B: коммит не может содержать собственный хеш, поэтому они собираются в конце через `git log` (п. 6.3).

**Никогда не коммитим:** `data/raw/`, `data/processed/`, модели (`*.pt`, `*.joblib`), архивы. Они уже в `.gitignore`. Модели попадают только в архив для Moodle.

---

## Правила задания, которые нельзя нарушить

- Метки везде: **1 = фишинг/аномалия, 0 = норма**.
- Seed везде **42**.
- Настройки, эпоха и порог выбираются только на validation.
- **Test оценивается один раз**, когда все решения приняты.
- Словари, TF-IDF и счётчики событий строятся только по train.
- URL — это просто строки: не открывать, не резолвить, домены не регистрировать.
- ИИ — только с разрешения преподавателя, каждое использование указывается в Appendix B.
- Каждую строку кода нужно уметь объяснить и изменить на защите.

---

## Этап 0. Подготовка

### 0.1 Данные и план
- [x] Скачать оба датасета, положить 4 CSV в `data/raw/`
- [x] Сверить контрольные суммы и число строк
- [x] Составить план

**Коммит:** `PLAN.md`, `Assignment2_DLC.pdf` → `A2: add assignment text and work plan`

### 0.2 Вопросы преподавателю (делаешь ты)
- [x] Разрешён ли генеративный ИИ? **Да, разрешён на курсе** (ответ от 25.12); использование раскрываем в Appendix B
- [ ] Что такое case pack / hidden case files и где их взять? В PDF нет ни ссылки, ни инструкции
- [ ] Как из 10 баллов за задания складываются 25?
- [ ] Определить `<TeamName>` и состав команды

**Коммит:** `PLAN.md` (ответы записать в журнал) → `A2: record instructor clarifications`

### 0.3 Структура и окружение
- [x] Создать папки `src/`, `notebooks/`, `models/`, `results/figures/`, `results/tables/`, `report/screenshots/`
- [x] Использовать готовое окружение `C:\Users\qwert\.venvs\dlc-a1` (Python 3.12, PyTorch 2.11, scikit-learn 1.10)
- [x] `requirements.txt` с **точными версиями**
- [x] `src/config.py`: пути, `SEED = 42`, `set_seed()`
- [x] `src/metrics.py`: PR-AUC, F1, precision, recall, FPR, выбор порога по максимуму F1
- [x] Черновик `README.md`: порядок запуска, куда положить датасеты

**Коммит:** `src/`, `requirements.txt`, `README.md`, `PLAN.md` → `A2: project skeleton, config and metrics`

---

## Этап 1. Task 1 — URL, сплит, baseline (2 балла)

Ноутбук: `notebooks/01_urls_baseline.ipynb`

### 1.1 Загрузка и сравнение классов
- [x] Загрузить `URL`, `Domain`, `label` (`encoding="utf-8-sig"`: в начале файла BOM)
- [x] **Инвертировать метку**: в файле 1 = легитимный
- [x] Указать число строк, баланс классов, число уникальных доменов
- [x] Гистограмма длины URL по классам
- [x] Доля URL с `https://` и с `www.` по классам
- [x] Назвать shortcut — признак, который почти сам разделяет классы
- [x] 📸 Скриншот: сравнение классов

**Коммит:** ноутбук 01, `results/`, `README.md`, `PLAN.md` → `A2 Task 1: URL data overview and shortcut analysis`

### 1.2 Сплит по доменам
- [x] 70/15/15 через `GroupShuffleSplit` (groups = `Domain`, seed 42) в два шага: 70/30, затем 50/50
- [x] Указать фактические доли строк и классов: сплит делит домены, а не строки
- [x] `assert`: между тремя сплитами 0 общих доменов
- [x] Дополнительно проверить пересечение после приведения доменов к одному виду (`www.example.com` и `example.com` — разные значения `Domain`)
- [x] Сплит считается функцией `add_split()` с seed 42, поэтому во всех ноутбуках он одинаковый и файл с индексами не нужен
- [x] 📸 Скриншот: проверка нулевого пересечения

**Коммит:** ноутбук 01, `src/`, `README.md`, `PLAN.md` → `A2 Task 1: domain-grouped split with zero overlap`

### 1.3 Baseline TF-IDF + логистическая регрессия
- [x] Символьные n-граммы 3–5, `fit` только на train
- [x] Ограничить размер словаря (`max_features`): все модели вместе должны быть меньше 50 МБ
- [x] `class_weight="balanced"`, C из {0.1, 1, 10} по validation PR-AUC
- [x] Выбрать порог на validation (максимум F1)
- [x] Сохранить модель и порог в `models/`
- [x] **Test не трогать**: он оценивается в п. 2.4
- [x] 📸 Скриншот: результаты baseline

**Коммит:** ноутбук 01, `results/tables/`, `README.md`, `PLAN.md` → `A2 Task 1: TF-IDF baseline tuned on validation`

### 1.4 Format check и ответы
- [x] Нормализовать URL: нижний регистр, убрать `http://`, `https://`, начальный `www.`, конечный `/`
- [x] Один раз переобучить baseline с тем же C, сравнить validation PR-AUC
- [x] Ответ: почему делим по домену, а не по URL?
- [x] Ответ: какой shortcut найден и что format check говорит о датасете?
- [x] Перезапустить ноутбук с нуля
- [x] 📸 Скриншот: результат format check

**Коммит:** ноутбук 01, `results/tables/`, `README.md`, `PLAN.md` → `A2 Task 1: format check and answers`, затем `git push`

---

## Этап 2. Task 2 — символьная CNN (3 балла)

Ноутбук: `notebooks/02_char_cnn.ipynb`

### 2.1 Кодирование URL
- [x] Словарь символов только из train: 0 = padding, 1 = unknown
- [x] Выбрать L по длинам URL в train (например, 95-й перцентиль)
- [x] Обрезка и padding до L, `Dataset` и `DataLoader` (batch 256)

**Коммит:** `src/`, ноутбук 02, `PLAN.md` → `A2 Task 2: character vocabulary and URL encoding`

### 2.2 Модель
- [x] Embedding(V, 32) → Conv1d(kernel 5, 128 фильтров) → ReLU → global max pooling → dropout 0.3 → Linear → 1 логит
- [x] Посчитать обучаемые параметры, сверить с ручным расчётом
- [x] 📸 Скриншот: класс модели и число параметров

**Коммит:** `src/`, ноутбук 02, `README.md`, `PLAN.md` → `A2 Task 2: character-level CNN model`

### 2.3 Обучение
- [x] `BCEWithLogitsLoss(pos_weight = negatives / positives)` по train
- [x] Adam, lr 10⁻³, максимум 10 эпох
- [x] Early stopping по validation PR-AUC, patience 2, сохранить лучший чекпойнт
- [x] Кривые обучения: loss и validation PR-AUC
- [x] 📸 Скриншоты: цикл обучения; кривые обучения

**Коммит:** `src/`, ноутбук 02, `results/figures/`, `README.md`, `PLAN.md` → `A2 Task 2: CNN training with early stopping`

### 2.4 Порог, test и ответы
- [x] Порог CNN по максимуму F1 на validation, сохранить
- [x] **Один раз** оценить на test CNN и baseline: PR-AUC, F1, precision, recall, FPR
- [x] Confusion matrix для CNN
- [x] Ответ: на что смотрит ядро размера 5 и зачем global max pooling?
- [x] Ответ: стоит ли CNN того по сравнению с TF-IDF?
- [x] 📸 Скриншот: таблица на test

**Коммит:** ноутбук 02, `results/`, `README.md`, `PLAN.md` → `A2 Task 2: single test evaluation, CNN vs TF-IDF`, затем `git push`

---

## Этап 3. Task 3 — red team (1 балл)

Ноутбук: `notebooks/03_redteam.ipynb`

### 3.1 Список URL (черновик составил ИИ, указать в Appendix B)
- [x] 5 evasions: явный фишинг, который модель считает легитимным
- [x] 5 false alarms: обычные URL, на которых модель срабатывает
- [x] Минимум 3 техники: shortcut из Task 1, бренд в поддомене, похожие символы, длинный путь
- [x] Только выдуманные домены, не открывать
- [x] Сохранить `redteam_urls.csv` с колонками `url`, `intent`, `technique`

**Коммит:** `redteam_urls.csv`, `PLAN.md` → `A2 Task 3: red-team URL list (AI-assisted)`

### 3.2 Оценка и вывод
- [x] Оценить CNN с порогом из validation
- [x] Таблица: URL, техника, score, обманута или нет; неудачные попытки показать честно
- [x] 2–3 предложения: какую слабость используют удачные URL и как её исправить
- [x] Ответ: может ли реальный атакующий контролировать эти признаки?
- [x] 📸 Скриншот: таблица с оценками

**Коммит:** ноутбук 03, `results/tables/`, `README.md`, `PLAN.md` → `A2 Task 3: red-team scoring and weakness analysis`, затем `git push`

---

## Этап 4. Task 4 — LSTM/GRU для логов (3 балла)

Ноутбук: `notebooks/04_hdfs_rnn.ipynb`

### 4.1 Данные и статистика
- [x] Из `Event_traces.csv` взять **только** `BlockId` и `Features`: колонка `Label` там содержит ответ, `Type`, `TimeInterval` и `Latency` не нужны
- [x] Метку взять из `anomaly_label.csv`, соединить по `BlockId`
- [x] Стратифицированная выборка 150 000 блоков (seed 42)
- [x] Превратить `Features` в список событий
- [x] Указать баланс классов, длину (медиана, 95-й перцентиль, максимум), число разных событий
- [x] 📸 Скриншот: статистика

**Коммит:** `src/`, ноутбук 04, `README.md`, `PLAN.md` → `A2 Task 4: HDFS sample and sequence statistics`

### 4.2 Сплит и seen/unseen
- [x] 70/15/15 по блокам, стратификация по метке, seed 42
- [x] Посчитать test-блоки seen и unseen (есть ли точно такая последовательность в train)
- [x] Указать число аномалий среди unseen: если их мало, метрики на unseen неустойчивы
- [x] 📸 Скриншот: счётчики seen/unseen

**Коммит:** `src/`, ноутбук 04, `README.md`, `PLAN.md` → `A2 Task 4: stratified block split, seen vs unseen sequences`

### 4.3 Baseline по количеству событий
- [x] Вектор количества событий, словарь только из train
- [x] Логистическая регрессия, `class_weight="balanced"`
- [x] Порог на validation, сохранить модель и порог

**Коммит:** `src/`, ноутбук 04, `README.md`, `PLAN.md` → `A2 Task 4: event-count baseline`

### 4.4 RNN: модель и обучение
- [x] Индексы событий из train: 0 = padding, 1 = unknown; выбрать L по п. 4.1
- [x] Выбрать LSTM или GRU и обосновать
- [x] Embedding(E, 16) → 1 слой, 64 скрытых → `pack_padded_sequence` → последнее скрытое состояние → Linear → 1 логит
- [x] Обучить как в Task 2: `pos_weight`, Adam 10⁻³, batch 256, до 10 эпох, patience 2
- [x] Число параметров и кривые обучения
- [x] Порог на validation, сохранить чекпойнт
- [x] 📸 Скриншоты: класс модели; кривые обучения

**Коммит:** `src/`, ноутбук 04, `results/figures/`, `README.md`, `PLAN.md` → `A2 Task 4: recurrent model and training`

### 4.5 Оценка на test
- [x] **Один раз** оценить baseline и RNN: PR-AUC, F1, FPR
- [x] Отдельно для всех блоков и для unseen
- [x] 📸 Скриншот: таблица на test

**Коммит:** ноутбук 04, `results/tables/`, `README.md`, `PLAN.md` → `A2 Task 4: test results on all and unseen blocks`

### 4.6 Order test
- [x] Перемешать события внутри каждой test-последовательности (seed 42)
- [x] Перемешивать уже обрезанную до L последовательность, иначе изменятся и количества событий
- [x] Оценить той же RNN, указать изменение PR-AUC
- [x] 📸 Скриншот: order test

**Коммит:** ноутбук 04, `results/tables/`, `README.md`, `PLAN.md` → `A2 Task 4: event order test`

### 4.7 Разбор примеров и ответы
- [x] 2 найденные и 1 пропущенная аномалия: события с текстом из `HDFS.log_templates.csv`
- [x] По 2–3 предложения: что выглядит аномальным или нормальным
- [x] Ответ: почему оставляем повторы и почему unseen считаем отдельно?
- [x] Ответ: использует ли RNN порядок событий? (по order test)
- [x] Перезапустить ноутбук с нуля
- [x] 📸 Скриншот: три последовательности

**Коммит:** ноутбук 04, `README.md`, `PLAN.md` → `A2 Task 4: case analysis and answers`, затем `git push`

---

## Этап 5. Task 5 — передача инструмента (1 балл)

Ноутбук: `notebooks/05_handover.ipynb`

### 5.1 `predict.py`
- [x] Читает CSV, по колонке `url` или `events` выбирает модель
- [x] Загружает чекпойнт, словарь и порог; работает на CPU
- [x] Пишет те же строки в том же порядке, добавляя `score` (0–1) и `alert` (0/1)
- [x] Принимает события как `E5 E22 E5` и как `[E5,E22,E5]`
- [x] Не падает на BOM, пустых значениях, незнакомых символах и событиях, слишком длинных строках
- [x] Проверить, что оценки совпадают с ноутбуками 02 и 04

**Коммит:** `predict.py`, `src/`, `README.md`, `PLAN.md` → `A2 Task 5: predict.py scoring tool`

### 5.2 Запуск на двух файлах
- [x] Запустить на `redteam_urls.csv`
- [x] Запустить на 20 случайных блоках из test (seed 42)
- [x] Сохранить оба результата в `results/predictions/`
- [x] 📸 Скриншоты: оба запуска и первые строки результатов

**Коммит:** ноутбук 05, `results/predictions/`, `PLAN.md` → `A2 Task 5: scored red-team and HDFS outputs`

### 5.3 Прогноз и CISO brief
- [x] Прогноз PR-AUC для URL с новых доменов и для новых блоков, с обоснованием по test
- [x] Алерты на 10 000 = 10 000 × (recall × p + FPR × (1 − p)), где p — доля атак; указать, какая p взята
- [x] CISO brief, **100–150 слов**: что внедрять, ложные тревоги на 10 000 писем, слабость из Task 3, следующий шаг
- [x] Ответ: почему на реальном трафике может быть хуже даже при правильном сплите?
- [x] Перезапустить ноутбук с нуля

**Коммит:** ноутбук 05, `README.md`, `PLAN.md` → `A2 Task 5: forecast and CISO brief`, затем `git push`

---

## Этап 6. Отчёт (3–5 страниц + приложения, на английском)

### 6.1 Скриншоты для Appendix A
- [x] Собрать все пункты с 📸 в `report/screenshots/`, имена вида `T1_class_comparison.png`
- [x] На каждом видны ячейка кода, вывод и счётчик `[N]`; подпись с номером задания

**Коммит:** `report/screenshots/`, `PLAN.md` → `A2 report: screenshots for Appendix A`

### 6.2 Основной текст
- [x] 1. Abstract
- [x] 2. Introduction: два кейса и что измеряем
- [x] 3. URL detection (Tasks 1–2)
- [x] 4. Red team (Task 3)
- [x] 5. Log detection (Task 4)
- [x] 6. Forecast, case files и CISO brief (Task 5)
- [x] 7. Discussion, limitations, conclusion
- [x] 8. References: PhiUSIIL, Loghub, использованные библиотеки и статьи
- [x] Есть ответы на **все** вопросы заданий и ссылки на скриншоты
- [x] Все числа совпадают с выводом ноутбуков

**Коммит:** `report/`, `README.md`, `PLAN.md` → `A2 report: main text`

### 6.3 Приложения и PDF
- [x] Appendix A: скриншоты
- [~] Appendix B: хеши коммитов есть; **имена и вклад участников вписать в `.docx`** (жёлтые поля). Хеши: (`git log --oneline -- Assignment2`)
- [~] Appendix B: раскрытие ИИ написано, **проверяешь ты**
- [x] Собрать `DLC_A2_<TeamName>_report.pdf`, проверить объём 3–5 страниц без приложений

**Коммит:** `report/`, `PLAN.md` → `A2 report: appendices and final PDF`, затем `git push`

---

## Этап 7. Сборка и сдача

### 7.1 Финальная проверка
- [x] Все 5 ноутбуков выполнены и содержат выводы
- [x] `README.md`: порядок запуска и расположение датасетов
- [x] В корневой `README.md` добавлена строка про Assignment2
- [x] Модели, оба baseline и пороги вместе меньше 50 МБ

**Коммит:** `README.md`, `../README.md`, `PLAN.md` → `A2: final README and checks`, затем `git push`

### 7.2 Архив `DLC_A2_<TeamName>.zip`
- [x] Отчёт PDF
- [x] 5 ноутбуков
- [x] `predict.py`, `src/`, `requirements.txt`, `README.md`
- [x] `models/`: CNN и RNN (`.pt`), оба baseline, пороги
- [x] `redteam_urls.csv` и файл с оценками
- [x] **Нет** датасетов и case pack
- [x] Распаковать архив в пустую папку и запустить оттуда `predict.py`

**Коммит:** `PLAN.md` (сам архив не коммитится: `*.zip` в `.gitignore`) → `A2: submission archive built and tested`

### 7.3 Загрузка (делаешь ты)
- [ ] В `report/DLC_A2_TeamName_report.docx` заполнить жёлтые поля: имена и баркоды на титуле, таблица B1. Проверить дату
- [ ] В Word: Сохранить как PDF → `report/DLC_A2_<TeamName>_report.pdf`, затем выполнить `tools/build_zip.py` (название команды берётся из имени PDF)
- [ ] Не запускать `tools/build_report.py` после заполнения: он перезапишет `.docx`
- [ ] Один участник загружает архив в Moodle, цель — 28 декабря до 20:00
- [ ] Скачать загруженный файл и проверить, что он открывается

**Коммит:** `PLAN.md` → `A2: submitted`, затем `git push`

---

## Этап 8. Подготовка к защите

- [ ] Проверить живой запуск `predict.py` на новых CSV с URL и с событиями
- [ ] Уметь объяснить каждую строку `src/` и `predict.py`
- [ ] Потренироваться менять код: размер ядра, порог, LSTM ↔ GRU
- [ ] Подготовить на английском ответы на все вопросы заданий
- [ ] Каждый участник готов отвечать по всем частям, не только по своей

**Коммит:** `PLAN.md` → `A2: defence preparation notes`

---

## Журнал выполнения

Новая строка после каждого пункта, в том же коммите.

| Дата | Пункт | Что сделано, главные числа | Сообщение коммита |
|---|---|---|---|
| 25.12 | 0.1 | 4 CSV в `data/raw/`, контрольные суммы совпали. URL: 235 795. HDFS: 575 061 блок, 16 838 аномалий (2,9 %) | `A2: add assignment text and work plan` |
| 25.12 | 0.3 | Каркас: `config`, `metrics`, `urls`, `models`, `train`; окружение из Assignment1 | `A2: project skeleton, config and metrics` |
| 25.12 | 1.1 | 235 795 URL, 42,8 % фишинг, 220 086 доменов. Shortcut: 100 % легитимных начинаются с `https://www.` (фишинг — 2,4 %); правило само даёт F1 0,988 | `A2 Task 1: URL data overview and shortcut analysis` |
| 25.12 | 1.2 | 165 452 / 35 380 / 34 963 строк, 0 общих доменов. После удаления `www.` совпадают 206 / 207 / 31 доменов: остаточное пересечение, указать в ограничениях | `A2 Task 1: domain-grouped split with zero overlap` |
| 25.12 | 1.3 | C = 10, validation PR-AUC 0,9992, порог 0,218. Словарь 200 000 n-грамм из 1,73 млн, файл 2,5 МБ | `A2 Task 1: TF-IDF baseline tuned on validation` |
| 25.12 | 1.4 | После нормализации PR-AUC 0,999 → 0,946, FPR 0,05 % → 4,1 %: большая часть качества — формат записи URL | `A2 Task 1: format check and answers` |
| 25.12 | 2.1,2.2 | 71 символ в словаре, L = 75 (95-й перцентиль), 23 073 параметра | `A2 Task 2: URL encoding and character-level CNN model` |
| 25.12 | 2.3 | Лучшая эпоха 5, остановка после 7-й; validation PR-AUC 0,9992 | `A2 Task 2: CNN training with early stopping` |
| 25.12 | 2.4 | Test: CNN F1 0,9982 (7 FP, 46 FN), TF-IDF F1 0,9978 (12 FP, 53 FN). Все 46 пропусков — формат `https://www.домен` | `A2 Task 2: single test evaluation, CNN vs TF-IDF` |
| 25.12 | 4.1 | 150 000 блоков, 4 392 аномалии (2,93 %), длина: медиана 19, 95 % — 28, максимум 298; 29 событий | `A2 Task 4: HDFS sample and sequence statistics` |
| 25.12 | 4.2,4.3 | 105 000 / 22 500 / 22 500; test: 21 642 seen, 858 unseen (167 аномалий). Baseline: validation PR-AUC 0,942, порог 0,667 | `A2 Task 4: block split, seen vs unseen sequences, event-count baseline` |
| 25.12 | 4.4 | GRU, 16 305 параметров, L = 41 (99,9-й перцентиль), лучшая эпоха 10 из 10, validation PR-AUC 0,997, порог 0,993 | `A2 Task 4: recurrent model and training` |
| 25.12 | 4.5 | GRU: F1 0,986 на всех, 0,964 на unseen. Baseline: 0,979 и 0,940 | `A2 Task 4: test results on all and unseen blocks` |
| 25.12 | 4.6 | Перемешивание: PR-AUC 0,999 → 0,063, FPR 40 %: GRU зависит от порядка | `A2 Task 4: event order test` |
| 25.12 | 4.7 | Разобраны 2 найденные и 1 пропущенная: ошибка E20 стоит на 223-й позиции, модель видит первые 41. Обрезаны 3 из 12 пропусков | `A2 Task 4: case analysis and answers` |
| 25.12 | 5.1 | На всём test совпадает с ноутбуками (TP и FP те же); проверены BOM, пустые строки, юникод, неизвестные события | `A2 Task 5: predict.py scoring tool` |
| 25.12 | 3.1 | 10 URL (5 evasions, 5 false alarms), все 10 обманули CNN. Черновик составил ИИ: отобраны из 18 вариантов по оценкам CNN, 4 из остальных 8 модель не обманули | `A2 Task 3: red-team URL list (AI-assisted)` |
| 25.12 | 3.2 | Замена только формата при том же домене переворачивает все 10 решений CNN | `A2 Task 3: red-team scoring and weakness analysis` |
| 25.12 | 5.2 | Red-team: 5 алертов из 10. 20 блоков: 0 аномалий в выборке, 0 алертов | `A2 Task 5: scored red-team and HDFS outputs` |
| 25.12 | 5.3 | Прогноз на 10 000: URL — 4 230 алертов (42 % фишинга), логи — 290. CISO brief: 136 слов | `A2 Task 5: forecast and CISO brief` |
| 25.12 | 6.1 | 18 скриншотов: рендер выполненных ячеек ноутбуков (`tools/make_screenshots.py`) | `A2 report: screenshots for Appendix A` |
| 25.12 | 6.2 | Основной текст, таблицы берутся из `results/tables`; есть ответы на все вопросы | `A2 report: main text` |
| 25.12 | 7.1 | README, строка в корневом README; модели 2,7 МБ из 50 | `A2: final README and checks` |
| 25.12 | 6.3 | PDF собран: основной текст 4 страницы, приложения A и B. Команда пока заглушка | `A2 report: appendices and final PDF` |
| 25.12 | 7.2 | Архив 5,1 МБ, без датасетов; `predict.py` из распакованной папки даёт те же файлы | `A2: submission archive built and tested` |
| 26.12 | 6.3 | Отчёт перенесён в шаблон курса (`.docx` и PDF): титул, Objectives, Libraries, нумерация формул, таблиц и рисунков; код текстом в приложении C; скриншоты крупнее. В код добавлены комментарии, ноутбуки перезапущены, результаты те же | `A2 report: course template, commented code, larger screenshots` |
| 26.12 | 6.3 | Приложение C сокращено: только `src/` и `predict.py`, код ноутбуков сдаётся файлами | `A2 report: shorter Appendix C` |
| 26.12 | 7.1 | Общая проверка: числа отчёта пересчитаны независимым кодом и совпали; исправлена фраза в CISO brief (8 фишинговых ссылок, не 5), добавлены ссылки на таблицы; `predict.py` понимает события в кавычках | `A2: final review fixes` |
