# Assignment 1 (DLC): план выполнения

**Курс:** DLC — Deep Learning in Cybersecurity, Astana IT University, 2026–2027
**Вес:** 25 баллов (1-я аттестация)
**Сдача:** через Moodle, затем устная защита на английском (защищается каждый участник отдельно)
**Формат:** один человек или команда до 2 человек; одна загрузка на команду
**Датасет:** CIC-IDS2017 (офлайн CSV, версия GeneratedLabelledFlows)
**Стек:** Python 3.12, PyTorch, scikit-learn, pandas, NumPy, matplotlib/seaborn, Jupyter, Git

> Задача: построить детектор вторжений (BENIGN vs Attack) на потоковых признаках CIC-IDS2017. Сплит должен быть без утечек. Нужно честно сравнить PyTorch-MLP с Logistic Regression и ансамблем деревьев, проверить устойчивость к сдвигу распределения и разобрать ошибки.

---

## Текущий статус

**Обозначения:**
- `[x]` ✅ — выполнено;
- `[~]` 🟡 — выполнено частично / нужно доделать;
- `[ ]` ⬜ — не начато.

| № | Этап | Статус | Коммит |
|---|---|---|---|
| 1 | Подготовка окружения и репозитория | ✅ выполнено (кроме п. 1.4.3, его заполняешь ты) | ✅ в коммите Part A |
| 2 | Part A — данные, утечки, сплит | ✅ выполнено | ✅ `Part A: EDA, leakage audit and leakage-free split` |
| 3 | Part B — классические модели | ✅ выполнено | ✅ `Part B: Logistic Regression and HGB baselines` |
| 4 | Part C — PyTorch MLP | ✅ выполнено | ✅ `Part C: PyTorch residual MLP with threshold calibration` |
| 5 | Part D — бенчмарк, сдвиг, ошибки | ✅ выполнено | ✅ `Part D: multi-seed benchmark, regime shift and error analysis` |
| 6 | Оформление и сдача | ✅ (Team и GenAI — вручную перед сдачей) | ✅ `Final: README cleanup and plan status` |
| 7 | Подготовка к защите | ⬜ | — |

---

## Правило коммитов

**После завершения каждой части (1–6) сразу делать коммит.** Порядок:
1. Перезапустить ноутбук этой части с нуля (`Restart & Run All` или `nbconvert --execute`) и убедиться, что он проходит без ошибок.
2. Обновить статус части в этом файле (`[ ]` → `[x]`, таблица «Текущий статус») и в таблице статусов в `README.md`.
3. Проверить `git status`: в коммит **не** должны попасть `data/`, `*.npy`, `*.parquet`, чекпоинты (`*.pt`) и модели (`*.joblib`). Всё это исключено через `.gitignore`.
4. Закоммитить с понятным сообщением:

| Часть | Сообщение коммита |
|---|---|
| 1 + 2 | `Part A: EDA, leakage audit and leakage-free split` |
| 3 | `Part B: Logistic Regression and HGB baselines` |
| 4 | `Part C: PyTorch residual MLP with threshold calibration` |
| 5 | `Part D: multi-seed benchmark, regime shift and error analysis` |
| 6 | `Final: README cleanup and plan status` |

5. Отметить в таблице «Текущий статус», что коммит сделан.

Мелкие исправления внутри части тоже можно коммитить отдельно. Главное — **не переходить к следующей части без коммита предыдущей**.

---

## 0. Распределение баллов

| Часть | Что оценивается | Баллы |
|---|---|---|
| **A** Data Prep & Split Audit | Полный EDA (NaN/±Inf/дубликаты/нулевая дисперсия), аудит утечек с обоснованием удалений, сплит 70/15/15 без пересечения сессий/записей, проверка сдвига, скейлинг и импутация только по train | 7 |
| **B** Classical Baselines | LogReg + ансамбль деревьев, тюнинг на validation, замер времени обучения и мс/1000 потоков на одинаковых сплитах | 5 |
| **C** PyTorch MLP & Thresholding | Свой `nn.Module` (≥2 скрытых слоя, нормализация, dropout), AdamW, loss с учётом дисбаланса, early stopping, **кривые обучения**, порог по validation | 7 |
| **D** Multi-Seed, Shift & Error | Таблица mean ± std по ≥3 seed'ам, стресс-тест на сдвиг, ≥3 конкретных разбора ошибок | 6 |
| **Итого** | | **25** |

---

## 1. Подготовка окружения и репозитория — ✅ выполнено

### 1.1 Структура проекта — ✅
```
deeplearning-botnet/
├── Assignment1_DLC.pdf
├── PLAN.md
├── README.md                    # как воспроизвести, железо, ссылки, раскрытие ИИ
├── requirements.txt
├── .gitignore                   # data/, *.npy, *.parquet, *.pt, *.joblib, __pycache__/
├── data/
│   ├── raw/                     # исходные CSV (НЕ коммитить)
│   └── processed/               # массивы и parquet со сплитами (НЕ коммитить)
├── src/
│   ├── config.py                # ✅ пути, SEEDS, доли сплитов, set_seed
│   ├── data.py                  # ✅ загрузка, очистка схемы, отчёты NaN/Inf/константы
│   ├── split.py                 # ✅ группы, сегменты, сессии, сплит, дедупликация
│   ├── features.py              # ✅ решения по признакам, препроцессор, PSI
│   ├── models.py                # ✅ MLP (nn.Module), FocalLoss — Part C
│   ├── train_mlp.py             # ✅ цикл обучения, early stopping — Part C
│   ├── metrics.py               # ✅ PR-AUC, F1, FPR, подбор порога — Part B
│   └── timing.py                # ✅ замер train time / inference latency — Part B
├── tools/                       # ✅ скрипты, генерирующие ноутбуки (build_nb01.py, ...)
├── notebooks/
│   ├── 01_eda_leakage_split.ipynb      # ✅ Part A
│   ├── 02_classical_baselines.ipynb    # ✅ Part B
│   ├── 03_mlp_training.ipynb           # ✅ Part C
│   └── 04_benchmark_shift_errors.ipynb # ✅ Part D
└── results/
    ├── figures/                 # все графики (png)
    ├── tables/                  # csv-таблицы метрик
    └── checkpoints/             # веса MLP (НЕ коммитить)
```

### 1.2 Окружение — ✅
- [x] 1.2.1 Python 3.12 в venv `C:\Users\qwert\.venvs\dlc-a1`. Лежит вне OneDrive, чтобы гигабайты PyTorch не синхронизировались.
- [x] 1.2.2 `requirements.txt`: torch 2.11 (CUDA 12.8), scikit-learn 1.10, pandas 3.1, numpy, matplotlib, seaborn, pyarrow, lightgbm, jupyter.
- [x] 1.2.3 Jupyter-ядро `dlc-a1` зарегистрировано.
- [x] 1.2.4 Железо записано: Ryzen 7 7435HS (8C/16T), 23.7 ГБ RAM, RTX 4060 Laptop 8 ГБ, Windows 11.
- [x] 1.2.5 Функция `set_seed(seed)` в `src/config.py`: random, numpy, torch, cuda, cudnn.deterministic.

### 1.3 Данные — ✅
- [x] 1.3.1 Скачана версия **GeneratedLabelledFlows** (с `Flow ID`, IP, портами, `Timestamp`).
- [x] 1.3.2 8 CSV лежат в `data/raw/`: Monday … Friday-DDoS.
- [x] 1.3.3 Весь датасет помещается в RAM, подмножество не нужно. Это задокументировано в ноутбуке 01.

### 1.4 Академическая честность — 🟡
- [x] 1.4.1 Ссылка на датасет (Sharafaldin et al., ICISSP 2018) есть в README.
- [x] 1.4.2 Черновик раздела «Generative AI disclosure» есть в README.
- [~] 1.4.3 **Нужно от тебя:** проверить и дополнить раскрытие ИИ, вписать состав команды и кто что делал.

**→ Коммит: ✅ вошло в коммит Part A (см. 2.7).**

---

## 2. Part A: очистка, аудит утечек, сплит (7 баллов) — ✅ выполнено

**Ноутбук:** `notebooks/01_eda_leakage_split.ipynb` (генерируется `tools/build_nb01.py`)

### 2.1 Загрузка и чистка схемы — ✅
- [x] 2.1.1 Прочитаны и объединены 8 CSV (кодировка latin-1). Добавлены колонки `source_file` и `day`.
- [x] 2.1.2 Почищены имена колонок (ведущие пробелы).
- [x] 2.1.3 Найдены дубликаты колонок: `Fwd Header Length.1`, `Subflow Fwd/Bwd Packets`, `SYN Flag Count`, `CWE Flag Count`.
- [x] 2.1.4 Метки нормализованы: `Web Attack \x96 XSS` → `Web Attack - XSS`.
- [x] 2.1.5 Удалены 288 602 полностью пустые строки (файл Thursday WebAttacks).
- [x] 2.1.6 Исправлено время: 12-часовой формат без AM/PM, часы < 8 сдвинуты на +12 ч. Есть график «до/после».

### 2.2 EDA-отчёт — ✅
- [x] 2.2.1 Таблица «шаг → строк → колонок» по всем этапам очистки.
- [x] 2.2.2 Число примеров по классам (всего и по дням), барплот в log-масштабе. BENIGN : attack = 4.08 : 1.
- [x] 2.2.3 NaN: 1 358 (`Flow Bytes/s`).
- [x] 2.2.4 +Inf: 1 509 (`Flow Bytes/s`) и 2 867 (`Flow Packets/s`); −Inf: 0.
- [x] 2.2.5 8 константных колонок.
- [x] 2.2.6 4 почти константные колонки (порог 99.9 %).
- [x] 2.2.7 Дубликаты строк:
  - полные дубликаты: 203;
  - дубликаты по признакам: 786 647 (28 %);
  - конфликтные (одинаковые признаки, разные метки): 1 117 векторов / ~257 тыс. строк.
- [x] 2.2.8 Отрицательные значения посчитаны, решение задокументировано.
- [x] 2.2.9 Гистограммы 9 ключевых признаков (BENIGN vs Attack).
- [x] 2.2.10 Корреляционная матрица: 18 пар с |r| > 0.99.

### 2.3 Аудит утечек и выбор признаков — ✅
- [x] 2.3.1 Удалены идентификаторы: `Flow ID`, IP, порты, `Timestamp`, `day`, `source_file`.
- [x] 2.3.2 Удалены отпечатки хоста `Init_Win_bytes_forward/backward` (TCP-стек атакующего Kali = 29200).
- [x] 2.3.3 AUC каждого признака в одиночку (только на train).
- [x] 2.3.4 Проверка «всплесков»: медианы признаков по минутам внутри атак. Найден фазовый сдвиг DoS Hulk около 11:00.
- [x] 2.3.5 Аблация (HGB, val PR-AUC):
  - финальные признаки: 0.9921;
  - + Destination Port: 0.9951;
  - + Init_Win: 0.9973.
- [x] 2.3.6 Таблица по всем 87 колонкам (63 оставлено, 23 удалено) → `results/tables/A_feature_decisions.csv`.

### 2.4 NaN, ±Inf и дубликаты — ✅
- [x] 2.4.1 ±Inf → NaN, импутация медианой **только внутри препроцессора** (по train).
- [x] 2.4.2 Полные дубликаты удалены до сплита.
- [x] 2.4.3 Дубликаты (признаки + метка) удалены внутри каждого сплита.
- [x] 2.4.4 Межсплитовые дубликаты удалены из val/test (24 547 и 29 558 строк).
- [x] 2.4.5 Конфликтные дубликаты задокументированы (это потоки по 2 пакета).

### 2.5 Сплит 70/15/15 без утечек — ✅
**Реализованная стратегия** (отличается от первоначального наброска; описана в `src/split.py`):
- [x] 2.5.1 Группа = одна минута записи одного дня (точность timestamp — минута).
- [x] 2.5.2 День разбит на сегменты: эпизоды атак (мостик 30 мин) и benign-промежутки между ними.
- [x] 2.5.3 Внутри каждого сегмента минуты распределяются хронологически: ~70 % → train, ~15 % → val, ~15 % → test.
- [x] 2.5.4 Сессия = цепочка записей одного Flow ID с разрывом ≤ 1 мин после конца предыдущей. Сессии, пересекающие границу, остаются только в самом раннем сплите.
  - Главная находка: соединения DoS Hulk и Heartbleed.
- [x] 2.5.5 Сценарий **DDoS** целиком вынесен как срез сдвига для Part D (124 756 строк).
- [x] 2.5.6 Доказано нулевое пересечение по `group` и `session` (assert в ноутбуке).
- [x] 2.5.7 Итоговые доли: **69.03 / 15.26 / 15.70 %**. Доля атак: 11.3 / 1.7 / 2.5 %.
- [x] 2.5.8 Таблица и график распределения классов по сплитам, отдельно редкие классы.
- [x] 2.5.9 Таймлайн сплита по дням (`results/figures/A_split_timeline.png`).
- [x] 2.5.10 PSI признаков (train→val/test/DDoS): сильный сдвиг в 0 / 0 / 46 признаках.

### 2.6 Предобработка только по train — ✅
- [x] 2.6.1 Pipeline: inf→NaN → signed log1p → `SimpleImputer(median)` → `RobustScaler`.
- [x] 2.6.2 `.fit()` только на train, проверка в ноутбуке (медиана test ≠ 0).
- [x] 2.6.3 Сохранено в `data/processed/`:
  - `X_{train,val,test,shift}.npy`;
  - `meta_*.parquet`;
  - `raw_*.parquet`;
  - `preprocessor.joblib`;
  - `features.json`.
- [x] 2.6.4 Цель: `y = (Label != BENIGN)`; многоклассовая метка сохранена в meta.

### 2.7 Коммит Part A — ✅
- [x] 2.7.1 `git add` (src, notebooks, tools, results, PLAN.md, README.md, requirements.txt, .gitignore, PDF).
- [x] 2.7.2 `git commit -m "Part A: EDA, leakage audit and leakage-free split"`.
- [x] 2.7.3 Отметить коммит в таблице «Текущий статус».

---

## 3. Part B: классические модели (5 баллов) — ✅ выполнено

**Ноутбук:** `notebooks/02_classical_baselines.ipynb` (генерируется `tools/build_nb02.py`). Загружает те же `X_*.npy` и `meta_*.parquet`.

### 3.1 Общие утилиты — ✅
- [x] 3.1.1 `src/metrics.py`: PR-AUC, ROC-AUC, Precision, Recall, F1, Macro/Weighted F1, FPR, свип порогов. Правило порога: **max F1 на val** (одно для всех моделей).
- [x] 3.1.2 `src/timing.py`: время обучения (s), инференс (мс на 1000 потоков, 1 прогрев + медиана 5 прогонов).

### 3.2 Logistic Regression — ✅
- [x] 3.2.1 Сетка `C ∈ {1e-3 … 100}`, `class_weight='balanced'` (вес атак ≈ 7.84), lbfgs. Все конфигурации сошлись.
  - В sklearn 1.10 `C` устарел, поэтому передаётся `alpha = 1/C`; модель та же.
- [x] 3.2.2 Выбран **C = 10** (val PR-AUC 0.631; train 0.969 — линейной модели не хватает).
- [x] 3.2.3 Порог на val: t = 0.735 (FPR 1.0 %).
- [x] 3.2.4 Test: **PR-AUC 0.613**, Precision 0.602, Recall 0.662, FPR 1.14 %.

### 3.3 HistGradientBoostingClassifier — ✅
- [x] 3.3.1 Сетка 12 конфигураций: `learning_rate {0.05, 0.1, 0.2}` × `max_depth {6, None/127 листьев}` × `min_samples_leaf {20, 200}`, `class_weight='balanced'`.
- [x] 3.3.2 Число деревьев подобрано по val через `staged_predict_proba` (встроенный early stopping выключен: он берёт случайные строки train).
- [x] 3.3.3 Выбрано: lr 0.2, без ограничения глубины (127 листьев), min_leaf 20, **85 деревьев**. Val PR-AUC 0.995.
- [x] 3.3.4 Порог на val: t = 0.995. Test: **PR-AUC 0.988**, Precision 0.997, Recall 0.755, FPR 0.006 %.

### 3.4 Замеры времени — ✅
- [x] 3.4.1 Train time: LogReg 46.8 s, HGB 9.5 s (разброс между прогонами ±15 %).
- [x] 3.4.2 Inference (CPU, 16 потоков): LogReg 0.035 мс/1k, HGB 1.36 мс/1k.
- [x] 3.4.3 Железо и настройки записаны в ноутбуке.

### 3.5 Результаты и находки — ✅
- [x] 3.5.1 Таблицы → `results/tables/B_*.csv` (сетки, операционные точки, тайминг, результаты, детекция по классам).
- [x] 3.5.2 Модели → `results/checkpoints/*.joblib`, вероятности на train/val/test/shift → `data/processed/preds/`.
- [x] 3.5.3 Находки для Part D:
  - **Bot не детектится вообще** (0/317 на test, 0 % на val): без порта 8080 и TCP-окна 8192 его потоки неотличимы от benign;
  - **порог HGB 0.995 плохо переносится** на test (recall 0.957 → 0.755; Slowhttptest 37 %, slowloris 54 %);
  - `min_seg_size_forward` — 3-й по важности признак HGB, возможный остаточный «отпечаток ОС».

### 3.6 Коммит Part B — ✅
- [x] 3.6.1 Перезапуск ноутбука 02 с нуля.
- [x] 3.6.2 Обновить статусы в PLAN.md и README.md.
- [x] 3.6.3 `git commit -m "Part B: Logistic Regression and HGB baselines"`.

---

## 4. Part C: PyTorch MLP (7 баллов) — ✅ выполнено

**Ноутбук:** `notebooks/03_mlp_training.ipynb` (генерируется `tools/build_nb03.py`). Код модели в `src/models.py`, обучение в `src/train_mlp.py`.

### 4.1 Архитектура — ✅
- [x] 4.1.1 `FlowMLP(nn.Module)`: 63 → 256 → 2 residual-блока (256→512→256, pre-norm) → bottleneck 64 → 1 логит.
- [x] 4.1.2 Требования выполнены: ≥2 скрытых слоя, GELU, LayerNorm, Dropout. LayerNorm выбран вместо BatchNorm и обоснован: доля атак в батче плавает.
- [x] 4.1.3 Архитектурные решения: residual-связи + bottleneck + cosine annealing LR. Сравнения на 3 seed'ах.
- [x] 4.1.4 Параметров: **560 769** (у обычного MLP — 166 529).

### 4.2 Обучение и дисбаланс — ✅
- [x] 4.2.1 AdamW.
- [x] 4.2.2 `BCEWithLogitsLoss(pos_weight = 7.84)` по train. Для сравнения focal loss (α 0.75, γ 2) и BCE без весов.
- [x] 4.2.3 Подбор на val: сетка `lr` × `wd` 3×3, затем dropout → **lr 3e-3, wd 1e-3, dropout 0.2**.
- [x] 4.2.4 Early stopping по val PR-AUC (patience 6) с восстановлением лучшего чекпоинта (эпоха 28 из 30).
- [x] 4.2.5 Кривые обучения: loss, val PR-AUC, LR → `results/figures/C_learning_curves.png`.
- [x] 4.2.6 Сравнения на 3 seed'ах (val PR-AUC mean ± std):
  - выбранная: residual + cosine + BCE(pw) 0.9911 ± 0.0010;
  - focal 0.9899 ± 0.0006;
  - без весов 0.9919 ± 0.0002 (эталон, к выбору не допускается);
  - обычный MLP 0.9905 ± 0.0009;
  - LR без cosine 0.9908 ± 0.0019.
- [x] 4.2.7 Правило выбора: лучшее среднее среди вариантов, **выполняющих требования** (loss с учётом дисбаланса).

### 4.3 Выбор порога — ✅
- [x] 4.3.1 Свип порогов на val (то же правило max F1, что у LogReg/HGB).
- [x] 4.3.2 Порог t = 0.994 зафиксирован. Альтернативы: FPR ≤ 0.1 % → t = 0.67; 0.5.
- [x] 4.3.3 График порог → метрики (`C_threshold_sweep.png`).
- [x] 4.3.4 Test: **PR-AUC 0.982**, Precision 0.996, Recall 0.775, FPR 0.009 %.

### 4.4 Результаты — ✅
- [x] 4.4.1 Время: обучение 98.6 s (GPU), инференс 0.42 мс/1k (GPU) и 4.81 мс/1k (CPU).
- [x] 4.4.2 Таблицы → `results/tables/C_*.csv`, веса → `results/checkpoints/mlp_seed42.pt`, вероятности → `data/processed/preds/MLP_*.npy`.
- [x] 4.4.3 Главные выводы:
  - все варианты в пределах шума (0.989–0.993);
  - веса в loss влияют на калибровку и порог, но не на ранжирование;
  - cosine вдвое снижает разброс по seed'ам;
  - порог снова плохо переносится на test (Slowhttptest 26 %, PortScan 42 %, Bot 0 %).

### 4.5 Коммит Part C — ✅
- [x] 4.5.1 Перезапуск ноутбука 03 с нуля.
- [x] 4.5.2 Обновить статусы в PLAN.md и README.md.
- [x] 4.5.3 `git commit -m "Part C: PyTorch residual MLP with threshold calibration"`.

---

## 5. Part D: бенчмарк, сдвиг, ошибки (6 баллов) — ✅ выполнено

**Ноутбук:** `notebooks/04_benchmark_shift_errors.ipynb` (генерируется `tools/build_nb04.py`)

### 5.1 Оценка на нескольких seed'ах — ✅
- [x] 5.1.1 MLP переобучен с нуля на seed'ах 42, 1024, 2026; порог для каждого seed подбирается отдельно на val.
- [x] 5.1.2 HGB на тех же seed'ах. Небольшой разброс есть: бины строятся по случайной подвыборке 200k. LogReg детерминирован (std = 0).
- [x] 5.1.3 Итоговая таблица на test (mean ± std) → `results/tables/D_main_table.csv`:
  - LogReg: PR-AUC 0.613;
  - HGB: **0.9885 ± 0.0003**, recall 0.770, FPR 0.01 %;
  - MLP: **0.9774 ± 0.0039**, recall 0.764, FPR 0.01 %;
  - плюс время обучения, инференс на CPU/GPU и число параметров (64 / — / 560 769).
- [x] 5.1.4 Recall по каждому типу атаки (`D_per_class_detection.csv`).
- [x] 5.1.5 PR-кривые (`D_pr_curves.png`).
- [x] 5.1.6 Перенос порога с val на test: правило FPR ≤ 0.1 % дало бы test recall 0.93 (HGB) и 0.91 (MLP) вместо 0.75 / 0.77.

### 5.2 Стресс-тест на сдвиг — ✅
- [x] 5.2.1 **Невиданный DDoS.**
  - Ранжирование (PR-AUC): HGB 0.980, MLP 0.928, LogReg 0.902.
  - Recall при зафиксированном пороге: LogReg 65 %, MLP 16 %, HGB 1.4 %.
- [x] 5.2.2 **Скорость трафика, k от 0.1 до 10.** MLP деградирует мягче (PR-AUC 0.90–0.98 против 0.82–0.95 у HGB при k ≠ 1 в диапазоне [0.1, 4]).
- [x] 5.2.3 **Гауссов шум.** При σ = 0.1: MLP 0.971, HGB 0.803, LogReg 0.088.
- [x] 5.2.4 **Хрупкость к округлению float.** У HGB меняются скоры 610 атак, recall 0.755 → 0.672. У MLP изменений 0.
- [x] 5.2.5 Вывод: на плавные возмущения MLP реагирует мягче, а новое семейство атак лучше ранжирует HGB.

### 5.3 Анализ ошибок — ✅
- [x] 5.3.1 Матрицы ошибок и ошибки по каждой исходной метке (`D_confusion.png`).
- [x] 5.3.2 Случай 1: **Bot** пропущен всеми моделями. Тестовые потоки без полезной нагрузки лежат в benign-области (66 % соседей benign), есть конфликтные векторы. Работают только агрегаты по хосту/времени.
- [x] 5.3.3 Случай 2: **ложные тревоги**. Это benign-микровсплески (похожи на зонды) и долгие тихие соединения (похожи на slow DoS).
- [x] 5.3.4 Случай 3: **MLP и HGB расходятся** на потоках вне диапазона train (в 6 раз чаще): константная экстраполяция у дерева против линейной у MLP. Пример — PortScan: HGB 0.9996, MLP 0.000.
- [x] 5.3.5 Случай 4: **поздняя фаза Slowhttptest**. В val всего 49 потоков этого класса; 73 % тестовых потоков получают скор в [0.5, t) и срезаются порогом.
- [x] 5.3.6 Каждый случай разобран по схеме «что → данные → почему (геометрия, граница, дисбаланс) → что можно сделать».

### 5.4 Коммит Part D — ✅
- [x] 5.4.1 Перезапуск ноутбука 04 с нуля.
- [x] 5.4.2 Обновить статусы в PLAN.md и README.md.
- [x] 5.4.3 `git commit -m "Part D: multi-seed benchmark, regime shift and error analysis"`.

---

## 6. Оформление и сдача — ✅ выполнено (кроме пунктов, которые заполняешь ты)

### 6.1 README.md
- [x] 6.1.1 Описание задачи, результаты Part A, таблица статусов.
- [x] 6.1.2 Инструкция по воспроизведению.
- [x] 6.1.3 Железо и ограничения по ресурсам.
- [x] 6.1.4 Ссылки на источники.
- [~] 6.1.5 Generative AI disclosure — черновик есть; пропущено по решению автора, заполнить вручную перед сдачей.
- [~] 6.1.6 Состав команды и распределение работы — пропущено по решению автора, заполнить вручную перед сдачей.
- [x] 6.1.7 Итоговая таблица метрик (после Part D).

### 6.2 Качество ноутбуков
- [x] 6.2.1 Ноутбуки выполняются сверху вниз без ошибок (01–04).
- [x] 6.2.2 Выводы в markdown на английском (01–04).
- [x] 6.2.3 Цифры в тексте совпадают с таблицами (финальная сверка README ↔ `results/tables`).
- [x] 6.2.4 Seeds зафиксированы.

### 6.3 Git
- [x] 6.3.1 Коммиты по частям — см. «Правило коммитов».
- [x] 6.3.2 `data/` и чекпоинты исключены в `.gitignore`.

### 6.4 Сдача в Moodle
- [ ] 6.4.1 Архив или ссылка на репозиторий с ноутбуками, `src/`, README и результатами.
- [ ] 6.4.2 Одна загрузка на команду.

### 6.5 Финальный коммит
- [x] 6.5.1 `git commit -m "Final: README cleanup and plan status"`.

---

## 7. Подготовка к защите (на английском) — ⬜

Вопросы, которые почти наверняка зададут:
1. Why did you drop IPs, ports, Flow ID and Timestamp? What would happen if you kept them? *(аблация: +0.003 / +0.005 PR-AUC)*
2. How exactly does your split prevent leakage? Show the zero-overlap proof. *(минутные группы, сессии, assert)*
3. Why are there so few DoS Hulk flows in val/test? *(долгие keep-alive соединения, сессионная утечка)*
4. Why fit the scaler only on train? What leaks otherwise?
5. Why PR-AUC and not accuracy or ROC-AUC under heavy class imbalance?
6. How did you choose the threshold? Why not 0.5? What's the trade-off between Recall and FPR for an IDS?
7. What does `pos_weight` do mathematically? How is focal loss different?
8. Why residual connections, LayerNorm or BatchNorm, AdamW (vs Adam + L2)?
9. How does early stopping work in your code, and which checkpoint is restored?
10. Why does the MLP or the tree model degrade more under shift?
11. Walk through one error case: why did the model fail?
12. Why is std near zero for LogReg?

Для команды из двух человек: **каждый** должен уметь объяснить **все** части, а не только свою.

---

## 8. Финальная самопроверка по рубрике

- [x] (A) NaN/±Inf/дубликаты/нулевая дисперсия посчитаны **точно**
- [x] (A) Таблица всех признаков с причинами drop/keep
- [x] (A) Сплит 70/15/15, пересечения = 0 (доказано кодом), таблица сдвига классов
- [x] (A) Скейлер и импутер обучены только на train
- [x] (B) LogReg: `C` подобран на val, учтён дисбаланс
- [x] (B) Деревья: depth/leaf/lr подобраны на val
- [x] (B) Train time (s) и ms/1000 flows для обеих моделей
- [x] (C) `nn.Module`, ≥2 скрытых слоя, norm, dropout, обоснованная «фишка»
- [x] (C) AdamW, `lr` и `wd` подобраны на val, взвешенный или focal loss
- [x] (C) Early stopping по val PR-AUC с восстановлением чекпоинта
- [x] (C) Кривые обучения
- [x] (C) Порог подобран на val и зафиксирован для test
- [x] (D) ≥3 seed'а, mean ± std, все метрики + вычислительная стоимость + число параметров
- [x] (D) Стресс-тест на сдвиг с выводами о деградации
- [x] (D) Матрицы ошибок + ≥3 конкретных разбора с объяснением «почему»
