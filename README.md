# Lead Scoring System

Нейросетевая система оценки вероятности конверсии лида в клиента.  
Ансамбль MLP + GradientBoosting + RandomForest + LogisticRegression, FastAPI, SQLite, live-дашборд.

---

## Структура проекта

```
lidsys/
│
├── 1_concept/
│   └── README.md                  — концептуальная модель, архитектура, описание признаков
│
├── 2_prototype/                   — FastAPI сервер + ML + база данных
│   ├── main.py                    — API эндпоинты (FastAPI)
│   ├── ml_model.py                — нейросеть: ансамбль MLP+GB+RF+LR, обучение, предсказание
│   ├── database.py                — SQLite WAL, все операции с БД, миграции
│   ├── metadata_extractor.py      — парсинг User-Agent, IP геолокация, UTM-метки
│   ├── requirements.txt           — зависимости Python
│   ├── leads.db                   — база данных SQLite (создаётся автоматически)
│   ├── model.joblib               — сохранённая модель (создаётся после обучения)
│   ├── encoders.joblib            — LabelEncoder для категориальных признаков
│   └── scaler.joblib              — MinMaxScaler для числовых признаков
│
├── 3_simulation/                  — симулятор ботов + дашборд
│   ├── dashboard.html             — live-дашборд (открыть в браузере)
│   ├── simulator.py               — CLI симулятор: генерирует ботов, отправляет запросы к API
│   ├── bot_profiles.py            — профили ботов с поведенческими параметрами
│   ├── requirements.txt           — зависимости симулятора
│   └── simulation.db              — результаты симуляции (создаётся автоматически)
│
└── README.md
```

---

## Быстрый старт

### 1. Установка зависимостей

```bash
cd 2_prototype
pip install fastapi uvicorn scikit-learn numpy pandas joblib httpx python-multipart
```

### 2. Запуск API сервера

```bash
cd 2_prototype
python main.py
```

API запустится на `http://127.0.0.1:8000`  
Swagger документация: `http://127.0.0.1:8000/docs`

### 3. Открыть дашборд

Открыть файл `3_simulation/dashboard.html` в браузере.  
Нажать **▶ Запустить** — боты начнут генерироваться в реальном времени.

### 4. Запуск симулятора из командной строки

```bash
# из корня проекта
python 3_simulation/simulator.py --waves 20 --bots 8 --interval 1
```

Параметры:
- `--waves` — количество волн (по умолчанию 20)
- `--bots` — ботов в каждой волне (по умолчанию 5)
- `--interval` — интервал между волнами в секундах (по умолчанию 3)
- `--profile` — фильтр по профилю: `random_browser` / `interested_visitor` / `hot_buyer` / `mobile_scroller`

После завершения симуляция автоматически запускает обучение нейросети.

### 5. Принудительное обучение нейросети

Через дашборд — кнопка **⬡ Обучить нейросеть**.

Или через API:
```bash
curl -X POST http://127.0.0.1:8000/model/train
```

Минимум для обучения: **30 записей** с известным результатом конверсии.

---

## API Endpoints

| Метод | URL | Описание |
|---|---|---|
| `POST` | `/lead/start` | Начало сессии, извлечение метаданных, ранний скоринг |
| `POST` | `/lead/event` | Поведенческое событие, пересчёт скоринга |
| `POST` | `/lead/end` | Конец сессии, финальный скоринг, автопереобучение |
| `POST` | `/lead/convert` | Отметить лид как конвертированного клиента |
| `POST` | `/score` | **Прямой скоринг** по метаданным без создания сессии |
| `GET`  | `/lead/{session_id}` | Полные данные лида + история предсказаний |
| `GET`  | `/stats` | Статистика в реальном времени |
| `POST` | `/model/train` | Принудительное переобучение нейросети |
| `GET`  | `/model/status` | Статус модели, метрики, история обучений |
| `GET`  | `/model/features` | Важность признаков (из RandomForest) |
| `POST` | `/debug/clear` | Очистить все данные |

### Пример прямого скоринга (`/score`)

```bash
curl -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "ip": "85.143.1.100",
    "user_agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/124.0.0.0",
    "referrer": "https://www.google.com/search?q=buy",
    "query_string": "utm_source=google",
    "session_duration": 240,
    "pages_visited": 6,
    "scroll_depth": 75,
    "cart_added": 1
  }'
```

Ответ:
```json
{
  "metadata": { "source": "google", "device_type": "desktop", "browser": "Chrome", ... },
  "score": {
    "probability": 0.82,
    "probability_pct": 82.0,
    "segment": "hot",
    "segment_label": "Горячий",
    "model_version": "v20260517_012927",
    "model_used": "neural_ensemble",
    "explanation": ["Добавил товар в корзину (+)", "Долгая сессия 240с (+)", ...]
  }
}
```

---

## Нейросеть

### Архитектура ансамбля

| Модель | Вес | Роль |
|---|---|---|
| MLPClassifier (128→64→32, ReLU, Adam) | 3 | Нелинейные паттерны поведения |
| GradientBoostingClassifier (150 деревьев) | 3 | Табличные данные, взаимодействия признаков |
| RandomForestClassifier (100 деревьев) | 2 | Важность признаков, устойчивость |
| LogisticRegression | 1 | Линейная база, интерпретируемость |

### Признаки (22 штуки)

**Метаданные источника:** `source`, `device_type`, `browser`, `os`, `country`  
**Поведенческие:** `session_duration`, `pages_visited`, `scroll_depth`, `clicks_count`, `time_on_key_page`, `form_interactions`, `video_watched`, `bounce`, `cart_added`, `checkout_started`  
**Временные:** `hour_of_day`, `day_of_week`, `visit_number`, `is_returning`  
**Производные:** `engagement_score`, `intent_score`, `pages_per_minute`

### Самообучение

- Автоматическое переобучение каждые **40 новых записей**
- Минимум для обучения: **30 записей**
- До обучения — эвристический скоринг
- Метрики: ROC-AUC, Precision, Recall, F1, Brier Score

---

## Профили ботов

| Профиль | Конверсия | Источники | Устройства | Описание |
|---|---|---|---|---|
| `random_browser` | ~5% | google, yandex, direct | mobile, desktop | Зашёл и ушёл |
| `interested_visitor` | ~35% | google, yandex, referral | desktop, mobile | Изучает сайт |
| `hot_buyer` | ~75% | direct, google | desktop | Готов купить |
| `mobile_scroller` | ~15% | vk, instagram, telegram | mobile | Листает с телефона |

---

## Сегменты лидов

| Сегмент | Вероятность | Действие |
|---|---|---|
| ❄ Холодный | 0–30% | Ретаргетинг, прогрев |
| 🌡 Тёплый | 30–70% | Email-цепочка, нутриция |
| 🔥 Горячий | 70–100% | Срочный звонок менеджера |

---

## База данных (SQLite)

| Таблица | Описание |
|---|---|
| `leads` | Все сессии с метаданными и поведением |
| `events` | Лог поведенческих событий |
| `predictions` | История предсказаний модели |
| `model_metrics` | Метрики качества по версиям модели |
