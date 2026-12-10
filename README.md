# От научной статьи к проверенной разметке с помощью LLM-агента

**Команда:** Осман (`osman`), Саид (`said`), Кирилл (`kirill`).

Проект посвящён автоматическому поиску доказательств в научных статьях и проверке обоснованности утверждений авторов. Сравниваются однопроходная LLM и многошаговый агент на одной базовой модели — DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`).

Основной эксперимент включает 18 утверждений из трёх статей, проверка устойчивости — восемь утверждений и два смыслосохраняющих преобразования для каждого, контрольный эксперимент — шесть утверждений из отдельной статьи №50.

## Архитектура

Агент выполняет анализ утверждения, гибридный поиск доказательств по полной статье (BM25Plus, MiniLM и Reciprocal Rank Fusion), определение вердикта и отдельную перепроверку (self-check). На выходе сохраняются вердикт (`warranted`, `overclaimed`, `contradicted` или `insufficient`), идентификаторы найденных блоков, уверенность и краткое обоснование.

## Установка

Python 3.11 (проверено на 3.11.9). Команды выполняются из корня репозитория:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Для новых запросов к модели необходимо задать `OPENROUTER_API_KEY` в локальном `.env` или переменных окружения. API-ключ нельзя добавлять в Git. При первом запуске гибридного поиска может потребоваться загрузка весов MiniLM. Проверка данных и пересчёт сохранённых метрик не требуют запросов к API.

## Структура репозитория

| Путь | Содержание |
|---|---|
| `run.py`, `src/` | Baseline и многошаговый агент |
| `scripts/`, `tests/`, `schemas/` | Валидация, метрики, тесты и JSON-схемы |
| `data/papers/` | Полные структурированные тексты статей |
| `data/submission/` | Claims, источники, ручная и согласованная разметка, исходные и исправленные ответы, рецензии |
| `data/robustness/` | Преобразованные входы, manifest, предсказания и повторные запуски |
| `data/control/` | Контрольная статья, входы, разметка, результаты и настройки |
| `logs/` | Журналы экспериментов |
| [`reports/report.md`](reports/report.md) | Аналитический отчёт |
| [`reports/contributions.md`](reports/contributions.md) | Вклад участников |

## Запуск baseline и агента

Следующие команды выполняют новые платные API-запросы и сохраняют результаты отдельно от исходных экспериментальных данных:

```bash
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/new_baseline.jsonl
python run.py --method agent --input data/submission/inputs.jsonl --output outputs/new_agent.jsonl
```

Параметры CLI доступны через `python run.py --help`. Для повторной серии экспериментов на устойчивость и контрольной оценки использовались модель DeepSeek V4.1 Flash, `temperature=0`, `max_tokens=16384` и фиксированный провайдер `OPENROUTER_PROVIDER=Relace`. Настройки сохранены в `data/robustness/repeated/version.json` и `data/control/version.json`.

## Проверка данных и тесты

```bash
python scripts/validate.py --kind paper --path data/papers
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/submission/llm_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
python -m unittest discover -s tests -v
```

## Расчёт метрик

Основной эксперимент и человеческие исправления:

```bash
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/llm_raw.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl
python scripts/score.py --human data/submission/llm_corrected.jsonl
python scripts/score.py --human data/submission/agent_corrected.jsonl
```

Устойчивость:

```bash
python scripts/score.py --gold data/submission/final_annotations.jsonl --manifest data/robustness/manifest.jsonl --repeats data/robustness/repeated/run1.jsonl data/robustness/repeated/run2.jsonl data/robustness/repeated/run3.jsonl
```

Контрольный эксперимент:

```bash
python scripts/score.py --gold data/control/reference_content.jsonl --pred data/control/baseline_raw.jsonl --inputs data/control/inputs.jsonl
python scripts/score.py --gold data/control/reference_content.jsonl --pred data/control/agent_raw.jsonl --inputs data/control/inputs.jsonl
```

## Основные результаты

| Метрика | Baseline | Агент |
|---|---:|---:|
| Accuracy | 66,67% (12/18) | 88,89% (16/18) |
| Macro-F1 | 0,4970 | 0,7141 |
| Evidence precision | 34,04% | 26,87% |
| Evidence recall | 76,19% | 85,71% |
| Evidence F1 | 0,4706 | 0,4091 |
| Исправления вердиктов | 6 | 2 |

В экспериментах на устойчивость вердикты сохранялись в 91,67% пар для каждого преобразования, точные наборы доказательств — в 37,5%. На отдельной контрольной статье оба метода достигли accuracy 83,33% (5/6) и recall доказательств 100% относительно использованной разметки.

Подробные результаты, разбор ошибок, условия сравнения и ограничения исследования приведены в [аналитическом отчёте](reports/report.md).
